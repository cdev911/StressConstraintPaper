// C++ headers

// Deal.II headers

// Project headers
#include <BubbleResponseComplianceNlSIMP.h>

namespace StructuralOptimization {

  template<int dim>
  BubbleResponseComplianceNlSIMP<dim>::BubbleResponseComplianceNlSIMP(Parameter &par_, Mesh<dim> &mesh_, EddBVP_<dim> &bvp_)
      :
      BubbleResponse_<dim>(par_, mesh_, bvp_),
      mpi_communicator(par_.mpi_communicator),
      this_mpi_process(par_.this_mpi_process),
      pcout(par_.pcout),
      compute_timer(par_.compute_timer),
      _data(par_.data),
      _mesh(mesh_),
      _bvp(bvp_)
      {
        if (par_.data.material_law == "NeoHooke")
          _mat = std::make_unique<MaterialNeoHookeCompressible<dim>>(par_.data);
        else if (par_.data.material_law == "StVenant")
          _mat = std::make_unique<MaterialStVenant<dim>>(par_.data);
        else
          throw std::runtime_error("invalid non linear material");

      }

  template<int dim>
  void BubbleResponseComplianceNlSIMP<dim>::_ComputeElementSensitivity(){

    Vector<double> global_solution(this->_bvp._solution);
    _sensitivity.reinit(_bvp._tria_base.n_active_cells());

    _min_sensitivity = 1e20;
    _max_sensitivity = 0.0;

    FESystem<dim> fe_void(FE_Nothing<dim>(), dim);
    FESystem<dim> fe_solid(FE_Q<dim>(_data.poly_degree), dim);
    hp::FECollection<dim> fe_collection;
    fe_collection.push_back(fe_void);
    fe_collection.push_back(fe_solid);

    QGauss<dim> quadrature_formula_inside( _data.poly_degree + 1);
    QGauss<dim> quadrature_formula_void(1);

    hp::QCollection<dim> q_collection_inside;
    q_collection_inside.push_back(quadrature_formula_void); // void cells
    q_collection_inside.push_back(quadrature_formula_inside); // solid cells

    // FEValues for inside
    hp::FEValues<dim> fe_values_hp_inside(fe_collection, q_collection_inside,
                                          update_values | update_gradients | update_quadrature_points |
                                          update_JxW_values);

    const FEValuesExtractors::Vector u_extractor(0);

    unsigned int dofs_per_cell = fe_solid.dofs_per_cell;

    FullMatrix<double> cell_matrix(dofs_per_cell, dofs_per_cell);

    unsigned int counter = 0;
    for (const auto &cell : _bvp._dof_handler_base.active_cell_iterators()) {
      if (!cell->is_locally_owned()) {
        ++counter;
        continue;
      }

      if (cell->material_id() != e_inside_cell) {
        ++counter;
        continue;
      }

      cell_matrix = 0.0;
      fe_values_hp_inside.reinit(cell);

      const FEValues<dim> &fe_values_inside = fe_values_hp_inside.get_present_fe_values();

      //Vector to store the gradients of the solution at
      //n_q_points quadrature points
      std::vector<Tensor<2, dim> > solution_grads_u(fe_values_inside.n_quadrature_points);
      //Fill the previous vector using get_function_gradients
      fe_values_inside[u_extractor].get_function_gradients(global_solution, solution_grads_u);

      for (unsigned int q = 0; q < fe_values_inside.n_quadrature_points; ++q) {

        Tensor<2, dim> F_def_grad = Physics::Elasticity::Kinematics::F(solution_grads_u[q]);
        SymmetricTensor<2, dim> S_sec_pk_stress = _mat->GetSecondPiolaStress(F_def_grad);
        SymmetricTensor<4, dim> E_elasticity_tensor = _mat->GetLagrangianElasticityTensor(F_def_grad);

        //The quadrature weight for the current quadrature point
        const double JxW = fe_values_inside.JxW(q);

        for (unsigned int i = 0; i < dofs_per_cell; ++i) {

          Tensor<2, dim> shape_gradient_wrt_ref_config_i = fe_values_inside[u_extractor].gradient(i, q);
          SymmetricTensor<2, dim> sym_def_grad_shape_grad_wrt_ref_i = symmetrize(
              transpose(F_def_grad) * shape_gradient_wrt_ref_config_i);

          for (unsigned int j = 0; j < dofs_per_cell; ++j) {

            Tensor<2, dim> shape_gradient_wrt_ref_config_j = fe_values_inside[u_extractor].gradient(j, q);
            SymmetricTensor<2, dim> sym_shape_grad_wrt_ref_j_def_grad = symmetrize(
                transpose(shape_gradient_wrt_ref_config_j) * F_def_grad);

            cell_matrix(i, j) += ((symmetrize(transpose(shape_gradient_wrt_ref_config_j) *
                                                  shape_gradient_wrt_ref_config_i) *
                                       S_sec_pk_stress) //geometrical contribution
                                      + (sym_def_grad_shape_grad_wrt_ref_i *
                                         E_elasticity_tensor // The material contribution:
                                         * sym_shape_grad_wrt_ref_j_def_grad))
                                     * JxW;
          }
        }
      } // end of loop over quadrature points
      _element_stiffness_matrix[cell->id()] = cell_matrix;

      // get solution corresonding to cell dofs
      Vector<double> local_solution(dofs_per_cell);
      cell->get_dof_values(global_solution, local_solution);

      // compute sensitivity
      double sensitivity;
      Vector<double> tmp(dofs_per_cell);
      cell_matrix.vmult(tmp, local_solution);
      sensitivity = local_solution * tmp;

      _element_sensitivity[cell->id()] = sensitivity; // to be used when loop over cells
      _sensitivity[counter] = sensitivity; // for output.
      ++counter;

      if(sensitivity <= _min_sensitivity)
        _min_sensitivity = sensitivity;
      if(sensitivity >= _max_sensitivity)
        _max_sensitivity = sensitivity;

    } // end of loop over cells

    std::vector<double> min_sensitivities = Utilities::MPI::all_gather(mpi_communicator, _min_sensitivity);
    std::vector<double> max_sensitivities = Utilities::MPI::all_gather(mpi_communicator, _max_sensitivity);

    _min_sensitivity = *(std::min_element(min_sensitivities.begin(),min_sensitivities.end()));
    _max_sensitivity = *(std::min_element(max_sensitivities.begin(),max_sensitivities.end()));

//    std::cout << __FILE__ << ":" << __LINE__ << "| P:" << this_mpi_process
//              << " min_sens= " << _min_sensitivity
//              << " max_sens= " << _max_sensitivity << std::endl;
  }


  template<int dim>
  void BubbleResponseComplianceNlSIMP<dim>::_FilterSensitivity(){

    _filtered_sensitivity.reinit(_bvp._tria_base.n_active_cells());

    _min_sensitivity = 1e20;
    _max_sensitivity = 0.0;

    unsigned int counter = 0;
    for (const auto &cell : _bvp._dof_handler_base.active_cell_iterators()) {
      if (!cell->is_locally_owned()) {
        ++counter;
        continue;
      }

      if (cell->material_id() != e_inside_cell ){
        ++counter;
        continue;
      }

      double cell_measures = cell->measure();
      _filtered_element_sensitivity[cell->id()] = _element_sensitivity[cell->id()];

      // find the neighbours
      for(unsigned int face_n : GeometryInfo<dim>::face_indices()){
        const auto neighbor = cell->neighbor(face_n);

        if(!neighbor->is_active())
          continue;
        if(neighbor->material_id() != e_inside_cell)
          continue;

        cell_measures += neighbor->measure();
        _filtered_element_sensitivity[cell->id()] += _element_sensitivity[neighbor->id()];
      }
      _filtered_element_sensitivity[cell->id()] /= cell_measures;
      _filtered_sensitivity[counter] = _filtered_element_sensitivity[cell->id()];
      ++counter;

      if(_filtered_element_sensitivity[cell->id()] <= _min_sensitivity)
        _min_sensitivity = _filtered_element_sensitivity[cell->id()];
      if(_filtered_element_sensitivity[cell->id()] >= _max_sensitivity)
        _max_sensitivity = _filtered_element_sensitivity[cell->id()];
    } // end of loop over cells


    std::vector<double> min_sensitivities = Utilities::MPI::all_gather(mpi_communicator, _min_sensitivity);
    std::vector<double> max_sensitivities = Utilities::MPI::all_gather(mpi_communicator, _max_sensitivity);

    _min_sensitivity = *(std::min_element(min_sensitivities.begin(),min_sensitivities.end()));
    _max_sensitivity = *(std::min_element(max_sensitivities.begin(),max_sensitivities.end()));

//    std::cout << __FILE__ << ":" << __LINE__ << "| P:" << this_mpi_process
//              << " min_sens= " << _min_sensitivity
//              << " max_sens= " << _max_sensitivity << std::endl;
  }


  template<int dim>
  void BubbleResponseComplianceNlSIMP<dim>::_PrepareBubblePointsToRemove(){
//    std::cout << __FILE__ << ":" << __LINE__ << "| P:" << this_mpi_process << " I am removing bubble" << std::endl;

    this->_points_to_remove.clear();

    _ComputeElementSensitivity();
    _FilterSensitivity();

    double boundary_zone = ((6.0 * _bvp.min_face_length_base) < (1.5*_data.bubble_patch_radius)) ? (1.5*_data.bubble_patch_radius) : (6.0 * _bvp.min_face_length_base);
    double threshold_factor = std::sqrt(_max_sensitivity/_min_sensitivity)*_min_sensitivity;

    for (const auto& cell : _bvp._dof_handler_base.active_cell_iterators()){

      if (!cell->is_locally_owned())
        continue;


      if (cell->material_id() != e_inside_cell )
        continue;


      Point<dim> cell_center = cell->center();
      double distance_from_shape = _mesh.DistanceFromShape(cell_center);
      if(distance_from_shape < boundary_zone)
        continue;

      if(_filtered_element_sensitivity[cell->id()] <= threshold_factor) {
//        cell->set_material_id(e_outside_cell);
        this->_points_to_remove.push_back(cell->center());

//        std::cout << __FILE__ << ":" << __LINE__ << "| P:" << this_mpi_process
//                  << " Removing cell with center: " << cell->center()
//                  << " Sensitivity = " <<  _filtered_element_sensitivity[cell->id()]
//                  << " Min sensitivity = " << _min_sensitivity
//                  << " Max sensitivity = " << _max_sensitivity << std::endl;
      }

    } // end of loop over base cells

    return;
  }

  template<int dim>
  Point<dim> BubbleResponseComplianceNlSIMP<dim>::GetBubblePosition() {
    TimerOutput::Scope t(this->compute_timer, "BubbleResponseComplianceNlSIMP<dim>::GetBubblePosition");

    _ComputeElementSensitivity();

    Point<dim> min_position;
    double min_sensitivity = 1e20;

    double boundary_zone = ((6.0 * _bvp.min_face_length_base) < (1.5*_data.bubble_patch_radius)) ? (1.5*_data.bubble_patch_radius) : (6.0 * _bvp.min_face_length_base);

    unsigned int counter = 0;
    for (const auto& cell : _bvp._dof_handler_base.active_cell_iterators()){

      if (!cell->is_locally_owned()) {
        ++counter;
        continue;
      }

      if (cell->material_id() != e_inside_cell ){
        ++counter;
        continue;
      }

      Point<dim> cell_center = cell->center();
      double distance_from_shape = _mesh.DistanceFromShape(cell_center);
      if(distance_from_shape < boundary_zone)
        continue;

      if(_data.mirror_patch ){
        double distance_from_mirror = std::abs(cell_center[_data.mirror_about_axis] - _data.mirror_center_coord);
        if(distance_from_mirror < boundary_zone)
          continue;
      }

      if(_element_sensitivity[cell->id()] < min_sensitivity){
        min_sensitivity = _element_sensitivity[cell->id()] ;
        min_position = cell->center();
      }

    }
    std::vector<Point<dim>> min_points = Utilities::MPI::all_gather(mpi_communicator, min_position);
    std::vector<double> min_sensitivities = Utilities::MPI::all_gather(mpi_communicator, min_sensitivity);

    int minElementIndex = std::min_element(min_sensitivities.begin(),min_sensitivities.end()) - min_sensitivities.begin();

    min_position = min_points[minElementIndex];

    return min_position;
  }

  template<int dim>
  void BubbleResponseComplianceNlSIMP<dim>::PushBubbleOutputData(DataOutput<dim, BaseTriaType<dim>, hp::DoFHandler<dim>> &output) {
    std::vector<std::string> sens_names(1, "topo_sens"), fil_sens_names(1, "topo_sens_filt");
    std::vector<DataComponentInterpretation::DataComponentInterpretation>
        sens_data_component_interpretation(DataComponentInterpretation::component_is_scalar),
        fil_sens_data_component_interpretation(DataComponentInterpretation::component_is_scalar);
    output.template PushDataName<Vector<double>>(_sensitivity, sens_names,
                                                 sens_data_component_interpretation,
                                                 &_bvp._dof_handler_base);
    output.template PushDataName<Vector<double>>(_filtered_sensitivity, fil_sens_names,
                                                 fil_sens_data_component_interpretation,
                                                 &_bvp._dof_handler_base);
  }// end of functions

} // End of StructuralOptimization namespace

template
class StructuralOptimization::BubbleResponseComplianceNlSIMP<2>;

template
class StructuralOptimization::BubbleResponseComplianceNlSIMP<3>;