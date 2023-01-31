// C++ headers

// Deal.II headers

// Project headers
#include <BubbleResponseComplianceSIMP.h>

namespace StructuralOptimization {

  template<int dim>
  BubbleResponseComplianceSIMP<dim>::BubbleResponseComplianceSIMP(Parameter &par_, Mesh<dim> &mesh_, EddBVP_<dim> &bvp_)
      :
      BubbleResponse_<dim>(par_, mesh_, bvp_),
      mpi_communicator(par_.mpi_communicator),
      this_mpi_process(par_.this_mpi_process),
      pcout(par_.pcout),
      compute_timer(par_.compute_timer),
      _data(par_.data),
      _mesh(mesh_),
      _bvp(bvp_),
      _mat(par_.data) {

  }

  template<int dim>
  void BubbleResponseComplianceSIMP<dim>::_ComputeElementSensitivity(){

    Vector<double> global_solution(this->_bvp._solution);
    _sensitivity.reinit(_bvp._tria_base.n_active_cells());
    n_inside_cells = 0;
    n_outside_cells = 0;
    unsigned int n_inside_cells_per_p =0, n_outside_cells_per_p =0;
    double inside_measure_p=0.0, outside_measure_p=0.0;

    n_inside_cells = Utilities::MPI::sum(n_inside_cells_per_p, mpi_communicator);
    n_outside_cells = Utilities::MPI::sum(n_outside_cells_per_p, mpi_communicator);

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

    Tensor<4, dim> elasticity_tensor = _mat.GetElasticityTensor();

    unsigned int counter = 0;
    for (const auto &cell : _bvp._dof_handler_base.active_cell_iterators()) {
      if (!cell->is_locally_owned()) {
        ++counter;
        continue;
      }

      if (cell->material_id() == e_outside_cell ) {
        ++n_outside_cells_per_p;
        outside_measure_p += cell->measure();
      }

      if (cell->material_id() != e_inside_cell ){
        ++counter;
        continue;
      }

      ++n_inside_cells_per_p;
      inside_measure_p += cell->measure();

      cell_matrix = 0.0;
      fe_values_hp_inside.reinit(cell);

      const FEValues<dim> &fe_values_inside = fe_values_hp_inside.get_present_fe_values();

      for (unsigned int q = 0; q < fe_values_inside.n_quadrature_points; ++q) {
        for (unsigned int i = 0; i < dofs_per_cell; ++i) {
          SymmetricTensor<2, dim> Grad_N_i = symmetrize(fe_values_inside[u_extractor].gradient(i, q));
          for (unsigned int j = 0; j < dofs_per_cell; ++j) {
            SymmetricTensor<2, dim> Grad_N_j = symmetrize(fe_values_inside[u_extractor].gradient(j, q));
            cell_matrix(i, j) +=
                contract3(Grad_N_i, elasticity_tensor, Grad_N_j) * fe_values_inside.JxW(q);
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

    } // end of loop over cells

    n_inside_cells = Utilities::MPI::sum(n_inside_cells_per_p, mpi_communicator);
    n_outside_cells = Utilities::MPI::sum(n_outside_cells_per_p, mpi_communicator);
    inside_measure = Utilities::MPI::sum(inside_measure_p, mpi_communicator);
    outside_measure = Utilities::MPI::sum(outside_measure_p, mpi_communicator);

    const unsigned int vol_index = std::distance(_data.responses.begin(),  std::find(_data.responses.begin(), _data.responses.end(), "volume"));
    const unsigned int vol_ub_index = std::distance(_data.constraints_ub_id.begin(),  std::find(_data.constraints_ub_id.begin(), _data.constraints_ub_id.end(), vol_index));
    bubble_radius = std::sqrt(std::abs(this->initial_inside_measure*_data.constraints_ub[vol_ub_index] - inside_measure)/ dealii::numbers::PI);
    bubble_radius *= _data.constraints_ub[vol_ub_index];
//    std::cout << __FILE__ << ":" << __LINE__ << "| P:" << this_mpi_process
//              << " inital_inside_measure = " << this->initial_inside_measure
//              << " inside_measure = " << inside_measure
//              << " bubble_radius = " << bubble_radius << std::endl;

  }

  template<int dim>
  void BubbleResponseComplianceSIMP<dim>::_FilterSensitivity(){

    _filtered_sensitivity.reinit(_bvp._tria_base.n_active_cells());

    _map_sensitivity_cell.clear();

    _min_sensitivity = 1e20;
    _max_sensitivity = 0.0;

    unsigned int counter = 0; // counter used only to write output data with correct index.
    for (const auto &cell : _bvp._dof_handler_base.active_cell_iterators()) {
      if (!cell->is_locally_owned()) {
        ++counter;
        continue;
      }

      if (cell->material_id() != e_inside_cell ){
        ++counter;
        continue;
      }

      // here we are getting the list of neighbours
      std::vector<typename hp::DoFHandler<dim>::active_cell_iterator> adjacent_cells;
      std::map<CellId, typename hp::DoFHandler<dim>::active_cell_iterator> neighbours_cellid_iter;
      // find the neighbours
      for(unsigned int vertex_n =0; vertex_n < GeometryInfo<dim>::vertices_per_cell ; ++vertex_n){

        unsigned int vertex_index = cell->vertex_index(vertex_n);
        adjacent_cells = GridTools::find_cells_adjacent_to_vertex(_bvp._dof_handler_base, vertex_index);

        for(const auto &adj_cell : adjacent_cells){
          if(!adj_cell->is_active())
            continue;
          if(adj_cell->material_id() != e_inside_cell)
            continue;

          neighbours_cellid_iter[adj_cell->id()] = adj_cell;
        } // end of loop over adj cells
      } // end of loop over cell vertex
      // end of getting the list of cell neighbours

      double cell_measures = cell->measure();
      _filtered_element_sensitivity[cell->id()] = _element_sensitivity[cell->id()]*cell_measures;
      for(const auto &iter : neighbours_cellid_iter){
        cell_measures += iter.second->measure();
        _filtered_element_sensitivity[cell->id()] += (iter.second->measure()*_element_sensitivity[iter.first]);
      }
      _filtered_element_sensitivity[cell->id()] /= cell_measures;

      _map_sensitivity_cell.emplace(_filtered_element_sensitivity[cell->id()], cell);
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
  void BubbleResponseComplianceSIMP<dim>::_PrepareBubblePointsToRemove(){
//    std::cout << __FILE__ << ":" << __LINE__ << "| P:" << this_mpi_process << " I am removing bubble" << std::endl;

    this->_points_to_remove.clear();

    _ComputeElementSensitivity();
    _FilterSensitivity();

    // if volume constraint is satisfied stop removing points.
    const unsigned int vol_index = std::distance(_data.responses.begin(),  std::find(_data.responses.begin(), _data.responses.end(), "volume"));
    const unsigned int vol_ub_index = std::distance(_data.constraints_ub_id.begin(),  std::find(_data.constraints_ub_id.begin(), _data.constraints_ub_id.end(), vol_index));
    if(inside_measure < this->initial_inside_measure*_data.constraints_ub[vol_ub_index] )
      return;

    bubble_radius = 0.5*std::sqrt(std::abs(this->initial_inside_measure*_data.constraints_ub[vol_ub_index] - inside_measure)/dealii::numbers::PI);
//    bubble_radius = 0.05;
    double boundary_zone = ((8.0 * _bvp.min_face_length_base) < (bubble_radius)) ? (bubble_radius) : (8.0 * _bvp.min_face_length_base);

    std::multimap<double, Point<dim>> map_sensitivity_center_p;
    for(const auto &iter : _map_sensitivity_cell){

      Point<dim> cell_center = iter.second->center();
      double distance_from_shape = _mesh.DistanceFromShape(cell_center);
      if(distance_from_shape < boundary_zone)
        continue;

      map_sensitivity_center_p.emplace(iter.first, iter.second->center());
    }

    std::vector<std::multimap<double, Point<dim>>> all_p_sensitivity_center = Utilities::MPI::all_gather(mpi_communicator, map_sensitivity_center_p);
    std::multimap<double, Point<dim>> all_sensitivity_center;
    for(const auto &map : all_p_sensitivity_center){
      for(const auto &iter : map){
        all_sensitivity_center.emplace(iter.first, iter.second);
      }
    }

    const unsigned int n_cells_to_remove = std::ceil(n_inside_cells*_data.frac_of_cells_remove);
//    std::cout << __FILE__ << ":" << __LINE__ << "| P:" << this_mpi_process
//              << " num of qualified items: " << all_sensitivity_center.size()
//              << " num of cells to remove: " << n_cells_to_remove << std::endl;

    unsigned int n_points =0;
    double threshold = 0.0;

    // doing this to avoid asymmetric removal of cells.
    // Example if only 3 cells were to be removed. Based on bubble radius value. But there is a 4th cell with
    // exactly same sensitivity on the symmetric side. We should also take care to remove this.
    for(const auto &iter: all_sensitivity_center){
      ++n_points;
      if(n_points == n_cells_to_remove) {
        threshold=iter.first*1.0001; // doing this to avoid asymmetric removal of cells.
        break;
      }
    }

    for(const auto &iter: all_sensitivity_center){
      if(iter.first < threshold) {
        Point<dim> cell_center = iter.second;
        double distance_from_shape = _mesh.DistanceFromShape(cell_center);
        if(distance_from_shape > boundary_zone)
          this->_points_to_remove.push_back(iter.second);
      }
      else
        break;
    }

    return;
  }

  template<int dim>
  Point<dim> BubbleResponseComplianceSIMP<dim>::GetBubblePosition() {

    TimerOutput::Scope t(this->compute_timer, "BubbleResponseComplianceSIMP<dim>::GetBubblePosition");

    _ComputeElementSensitivity();

    Point<dim> min_position;
    double min_sensitivity = 1e20;

    double boundary_zone = ((6.0 * _bvp.min_face_length_base) < (1.5*bubble_radius)) ? (1.5*bubble_radius) : (6.0 * _bvp.min_face_length_base);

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
  void BubbleResponseComplianceSIMP<dim>::PushBubbleOutputData(DataOutput<dim, BaseTriaType<dim>, hp::DoFHandler<dim>> &output) {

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
class StructuralOptimization::BubbleResponseComplianceSIMP<2>;

template
class StructuralOptimization::BubbleResponseComplianceSIMP<3>;