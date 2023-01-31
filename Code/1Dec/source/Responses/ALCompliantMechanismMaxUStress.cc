// C++ headers

// Deal.II headers

// Project headers
#include <ALCompliantMechanismMaxUStress.h>

namespace StructuralOptimization {
  
  template<int dim>
  ALCompliantMechanismMaxUStress<dim>::ALCompliantMechanismMaxUStress(Parameter &par_, Mesh<dim> &mesh_, EddBVP_<dim> &bvp_)
      :
      Response_<dim>(par_, mesh_, bvp_),
      mpi_communicator(par_.mpi_communicator),
      n_mpi_processes(par_.n_mpi_processes),
      this_mpi_process(par_.this_mpi_process),
      pcout(par_.pcout),
      compute_timer(par_.compute_timer),
      _adjoint_al_cm_stress(par_, bvp_),
      _mat(par_.data),
      _shape_debug_output(par_.data, par_.mpi_communicator, par_.compute_timer, "alcmlsc-shape", bvp_._tria_shape)
  {

    if (par_.data.material_law == "NeoHooke")
      _nl_mat = std::make_unique<MaterialNeoHookeCompressible<dim>>(par_.data);
    else if (par_.data.material_law == "StVenant")
      _nl_mat = std::make_unique<MaterialStVenant<dim>>(par_.data);

    if(this_mpi_process == 0) {
      std::string logging_filename = this->_data.destination_path + this->_data.analysis_name
                                     + "al_cmsc-logging.csv";

      std::remove(logging_filename.c_str());

          _logging.open(logging_filename, std::ios_base::app);
          _logging << "Iter , Function , CM contribution , Stress contribution , Penalty r, Max stress, Out force[id | force]" << std::endl;
        }
  }


  template<int dim>
  ALCompliantMechanismMaxUStress<dim>::~ALCompliantMechanismMaxUStress() = default;

  template<int dim>
  void ALCompliantMechanismMaxUStress<dim>::RunAdjointBVP() {

    _adjoint_al_cm_stress.Run();

  }

  template<int dim>
  void ALCompliantMechanismMaxUStress<dim>::GetAdjointOutputData(DataOutput<dim, BaseTriaType<dim>, hp::DoFHandler<dim>> &output) {
    _adjoint_al_cm_stress.GetOutputData(output, "adj_max_disp");
    PROJ_MPI_BARRIER
  }

  template<int dim>
  double ALCompliantMechanismMaxUStress<dim>::GetFunction() {
    Vector<double> sol(this->_bvp._solution), rhs(_adjoint_al_cm_stress._adjoint_rhs_cm);
    double max_disp = sol * rhs;
    max_disp *= -1.0; // -ve sign because we minimize the max displacement

    if(_first_evaluation){
      _al_penalty_r = 2.0 * std::abs(max_disp);
      _max_al_penalty_r = 10000.0 * std::abs(max_disp);
      n_vertices_previous = this->_bvp._dof_handler_shape_scalar.n_dofs();
      if(this->_data.stress_constraint_type == "local"){
        for(unsigned int i=0;i<n_vertices_previous;++i)
          _slack_mu[i] = 0.0;
      } else if(this->_data.stress_constraint_type == "global") {
        _pnorm_slack_mu = 0.0;
      }
    }

    double sum_stress_penalty;
    if(this->_data.stress_constraint_type == "local") {
      sum_stress_penalty = _ComputeLocalStressSummation();
      _adjoint_al_cm_stress.SetAlParameters(_al_penalty_r, _slack_mu);
    }
    else if(this->_data.stress_constraint_type == "global") {
      sum_stress_penalty = _ComputePnormStressSummation();
      _adjoint_al_cm_stress.SetHelpVariables(_integral_p_norm_vm, _volume, _outer_contribution_machauly_bracket);
    }
    else
      throw std::runtime_error("incorrect stress constraint type.");

    // Running 2nd time because the slack variables are updated after ComputeLocalStressSummation()
    _adjoint_al_cm_stress.Run();

    _first_evaluation = false; // _first_evaluation variable is also used in _ComputeLocalStressSummation(). So it set false only after _ComputeLocalStressSummation is called once.
    n_vertices_previous = this->_bvp._dof_handler_shape_scalar.n_dofs(); // this is set to new values after evaluation of _ComputeLocalStressSummation(). Because the previous values are used here.
    double result = max_disp + sum_stress_penalty;

    if(this_mpi_process == 0)
      _logging << _cycle << " , " << result << " , " << max_disp << " , " << sum_stress_penalty << " , " << _al_penalty_r << " , " << _max_vm_stress << " , ";

    std::map<unsigned int, double> out_forces = _GetOutputSpringForces();
    for(auto &[id, force]:out_forces)
      _logging << id << " | " << force << " , " << std::endl;

    return result;
  }

  template<int dim>
  double ALCompliantMechanismMaxUStress<dim>::_ComputeLocalStressSummation(){

    struct RefinedPointInterpolationData{
      unsigned int current_vertex_index;
      double vm_stress;
      double stress_constraint;
      std::vector<typename DoFHandler<dim - 1, dim>::active_cell_iterator> adjacent_cells_to_vertex;
    };
    std::vector<RefinedPointInterpolationData> vec_refined_point_interpolation_data;

    // Removing repeated dbc id, we will have repeated id corresponding to each dof constrained.
    std::vector<int> unique_dirichlet_id = this->_data.dbc_id;
    sort(unique_dirichlet_id.begin(), unique_dirichlet_id.end());
    unique_dirichlet_id.erase(std::unique(unique_dirichlet_id.begin(), unique_dirichlet_id.end()),
                              unique_dirichlet_id.end());

    double summation_stress_al = 0.0;

    double old_al_penalty_r = 0.0;
    if(!_first_evaluation) {
      old_al_penalty_r = _al_penalty_r;
      _al_penalty_r = std::min(_al_penalty_r * 1.2, _max_al_penalty_r);
    }

    // To handle adaptive shape refinement. Each processor should have all the old Ids and mu values to perform interpolation.
    const bool is_shape_refined = (n_vertices_previous != this->_bvp._dof_handler_shape_scalar.n_dofs());

    _max_vm_stress = 0.0;

    FESystem<dim> fe_smoothing(FE_Q<dim>(this->_data.poly_degree), 1);

    // Get data from bvp
    // in these map, the key is enum.
    std::map<unsigned int, Vector<double>> primary_bvp_data;
    std::map<unsigned int, Vector<double>> primary_shape_data;
    if(dim == 2) {
      for (unsigned int i = e_sym_grad_u_11; i <= e_sym_grad_u_22; ++i) {
        primary_bvp_data[i] = this->_bvp.GetPostprocessingData(i);
        primary_shape_data[i] = this->_bvp.GetShapePostprocessingData(i);
      }
    } else if(dim == 3){
      for (unsigned int i = e_sym_grad_u_11; i <= e_sym_grad_u_33; ++i) {
        primary_bvp_data[i] = this->_bvp.GetPostprocessingData(i);
        primary_shape_data[i] = this->_bvp.GetShapePostprocessingData(i);
      }
    }
    {
      unsigned int enum_index = e_von_mises_s;
      primary_shape_data[enum_index] = this->_bvp.GetShapePostprocessingData(enum_index);
    }

    // Vectors for output.
    const unsigned int n_vertices = this->_bvp._dof_handler_shape_scalar.n_dofs();
    Vector<double> output_node_stress(n_vertices);
    Vector<double> output_al_contribution(n_vertices);
    Vector<double> output_slack_mu(n_vertices);


    Vector<double> output_node_stress_shapepp(n_vertices);
    std::vector<typename DoFHandler<dim - 1, dim>::active_cell_iterator> adjacent_cells_shape;
    for (unsigned int v = 0; v < n_vertices; ++v) {
      unsigned int dof_index = 0;
      Point<dim> vertex;

      adjacent_cells_shape = GridTools::find_cells_adjacent_to_vertex(this->_bvp._shape_smoothing_dof_handler, v);

      if (adjacent_cells_shape.empty())
        std::cout << "Could not establish adjacent_cells for shape vertex.." << std::endl;

      bool flag = true;

      for (const auto &adj_cell : adjacent_cells_shape) {

//        unsigned int mat_id = adj_cell->material_id();
        // If shape material id belongs to dirichlet id, do not compute
//        if(std::find(unique_dirichlet_id.begin(), unique_dirichlet_id.end(),mat_id) != unique_dirichlet_id.end())
//          continue;

        if(!flag)
          continue;

        if (flag) {
          if (adj_cell->vertex_index(0) == v) {
            vertex = adj_cell->vertex(0);
            dof_index = adj_cell->vertex_dof_index(0, 0);
          } else if (adj_cell->vertex_index(1) == v) {
            vertex = adj_cell->vertex(1);
            dof_index = adj_cell->vertex_dof_index(1, 0);
          } else
            std::cout << "Could not establish dof_index.." << std::endl;
        }
        flag = false;

        unsigned int enum_index = e_von_mises_s;

        const double vm_stress = primary_shape_data[enum_index][dof_index];
        _max_vm_stress = std::max(_max_vm_stress, vm_stress);
        const double stress_constraint = (vm_stress/this->_data.vm_stress_allow - 1.0);

        bool should_add_al_contribution = true;
        // Below block for co of mu in case of shape refinement.
        if(is_shape_refined) {
          if (this->_mesh.shape_new_vertex_index_2_old_index[dof_index] == -1){ // just collect data to perform interpolation later.
            RefinedPointInterpolationData temp_data;
            temp_data.current_vertex_index = dof_index;
            temp_data.vm_stress = vm_stress;
            temp_data.stress_constraint = stress_constraint;
            temp_data.adjacent_cells_to_vertex = adjacent_cells_shape;

            vec_refined_point_interpolation_data.push_back(temp_data);

            should_add_al_contribution = false;
            _slack_mu[dof_index] = 0.0;
          } else{
            _slack_mu[dof_index] = std::max(
                _slack_mu[dof_index] + old_al_penalty_r * stress_constraint,
                0.0);
          }
        }
        else { // shape not refined
          _slack_mu[dof_index] = std::max(
              _slack_mu[dof_index] + old_al_penalty_r * stress_constraint,
              0.0);
        }

        // Do not perform computation and logging for refined cells.
        if(should_add_al_contribution) {
          double slack_contribution = _slack_mu[dof_index] / _al_penalty_r;
          double al_contribution = _al_penalty_r * 0.5
                                   * std::pow(std::max(slack_contribution + stress_constraint, 0.0), 2.0);

          summation_stress_al += al_contribution;

          output_node_stress[dof_index] = vm_stress;
          output_slack_mu[dof_index] = _slack_mu[dof_index];
          output_al_contribution[dof_index] = al_contribution;
        }

        output_node_stress_shapepp[dof_index] = primary_shape_data[enum_index][dof_index];
      } // end of loop over adjacent_cells_shape

    } // end of loop over vertices

    // Interpolating values for the refined nodes
    if(!_first_evaluation && is_shape_refined) {
      std::map<unsigned int, double> reduced_Ids_v_slack_mu;
      std::vector<std::map<unsigned int, double>> vec_slack_mu = Utilities::MPI::all_gather(mpi_communicator, _slack_mu);
      for(auto &proc_slack_mu : vec_slack_mu)
        for(auto &[id, val] : proc_slack_mu)
          reduced_Ids_v_slack_mu[id] = val; // all the ids are old ids

      for(auto &ref_point_data : vec_refined_point_interpolation_data) {

        const unsigned int current_vertex_index = ref_point_data.current_vertex_index;
        double vm_stress = ref_point_data.vm_stress;
        double stress_constraint = ref_point_data.stress_constraint;

        // do interpolation
        // Find neighbouring vertices
        std::vector<unsigned int> neighbours_vertex_indices;
        std::vector<typename DoFHandler<dim - 1, dim>::active_cell_iterator> vertex_neighbour_cells
         = ref_point_data.adjacent_cells_to_vertex;
        for(auto &neigh_cell : vertex_neighbour_cells){
          for(unsigned int v_neigh =0; v_neigh < GeometryInfo<dim-1>::vertices_per_cell ; ++v_neigh){
            const unsigned int neigh_vertex_index = neigh_cell->vertex_dof_index(v_neigh, 0);
            if(neigh_vertex_index != current_vertex_index){
              neighbours_vertex_indices.push_back(neigh_vertex_index);
              int old_neigh_index = this->_mesh.shape_new_vertex_index_2_old_index[neigh_vertex_index];
              if(old_neigh_index == -1) {
                std::string err = std::string(__FILE__) + ":" + std::to_string(__LINE__) +
                                  " old_neigh_index cannot be -1. neigh of newly created vertex are old vertex. Hence the implementation is wrong.";
                throw std::runtime_error(err);
              }
            }
          }// end of loop over vetices
        } // end of loop over neighbour cells


        if(neighbours_vertex_indices.size() != 2) {
          std::string err = std::string(__FILE__) + ":" + std::to_string(__LINE__) +
                            " In 2D there should be exactly 2 nighbours.";
          throw std::runtime_error(err);
        }

        double sum_neigh_slack = 0.0;
        for(auto& neigh_vi:neighbours_vertex_indices){
          if(reduced_Ids_v_slack_mu.find(neigh_vi) != reduced_Ids_v_slack_mu.end())
            sum_neigh_slack += reduced_Ids_v_slack_mu[neigh_vi];
        }

        _slack_mu[current_vertex_index] = sum_neigh_slack * 0.5; // interpolation.

        double slack_contribution = _slack_mu[current_vertex_index] / _al_penalty_r;
        double al_contribution = _al_penalty_r * 0.5
                                 * std::pow(std::max(slack_contribution + stress_constraint, 0.0) , 2.0);

        summation_stress_al += al_contribution;

        output_node_stress[current_vertex_index] = vm_stress;
        output_slack_mu[current_vertex_index] = _slack_mu[current_vertex_index];
        output_al_contribution[current_vertex_index] = al_contribution;
      } // loop over refined cell data

    } // if is_shape_refined


    summation_stress_al = Utilities::MPI::sum(summation_stress_al,mpi_communicator);

    std::vector<std::string> stress_names(1, "vm_stress"),
                             al_names(1, "al_cntribution"),
                             mu_names(1, "slack_mu");
    std::vector<DataComponentInterpretation::DataComponentInterpretation>
        component_interpretation(1, DataComponentInterpretation::component_is_scalar);
    _shape_debug_output.template PushDataName<Vector<double>>(output_node_stress, stress_names,
                                                              component_interpretation,
                                                              &this->_bvp._dof_handler_shape_scalar);
    _shape_debug_output.template PushDataName<Vector<double>>(output_al_contribution, al_names,
                                                              component_interpretation,
                                                              &this->_bvp._dof_handler_shape_scalar);
    _shape_debug_output.template PushDataName<Vector<double>>(output_slack_mu, mu_names,
                                                              component_interpretation,
                                                              &this->_bvp._dof_handler_shape_scalar);
    std::vector<std::string> stresspp_names(1, "vm_stress_pp");
    _shape_debug_output.template PushDataName<Vector<double>>(output_node_stress_shapepp, stresspp_names,
                                                              component_interpretation,
                                                              &this->_bvp._dof_handler_shape_scalar);

    _shape_debug_output.WriteDataOutput(_cycle++);
    _max_vm_stress = Utilities::MPI::max(_max_vm_stress, mpi_communicator);

    return summation_stress_al;

  } // end of function

  template<int dim>
  double ALCompliantMechanismMaxUStress<dim>::_ComputePnormStressSummation(){
    hp::FECollection<dim> fe_collection;
    FESystem<dim> fe_solid(FE_Q<dim>(this->_data.poly_degree), dim);
    FESystem<dim> fe_void(FE_Nothing<dim>(), dim);
    fe_collection.push_back(fe_void);
    fe_collection.push_back(fe_solid);

    const FEValuesExtractors::Vector u_fe(0);

    QGauss<dim> quadrature_formula_inside(this->_data.poly_degree+ 1), quadrature_formula_boundary(this->_data.cut_cell_quadrature);
    QGauss<dim> quadrature_formula_void(1);
    hp::QCollection<dim> q_collection_inside, q_collection_boundary;
    q_collection_inside.push_back(quadrature_formula_void); // void cells
    q_collection_inside.push_back(quadrature_formula_inside); // solid cells

    q_collection_boundary.push_back(quadrature_formula_void); // void cells
    q_collection_boundary.push_back(quadrature_formula_boundary); // solid cells

    hp::FEValues<dim> fe_values_hp_inside(fe_collection, q_collection_inside,
                                          update_gradients | update_quadrature_points | update_JxW_values);

    hp::FEValues<dim> fe_values_hp_boundary(fe_collection, q_collection_boundary,
                                            update_gradients | update_quadrature_points | update_JxW_values);


    double local_integral_p_norm_vm = 0.0,
        local_volume = 0.0;

    for(auto &cell : this->_bvp._dof_handler_base.active_cell_iterators()) {
      if (!cell->is_locally_owned())
        continue;

      if (cell->material_id() == e_inside_cell) {

        fe_values_hp_inside.reinit(cell);
        const FEValues<dim> &fe_values_inside = fe_values_hp_inside.get_present_fe_values();
        const unsigned int n_q_points = fe_values_inside.n_quadrature_points;
        std::vector<SymmetricTensor<2, dim>> solution_sym_grads_u(n_q_points);
        std::vector<Tensor<2, dim>> solution_grads_u(n_q_points);
        fe_values_inside[u_fe].get_function_symmetric_gradients(this->_bvp._solution, solution_sym_grads_u);
        fe_values_inside[u_fe].get_function_gradients(this->_bvp._solution, solution_grads_u);
        for (unsigned int q = 0; q < n_q_points; ++q) {

          double vm_stress = 0.;
          if(this->_data.bvp_type == "elasticityLin")
            vm_stress = _mat.GetVonMisesStress(solution_sym_grads_u[q]);
          else if(this->_data.bvp_type == "elasticityNonLin")
            vm_stress = _nl_mat->GetVonMisesStress(Physics::Elasticity::Kinematics::F(solution_grads_u[q]));
          else
            throw std::runtime_error("PNVM Stress response not supported for current BVP.");

          // In some cases the vm_stress turn out to be zero this will result in nan error so this check.
          if(vm_stress == 0)
            continue;

          local_volume += fe_values_inside.JxW(q);

          double norm_stress = vm_stress / this->_data.vm_stress_allow;
          local_integral_p_norm_vm += (std::pow(norm_stress , this->_data.vm_p_norm_par) * fe_values_inside.JxW(q));
        } // end of loop over q points
      } // end if inside cell

      if (cell->material_id() == e_boundary_cell) {

        fe_values_hp_boundary.reinit(cell);
        const FEValues<dim> &fe_values_boundary = fe_values_hp_boundary.get_present_fe_values();
        const unsigned int n_q_points = fe_values_boundary.n_quadrature_points;
        std::vector<SymmetricTensor<2, dim>> solution_sym_grads_u(n_q_points);
        std::vector<Tensor<2, dim>> solution_grads_u(n_q_points);
        fe_values_boundary[u_fe].get_function_symmetric_gradients(this->_bvp._solution, solution_sym_grads_u);
        fe_values_boundary[u_fe].get_function_gradients(this->_bvp._solution, solution_grads_u);
        for (unsigned int q = 0; q < n_q_points; ++q) {
          Point<dim> q_point = fe_values_boundary.quadrature_point(q);

          if (!GeometryAlgorithms::PointInShape(q_point, this->_bvp._tria_shape, this->_bvp.min_face_length_base))
            continue;

          double vm_stress = 0.;
          if(this->_data.bvp_type == "elasticityLin")
            vm_stress = _mat.GetVonMisesStress(solution_sym_grads_u[q]);
          else if(this->_data.bvp_type == "elasticityNonLin")
            vm_stress = _nl_mat->GetVonMisesStress(Physics::Elasticity::Kinematics::F(solution_grads_u[q]));
          else
            throw std::runtime_error("PNVM Stress response not supported for current BVP.");

          // In some cases the vm_stress turn out to be zero this will result in nan error so this check.
          if(vm_stress == 0)
            continue;

          local_volume += fe_values_boundary.JxW(q);
          double norm_stress = vm_stress / this->_data.vm_stress_allow;
          local_integral_p_norm_vm += (std::pow(norm_stress, this->_data.vm_p_norm_par) * fe_values_boundary.JxW(q));
        } // end of loop over q points
      } // end if boundary cell
    } // end of loop over cells

    _integral_p_norm_vm = Utilities::MPI::sum(local_integral_p_norm_vm, mpi_communicator);

    _volume = Utilities::MPI::sum(local_volume, mpi_communicator);

    double p_norm_function = ((std::pow(_integral_p_norm_vm / _volume, 1.0 / this->_data.vm_p_norm_par)) - 1.0);

    double old_al_penalty_r = 0.0;
    if(!_first_evaluation) {
      old_al_penalty_r = _al_penalty_r;
      _al_penalty_r = std::min(_al_penalty_r * 1.2, _max_al_penalty_r);
    }

    _pnorm_slack_mu = std::max(
        _pnorm_slack_mu + old_al_penalty_r * p_norm_function,
        0.0);

    _outer_contribution_machauly_bracket = _al_penalty_r * std::max((_pnorm_slack_mu/_al_penalty_r) + p_norm_function, 0.0);

    const double result = 0.5 * _al_penalty_r * std::pow(std::max((_pnorm_slack_mu/_al_penalty_r) + p_norm_function, 0.0) , 2.0);

    // --------------------------------------------------------------------------------------------------
    // Computing max stress based on shape post process data.
    // Removing repeated dbc id, we will have repeated id corresponding to each dof constrained.
    std::vector<int> unique_dirichlet_id = this->_data.dbc_id;
    sort(unique_dirichlet_id.begin(), unique_dirichlet_id.end());
    unique_dirichlet_id.erase(std::unique(unique_dirichlet_id.begin(), unique_dirichlet_id.end()),
                              unique_dirichlet_id.end());

    double local_max_vm_stress = 0.0;
    std::map<unsigned int, Vector<double>> primary_shape_data;
    unsigned int enum_index = e_von_mises_s;
    primary_shape_data[enum_index] = this->_bvp.GetShapePostprocessingData(enum_index);

    const unsigned int n_vertices = this->_bvp._dof_handler_shape_scalar.n_dofs();
    std::vector<typename DoFHandler<dim - 1, dim>::active_cell_iterator> adjacent_cells_shape;
    for (unsigned int v = 0; v < n_vertices; ++v) {
      unsigned int dof_index = 0;

      adjacent_cells_shape = GridTools::find_cells_adjacent_to_vertex(this->_bvp._shape_smoothing_dof_handler, v);

      if (adjacent_cells_shape.empty())
        std::cout << "Could not establish adjacent_cells for shape vertex.." << std::endl;

      bool flag = true;

      for (const auto &adj_cell : adjacent_cells_shape) {

//        unsigned int mat_id = adj_cell->material_id();
        // If shape material id belongs to dirichlet id, do not compute
//        if (std::find(unique_dirichlet_id.begin(), unique_dirichlet_id.end(), mat_id) != unique_dirichlet_id.end())
//          continue;

        if (!flag)
          continue;

        if (flag) {
          if (adj_cell->vertex_index(0) == v) {
            dof_index = adj_cell->vertex_dof_index(0, 0);
          } else if (adj_cell->vertex_index(1) == v) {
            dof_index = adj_cell->vertex_dof_index(1, 0);
          } else
            std::cout << "Could not establish dof_index.." << std::endl;
        }
        flag = false;

        unsigned int enum_index = e_von_mises_s;

        const double vm_stress = primary_shape_data[enum_index][dof_index];
        local_max_vm_stress = std::max(local_max_vm_stress, vm_stress);
      } // end of loop over adjacent cells

    } // end of loop over vertices
    _max_vm_stress = Utilities::MPI::max(local_max_vm_stress, mpi_communicator);
    // --------------------------------------------------------------------------------------------------


    return result;
  }

  template<int dim>
  void ALCompliantMechanismMaxUStress<dim>::IntegrateBaseCellShapeGradient(typename hp::DoFHandler<dim>::active_cell_iterator &cell,
                                                                              Point<dim> &segment_p1, Point<dim> &segment_p2,
                                                                              std::vector<std::vector<Point<dim>>> &subtriangulation,
                                                                              Point<dim> &v1, Point<dim> &v2, Point<dim> &v3,
                                                                              Point<dim> &anchor,
                                                                              double &shape_cell_measure,
                                                                              double &base_cell_gradient_density) {

    if(this->_data.stress_constraint_type == "local") {
      LocalStressIntegrateBaseCellShapeGradient(cell,
                                                segment_p1, segment_p2,
                                                subtriangulation,
                                                v1, v2, v3,
                                                anchor,
                                                shape_cell_measure,
                                                base_cell_gradient_density);
    } else if(this->_data.stress_constraint_type == "global") {
      GlobalPNormStressIntegrateBaseCellShapeGradient(cell,
                                                segment_p1, segment_p2,
                                                subtriangulation,
                                                v1, v2, v3,
                                                anchor,
                                                shape_cell_measure,
                                                base_cell_gradient_density);
    }
    else
      throw std::runtime_error("incorrect stress constraint type.");


  }

  template<>
  void ALCompliantMechanismMaxUStress<2>::LocalStressIntegrateBaseCellShapeGradient(typename hp::DoFHandler<2>::active_cell_iterator &cell,
                                                            Point<2> &segment_p1, Point<2> &segment_p2,
                                                            std::vector<std::vector<Point<2>>> &subtriangulation,
                                                            Point<2> &v1, Point<2> &v2, Point<2> &v3,
                                                            Point<2> &anchor,
                                                            double &shape_cell_measure,
                                                            double &base_cell_gradient_density)
  {
    // dim=2 --> ignore subtriangulation, v1, v2, v3 input
    (void) subtriangulation, (void) v1, (void) v2, (void) v3;

    base_cell_gradient_density = 0;

    unsigned int dofs_per_cell, dof_index;
    Point<2> q_point, unit_q_point;
    std::vector<Point<2> > q_points, unit_q_points;

    double tmp_sens_density;
    std::vector<double> sens_density;

    std::vector<unsigned int> local_dof_indices;

    double frac, d_ext, N_anchor, N_i;
    double segment_jacobian, segment_gauss_weight;

    const unsigned int n_q_points = 2;
    const double frac_1 = 0.2113249;
    const double frac_2 = 0.7886751;

    FESystem<2> _fe_smoothing(FE_Q<2>(this->_data.poly_degree), 1);

    // Get data from bvp
    // in these map, the key is enum.
    std::map<unsigned int, Vector<double>> primary_bvp_data;
    std::map<unsigned int, Vector<double>> adjoint_bvp_data;

    for (unsigned int i = e_sym_grad_u_11; i <= e_sym_grad_u_22; ++i) {
      primary_bvp_data[i] = this->_bvp.GetPostprocessingData(i);
      adjoint_bvp_data[i] = _adjoint_al_cm_stress.GetPostprocessingData(i);
    }

    q_points.clear();
    unit_q_points.clear();
    sens_density.clear();

    // determine location of quadrature points within base cell
    for (unsigned int q = 0; q < n_q_points; ++q) {
      frac = frac_1;
      if (q == 1)
        frac = frac_2;

      q_point = (1 - frac) * segment_p1;
      q_point += frac * segment_p2;

      if (!cell->point_inside(q_point))
        std::cout << "integration point not within cell domain.." << std::endl;

      for (unsigned int d = 0; d < 2; ++d) {
        d_ext = 2 * std::abs((cell->center()[d] - cell->vertex(0)[d]));
        unit_q_point[d] = (q_point[d] - cell->vertex(0)[d]) / d_ext;
      }

      q_points.push_back(q_point);
      unit_q_points.push_back(unit_q_point);
    }

    // determine cmp density at each quadrature point
    dofs_per_cell = cell->get_fe().dofs_per_cell;
    local_dof_indices.resize(dofs_per_cell);
    cell->get_dof_indices(local_dof_indices);

    MaterialLinElastic<2> mat(this->_data);
    SymmetricTensor<2, 2> adj_sym_grad_U, primary_sym_grad_U;
    SymmetricTensor<4, 2> elasticity_tensor = mat.GetElasticityTensor();

    Tensor<1, 2> segment_normal;
    segment_normal[0] = segment_p2[1] - segment_p1[1];
    segment_normal[1] = segment_p1[0] - segment_p2[0];
    segment_normal /= segment_normal.norm();

    for (unsigned int q = 0; q < n_q_points; ++q) {
      unit_q_point = unit_q_points[q];

      adj_sym_grad_U = 0;
      primary_sym_grad_U = 0;

      for (unsigned int i = 0; i < dofs_per_cell; ++i) {

        dof_index = local_dof_indices[i];
        N_i = _fe_smoothing.shape_value(i, unit_q_point);

        adj_sym_grad_U[0][0] += N_i * adjoint_bvp_data[e_sym_grad_u_11][dof_index];
        adj_sym_grad_U[0][1] += N_i * adjoint_bvp_data[e_sym_grad_u_12][dof_index];
        adj_sym_grad_U[1][1] += N_i * adjoint_bvp_data[e_sym_grad_u_22][dof_index];

        primary_sym_grad_U[0][0] += N_i * primary_bvp_data[e_sym_grad_u_11][dof_index];
        primary_sym_grad_U[0][1] += N_i * primary_bvp_data[e_sym_grad_u_12][dof_index];
        primary_sym_grad_U[1][1] += N_i * primary_bvp_data[e_sym_grad_u_22][dof_index];

      }

      tmp_sens_density = contract3(adj_sym_grad_U, elasticity_tensor, primary_sym_grad_U);

      sens_density.push_back(tmp_sens_density);
    }

    segment_jacobian = segment_p1.distance(segment_p2);
    segment_gauss_weight = .5;

    // integrate quadrature point contributions
    for (unsigned int q = 0; q < n_q_points; ++q) {
      q_point = q_points[q];
      N_anchor = 1 - (anchor.distance(q_point) / shape_cell_measure);
      base_cell_gradient_density +=
          N_anchor * sens_density[q] * segment_gauss_weight * segment_jacobian;
    }

  } // end of function

  template<>
  void ALCompliantMechanismMaxUStress<3>::LocalStressIntegrateBaseCellShapeGradient(typename hp::DoFHandler<3>::active_cell_iterator &cell,
                                                            Point<3> &segment_p1, Point<3> &segment_p2,
                                                            std::vector<std::vector<Point<3>>> &subtriangulation,
                                                            Point<3> &v1, Point<3> &v2, Point<3> &v3,
                                                            Point<3> &anchor,
                                                            double &shape_cell_measure,
                                                            double &base_cell_gradient_density)
  {
    // dim=3 --> ignore segment_p1, segment_p2 and cell_ext input
    (void) segment_p1, (void) segment_p2, (void) shape_cell_measure;

    base_cell_gradient_density = 0;

    Tensor<1, 3> edge_a, edge_b, edge_c;
    Point<3> q_point, unit_q_point;
    Tensor<1, 3> b0, b1, b2;
    double len_a, len_b, len_c;
    double s, tmp_area, d_ext;
    double d00, d01, d11, d20, d21, denom;
    double u, v, w, N_anchor, N_i;
    unsigned int anchor_bary;
    unsigned int dof_index;
    std::vector<Point<3>> tmp_tria;
    std::vector<Point<3>> q_points, unit_q_points;

    double tmp_sens_density;
    std::vector<double> sens_density;

    unsigned int dofs_per_cell;
    std::vector<unsigned int> local_dof_indices;
    unsigned int n_q_points = 3;
    double unit_tria_area = 0.5;
    double gauss_weight = 1.0 / 3.0;
    const double tol = 1.e-8;

    FESystem<3> _fe_smoothing(FE_Q<3>(this->_data.poly_degree), 1);

    MaterialLinElastic<3> mat(this->_data);
    SymmetricTensor<2, 3> adj_sym_grad_U, primary_sym_grad_U;
    SymmetricTensor<4, 3> elasticity_tensor = mat.GetElasticityTensor();

    // Get data from bvp
    // in these map, the key is enum.
    std::map<unsigned int, Vector<double>> primary_bvp_data;
    std::map<unsigned int, Vector<double>> adjoint_bvp_data;

    for (unsigned int i = e_sym_grad_u_11; i <= e_sym_grad_u_33; ++i) {
      primary_bvp_data[i] = this->_bvp.GetPostprocessingData(i);
      adjoint_bvp_data[i] = _adjoint_al_cm_stress.GetPostprocessingData(i);
    }

    b0 = v2 - v1;
    b1 = v3 - v1;

    anchor_bary = 0;
    if (anchor.distance(v1) < tol)
      anchor_bary = 1;
    else if (anchor.distance(v2) < tol)
      anchor_bary = 2;
    else if (anchor.distance(v3) < tol)
      anchor_bary = 3;

    if (anchor_bary == 0)
      std::cout << "could not establish anchor bary coord.." << std::endl;

    for (unsigned int tria = 0; tria < subtriangulation.size(); ++tria) {
      // get current tria
      tmp_tria = subtriangulation[tria];

      edge_a = tmp_tria[1] - tmp_tria[0];
      edge_b = tmp_tria[2] - tmp_tria[0];
      edge_c = tmp_tria[2] - tmp_tria[1];

      len_a = edge_a.norm();
      len_b = edge_b.norm();
      len_c = edge_c.norm();

      // evaluate area of current tria
      s = 0.5 * (len_a + len_b + len_c);
      tmp_area = std::pow(s * (s - len_a) * (s - len_b) * (s - len_c), 0.5);

      // determine quadrature point locations
      q_points.clear();
      unit_q_points.clear();
      for (unsigned int q = 0; q < n_q_points; ++q) {
        if (q == 0)
          q_point = 0.5 * (tmp_tria[0] + tmp_tria[1]);
        else if (q == 1)
          q_point = 0.5 * (tmp_tria[0] + tmp_tria[2]);
        else if (q == 2)
          q_point = 0.5 * (tmp_tria[1] + tmp_tria[2]);

        for (unsigned int d = 0; d < 3; ++d) {
          d_ext = 2 * std::abs((cell->center()[d] - cell->vertex(0)[d]));
          unit_q_point[d] = (q_point[d] - cell->vertex(0)[d]) / d_ext;
        }

        q_points.push_back(q_point);
        unit_q_points.push_back(unit_q_point);
      }

      // determine cmp density at each quadrature point
      dofs_per_cell = cell->get_fe().dofs_per_cell;
      local_dof_indices.clear();
      local_dof_indices.resize(dofs_per_cell);
      cell->get_dof_indices(local_dof_indices);
      sens_density.clear();
      for (unsigned int q = 0; q < n_q_points; ++q) {
        unit_q_point = unit_q_points[q];

        adj_sym_grad_U = 0;
        primary_sym_grad_U = 0;

        for (unsigned int i = 0; i < dofs_per_cell; ++i) {

          dof_index = local_dof_indices[i];
          N_i = _fe_smoothing.shape_value(i, unit_q_point);

          adj_sym_grad_U[0][0] += N_i * adjoint_bvp_data[e_sym_grad_u_11][dof_index];
          adj_sym_grad_U[0][1] += N_i * adjoint_bvp_data[e_sym_grad_u_12][dof_index];
          adj_sym_grad_U[1][1] += N_i * adjoint_bvp_data[e_sym_grad_u_22][dof_index];
          adj_sym_grad_U[0][2] += N_i * adjoint_bvp_data[e_sym_grad_u_13][dof_index];
          adj_sym_grad_U[1][2] += N_i * adjoint_bvp_data[e_sym_grad_u_23][dof_index];
          adj_sym_grad_U[2][2] += N_i * adjoint_bvp_data[e_sym_grad_u_33][dof_index];


          primary_sym_grad_U[0][0] += N_i * primary_bvp_data[e_sym_grad_u_11][dof_index];
          primary_sym_grad_U[0][1] += N_i * primary_bvp_data[e_sym_grad_u_12][dof_index];
          primary_sym_grad_U[1][1] += N_i * primary_bvp_data[e_sym_grad_u_22][dof_index];
          primary_sym_grad_U[0][2] += N_i * primary_bvp_data[e_sym_grad_u_13][dof_index];
          primary_sym_grad_U[1][2] += N_i * primary_bvp_data[e_sym_grad_u_23][dof_index];
          primary_sym_grad_U[2][2] += N_i * primary_bvp_data[e_sym_grad_u_33][dof_index];

        }

        tmp_sens_density = contract3(adj_sym_grad_U, elasticity_tensor, primary_sym_grad_U);

        sens_density.push_back(tmp_sens_density);
      }

      // loop over quadrature points
      for (unsigned int q = 0; q < n_q_points; ++q) {
        q_point = q_points[q];
        b2 = q_point - v1;

        // barycentric coordinates (u,v,w) of q_point with respect to triangle (v1, v2, v3)
        d00 = b0 * b0;
        d01 = b0 * b1;
        d11 = b1 * b1;
        d20 = b2 * b0;
        d21 = b2 * b1;
        denom = d00 * d11 - d01 * d01;
        v = (d11 * d20 - d01 * d21) / denom;
        w = (d00 * d21 - d01 * d20) / denom;
        u = 1.0 - v - w;

        N_anchor = 0;
        if (anchor_bary == 1)
          N_anchor = u;
        else if (anchor_bary == 2)
          N_anchor = v;
        else if (anchor_bary == 3)
          N_anchor = w;

        base_cell_gradient_density +=
            N_anchor * sens_density[q] * gauss_weight * unit_tria_area * 2.0 * tmp_area;
      }
    }
  }


  template<>
  void ALCompliantMechanismMaxUStress<2>::GlobalPNormStressIntegrateBaseCellShapeGradient(typename hp::DoFHandler<2>::active_cell_iterator &cell,
                                                               Point<2> &segment_p1, Point<2> &segment_p2,
                                                               std::vector<std::vector<Point<2>>> &subtriangulation,
                                                               Point<2> &v1, Point<2> &v2, Point<2> &v3,
                                                               Point<2> &anchor,
                                                               double &shape_cell_measure,
                                                               double &base_cell_gradient_density)
  {
    // dim=2 --> ignore subtriangulation, v1, v2, v3 input
    (void) subtriangulation, (void) v1, (void) v2, (void) v3;

    base_cell_gradient_density = 0.0;

    unsigned int dofs_per_cell, dof_index;
    Point<2> q_point, unit_q_point;
    std::vector<Point<2> > q_points, unit_q_points;

    double tmp_sens_density=0.0;
    std::vector<double> sens_density;

    std::vector<unsigned int> local_dof_indices;

    double frac, d_ext, N_anchor, N_i;
    double segment_jacobian, segment_gauss_weight;

    const unsigned int n_q_points = 2;
    const double frac_1 = 0.2113249;
    const double frac_2 = 0.7886751;

    FESystem<2> fe_smoothing(FE_Q<2>(this->_data.poly_degree), 1);

    // Get data from bvp
    // in these map, the key is enum.
    std::map<unsigned int, Vector<double>> primary_bvp_data;
    std::map<unsigned int, Vector<double>> adjoint_bvp_data;

    for (unsigned int i = e_sym_grad_u_11; i <= e_sym_grad_u_22; ++i) {
      primary_bvp_data[i] = this->_bvp.GetPostprocessingData(i);
      adjoint_bvp_data[i] = _adjoint_al_cm_stress.GetPostprocessingData(i);
    }

    if (this->_data.bvp_type == "elasticityNonLin") {
      for (unsigned int i = e_grad_u_11; i <= e_grad_u_22; ++i) {
        adjoint_bvp_data[i] = _adjoint_al_cm_stress.GetPostprocessingData(i);
      }
      for (unsigned int i = e_def_grad_F_11; i <= e_def_grad_F_22; ++i) {
        primary_bvp_data[i] = _bvp.GetPostprocessingData(i);
      }
      for (unsigned int i = e_sec_piola_kirchhoff_S_11; i <= e_sec_piola_kirchhoff_S_22; ++i) {
        primary_bvp_data[i] = _bvp.GetPostprocessingData(i);
      }
    } else if (this->_data.bvp_type != "elasticityLin") {
      throw std::runtime_error("Compliance response does not support chosen BVP type!");
    }

    unsigned int index_von_mises_s = e_von_mises_s;
    primary_bvp_data[index_von_mises_s] = this->_bvp.GetPostprocessingData(index_von_mises_s);

    q_points.clear();
    unit_q_points.clear();
    sens_density.clear();

    // determine location of quadrature points within base cell
    for (unsigned int q = 0; q < n_q_points; ++q) {
      frac = frac_1;
      if (q == 1)
        frac = frac_2;

      q_point = (1 - frac) * segment_p1;
      q_point += frac * segment_p2;

      if (!cell->point_inside(q_point))
        std::cout << "integration point not within cell domain.." << std::endl;

      for (unsigned int d = 0; d < 2; ++d) {
        d_ext = 2 * std::abs((cell->center()[d] - cell->vertex(0)[d]));
        unit_q_point[d] = (q_point[d] - cell->vertex(0)[d]) / d_ext;
      }

      q_points.push_back(q_point);
      unit_q_points.push_back(unit_q_point);
    }

    // determine cmp density at each quadrature point
    dofs_per_cell = cell->get_fe().dofs_per_cell;
    local_dof_indices.resize(dofs_per_cell);
    cell->get_dof_indices(local_dof_indices);

    SymmetricTensor<2, 2> adj_sym_grad_U, primary_sym_grad_U;
    Tensor<2, 2> adj_grad_U;
    SymmetricTensor<4, 2> elasticity_tensor = _mat.GetElasticityTensor();

    Tensor<1, 2> segment_normal;
    segment_normal[0] = segment_p2[1] - segment_p1[1];
    segment_normal[1] = segment_p1[0] - segment_p2[0];
    segment_normal /= segment_normal.norm();

    double outer_contribution = _outer_contribution_machauly_bracket * (1.0 / this->_data.vm_p_norm_par
                                 * std::pow(_integral_p_norm_vm / _volume, (1.0 / this->_data.vm_p_norm_par) - 1.0));
    for (unsigned int q = 0; q < n_q_points; ++q) {
      unit_q_point = unit_q_points[q];

      if (this->_data.bvp_type == "elasticityLin") {

        adj_sym_grad_U = 0.0;
        primary_sym_grad_U = 0.0;

        for (unsigned int i = 0; i < dofs_per_cell; ++i) {

          dof_index = local_dof_indices[i];
          N_i = fe_smoothing.shape_value(i, unit_q_point);

          adj_sym_grad_U[0][0] += N_i * adjoint_bvp_data[e_sym_grad_u_11][dof_index];
          adj_sym_grad_U[0][1] += N_i * adjoint_bvp_data[e_sym_grad_u_12][dof_index];
          adj_sym_grad_U[1][1] += N_i * adjoint_bvp_data[e_sym_grad_u_22][dof_index];

          primary_sym_grad_U[0][0] += N_i * primary_bvp_data[e_sym_grad_u_11][dof_index];
          primary_sym_grad_U[0][1] += N_i * primary_bvp_data[e_sym_grad_u_12][dof_index];
          primary_sym_grad_U[1][1] += N_i * primary_bvp_data[e_sym_grad_u_22][dof_index];

        }
        double vm_stress = _mat.GetVonMisesStress(primary_sym_grad_U);

        tmp_sens_density = contract3(adj_sym_grad_U, elasticity_tensor, primary_sym_grad_U)
                           + (outer_contribution * (-1.0 * _integral_p_norm_vm / std::pow(_volume, 2)))
                           + (outer_contribution / _volume *
                              std::pow(vm_stress / this->_data.vm_stress_allow, this->_data.vm_p_norm_par));

      } else if (this->_data.bvp_type == "elasticityNonLin") {

        adj_grad_U = 0.0;
        Tensor<2,2> F;
        SymmetricTensor<2,2> S;

        for (unsigned int i = 0; i < dofs_per_cell; ++i) {

          dof_index = local_dof_indices[i];
          N_i = fe_smoothing.shape_value(i, unit_q_point);

          adj_grad_U[0][0] += N_i * adjoint_bvp_data[e_grad_u_11][dof_index];
          adj_grad_U[0][1] += N_i * adjoint_bvp_data[e_grad_u_12][dof_index];
          adj_grad_U[1][0] += N_i * adjoint_bvp_data[e_grad_u_21][dof_index];
          adj_grad_U[1][1] += N_i * adjoint_bvp_data[e_grad_u_22][dof_index];

          S[0][0] += N_i * primary_bvp_data[e_sec_piola_kirchhoff_S_11][dof_index];
          S[0][1] += N_i * primary_bvp_data[e_sec_piola_kirchhoff_S_12][dof_index];
          S[1][1] += N_i * primary_bvp_data[e_sec_piola_kirchhoff_S_22][dof_index];

          F[0][0] += N_i * primary_bvp_data[e_def_grad_F_11][dof_index];
          F[0][1] += N_i * primary_bvp_data[e_def_grad_F_12][dof_index];
          F[1][1] += N_i * primary_bvp_data[e_def_grad_F_22][dof_index];
          F[1][0] += N_i * primary_bvp_data[e_def_grad_F_21][dof_index];

        }
        double vm_stress = _nl_mat->GetVonMisesStress(F);

        tmp_sens_density = S * symmetrize(transpose(F) * adj_grad_U)
                           + outer_contribution * (-1.0 * _integral_p_norm_vm / std::pow(_volume, 2))
                           + (outer_contribution / _volume *
                              std::pow(vm_stress / this->_data.vm_stress_allow, this->_data.vm_p_norm_par));
      }
      sens_density.push_back(tmp_sens_density);
    }



    segment_jacobian = segment_p1.distance(segment_p2);
    segment_gauss_weight = .5;

    // integrate quadrature point contributions
    for (unsigned int q = 0; q < n_q_points; ++q) {
      q_point = q_points[q];
      N_anchor = 1 - (anchor.distance(q_point) / shape_cell_measure);
      base_cell_gradient_density +=
          N_anchor * sens_density[q] * segment_gauss_weight * segment_jacobian;
    }

  } // end of function

  template<>
  void ALCompliantMechanismMaxUStress<3>::GlobalPNormStressIntegrateBaseCellShapeGradient(typename hp::DoFHandler<3>::active_cell_iterator &cell,
                                                               Point<3> &segment_p1, Point<3> &segment_p2,
                                                               std::vector<std::vector<Point<3>>> &subtriangulation,
                                                               Point<3> &v1, Point<3> &v2, Point<3> &v3,
                                                               Point<3> &anchor,
                                                               double &shape_cell_measure,
                                                               double &base_cell_gradient_density)
  {
    // dim=3 --> ignore segment_p1, segment_p2 and cell_ext input
    (void) segment_p1, (void) segment_p2, (void) shape_cell_measure;

    base_cell_gradient_density = 0;

    Tensor<1, 3> edge_a, edge_b, edge_c;
    Point<3> q_point, unit_q_point;
    Tensor<1, 3> b0, b1, b2;
    double len_a, len_b, len_c;
    double s, tmp_area, d_ext;
    double d00, d01, d11, d20, d21, denom;
    double u, v, w, N_anchor, N_i;
    unsigned int anchor_bary;
    unsigned int dof_index;
    std::vector<Point<3>> tmp_tria;
    std::vector<Point<3>> q_points, unit_q_points;

    double tmp_sens_density;
    std::vector<double> sens_density;

    unsigned int dofs_per_cell;
    std::vector<unsigned int> local_dof_indices;
    unsigned int n_q_points = 3;
    double unit_tria_area = 0.5;
    double gauss_weight = 1.0 / 3.0;
    const double tol = 1.e-8;

    FESystem<3> fe_smoothing(FE_Q<3>(this->_data.poly_degree), 1);

    MaterialLinElastic<3> mat(this->_data);
    SymmetricTensor<2, 3> adj_sym_grad_U, primary_sym_grad_U;
    SymmetricTensor<4, 3> elasticity_tensor = mat.GetElasticityTensor();

    // Get data from bvp
    // in these map, the key is enum.
    std::map<unsigned int, Vector<double>> primary_bvp_data;
    std::map<unsigned int, Vector<double>> adjoint_bvp_data;

    for (unsigned int i = e_sym_grad_u_11; i <= e_sym_grad_u_33; ++i) {
      primary_bvp_data[i] = this->_bvp.GetPostprocessingData(i);
      adjoint_bvp_data[i] = _adjoint_al_cm_stress.GetPostprocessingData(i);
    }

    unsigned int index_von_mises_s = e_von_mises_s;
    primary_bvp_data[index_von_mises_s] = this->_bvp.GetPostprocessingData(index_von_mises_s);

    b0 = v2 - v1;
    b1 = v3 - v1;

    anchor_bary = 0;
    if (anchor.distance(v1) < tol)
      anchor_bary = 1;
    else if (anchor.distance(v2) < tol)
      anchor_bary = 2;
    else if (anchor.distance(v3) < tol)
      anchor_bary = 3;

    if (anchor_bary == 0)
      std::cout << "could not establish anchor bary coord.." << std::endl;

    for (unsigned int tria = 0; tria < subtriangulation.size(); ++tria) {
      // get current tria
      tmp_tria = subtriangulation[tria];

      edge_a = tmp_tria[1] - tmp_tria[0];
      edge_b = tmp_tria[2] - tmp_tria[0];
      edge_c = tmp_tria[2] - tmp_tria[1];

      len_a = edge_a.norm();
      len_b = edge_b.norm();
      len_c = edge_c.norm();

      // evaluate area of current tria
      s = 0.5 * (len_a + len_b + len_c);
      tmp_area = std::pow(s * (s - len_a) * (s - len_b) * (s - len_c), 0.5);

      // determine quadrature point locations
      q_points.clear();
      unit_q_points.clear();
      for (unsigned int q = 0; q < n_q_points; ++q) {
        if (q == 0)
          q_point = 0.5 * (tmp_tria[0] + tmp_tria[1]);
        else if (q == 1)
          q_point = 0.5 * (tmp_tria[0] + tmp_tria[2]);
        else if (q == 2)
          q_point = 0.5 * (tmp_tria[1] + tmp_tria[2]);

        for (unsigned int d = 0; d < 3; ++d) {
          d_ext = 2 * std::abs((cell->center()[d] - cell->vertex(0)[d]));
          unit_q_point[d] = (q_point[d] - cell->vertex(0)[d]) / d_ext;
        }

        q_points.push_back(q_point);
        unit_q_points.push_back(unit_q_point);
      }

      // determine cmp density at each quadrature point
      dofs_per_cell = cell->get_fe().dofs_per_cell;
      local_dof_indices.clear();
      local_dof_indices.resize(dofs_per_cell);
      cell->get_dof_indices(local_dof_indices);
      sens_density.clear();

      double outer_contribution = _outer_contribution_machauly_bracket * (1.0 / this->_data.vm_p_norm_par
                                                                          * std::pow(_integral_p_norm_vm / _volume, (1.0 / this->_data.vm_p_norm_par) - 1.0));
      for (unsigned int q = 0; q < n_q_points; ++q) {
        unit_q_point = unit_q_points[q];

        adj_sym_grad_U = 0.0;
        primary_sym_grad_U = 0.0;

        for (unsigned int i = 0; i < dofs_per_cell; ++i) {

          dof_index = local_dof_indices[i];
          N_i = fe_smoothing.shape_value(i, unit_q_point);

          adj_sym_grad_U[0][0] += N_i * adjoint_bvp_data[e_sym_grad_u_11][dof_index];
          adj_sym_grad_U[0][1] += N_i * adjoint_bvp_data[e_sym_grad_u_12][dof_index];
          adj_sym_grad_U[1][1] += N_i * adjoint_bvp_data[e_sym_grad_u_22][dof_index];
          adj_sym_grad_U[0][2] += N_i * adjoint_bvp_data[e_sym_grad_u_13][dof_index];
          adj_sym_grad_U[1][2] += N_i * adjoint_bvp_data[e_sym_grad_u_23][dof_index];
          adj_sym_grad_U[2][2] += N_i * adjoint_bvp_data[e_sym_grad_u_33][dof_index];


          primary_sym_grad_U[0][0] += N_i * primary_bvp_data[e_sym_grad_u_11][dof_index];
          primary_sym_grad_U[0][1] += N_i * primary_bvp_data[e_sym_grad_u_12][dof_index];
          primary_sym_grad_U[1][1] += N_i * primary_bvp_data[e_sym_grad_u_22][dof_index];
          primary_sym_grad_U[0][2] += N_i * primary_bvp_data[e_sym_grad_u_13][dof_index];
          primary_sym_grad_U[1][2] += N_i * primary_bvp_data[e_sym_grad_u_23][dof_index];
          primary_sym_grad_U[2][2] += N_i * primary_bvp_data[e_sym_grad_u_33][dof_index];

        }

        double vm_stress = _mat.GetVonMisesStress(primary_sym_grad_U);
        tmp_sens_density = contract3(adj_sym_grad_U, elasticity_tensor, primary_sym_grad_U)
                           + (outer_contribution * (-1.0 * _integral_p_norm_vm / std::pow(_volume, 2)))
                           + (outer_contribution / _volume *
                              std::pow(vm_stress / this->_data.vm_stress_allow, this->_data.vm_p_norm_par));

        sens_density.push_back(tmp_sens_density);
      }

      // loop over quadrature points
      for (unsigned int q = 0; q < n_q_points; ++q) {
        q_point = q_points[q];
        b2 = q_point - v1;

        // barycentric coordinates (u,v,w) of q_point with respect to triangle (v1, v2, v3)
        d00 = b0 * b0;
        d01 = b0 * b1;
        d11 = b1 * b1;
        d20 = b2 * b0;
        d21 = b2 * b1;
        denom = d00 * d11 - d01 * d01;
        v = (d11 * d20 - d01 * d21) / denom;
        w = (d00 * d21 - d01 * d20) / denom;
        u = 1.0 - v - w;

        N_anchor = 0;
        if (anchor_bary == 1)
          N_anchor = u;
        else if (anchor_bary == 2)
          N_anchor = v;
        else if (anchor_bary == 3)
          N_anchor = w;

        base_cell_gradient_density +=
            N_anchor * sens_density[q] * gauss_weight * unit_tria_area * 2.0 * tmp_area;
      }
    }
  }


  template<int dim>
  void ALCompliantMechanismMaxUStress<dim>::ComputeCellDensityGradient(const typename hp::DoFHandler<dim>::active_cell_iterator &cell,
                                                   double &base_cell_gradient_density) {

    // Get local solution
    const unsigned int dofs_per_cell = cell->get_fe().dofs_per_cell;
    Vector<double> cell_solution(dofs_per_cell), adjoint_solution(dofs_per_cell);
    cell->get_dof_values(this->_bvp._solution, cell_solution);
    cell->get_dof_values(_adjoint_al_cm_stress._adjoint_solution, adjoint_solution);
    // Get local stiffness matrix
    FullMatrix<double> cell_stiffness_matrix = this->_bvp.GetCellStiffnessMatrix(cell->id());
    // Get penalty factor
    double penalty = this->_bvp.penalty;

    // Get the design variable
    double pseudo_density = this->_bvp.GetPseudoDensity(cell->id());
    // Compute the sensitivity
    cell_stiffness_matrix *= penalty * pow(pseudo_density, penalty-1.0);
    Vector<double> tmp(dofs_per_cell);

    cell_stiffness_matrix.vmult(tmp, cell_solution);

    base_cell_gradient_density = (adjoint_solution * tmp);
  }
  
  template<int dim>
  void ALCompliantMechanismMaxUStress<dim>::ParseCommonData() {

  }

  template<int dim>
  std::map<unsigned int, double> ALCompliantMechanismMaxUStress<dim>::_GetOutputSpringForces(){

    FE_Q<dim - 1, dim> fe_shape(1);
    const QGauss<dim - 1> quadrature(5);
    FEValues<dim - 1, dim> fe_values(fe_shape, quadrature, update_values | update_quadrature_points |
                                                              update_JxW_values | update_normal_vectors);
    const unsigned int n_q_points = quadrature.size();

    const FEValuesExtractors::Vector u_fe(0);

    std::map<unsigned int, double> output_port_area, output_port_force, output_port_spring;
    for(unsigned int i=0; i < this->_data.comp_mech_out_bnd_id.size(); ++i) {
      output_port_area[this->_data.comp_mech_out_bnd_id[i]] = 0.0;
      output_port_force[this->_data.comp_mech_out_bnd_id[i]] = 0.0;
      output_port_spring[this->_data.comp_mech_out_bnd_id[i]] = this->_data.comp_mech_out_spring[i];
    }

    typename hp::DoFHandler<dim>::active_cell_iterator base_cell = this->_bvp._dof_handler_base.begin_active();

    for (const auto &shape_cell : this->_bvp._dof_handler_shape.active_cell_iterators()) {
      unsigned int mat_id = shape_cell->material_id();
      if( std::find(this->_data.comp_mech_out_bnd_id.begin(), this->_data.comp_mech_out_bnd_id.end(), mat_id) == this->_data.comp_mech_out_bnd_id.end() )
        continue;

      fe_values.reinit(shape_cell);

      for(unsigned int q = 0; q < n_q_points; ++q){
        Point<dim> evaluation_point = fe_values.quadrature_point(q);
        base_cell = GridTools::find_active_cell_around_point(this->_bvp._dof_handler_base, evaluation_point);

        if(!base_cell->is_locally_owned())
          continue;

        Vector<double> solution_u_vec;

        VectorTools::point_value(	this->_bvp._dof_handler_base, this->_bvp._solution, evaluation_point, solution_u_vec );

        Tensor<1,dim> solution_u;
        for(unsigned int d = 0; d < dim; ++d)
          solution_u[d] = solution_u_vec[d];

        const double JxW = fe_values.JxW(q);
        Tensor<1, dim> normal = fe_values.normal_vector(q);

        output_port_force[mat_id] += output_port_spring[mat_id]*(normal*solution_u)*JxW;
        output_port_area[mat_id] += JxW;

      } // end of loop over q points

    } // end of loop over shape cell.

    for(auto &[id,val]:output_port_force) {
      val = Utilities::MPI::sum(val, mpi_communicator);
      output_port_area[id] = Utilities::MPI::sum(output_port_area[id], mpi_communicator);
      if(val != 0.0 || output_port_area[id] != 0.0)
        val /= output_port_area[id];
    }

    return output_port_force;

  } // end of function

}

template
class StructuralOptimization::ALCompliantMechanismMaxUStress<2>;

template
class StructuralOptimization::ALCompliantMechanismMaxUStress<3>;
