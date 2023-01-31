// C++ headers
#include <iostream>

// Project headers
#include <AdjointElectroElasticityLin_.h>

namespace StructuralOptimization {

  template<int dim>
  AdjointElectroElasticityLin_<dim>::AdjointElectroElasticityLin_(Parameter &par_,
                                                                  EddBVP_<dim> &primary_bvp_)
      :mpi_communicator(par_.mpi_communicator),
       n_mpi_processes(par_.n_mpi_processes),
       this_mpi_process(par_.this_mpi_process),
       pcout(par_.pcout),
       compute_timer(par_.compute_timer),
       data(par_.data),
       primary_bvp(primary_bvp_),
       mat(par_.data),
       _fe_void(FE_Nothing<dim>(), dim, // displacement
                FE_Nothing<dim>(), 1),  // potential,
       _fe_solid(FE_Q<dim>(par_.data.poly_degree), dim, // displacement
                 FE_Q<dim>(par_.data.poly_degree), 1),  // potential,
       _adjoint_constraints(primary_bvp_._constraints),
       _adjoint_smoothing_constraints(primary_bvp_._smoothing_constraints)
  {
    _fe_collection.push_back(_fe_void);
    _fe_collection.push_back(_fe_solid);

    std::cout << __FILE__ << ":" << __LINE__ << "TODO: In this class the constraints and system matrix is copied from primary BVP."
              << " Instead use the matrix from Primary BVP." << std::endl;
  }


  template<int dim>
  AdjointElectroElasticityLin_<dim>::~AdjointElectroElasticityLin_() {

  }


  template<int dim>
  void AdjointElectroElasticityLin_<dim>::_SetupQPointHistory() {
    std::vector<QPointHistory> tmp;
    tmp.swap(quadrature_point_history);

    QGauss<dim> solid_quadrature(this->_fe_solid.degree + 1);
    quadrature_point_history.resize(primary_bvp._tria_base.n_active_cells() * solid_quadrature.size());

    unsigned int history_index = 0;
    for (auto &cell : primary_bvp._tria_base.active_cell_iterators()) {
      if (!cell->is_locally_owned()) {
        history_index += solid_quadrature.size();
        continue;
      }
      cell->set_user_pointer(&quadrature_point_history[history_index]);
      history_index += solid_quadrature.size();
    }
  }


  template<int dim>
  void AdjointElectroElasticityLin_<dim>::_SetupSystem()
  {
    _adjoint_system_matrix.copy_from(primary_bvp._system_matrix);
    _adjoint_rhs.reinit(primary_bvp._locally_owned_dofs, mpi_communicator);
    _adjoint_solution.reinit(primary_bvp._locally_owned_dofs, primary_bvp._locally_relevant_dofs, mpi_communicator);

    _smoothing_matrix.copy_from(primary_bvp._smoothing_matrix);
    _smoothing_solution.reinit(primary_bvp._locally_owned_smooth_dofs, primary_bvp._locally_relevant_smooth_dofs, mpi_communicator);
    _smoothing_rhs.reinit(primary_bvp._locally_owned_smooth_dofs, mpi_communicator);

    this->_adjoint_constraints.clear();
    this->_adjoint_constraints.reinit(primary_bvp._locally_relevant_dofs);
    DoFTools::make_hanging_node_constraints(primary_bvp._dof_handler_base, this->_adjoint_constraints);
    this->_adjoint_constraints.close();

    this->_adjoint_smoothing_constraints.clear();
    this->_adjoint_smoothing_constraints.reinit(primary_bvp._locally_relevant_smooth_dofs);
    DoFTools::make_hanging_node_constraints(primary_bvp._smoothing_dof_handler, this->_adjoint_smoothing_constraints);
    this->_adjoint_smoothing_constraints.close();

    _SetupQPointHistory();
  }

  template<int dim>
  void AdjointElectroElasticityLin_<dim>::_SolveSystem()
  {
    LA::MPI::Vector completely_distributed_solution(_adjoint_rhs);
    completely_distributed_solution = 0.0;
    _adjoint_constraints.set_zero(completely_distributed_solution);

    primary_bvp.SolveLinearSystem(_adjoint_system_matrix, completely_distributed_solution, _adjoint_rhs);

    _adjoint_constraints.distribute(completely_distributed_solution);
    _adjoint_solution = completely_distributed_solution;

  }


  template<int dim>
  void AdjointElectroElasticityLin_<dim>::_UpdateQPointHistory()
  {
    const QGauss<dim> void_quadrature(this->_fe_solid.degree + 1);
    const QGauss<dim> solid_quadrature(this->_fe_solid.degree + 1);

    hp::QCollection<dim> q_collection;
    q_collection.push_back(void_quadrature);
    q_collection.push_back(solid_quadrature);

    std::vector<Tensor<2, dim>> local_displacement_gradients(solid_quadrature.size());
    std::vector<Tensor<1, dim>> local_potential_gradients(solid_quadrature.size());

    hp::FEValues<dim> fe_values_hp(_fe_collection, q_collection,
                                   update_values | update_quadrature_points | update_JxW_values | update_gradients);

    const FEValuesExtractors::Vector u_fe(0);
    const FEValuesExtractors::Scalar phi_fe(dim);

    for (auto &cell : primary_bvp._dof_handler_base.active_cell_iterators()) {
      if (!cell->is_locally_owned()) {
        continue;
      }
      auto *local_quadrature_points_history = reinterpret_cast<QPointHistory *>(cell->user_pointer());

      fe_values_hp.reinit(cell);
      const FEValues<dim> &fe_values = fe_values_hp.get_present_fe_values();
      fe_values[u_fe].get_function_gradients(this->_adjoint_solution, local_displacement_gradients);
      fe_values[phi_fe].get_function_gradients(this->_adjoint_solution, local_potential_gradients);

      for (unsigned int q = 0; q < solid_quadrature.size(); ++q) {
        local_quadrature_points_history[q].sym_grad_U = symmetrize(local_displacement_gradients[q]);
        local_quadrature_points_history[q].grad_phi = local_potential_gradients[q];
      }
    }
  }

  template<int dim>
  void AdjointElectroElasticityLin_<dim>::_SolveSmoothingSystem() {

    SolverControl solver_control(_smoothing_matrix.m() * this->data.max_iter, 1e-12);

#ifdef USE_PETSC_LA
    LA::SolverCG solver(solver_control, mpi_communicator);
#else
    LA::SolverCG solver(solver_control);
#endif
    LA::MPI::PreconditionAMG preconditioner;
    LA::MPI::PreconditionAMG::AdditionalData additional_data;
#ifdef USE_PETSC_LA
    additional_data.symmetric_operator = true;
#else
    /* Trilinos defaults are good */
#endif
    preconditioner.initialize(_smoothing_matrix, additional_data);

    LA::MPI::Vector completely_distributed_solution(_smoothing_rhs);
    completely_distributed_solution = 0.0;

    _adjoint_smoothing_constraints.set_zero(completely_distributed_solution);

    solver.solve(_smoothing_matrix, completely_distributed_solution, _smoothing_rhs, preconditioner);

    _adjoint_smoothing_constraints.distribute(completely_distributed_solution);

    _smoothing_solution = completely_distributed_solution;

  }

  template<int dim>
  void AdjointElectroElasticityLin_<dim>::_AssembleSmoothingRhs(unsigned int assembly_flag) {

    this->_smoothing_rhs = 0;

    const QGauss<dim> void_quadrature(this->_fe_solid.degree + 1);
    const QGauss<dim> solid_quadrature(this->_fe_solid.degree + 1);

    hp::QCollection<dim> q_collection;
    q_collection.push_back(void_quadrature);
    q_collection.push_back(solid_quadrature);

    hp::FEValues<dim> fe_values_hp(primary_bvp._smoothing_fe_collection, q_collection,
                                   update_values | update_quadrature_points | update_JxW_values);

    Vector<double> cell_rhs;
    std::vector<unsigned int> local_dof_indices;
    double q_value;

    for (auto &cell : primary_bvp._smoothing_dof_handler.active_cell_iterators()) {
      if (!cell->is_locally_owned()) {
        continue;
      }

      fe_values_hp.reinit(cell);
      cell_rhs.reinit(cell->get_fe().dofs_per_cell);

      auto *local_quadrature_points_history = reinterpret_cast<QPointHistory *>(cell->user_pointer());

      if (EddTools::CellIsInside<dim>(cell)) {
        const unsigned int dofs_per_cell = cell->get_fe().dofs_per_cell;
        const FEValues<dim> &fe_values = fe_values_hp.get_present_fe_values();

        for (unsigned int q = 0; q < fe_values.n_quadrature_points; ++q) {
          q_value = 0;

          if (assembly_flag == e_sym_grad_u_11)
            q_value = local_quadrature_points_history[q].sym_grad_U[0][0];
          else if (assembly_flag == e_sym_grad_u_12)
            q_value = local_quadrature_points_history[q].sym_grad_U[0][1];
          else if (assembly_flag == e_sym_grad_u_22)
            q_value = local_quadrature_points_history[q].sym_grad_U[1][1];

          else if (assembly_flag == e_grad_potential_1)
            q_value = local_quadrature_points_history[q].grad_phi[0];
          else if (assembly_flag == e_grad_potential_2)
            q_value = local_quadrature_points_history[q].grad_phi[1];

          else if (assembly_flag == e_sym_grad_u_13)
            q_value = local_quadrature_points_history[q].sym_grad_U[0][2];
          else if (assembly_flag == e_sym_grad_u_23)
            q_value = local_quadrature_points_history[q].sym_grad_U[1][2];
          else if (assembly_flag == e_sym_grad_u_33)
            q_value = local_quadrature_points_history[q].sym_grad_U[2][2];

          else if (assembly_flag == e_grad_potential_3)
            q_value = local_quadrature_points_history[q].grad_phi[2];

          for (unsigned int i = 0; i < dofs_per_cell; ++i) {
            cell_rhs(i) += q_value * fe_values.shape_value(i, q) * fe_values.JxW(q);
          }
        }
      }
      // add to system smoothing rhs
      local_dof_indices.resize(cell->get_fe().dofs_per_cell);
      cell->get_dof_indices(local_dof_indices);
      _adjoint_smoothing_constraints.distribute_local_to_global(cell_rhs, local_dof_indices, _smoothing_rhs);
    }
    _smoothing_rhs.compress(VectorOperation::add);
  }


  template<int dim>
  void AdjointElectroElasticityLin_<dim>::_UpdatePostprocessingData(unsigned int assembly_flag) {

    Vector<double> reduced_smoothing_solution(_smoothing_solution);

    if (assembly_flag == e_sym_grad_u_11) {
      postprocessing_data.base_sym_grad_U_11.reinit(primary_bvp._smoothing_dof_handler.n_dofs());
      postprocessing_data.base_sym_grad_U_11 = reduced_smoothing_solution;

    } else if (assembly_flag == e_sym_grad_u_12) {
      postprocessing_data.base_sym_grad_U_12.reinit(primary_bvp._smoothing_dof_handler.n_dofs());
      postprocessing_data.base_sym_grad_U_12 = reduced_smoothing_solution;

    } else if (assembly_flag == e_sym_grad_u_22) {
      postprocessing_data.base_sym_grad_U_22.reinit(primary_bvp._smoothing_dof_handler.n_dofs());
      postprocessing_data.base_sym_grad_U_22 = reduced_smoothing_solution;

    } else if (assembly_flag == e_grad_potential_1) {
      postprocessing_data.base_grad_phi_1.reinit(primary_bvp._smoothing_dof_handler.n_dofs());
      postprocessing_data.base_grad_phi_1 = reduced_smoothing_solution;

    } else if (assembly_flag == e_grad_potential_2) {
      postprocessing_data.base_grad_phi_2.reinit(primary_bvp._smoothing_dof_handler.n_dofs());
      postprocessing_data.base_grad_phi_2 = reduced_smoothing_solution;

    } else if (assembly_flag == e_sym_grad_u_13) {
      postprocessing_data.base_sym_grad_U_13.reinit(primary_bvp._smoothing_dof_handler.n_dofs());
      postprocessing_data.base_sym_grad_U_13 = reduced_smoothing_solution;

    } else if (assembly_flag == e_sym_grad_u_23) {
      postprocessing_data.base_sym_grad_U_23.reinit(primary_bvp._smoothing_dof_handler.n_dofs());
      postprocessing_data.base_sym_grad_U_23 = reduced_smoothing_solution;

    } else if (assembly_flag == e_sym_grad_u_33) {
      postprocessing_data.base_sym_grad_U_33.reinit(primary_bvp._smoothing_dof_handler.n_dofs());
      postprocessing_data.base_sym_grad_U_33 = reduced_smoothing_solution;

    } else if (assembly_flag == e_grad_potential_3) {
      postprocessing_data.base_grad_phi_3.reinit(primary_bvp._smoothing_dof_handler.n_dofs());
      postprocessing_data.base_grad_phi_3 = reduced_smoothing_solution;

    }
  }

  template<int dim>
  void AdjointElectroElasticityLin_<dim>::_Postprocess()
  {

    TimerOutput::Scope t(this->compute_timer, "AdjointElectroElasticityLin_<dim>::_Postprocess");

    _UpdateQPointHistory();

    if (dim == 2) {
      for (unsigned int i = e_sym_grad_u_11; i <= e_sym_grad_u_22; ++i) {
        _AssembleSmoothingRhs(i);
        _SolveSmoothingSystem();
        _UpdatePostprocessingData(i);
      }
      for (unsigned int i = e_grad_potential_1; i <= e_grad_potential_2; ++i) {
        _AssembleSmoothingRhs(i);
        _SolveSmoothingSystem();
        _UpdatePostprocessingData(i);
      }
    }

    if (dim == 3) {
      for (unsigned int i = e_sym_grad_u_11; i <= e_sym_grad_u_33; ++i) {
        _AssembleSmoothingRhs(i);
        _SolveSmoothingSystem();
        _UpdatePostprocessingData(i);
      }
      for (unsigned int i = e_grad_potential_1; i <= e_grad_potential_3; ++i) {
        _AssembleSmoothingRhs(i);
        _SolveSmoothingSystem();
        _UpdatePostprocessingData(i);
      }
    }
  }

  template<int dim>
  void AdjointElectroElasticityLin_<dim>::Run() {
      _SetupSystem();
      _AssembleAdjointRhs();
      _SolveSystem();
      _Postprocess();
  }

  template<int dim>
  void AdjointElectroElasticityLin_<dim>::GetOutputData(DataOutput<dim, BaseTriaType<dim>, hp::DoFHandler<dim>> &output, std::string name) {
    std::vector<std::string> sol_names(dim, name + "_sol_u"), rhs_names(dim, name +"_rhs_u");
    std::vector<DataComponentInterpretation::DataComponentInterpretation>
        sol_data_component_interpretation(dim, DataComponentInterpretation::component_is_part_of_vector),
        rhs_data_component_interpretation(dim, DataComponentInterpretation::component_is_part_of_vector);

    rhs_names.push_back(name + "_rhs_charge");
    sol_names.push_back(name + "_sol_phi");
    rhs_data_component_interpretation.push_back(DataComponentInterpretation::component_is_scalar); // for charge
    sol_data_component_interpretation.push_back(DataComponentInterpretation::component_is_scalar); // for potential

    output.template PushDataName<LA::MPI::Vector>(_adjoint_rhs, rhs_names,
                                                                rhs_data_component_interpretation,
                                                                &primary_bvp._dof_handler_base);
    output.template PushDataName<LA::MPI::Vector>(_adjoint_solution, sol_names,
                                                                sol_data_component_interpretation,
                                                                &primary_bvp._dof_handler_base);

    if(dim ==2) {
      for (unsigned int i = e_sym_grad_u_11; i <= e_sym_grad_u_22; ++i) {
        {
          Vector<double> reduced_smoothing_solution = GetPostprocessingData(i);

          std::vector<std::string> vec_names(1, name + "_adj_gradU_" + std::to_string(i));
          std::vector<DataComponentInterpretation::DataComponentInterpretation>
              vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);
          output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &primary_bvp._smoothing_dof_handler);
        }
        {
          Vector<double> reduced_smoothing_solution = primary_bvp.GetPostprocessingData(i);

          std::vector<std::string> vec_names(1, name + "_pri_gradU_" + std::to_string(i));
          std::vector<DataComponentInterpretation::DataComponentInterpretation>
              vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);
          output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &primary_bvp._smoothing_dof_handler);
        }

      }
      for (unsigned int i = e_grad_potential_1; i <= e_grad_potential_2; ++i){
        {
          Vector<double> reduced_smoothing_solution = GetPostprocessingData(i);

          std::vector<std::string> vec_names(1, name + "_adj_gradPhi_" + std::to_string(i));
          std::vector<DataComponentInterpretation::DataComponentInterpretation>
              vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);
          output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &primary_bvp._smoothing_dof_handler);
        }
        {
          Vector<double> reduced_smoothing_solution = primary_bvp.GetPostprocessingData(i);

          std::vector<std::string> vec_names(1, name + "_pri_gradPhi_" + std::to_string(i));
          std::vector<DataComponentInterpretation::DataComponentInterpretation>
              vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);
          output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &primary_bvp._smoothing_dof_handler);
        }
      }
    }
    if(dim ==3) {
      for (unsigned int i = e_sym_grad_u_11; i <= e_sym_grad_u_33; ++i) {
        {
          Vector<double> reduced_smoothing_solution = GetPostprocessingData(i);

          std::vector<std::string> vec_names(1, name + "_adj_gradU_" + std::to_string(i));
          std::vector<DataComponentInterpretation::DataComponentInterpretation>
              vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);
          output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &primary_bvp._smoothing_dof_handler);
        }
        {
          Vector<double> reduced_smoothing_solution = primary_bvp.GetPostprocessingData(i);

          std::vector<std::string> vec_names(1, name + "_pri_gradU_" + std::to_string(i));
          std::vector<DataComponentInterpretation::DataComponentInterpretation>
              vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);
          output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &primary_bvp._smoothing_dof_handler);
        }

      }
      for (unsigned int i = e_grad_potential_1; i <= e_grad_potential_3; ++i){
        {
          Vector<double> reduced_smoothing_solution = GetPostprocessingData(i);

          std::vector<std::string> vec_names(1, name + "_adj_gradPhi_" + std::to_string(i));
          std::vector<DataComponentInterpretation::DataComponentInterpretation>
              vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);
          output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &primary_bvp._smoothing_dof_handler);
        }
        {
          Vector<double> reduced_smoothing_solution = primary_bvp.GetPostprocessingData(i);

          std::vector<std::string> vec_names(1, name + "_pri_gradPhi_" + std::to_string(i));
          std::vector<DataComponentInterpretation::DataComponentInterpretation>
              vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);
          output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &primary_bvp._smoothing_dof_handler);
        }
      }
    }
    unsigned int index_vm_s = e_von_mises_s;
    {
      Vector<double> reduced_smoothing_solution = primary_bvp.GetPostprocessingData(index_vm_s);

      std::vector<std::string> vec_names(1, name + "_pri_vm_s_" + std::to_string(index_vm_s));
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);
      output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                   vec_data_component_interpretation,
                                                   &primary_bvp._smoothing_dof_handler);
    }
  }

  template<int dim>
  Vector<double> AdjointElectroElasticityLin_<dim>::GetPostprocessingData(unsigned int &data_flag) {
    Vector<double> postprocessing_vector;
    if (data_flag == e_sym_grad_u_11) postprocessing_vector = postprocessing_data.base_sym_grad_U_11;
    else if (data_flag == e_sym_grad_u_12) postprocessing_vector = postprocessing_data.base_sym_grad_U_12;
    else if (data_flag == e_sym_grad_u_22) postprocessing_vector = postprocessing_data.base_sym_grad_U_22;
    else if (data_flag == e_grad_potential_1) postprocessing_vector = postprocessing_data.base_grad_phi_1;
    else if (data_flag == e_grad_potential_2) postprocessing_vector = postprocessing_data.base_grad_phi_2;
    else if (data_flag == e_sym_grad_u_13) postprocessing_vector = postprocessing_data.base_sym_grad_U_13;
    else if (data_flag == e_sym_grad_u_23) postprocessing_vector = postprocessing_data.base_sym_grad_U_23;
    else if (data_flag == e_sym_grad_u_33) postprocessing_vector = postprocessing_data.base_sym_grad_U_33;
    else if (data_flag == e_grad_potential_3) postprocessing_vector = postprocessing_data.base_grad_phi_3;
    else throw std::runtime_error("Incorrect postprocessing data request." );
    return postprocessing_vector;
  }

} // end of StructuralOptimization namespace


template
class StructuralOptimization::AdjointElectroElasticityLin_<2>;

template
class StructuralOptimization::AdjointElectroElasticityLin_<3>;
