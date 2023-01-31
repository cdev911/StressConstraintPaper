// C++ headers
#include <iostream>

// Project headers
#include <AdjointElasticityLin_.h>

namespace StructuralOptimization {

  template<int dim>
  AdjointElasticityLin_<dim>::AdjointElasticityLin_(Parameter &par_,
                                                                  EddBVP_<dim> &primary_bvp_)
      :mpi_communicator(par_.mpi_communicator),
       n_mpi_processes(par_.n_mpi_processes),
       this_mpi_process(par_.this_mpi_process),
       pcout(par_.pcout),
       compute_timer(par_.compute_timer),
       data(par_.data),
       primary_bvp(primary_bvp_),
       l_mat(par_.data),
       _fe_void(FE_Nothing<dim>(), dim),  
       _fe_solid(FE_Q<dim>(par_.data.poly_degree), dim),
       _adjoint_base_output(par_.data, par_.mpi_communicator, par_.compute_timer, "adjoint-base-opt", primary_bvp._tria_base)
  {
    _fe_collection.push_back(_fe_void);
    _fe_collection.push_back(_fe_solid);
  }


  template<int dim>
  AdjointElasticityLin_<dim>::~AdjointElasticityLin_() {

  }


  template<int dim>
  void AdjointElasticityLin_<dim>::_SetupQPointHistory() {
    std::vector<QPointHistory> tmp;
    tmp.swap(quadrature_point_history);

    QGauss<dim> solid_quadrature(_fe_solid.degree + 1);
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
  void AdjointElasticityLin_<dim>::_SetupSystem()
  {
    _adjoint_rhs.reinit(primary_bvp._locally_owned_dofs, mpi_communicator);
    _adjoint_solution.reinit(primary_bvp._locally_owned_dofs, primary_bvp._locally_relevant_dofs, mpi_communicator);

    _smoothing_solution.reinit(primary_bvp._locally_owned_smooth_dofs, primary_bvp._locally_relevant_smooth_dofs, mpi_communicator);
    _smoothing_rhs.reinit(primary_bvp._locally_owned_smooth_dofs, mpi_communicator);

    _SetupQPointHistory();
  }

  template<int dim>
  void AdjointElasticityLin_<dim>::_SolveSystem()
  {
    LA::MPI::Vector completely_distributed_solution(_adjoint_rhs);
    completely_distributed_solution = 0.0;
    primary_bvp._constraints.set_zero(completely_distributed_solution);

    primary_bvp.SolveLinearSystem(primary_bvp._system_matrix, completely_distributed_solution, _adjoint_rhs);

    primary_bvp._constraints.distribute(completely_distributed_solution);
    _adjoint_solution = completely_distributed_solution;


    Vector<float> mat_id(primary_bvp._tria_base.n_active_cells());
    unsigned int counter = 0;
    for (const auto &cell : primary_bvp._tria_base.active_cell_iterators()) {
      if (!cell->is_locally_owned()) {
        ++counter;
        continue;
      }
      mat_id[counter] = cell->material_id();
      ++counter;
    }

    std::vector<std::string> data_names(1, "mat_id");
    std::vector<DataComponentInterpretation::DataComponentInterpretation>
        scalar_data_component_interpretation(DataComponentInterpretation::component_is_scalar);
    _adjoint_base_output.template PushDataName<Vector<float>>(mat_id, data_names, scalar_data_component_interpretation,
                                                &primary_bvp._dof_handler_base);

    std::vector<std::string> sol_names(dim, "adj_sol"), rhs_names(dim, "adj_rhs");
    std::vector<DataComponentInterpretation::DataComponentInterpretation>
        vec_data_component_interpretation(dim,
                                          DataComponentInterpretation::component_is_part_of_vector);

    _adjoint_base_output.template PushDataName<LA::MPI::Vector>(_adjoint_rhs,
                                                  rhs_names,
                                                  vec_data_component_interpretation,
                                                  &primary_bvp._dof_handler_base);
    _adjoint_base_output.template PushDataName<LA::MPI::Vector>(_adjoint_solution,
                                                  sol_names,
                                                  vec_data_component_interpretation,
                                                  &primary_bvp._dof_handler_base);


  }


  template<int dim>
  void AdjointElasticityLin_<dim>::_UpdateQPointHistory()
  {
    const QGauss<dim> void_quadrature(_fe_solid.degree + 1);
    const QGauss<dim> solid_quadrature(_fe_solid.degree + 1);

    hp::QCollection<dim> q_collection;
    q_collection.push_back(void_quadrature);
    q_collection.push_back(solid_quadrature);

    std::vector<Tensor<2, dim>> local_displacement_gradients(solid_quadrature.size());

    hp::FEValues<dim> fe_values_hp(_fe_collection, q_collection,
                                   update_values | update_quadrature_points | update_JxW_values | update_gradients);

    const FEValuesExtractors::Vector u_fe(0);

    for (auto &cell : primary_bvp._dof_handler_base.active_cell_iterators()) {
      if (!cell->is_locally_owned()) {
        continue;
      }
      auto *local_quadrature_points_history = reinterpret_cast<QPointHistory *>(cell->user_pointer());

      fe_values_hp.reinit(cell);
      const FEValues<dim> &fe_values = fe_values_hp.get_present_fe_values();
      fe_values[u_fe].get_function_gradients(_adjoint_solution, local_displacement_gradients);

      for (unsigned int q = 0; q < solid_quadrature.size(); ++q) {
        local_quadrature_points_history[q].sym_grad_U = symmetrize(local_displacement_gradients[q]);
        local_quadrature_points_history[q].grad_U = local_displacement_gradients[q];
      }
    }
  }

  template<int dim>
  void AdjointElasticityLin_<dim>::_SolveSmoothingSystem() {

    SolverControl solver_control(primary_bvp._smoothing_dof_handler.n_dofs(),
                                 data.solver_tol * _smoothing_rhs.l2_norm());


    LA::MPI::PreconditionJacobi preconditioner;
    LA::MPI::PreconditionJacobi::AdditionalData additional_data;

    preconditioner.initialize(primary_bvp._smoothing_matrix, additional_data);

    LA::MPI::Vector completely_distributed_solution(_smoothing_rhs);
    completely_distributed_solution = 0.0;

    primary_bvp._smoothing_constraints.set_zero(completely_distributed_solution);

    if(data.pp_solver_name == "CG") {
#ifdef USE_PETSC_LA
      LA::SolverCG solver(solver_control, mpi_communicator);
#else
      LA::SolverCG solver(solver_control);
#endif
      solver.solve(primary_bvp._smoothing_matrix,
                   completely_distributed_solution,
                   _smoothing_rhs,
                   preconditioner);
    }
    else{
#ifdef USE_PETSC_LA
      PETScWrappers::PreconditionLU precondition_lu(primary_bvp._smoothing_matrix);
    PETScWrappers::SparseDirectMUMPS solver(solver_control, mpi_communicator);
    solver.initialize(precondition_lu);
    solver.set_symmetric_mode(true);
#else
      TrilinosWrappers::SolverDirect::AdditionalData additional_data;
      if(data.pp_solver_name == "Mumps")
        additional_data.solver_type = "Amesos_Mumps";
      else if(data.pp_solver_name == "Superludist")
        additional_data.solver_type = "Amesos_Superludist";
      else
        additional_data.solver_type = "Amesos_Umfpack";
      TrilinosWrappers::SolverDirect solver(solver_control, additional_data);
#endif
      solver.solve(primary_bvp._smoothing_matrix,
                   completely_distributed_solution,
                   _smoothing_rhs);

    }

    primary_bvp._smoothing_constraints.distribute(completely_distributed_solution);

    _smoothing_solution = completely_distributed_solution;

  }

  template<int dim>
  void AdjointElasticityLin_<dim>::_AssembleSmoothingRhs(unsigned int assembly_flag) {

    _smoothing_rhs = 0;

    const QGauss<dim> void_quadrature(_fe_solid.degree + 1);
    const QGauss<dim> solid_quadrature(_fe_solid.degree + 1);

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

          else if (assembly_flag == e_sym_grad_u_13)
            q_value = local_quadrature_points_history[q].sym_grad_U[0][2];
          else if (assembly_flag == e_sym_grad_u_23)
            q_value = local_quadrature_points_history[q].sym_grad_U[1][2];
          else if (assembly_flag == e_sym_grad_u_33)
            q_value = local_quadrature_points_history[q].sym_grad_U[2][2];

          else if (assembly_flag == e_grad_u_11)
            q_value = local_quadrature_points_history[q].grad_U[0][0];
          else if (assembly_flag == e_grad_u_12)
            q_value = local_quadrature_points_history[q].grad_U[0][1];
          else if (assembly_flag == e_grad_u_21)
            q_value = local_quadrature_points_history[q].grad_U[1][0];
          else if (assembly_flag == e_grad_u_22)
            q_value = local_quadrature_points_history[q].grad_U[1][1];

          else if (assembly_flag == e_grad_u_13)
            q_value = local_quadrature_points_history[q].grad_U[0][2];
          else if (assembly_flag == e_grad_u_23)
            q_value = local_quadrature_points_history[q].grad_U[1][2];
          else if (assembly_flag == e_grad_u_31)
            q_value = local_quadrature_points_history[q].grad_U[2][0];
          else if (assembly_flag == e_grad_u_32)
            q_value = local_quadrature_points_history[q].grad_U[2][1];
          else if (assembly_flag == e_grad_u_33)
            q_value = local_quadrature_points_history[q].grad_U[2][2];


          for (unsigned int i = 0; i < dofs_per_cell; ++i) {
            cell_rhs(i) += q_value * fe_values.shape_value(i, q) * fe_values.JxW(q);
          }
        }
      }
      // add to system smoothing rhs
      local_dof_indices.resize(cell->get_fe().dofs_per_cell);
      cell->get_dof_indices(local_dof_indices);
      primary_bvp._smoothing_constraints.distribute_local_to_global(cell_rhs, local_dof_indices, _smoothing_rhs);
    }
    _smoothing_rhs.compress(VectorOperation::add);
  }


  template<int dim>
  void AdjointElasticityLin_<dim>::_UpdatePostprocessingData(unsigned int assembly_flag) {

    Vector<double> reduced_smoothing_solution(_smoothing_solution);

    std::vector<DataComponentInterpretation::DataComponentInterpretation>
        scalar_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

    std::vector<std::string> vec_names;

    if (assembly_flag == e_sym_grad_u_11) {
      postprocessing_data.base_sym_grad_U_11.reinit(primary_bvp._smoothing_dof_handler.n_dofs());
      postprocessing_data.base_sym_grad_U_11 = reduced_smoothing_solution;
      vec_names.push_back("sym_grad_u_11");

    } else if (assembly_flag == e_sym_grad_u_12) {
      postprocessing_data.base_sym_grad_U_12.reinit(primary_bvp._smoothing_dof_handler.n_dofs());
      postprocessing_data.base_sym_grad_U_12 = reduced_smoothing_solution;
      vec_names.push_back("sym_grad_u_12");

    } else if (assembly_flag == e_sym_grad_u_22) {
      postprocessing_data.base_sym_grad_U_22.reinit(primary_bvp._smoothing_dof_handler.n_dofs());
      postprocessing_data.base_sym_grad_U_22 = reduced_smoothing_solution;
      vec_names.push_back("sym_grad_u_22");

    } else if (assembly_flag == e_sym_grad_u_13) {
      postprocessing_data.base_sym_grad_U_13.reinit(primary_bvp._smoothing_dof_handler.n_dofs());
      postprocessing_data.base_sym_grad_U_13 = reduced_smoothing_solution;
      vec_names.push_back("sym_grad_u_13");

    } else if (assembly_flag == e_sym_grad_u_23) {
      postprocessing_data.base_sym_grad_U_23.reinit(primary_bvp._smoothing_dof_handler.n_dofs());
      postprocessing_data.base_sym_grad_U_23 = reduced_smoothing_solution;
      vec_names.push_back("sym_grad_u_23");

    } else if (assembly_flag == e_sym_grad_u_33) {
      postprocessing_data.base_sym_grad_U_33.reinit(primary_bvp._smoothing_dof_handler.n_dofs());
      postprocessing_data.base_sym_grad_U_33 = reduced_smoothing_solution;
      vec_names.push_back("sym_grad_u_33");

    } else if (assembly_flag == e_grad_u_11) {
      postprocessing_data.grad_U_11.reinit(primary_bvp._smoothing_dof_handler.n_dofs());
      postprocessing_data.grad_U_11 = reduced_smoothing_solution;
      vec_names.push_back("grad_u_11");

    } else if (assembly_flag == e_grad_u_12) {
      postprocessing_data.grad_U_12.reinit(primary_bvp._smoothing_dof_handler.n_dofs());
      postprocessing_data.grad_U_12 = reduced_smoothing_solution;
      vec_names.push_back("grad_u_12");

    } else if (assembly_flag == e_grad_u_21) {
      postprocessing_data.grad_U_21.reinit(primary_bvp._smoothing_dof_handler.n_dofs());
      postprocessing_data.grad_U_21 = reduced_smoothing_solution;
      vec_names.push_back("grad_u_21");

    } else if (assembly_flag == e_grad_u_22) {
      postprocessing_data.grad_U_22.reinit(primary_bvp._smoothing_dof_handler.n_dofs());
      postprocessing_data.grad_U_22 = reduced_smoothing_solution;
      vec_names.push_back("grad_u_22");

    } else if (assembly_flag == e_grad_u_13) {
      postprocessing_data.grad_U_13.reinit(primary_bvp._smoothing_dof_handler.n_dofs());
      postprocessing_data.grad_U_13 = reduced_smoothing_solution;
      vec_names.push_back("grad_u_13");

    } else if (assembly_flag == e_grad_u_23) {
      postprocessing_data.grad_U_23.reinit(primary_bvp._smoothing_dof_handler.n_dofs());
      postprocessing_data.grad_U_23 = reduced_smoothing_solution;
      vec_names.push_back("grad_u_23");

    } else if (assembly_flag == e_grad_u_31) {
      postprocessing_data.grad_U_31.reinit(primary_bvp._smoothing_dof_handler.n_dofs());
      postprocessing_data.grad_U_31 = reduced_smoothing_solution;
      vec_names.push_back("grad_u_31");

    } else if (assembly_flag == e_grad_u_32) {
      postprocessing_data.grad_U_32.reinit(primary_bvp._smoothing_dof_handler.n_dofs());
      postprocessing_data.grad_U_32 = reduced_smoothing_solution;
      vec_names.push_back("grad_u_32");

    } else if (assembly_flag == e_grad_u_33) {
      postprocessing_data.grad_U_33.reinit(primary_bvp._smoothing_dof_handler.n_dofs());
      postprocessing_data.grad_U_33 = reduced_smoothing_solution;
      vec_names.push_back("grad_u_33");

    }

    _adjoint_base_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                                 scalar_data_component_interpretation,
                                                                &primary_bvp._smoothing_dof_handler);
  }

  template<int dim>
  void AdjointElasticityLin_<dim>::_Postprocess()
  {

    TimerOutput::Scope t(compute_timer, "AdjointElasticityLin_<dim>::_Postprocess");

    _UpdateQPointHistory();

    if (dim == 2) {
      for (unsigned int i = e_grad_u_11; i <= e_grad_u_22; ++i) {
        _AssembleSmoothingRhs(i);
        _SolveSmoothingSystem();
        _UpdatePostprocessingData(i);
      }

      for (unsigned int i = e_sym_grad_u_11; i <= e_sym_grad_u_22; ++i) {
        _AssembleSmoothingRhs(i);
        _SolveSmoothingSystem();
        _UpdatePostprocessingData(i);
      }
    }

    if (dim == 3) {
      for (unsigned int i = e_grad_u_11; i <= e_grad_u_33; ++i) {
        _AssembleSmoothingRhs(i);
        _SolveSmoothingSystem();
        _UpdatePostprocessingData(i);
      }

      for (unsigned int i = e_sym_grad_u_11; i <= e_sym_grad_u_33; ++i) {
        _AssembleSmoothingRhs(i);
        _SolveSmoothingSystem();
        _UpdatePostprocessingData(i);
      }
    }

    _adjoint_base_output.WriteDataOutput(cycle); ++cycle;

  }

  template<int dim>
  void AdjointElasticityLin_<dim>::Run() {
      _SetupSystem();
      _AssembleAdjointRhs();

      _SolveSystem();

      _Postprocess();

  }

  template<int dim>
  void AdjointElasticityLin_<dim>::GetOutputData(DataOutput<dim, BaseTriaType<dim>, hp::DoFHandler<dim>> &output, std::string name) {
    std::vector<std::string> sol_names(dim, name + "_sol_u"), rhs_names(dim, name +"_rhs_u");
    std::vector<DataComponentInterpretation::DataComponentInterpretation>
        sol_data_component_interpretation(dim, DataComponentInterpretation::component_is_part_of_vector),
        rhs_data_component_interpretation(dim, DataComponentInterpretation::component_is_part_of_vector);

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

      } // end of loop over grad_u enum
    } // if dim == 3
    if(std::find(data.responses.begin(), data.responses.end(), "PNVMStress") != data.responses.end()) {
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
  }

  template<int dim>
  Vector<double> AdjointElasticityLin_<dim>::GetPostprocessingData(unsigned int &data_flag) {
    Vector<double> postprocessing_vector;
    if (data_flag == e_sym_grad_u_11) postprocessing_vector = postprocessing_data.base_sym_grad_U_11;
    else if (data_flag == e_sym_grad_u_12) postprocessing_vector = postprocessing_data.base_sym_grad_U_12;
    else if (data_flag == e_sym_grad_u_22) postprocessing_vector = postprocessing_data.base_sym_grad_U_22;
    else if (data_flag == e_sym_grad_u_13) postprocessing_vector = postprocessing_data.base_sym_grad_U_13;
    else if (data_flag == e_sym_grad_u_23) postprocessing_vector = postprocessing_data.base_sym_grad_U_23;
    else if (data_flag == e_sym_grad_u_33) postprocessing_vector = postprocessing_data.base_sym_grad_U_33;
    else if (data_flag == e_grad_u_11) postprocessing_vector = postprocessing_data.grad_U_11;
    else if (data_flag == e_grad_u_12) postprocessing_vector = postprocessing_data.grad_U_12;
    else if (data_flag == e_grad_u_21) postprocessing_vector = postprocessing_data.grad_U_21;
    else if (data_flag == e_grad_u_22) postprocessing_vector = postprocessing_data.grad_U_22;
    else if (data_flag == e_grad_u_13) postprocessing_vector = postprocessing_data.grad_U_13;
    else if (data_flag == e_grad_u_23) postprocessing_vector = postprocessing_data.grad_U_23;
    else if (data_flag == e_grad_u_31) postprocessing_vector = postprocessing_data.grad_U_31;
    else if (data_flag == e_grad_u_32) postprocessing_vector = postprocessing_data.grad_U_32;
    else if (data_flag == e_grad_u_33) postprocessing_vector = postprocessing_data.grad_U_33;
    else throw std::runtime_error("Incorrect postprocessing data request." );
    return postprocessing_vector;
  }

} // end of StructuralOptimization namespace


template
class StructuralOptimization::AdjointElasticityLin_<2>;

template
class StructuralOptimization::AdjointElasticityLin_<3>;
