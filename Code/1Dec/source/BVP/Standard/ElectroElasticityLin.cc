// C++ headers

// Deal.II headers

// Project headers
#include <ElectroElasticityLin.h>

namespace StructuralOptimization {

  template<int dim>
  ElectroElasticityLin<dim>::ElectroElasticityLin(Parameter &par_, Mesh<dim> &mesh_)
      : BVP_<dim>(par_, mesh_),
        _fe(FE_Q<dim>(par_.data.poly_degree), dim, // displacement
            FE_Q<dim>(par_.data.poly_degree), 1),  // potential
        _mat(par_.data),
        bvp_output(par_.data, par_.mpi_communicator, par_.compute_timer, "bvp-LEE", *mesh_.domain_parallel) {
  }

  template<int dim>
  ElectroElasticityLin<dim>::~ElectroElasticityLin() {
    this->_dof_handler.clear();
    this->_smoothing_dof_handler.clear();
  }

  template<int dim>
  void ElectroElasticityLin<dim>::_SetupSystem() {
    TimerOutput::Scope t(this->compute_timer, "ElectroElasticityLin<dim>::_SetupSystem");

    this->_dof_handler.distribute_dofs(_fe);

    this->_locally_owned_dofs = this->_dof_handler.locally_owned_dofs();
    DoFTools::extract_locally_relevant_dofs(this->_dof_handler, this->_locally_relevant_dofs);

    this->_solution.reinit(this->_locally_owned_dofs,
                           this->_locally_relevant_dofs,
                           this->mpi_communicator);
    this->_system_rhs.reinit(this->_locally_owned_dofs, this->mpi_communicator);
    
    _SetupConstraints();
    DynamicSparsityPattern dsp(this->_locally_relevant_dofs);
    DoFTools::make_sparsity_pattern(this->_dof_handler,
                                    dsp,
                                    this->_constraints,
                                    true);
    SparsityTools::distribute_sparsity_pattern(dsp,
                                               this->_locally_owned_dofs,
                                               this->mpi_communicator,
                                               this->_locally_relevant_dofs);
    this->_system_matrix.reinit(this->_locally_owned_dofs,
                                this->_locally_owned_dofs,
                                dsp,
                                this->mpi_communicator);

    this->_SetupSmoothingSystem();
    _SetupQPointHistory();

  }

  template<int dim>
  void ElectroElasticityLin<dim>::_SetupConstraints() {
    TimerOutput::Scope t(this->compute_timer, "ElectroElasticityLin<dim>::_SetupConstraints");

    this->_constraints.clear();
    this->_constraints.reinit(this->_locally_relevant_dofs);
    DoFTools::make_hanging_node_constraints(this->_dof_handler, this->_constraints);

    // For the first newton iteration inhomogeneous Dirichlet boundary conditions are set.
    // In the further newton iterations homogeneous Dirichlet boundary conditions are set.
    for (unsigned int i = 0; i < this->data.dbc_id.size(); ++i) {
      std::vector<bool> comp_vec(dim + 1);
      comp_vec[this->data.dbc_comp[i]] = true;
      ComponentMask comp_mask(comp_vec);
      VectorTools::interpolate_boundary_values(this->_dof_handler,
                                               this->data.dbc_id[i],
                                               Functions::ConstantFunction<dim>(this->data.dbc_value[i], dim + 1),
                                               this->_constraints,
                                               comp_mask);

    } // loop over all the given dbc id

    // Periodic BC
    for (unsigned int i = 0; i < this->data.periodic_id.size();++i) {
      DoFTools::make_periodicity_constraints(this->_dof_handler,
                                             this->data.periodic_id[i].first,
                                             this->data.periodic_id[i].second,
                                             this->data.periodic_comp[i],
                                             this->_constraints);
    }

    // Electrodes
    FEValuesExtractors::Scalar potential(dim);
    ComponentMask potential_mask = _fe.component_mask (potential);
    for (const auto & id : this->data.ec_id) {
      std::set<types::boundary_id> electrode_boundary_ids = {(unsigned int)id};

      std::vector<bool> electrode_dofs(this->_dof_handler.n_dofs());
      DoFTools::extract_boundary_dofs(this->_dof_handler,
                                      potential_mask,
                                      electrode_dofs,
                                      electrode_boundary_ids);

      auto iter = electrode_dofs.begin(),
           first = electrode_dofs.begin(),
           next = electrode_dofs.begin();
      const auto end_iter = electrode_dofs.end();
      while(iter != end_iter){
        iter = std::find(iter, end_iter, true);
        first = iter;
        ++iter;

        next = std::find(iter, end_iter, true);
        if(next != end_iter) {
          this->_constraints.add_line(std::distance(electrode_dofs.begin(), first));
          this->_constraints.add_entry(std::distance(electrode_dofs.begin(), first),
                                 std::distance(electrode_dofs.begin(), next),
                                 1);
        }
        iter = next;
      }

    }

    this->_constraints.close();
  }


  template<int dim>
  void ElectroElasticityLin<dim>::_SetupQPointHistory() {
    std::vector<QPointHistory> tmp;
    tmp.swap(quadrature_point_history);

    QGauss<dim> solid_quadrature(_fe.degree + 1);
    quadrature_point_history.resize(this->_tria_domain_parallel.n_active_cells() * solid_quadrature.size());

    unsigned int history_index = 0;
    for (auto &cell : this->_tria_domain_parallel.active_cell_iterators()) {
      if (!cell->is_locally_owned()){
      //if (cell->subdomain_id() != this->this_mpi_process) {
        history_index += solid_quadrature.size();
        continue;
      }
      cell->set_user_pointer(&quadrature_point_history[history_index]);
      history_index += solid_quadrature.size();
    }
  }

  template<int dim>
  void ElectroElasticityLin<dim>::_UpdateQPointHistory() {

    QGauss<dim> quadrature_formula(_fe.degree + 1);
    FEValues<dim> fe_values(_fe, quadrature_formula,
                            update_values | update_gradients | update_quadrature_points | update_JxW_values);

    Vector<double> local_solution(this->_solution);

    std::vector<SymmetricTensor<2, dim>> sym_local_displacement_gradients(quadrature_formula.size());
    std::vector<Tensor<2, dim>> local_displacement_gradients(quadrature_formula.size());
    std::vector<Tensor<1, dim>> local_potential_gradients(quadrature_formula.size());

    const FEValuesExtractors::Vector u_fe(0);
    const FEValuesExtractors::Scalar phi_fe(dim);

    SymmetricTensor<4, dim> elasticity_tensor = _mat.GetElasticityTensor();
    SymmetricTensor<2, dim> permittivity_tensor = _mat.GetPermitivityTensorStressCharge();
    Tensor<3, dim> piezo_tensor = _mat.GetPiezoTensor();

    for (auto &cell : this->_dof_handler.active_cell_iterators()) {
      if (!cell->is_locally_owned())
        continue;
      auto *local_quadrature_points_history = reinterpret_cast<QPointHistory *>(cell->user_pointer());

      fe_values.reinit(cell);
      fe_values[u_fe].get_function_symmetric_gradients(local_solution, sym_local_displacement_gradients);
      fe_values[u_fe].get_function_gradients(local_solution, local_displacement_gradients);
      fe_values[phi_fe].get_function_gradients(local_solution, local_potential_gradients);

      for (unsigned int q = 0; q < quadrature_formula.size(); ++q) {
        SymmetricTensor<2, dim> sym_grad_U_ = sym_local_displacement_gradients[q];
        Tensor<2, dim> grad_U_ = local_displacement_gradients[q];
        Tensor<1, dim> grad_phi_ = local_potential_gradients[q];
        local_quadrature_points_history[q].sym_grad_U = sym_grad_U_;
        local_quadrature_points_history[q].grad_phi = grad_phi_;

        SymmetricTensor<2, dim> cauchy_stress_at_q = sym_grad_U_ * elasticity_tensor - symmetrize((-grad_phi_) * piezo_tensor);
        Tensor<1, dim> electric_disp_at_q = double_contract<1,0,2,1>(piezo_tensor,grad_U_) + (-grad_phi_) * permittivity_tensor;

        local_quadrature_points_history[q].cauchy_stress = cauchy_stress_at_q;
        local_quadrature_points_history[q].electric_displacement = electric_disp_at_q;

        double strain_energy_at_q = 0.5 * contract3(sym_grad_U_, elasticity_tensor, sym_grad_U_);
        double electric_energy_at_q = 0.5 * contract3(grad_phi_, permittivity_tensor, grad_phi_);

        local_quadrature_points_history[q].strain_energy = strain_energy_at_q;
        local_quadrature_points_history[q].electric_energy = electric_energy_at_q;
      }
    }
  }


  template<int dim>
  void ElectroElasticityLin<dim>::_AssembleSystem() {
    TimerOutput::Scope t(this->compute_timer, "ElectroElasticityLin<dim>::_AssembleSystem");

   this->_system_matrix = 0.0;
   this->_system_rhs = 0.0;

    QGauss<dim> quadrature_formula(_fe.degree + 1);
    FEValues<dim> fe_values(_fe, quadrature_formula,
                            update_values | update_gradients | update_quadrature_points | update_JxW_values);

    const FEValuesExtractors::Vector u_fe(0);
    const FEValuesExtractors::Scalar phi_fe(dim);

    const unsigned int dofs_per_cell = _fe.dofs_per_cell;
    const unsigned int n_q_points = quadrature_formula.size();
    FullMatrix<double> cell_matrix(dofs_per_cell, dofs_per_cell);

    std::vector<types::global_dof_index> local_dof_indices(dofs_per_cell);

    SymmetricTensor<4, dim> elasticity_tensor = _mat.GetElasticityTensor();
    Tensor<3, dim> piezo_tensor = _mat.GetPiezoTensor();
    SymmetricTensor<2, dim> permittivity_tensor = _mat.GetPermitivityTensorStressCharge();

    for (const auto &cell : this->_dof_handler.active_cell_iterators()) {
      // if cell belong to some other domain, do nothing
      if (!cell->is_locally_owned())
        continue;

      cell_matrix = 0.0;
      fe_values.reinit(cell);

      for (unsigned int q = 0; q < n_q_points; ++q) {
        // K_u_u and K_u_phi Assembly
        for (unsigned int i = 0; i < dofs_per_cell; ++i) {
          const unsigned int i_group = _fe.system_to_base_index(i).first.first;
          if (i_group == e_u_dof) {
            SymmetricTensor<2, dim> Grad_N_i = fe_values[u_fe].symmetric_gradient(i, q);
            for (unsigned int j = 0; j < dofs_per_cell; ++j) {
              const unsigned int j_group = _fe.system_to_base_index(j).first.first;
              // K_u_u assembly
              if (j_group == e_u_dof) {
                SymmetricTensor<2, dim> Grad_N_j = fe_values[u_fe].symmetric_gradient(j, q);
                cell_matrix(i, j) += Grad_N_i * elasticity_tensor * Grad_N_j * fe_values.JxW(q);
              } // end of j_group condition
              // K_u_phi assembly
              if (j_group == e_phi_dof) {
                Tensor<1, dim> grad_N_j = fe_values[phi_fe].gradient(j, q);
                cell_matrix(i, j) += contract3(grad_N_j, piezo_tensor, Grad_N_i) * fe_values.JxW(q);
              } // end of j_group condition
            } // end of loop over j
          } // end of i_group if condition
        } // end of loop over i

        // K_phi_u K_phi_phi Assembly
        for (unsigned int i = 0; i < dofs_per_cell; ++i) {
          const unsigned int i_group = _fe.system_to_base_index(i).first.first;
          if (i_group == e_phi_dof) {
            Tensor<1, dim> grad_N_i = fe_values[phi_fe].gradient(i, q);
            for (unsigned int j = 0; j < dofs_per_cell; ++j) {
              const unsigned int j_group = _fe.system_to_base_index(j).first.first;
              // K_phi_u Assembly
              if (j_group == e_u_dof) {
                SymmetricTensor<2, dim> Grad_N_j = fe_values[u_fe].symmetric_gradient(j, q);
                cell_matrix(i, j) += contract3(grad_N_i, piezo_tensor, Grad_N_j) * fe_values.JxW(q);
              } // end of j_group condition
              // K_phi_phi Assembly
              if (j_group == e_phi_dof) {
                Tensor<1, dim> grad_N_j = fe_values[phi_fe].gradient(j, q);
                cell_matrix(i, j) -= grad_N_i * permittivity_tensor * grad_N_j * fe_values.JxW(q);
              } // end of j_group condition
            } // end of loop over j
          } // end of i_group if condition
        } // end of loop over i

      } // end of loop over quadrature points
      cell->get_dof_indices(local_dof_indices);

      Vector<double> dummy_cell_rhs(dofs_per_cell);
      dummy_cell_rhs = 0.0;

      this->_constraints
          .distribute_local_to_global(cell_matrix, dummy_cell_rhs, local_dof_indices,this->_system_matrix,
                                     this->_system_rhs);
    }// end of loop over cells
   this->_system_matrix.compress(VectorOperation::add);
   this->_system_rhs.compress(VectorOperation::add);
  }

  template<int dim>
  void ElectroElasticityLin<dim>::_AssembleRhs() {
    TimerOutput::Scope t(this->compute_timer,
                         "ElectroElasticityLin<dim>::_AssembleRhs");

    // if no neumann boundary condition, do nothing.
    if (this->data.nbc_id.size() == 0)
      return;

    const QGauss<dim - 1> face_quadrature(_fe.degree * 2 + 1);

    FEFaceValues<dim> fe_face_values(_fe, face_quadrature,
                                     update_values | update_quadrature_points | update_JxW_values);
    unsigned int dofs_per_cell = _fe.dofs_per_cell;
    unsigned int n_q_points = face_quadrature.size();

    std::vector<unsigned int> local_dof_indices(dofs_per_cell);
    Vector<double> cell_rhs(dofs_per_cell);
    FullMatrix<double> dummy_cell_matrix(dofs_per_cell, dofs_per_cell);

    unsigned int neumann_id = 0;
    int neumann_comp = 0;
    double neumann_value = 0.0;

    //actual run to assemble rhs vector
    for (const auto &cell : this->_dof_handler.active_cell_iterators()) {
      // if cell belong to some other domain, do nothing
      if (!cell->is_locally_owned())
        continue;
      cell_rhs = 0;
      dummy_cell_matrix = 0;

      if (cell->at_boundary()) {
        for (unsigned int f = 0; f < GeometryInfo<dim>::faces_per_cell; ++f) {
          fe_face_values.reinit(cell, f);
          for (unsigned int id = 0; id < this->data.nbc_id.size(); ++id) {
            neumann_id = this->data.nbc_id[id];
            neumann_comp = this->data.nbc_comp[id];
            neumann_value = this->data.nbc_value[id];
            if (cell->face(f)->boundary_id() == neumann_id) {
              for (unsigned int q_point = 0; q_point < n_q_points; ++q_point) {
                for (unsigned int i = 0; i < dofs_per_cell; ++i) {
                  const int component_i = this->_fe.system_to_component_index(i).first;
                  if (component_i == neumann_comp)
                    cell_rhs(i) +=
                        neumann_value * fe_face_values.shape_value(i, q_point) *
                        fe_face_values.JxW(q_point);
                }
              }
            }
          }
        }
      }
      cell->get_dof_indices(local_dof_indices);
      // we need to change this in order to allow for inhomogeneous dirichlet bc
      //constraints.distribute_local_to_global(cell_rhs, local_dof_indices, system_rhs);
      this->_constraints
          .distribute_local_to_global(dummy_cell_matrix, cell_rhs, local_dof_indices,this->_system_matrix,
                                     this->_system_rhs);
    }
   this->_system_matrix.compress(VectorOperation::add);
   this->_system_rhs.compress(VectorOperation::add);
  }

  template<int dim>
  void ElectroElasticityLin<dim>::_SolveSystem() {
    TimerOutput::Scope t(this->compute_timer, "ElectroElasticityLin<dim>::_SolveSystem");

  LA::MPI::Vector completely_distributed_solution(this->_locally_owned_dofs,
                                                    this->mpi_communicator);

    this->_constraints.set_zero(completely_distributed_solution);

    this->_SolveLinearSystem(this->_system_matrix, completely_distributed_solution,this->_system_rhs);

    this->_constraints.distribute(completely_distributed_solution);

    this->_solution = completely_distributed_solution;

    std::vector<std::string> rhs_names(dim, "rhs_force");
    rhs_names.push_back("rhs_charge");
    std::vector<std::string> sol_names(dim, "sol_u");
    sol_names.push_back("sol_phi");

    std::vector<DataComponentInterpretation::DataComponentInterpretation>
        rhs_data_component_interpretation(dim,
                                          DataComponentInterpretation::component_is_part_of_vector); // for force
    rhs_data_component_interpretation.push_back(DataComponentInterpretation::component_is_scalar); // for charge

    std::vector<DataComponentInterpretation::DataComponentInterpretation>
        sol_data_component_interpretation(dim,
                                          DataComponentInterpretation::component_is_part_of_vector); // for displacement
    sol_data_component_interpretation.push_back(DataComponentInterpretation::component_is_scalar); // for potential

    bvp_output.template PushDataName<LA::MPI::Vector>(this->_system_rhs, rhs_names,
                                                                    rhs_data_component_interpretation,
                                                                    &this->_dof_handler);
    bvp_output.template PushDataName<LA::MPI::Vector>(this->_solution, sol_names,
                                                                    sol_data_component_interpretation,
                                                                    &this->_dof_handler);

  }

  template<int dim>
  void ElectroElasticityLin<dim>::_Postprocess() {

    TimerOutput::Scope t(this->compute_timer, "ElectroElasticityLin<dim>::_Postprocess");

    _UpdateQPointHistory();
    this->AssembleSmoothingMatrix();

    if (dim == 2) {
      for (unsigned int i = e_sym_grad_u_11; i <= e_sym_grad_u_22; ++i) {
        _AssembleSmoothingRhs(i);
        this->SolveSmoothingSystem();
        _UpdatePostprocessingData(i);
      }
    } else if (dim == 3) {
      for (unsigned int i = e_sym_grad_u_11; i <= e_sym_grad_u_33; ++i) {
        _AssembleSmoothingRhs(i);
        this->SolveSmoothingSystem();
        _UpdatePostprocessingData(i);
      }
    }

    if (dim == 2) {
      for (unsigned int i = e_cauchy_s_11; i <= e_cauchy_s_22; ++i) {
        _AssembleSmoothingRhs(i);
        this->SolveSmoothingSystem();
        _UpdatePostprocessingData(i);
      }
    } else if (dim == 3) {
      for (unsigned int i = e_cauchy_s_11; i <= e_cauchy_s_33; ++i) {
        _AssembleSmoothingRhs(i);
        this->SolveSmoothingSystem();
        _UpdatePostprocessingData(i);
      }
    }

    if (dim == 2) {
      for (unsigned int i = e_grad_potential_1; i <= e_grad_potential_2; ++i) {
        _AssembleSmoothingRhs(i);
        this->SolveSmoothingSystem();
        _UpdatePostprocessingData(i);
      }
    } else if (dim == 3) {
      for (unsigned int i = e_grad_potential_1; i <= e_grad_potential_3; ++i) {
        _AssembleSmoothingRhs(i);
        this->SolveSmoothingSystem();
        _UpdatePostprocessingData(i);
      }
    }

    if (dim == 2) {
      for (unsigned int i = e_el_displacement_1; i <= e_el_displacement_2; ++i) {
        _AssembleSmoothingRhs(i);
        this->SolveSmoothingSystem();
        _UpdatePostprocessingData(i);
      }
    } else if (dim == 3) {
      for (unsigned int i = e_el_displacement_1; i <= e_el_displacement_3; ++i) {
        _AssembleSmoothingRhs(i);
        this->SolveSmoothingSystem();
        _UpdatePostprocessingData(i);
      }
    }

    for (unsigned int i = e_strain_energy; i <= e_electric_energy; ++i) {
      _AssembleSmoothingRhs(i);
      this->SolveSmoothingSystem();
      _UpdatePostprocessingData(i);
    }
  }


  template<int dim>
  void ElectroElasticityLin<dim>::_AssembleSmoothingRhs(unsigned int assembly_flag) {

    this->_smoothing_rhs = 0;

    QGauss<dim> quadrature_formula(this->_smoothing_fe.degree + 1);
    FEValues<dim> fe_values(this->_smoothing_fe, quadrature_formula,
                            update_values | update_gradients | update_quadrature_points | update_JxW_values);

    Vector<double> cell_rhs;
    std::vector<unsigned int> local_dof_indices;
    double q_value;

    for (auto &cell : this->_smoothing_dof_handler.active_cell_iterators()) {
      if (!cell->is_locally_owned())
        continue;

      fe_values.reinit(cell);
      cell_rhs.reinit(cell->get_fe().dofs_per_cell);

      auto *local_quadrature_points_history = reinterpret_cast<QPointHistory *>(cell->user_pointer());

      const unsigned int dofs_per_cell = cell->get_fe().dofs_per_cell;

      for (unsigned int q = 0; q < fe_values.n_quadrature_points; ++q) {
        q_value = 0;

        if (assembly_flag == e_sym_grad_u_11)
          q_value = local_quadrature_points_history[q].sym_grad_U[0][0];
        else if (assembly_flag == e_sym_grad_u_12)
          q_value = local_quadrature_points_history[q].sym_grad_U[0][1];
        else if (assembly_flag == e_sym_grad_u_22)
          q_value = local_quadrature_points_history[q].sym_grad_U[1][1];

        else if (assembly_flag == e_cauchy_s_11)
          q_value = local_quadrature_points_history[q].cauchy_stress[0][0];
        else if (assembly_flag == e_cauchy_s_12)
          q_value = local_quadrature_points_history[q].cauchy_stress[0][1];
        else if (assembly_flag == e_cauchy_s_22)
          q_value = local_quadrature_points_history[q].cauchy_stress[1][1];

        else if (assembly_flag == e_grad_potential_1)
          q_value = local_quadrature_points_history[q].grad_phi[0];
        else if (assembly_flag == e_grad_potential_2)
          q_value = local_quadrature_points_history[q].grad_phi[1];

        else if (assembly_flag == e_el_displacement_1)
          q_value = local_quadrature_points_history[q].electric_displacement[0];
        else if (assembly_flag == e_el_displacement_2)
          q_value = local_quadrature_points_history[q].electric_displacement[1];

        else if (assembly_flag == e_sym_grad_u_13)
          q_value = local_quadrature_points_history[q].sym_grad_U[0][2];
        else if (assembly_flag == e_sym_grad_u_23)
          q_value = local_quadrature_points_history[q].sym_grad_U[1][2];
        else if (assembly_flag == e_sym_grad_u_33)
          q_value = local_quadrature_points_history[q].sym_grad_U[2][2];

        else if (assembly_flag == e_cauchy_s_13)
          q_value = local_quadrature_points_history[q].cauchy_stress[0][2];
        else if (assembly_flag == e_cauchy_s_23)
          q_value = local_quadrature_points_history[q].cauchy_stress[1][2];
        else if (assembly_flag == e_cauchy_s_33)
          q_value = local_quadrature_points_history[q].cauchy_stress[2][2];

        else if (assembly_flag == e_grad_potential_3)
          q_value = local_quadrature_points_history[q].grad_phi[2];

        else if (assembly_flag == e_el_displacement_3)
          q_value = local_quadrature_points_history[q].electric_displacement[2];

        else if (assembly_flag == e_strain_energy)
          q_value = local_quadrature_points_history[q].strain_energy;
        else if (assembly_flag == e_electric_energy)
          q_value = local_quadrature_points_history[q].electric_energy;


        for (unsigned int i = 0; i < dofs_per_cell; ++i) {
          cell_rhs(i) += q_value * fe_values.shape_value(i, q) * fe_values.JxW(q);
        }

      }

      // add to system smoothing rhs
      local_dof_indices.resize(cell->get_fe().dofs_per_cell);
      cell->get_dof_indices(local_dof_indices);
      this->_smoothing_constraints.distribute_local_to_global(cell_rhs, local_dof_indices, this->_smoothing_rhs);
    }
    this->_smoothing_rhs.compress(VectorOperation::add);
  }

  template<int dim>
  void ElectroElasticityLin<dim>::_UpdatePostprocessingData(unsigned int assembly_flag) {

    Vector<double> reduced_smoothing_solution(this->_smoothing_solution);

    if (assembly_flag == e_sym_grad_u_11) {

      std::vector<std::string> vec_names(1, "sym_grad_U_11");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_sym_grad_u_12) {

      std::vector<std::string> vec_names(1, "sym_grad_U_12");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_sym_grad_u_22) {

      std::vector<std::string> vec_names(1, "sym_grad_U_22");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_cauchy_s_11) {

      std::vector<std::string> vec_names(1, "cauchy_s_11");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_cauchy_s_12) {

      std::vector<std::string> vec_names(1, "cauchy_s_12");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_cauchy_s_22) {

      std::vector<std::string> vec_names(1, "cauchy_s_22");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_grad_potential_1) {

      std::vector<std::string> vec_names(1, "grad_phi_1");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_grad_potential_2) {

      std::vector<std::string> vec_names(1, "grad_phi_2");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_el_displacement_1) {

      std::vector<std::string> vec_names(1, "el_displacement_1");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_el_displacement_2) {

      std::vector<std::string> vec_names(1, "el_displacement_2");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_sym_grad_u_13) {

      std::vector<std::string> vec_names(1, "sym_grad_U_13");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_sym_grad_u_23) {

      std::vector<std::string> vec_names(1, "sym_grad_U_23");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_sym_grad_u_33) {

      std::vector<std::string> vec_names(1, "sym_grad_U_33");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_cauchy_s_13) {

      std::vector<std::string> vec_names(1, "cauchy_s_13");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_cauchy_s_23) {

      std::vector<std::string> vec_names(1, "cauchy_s_23");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_cauchy_s_33) {

      std::vector<std::string> vec_names(1, "cauchy_s_33");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_grad_potential_3) {

      std::vector<std::string> vec_names(1, "grad_phi_3");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_el_displacement_3) {

      std::vector<std::string> vec_names(1, "el_displacement_3");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_strain_energy) {

      std::vector<std::string> vec_names(1, "strain_energy");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_electric_energy) {

      std::vector<std::string> vec_names(1, "electric_energy");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    }
  }

  template<int dim>
  void ElectroElasticityLin<dim>::Run(const unsigned int mode) {

    (void) mode;

    _SetupSystem();
    _AssembleSystem();
    _AssembleRhs();
    _SolveSystem();
    _Postprocess();
    _OutputResults(0);

    if (this->data.verbose)
      this->pcout << "Solved: ElectroElasticityLin<dim> " << std::endl;

  } // end of run


  template<int dim>
  void ElectroElasticityLin<dim>::_OutputResults(const unsigned int cycle) {
    TimerOutput::Scope t(this->compute_timer,
                         "ElectroElasticityLin<dim>::_OutputResults");

    bvp_output.WriteDataOutput(cycle);
  }

} // end of StructuralOptimization namespace

template
class StructuralOptimization::BVP_<2>;

template
class StructuralOptimization::BVP_<3>;

template
class StructuralOptimization::ElectroElasticityLin<2>;

template
class StructuralOptimization::ElectroElasticityLin<3>;
