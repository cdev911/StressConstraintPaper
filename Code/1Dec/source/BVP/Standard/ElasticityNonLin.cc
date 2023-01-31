// C++ headers

// Deal.II headers

// Project headers
#include <ElasticityNonLin.h>

namespace StructuralOptimization {

  template<int dim>
  ElasticityNonLin<dim>::ElasticityNonLin(Parameter &par_, Mesh<dim> &mesh_)
      :
      BVP_<dim>(par_, mesh_),
      _fe(FE_Q<dim>(par_.data.poly_degree), dim),
      bvp_output(par_.data, par_.mpi_communicator, par_.compute_timer, "bvp-NLE", *mesh_.domain_parallel) {

    if (this->data.material_law == "NeoHooke")
      _nl_mat = std::make_unique<MaterialNeoHookeCompressible<dim>>(par_.data);
    else if (this->data.material_law == "StVenant")
      _nl_mat = std::make_unique<MaterialStVenant<dim>>(par_.data);
    else
      throw std::runtime_error("invalid non linear material");

    _l_mat = std::make_unique<MaterialLinElastic<dim>>(par_.data);

    if(par_.data.problem_type != "std" && !par_.data.output_bvp)
      bvp_output.SwitchOffOutput();

    init_load = 1.0 / par_.data.number_load_steps;

  }

  template<int dim>
  ElasticityNonLin<dim>::~ElasticityNonLin() {
    this->_dof_handler.clear();
    this->_smoothing_dof_handler.clear();
  }

  template<int dim>
  void ElasticityNonLin<dim>::_SetupSystem() {
    TimerOutput::Scope t(this->compute_timer, "ElasticityNonLin<dim>::_SetupSystem");

    this->_dof_handler.distribute_dofs(_fe);

    this->_locally_owned_dofs = this->_dof_handler.locally_owned_dofs();
    DoFTools::extract_locally_relevant_dofs(this->_dof_handler, this->_locally_relevant_dofs);

    //curr_load = 1.0;
    //if(opt_iteration == 0)
    this->_solution.reinit(this->_locally_owned_dofs,
                           this->_locally_relevant_dofs,
                           this->mpi_communicator);
    this->_system_rhs.reinit(this->_locally_owned_dofs, this->mpi_communicator);
    this->_external_force.reinit(this->_locally_owned_dofs, this->mpi_communicator);

    _solution_delta.reinit(this->_locally_owned_dofs,
                           this->_locally_relevant_dofs,
                           this->mpi_communicator);
    _newton_update.reinit(this->_locally_owned_dofs,
                          this->_locally_relevant_dofs,
                          this->mpi_communicator);
    _residual.reinit(this->_locally_owned_dofs,
                     this->mpi_communicator);

    this->_constraints.clear();
    this->_constraints.reinit(this->_locally_relevant_dofs);
    DoFTools::make_hanging_node_constraints(this->_dof_handler, this->_constraints);

    for (unsigned int i = 0; i < this->data.dbc_id.size(); ++i) {
      std::vector<bool> comp_vec(dim);
      comp_vec[this->data.dbc_comp[i]] = true;
      ComponentMask comp_mask(comp_vec);
      VectorTools::interpolate_boundary_values(this->_dof_handler,
                                               this->data.dbc_id[i],
                                               Functions::ConstantFunction<dim>(this->data.dbc_value[i], dim),
                                               this->_constraints,
                                               comp_mask);
    } // loop over all the given dbc id

    this->_constraints.close();

    DynamicSparsityPattern dsp(this->_locally_relevant_dofs);
    DoFTools::make_sparsity_pattern(this->_dof_handler,
                                    dsp,
                                    this->_constraints,
                                    false);
    SparsityTools::distribute_sparsity_pattern(dsp,
                                               this->_dof_handler.locally_owned_dofs(),
                                               this->mpi_communicator,
                                               this->_locally_relevant_dofs);
    this->_system_matrix.reinit(this->_locally_owned_dofs,
                                this->_locally_owned_dofs,
                                dsp,
                                this->mpi_communicator);

    this->_SetupSmoothingSystem();
    _SetupQPointHistory();

    if (this->data.problem_type == "std"  )
      this->SetPseudoDensitiesToOne();
  } // end of _SetupSystem() function


  template<int dim>
  void ElasticityNonLin<dim>::_SetupConstraints() {
    TimerOutput::Scope t(this->compute_timer, "ElasticityNonLin<dim>::_SetupConstraints");

    this->_constraints.clear();
    DoFTools::make_hanging_node_constraints(this->_dof_handler, this->_constraints);

    const bool apply_dirichlet_bc = (newton_iteration == 0);// && opt_iteration == 0);
    const FEValuesExtractors::Vector displacement(0);

    // For the first newton iteration inhomogeneous Dirichlet boundary conditions are set.
    // In the further newton iterations homogeneous Dirichlet boundary conditions are set.
    if (apply_dirichlet_bc) {
      for (unsigned int i = 0; i < this->data.dbc_id.size(); ++i) {
        std::vector<bool> comp_vec(dim, false);
        comp_vec[this->data.dbc_comp[i]] = true;
        ComponentMask comp_mask(comp_vec);

        // Automatic stepping
        double step_fraction = curr_load;
        double current_load = this->data.dbc_value[i] * step_fraction;

        VectorTools::interpolate_boundary_values(this->_dof_handler,
                                                 this->data.dbc_id[i],
                                                 Functions::ConstantFunction<dim>(current_load, dim),
                                                 this->_constraints,
                                                 comp_mask);
      } // loop over all the given dbc id

    } else {
      for (unsigned int i = 0; i < this->data.dbc_id.size(); ++i) {
        std::vector<bool> comp_vec(dim, false);
        comp_vec[this->data.dbc_comp[i]] = true;
        ComponentMask comp_mask(comp_vec);
        VectorTools::interpolate_boundary_values(this->_dof_handler,
                                                 this->data.dbc_id[i],
                                                 Functions::ZeroFunction<dim>(dim),
                                                 this->_constraints,
                                                 comp_mask);
      }

    } // loop over all the given dbc id

    this->_constraints.close();
  }

  template<int dim>
  void ElasticityNonLin<dim>::_SetupQPointHistory() {
    std::vector<QPointHistory> tmp;
    tmp.swap(quadrature_point_history);

    QGauss<dim> solid_quadrature(_fe.degree + 1);
    quadrature_point_history.resize(this->_tria_domain_parallel.n_active_cells() * solid_quadrature.size());

    unsigned int history_index = 0;
    for (auto &cell : this->_tria_domain_parallel.active_cell_iterators()) {
      if (!cell->is_locally_owned()){
        history_index += solid_quadrature.size();
        continue;
      }
      cell->set_user_pointer(&quadrature_point_history[history_index]);
      history_index += solid_quadrature.size();
    }
  }

  template<int dim>
  void ElasticityNonLin<dim>::_UpdateQPointHistory() {

    QGauss<dim> quadrature_formula(_fe.degree + 1);
    FEValues<dim> fe_values(_fe, quadrature_formula,
                            update_values | update_gradients | update_quadrature_points | update_JxW_values);

    std::vector<Tensor<2, dim>> local_displacement_gradients(quadrature_formula.size());

    const FEValuesExtractors::Vector u_fe(0);

    SymmetricTensor<2, dim> E, S, sym_grad_u, cauchy_lin;

    for (auto &cell : this->_dof_handler.active_cell_iterators()) {
      if (!cell->is_locally_owned())
        continue;

      auto *local_quadrature_points_history = reinterpret_cast<QPointHistory *>(cell->user_pointer());

      fe_values.reinit(cell);
      fe_values[u_fe].get_function_gradients(this->_solution, local_displacement_gradients);

      double heaviside_gamma = 1.0;
      double physical_density = GetPhysicalDensity(this->pseudo_densities[cell->id()], this->data.initial_penalty);
      if(this->data.energy_interpolation)
        heaviside_gamma = SmoothedHeavisideProjection(physical_density, this->data.heaviside_beta, this->data.heaviside_threshold, this->data.heaviside_type);

      for (unsigned int q = 0; q < quadrature_formula.size(); ++q) {
        Tensor<2, dim> F_def_grad = Physics::Elasticity::Kinematics::F(heaviside_gamma * local_displacement_gradients[q]);
        E = _nl_mat->GetGreenLagrangeStrain(F_def_grad);
        S = _nl_mat->GetSecondPiolaStress(F_def_grad);
        sym_grad_u = symmetrize((1. - heaviside_gamma) * local_displacement_gradients[q]);
        cauchy_lin = _l_mat->GetCauchyStress(sym_grad_u);

        local_quadrature_points_history[q].F = F_def_grad;
        local_quadrature_points_history[q].E = E;
        local_quadrature_points_history[q].S = S;
        local_quadrature_points_history[q].sym_grad_u = sym_grad_u;
        local_quadrature_points_history[q].cauchy_lin = cauchy_lin;
        local_quadrature_points_history[q].strain_energy = 0.5*E*S + 0.5*sym_grad_u*cauchy_lin;
      }
    }
  }

  template<int dim>
  void ElasticityNonLin<dim>::_AssembleSpringSystem(){

    Vector<double> local_current_solution = _GetTotalSolution(_solution_delta);
    const FEValuesExtractors::Vector u_fe(0);

    const QGauss<dim - 1> face_quadrature(_fe.degree * 2 + 1);

    FEFaceValues<dim> fe_face_values(_fe, face_quadrature,
                                     update_values | update_quadrature_points | update_JxW_values);
    unsigned int dofs_per_cell = _fe.dofs_per_cell;
    unsigned int n_q_points = face_quadrature.size();

    std::vector<unsigned int> local_dof_indices(dofs_per_cell);
    FullMatrix<double> cell_matrix(dofs_per_cell, dofs_per_cell);
    Vector<double> cell_rhs(dofs_per_cell);

    std::vector<int> comp_mech_port_id = this->data.comp_mech_in_bnd_id;
    comp_mech_port_id.insert(comp_mech_port_id.end(), this->data.comp_mech_out_bnd_id.begin(), this->data.comp_mech_out_bnd_id.end());

    std::vector<int> comp_mech_port_comp = this->data.comp_mech_in_comp;
    comp_mech_port_comp.insert(comp_mech_port_comp.end(), this->data.comp_mech_out_comp.begin(), this->data.comp_mech_out_comp.end());

    std::vector<double> comp_mech_port_spring = this->data.comp_mech_in_spring;
    comp_mech_port_spring.insert(comp_mech_port_spring.end(), this->data.comp_mech_out_spring.begin(), this->data.comp_mech_out_spring.end());

    unsigned int port_id = 0;
    int port_comp = 0;
    double port_spring = 0.;

    //actual run to assemble rhs vector
    for (const auto &cell : this->_dof_handler.active_cell_iterators()) {
      // if cell belong to some other domain, do nothing
      if (!cell->is_locally_owned())
        continue;

      if(!cell->at_boundary())
        continue;

      cell_matrix = 0.0;
      cell_rhs = 0.0;

      for (unsigned int f = 0; f < GeometryInfo<dim>::faces_per_cell; ++f) {
        fe_face_values.reinit(cell, f);
        for (unsigned int id = 0; id < comp_mech_port_id.size(); ++id) {
          port_id = comp_mech_port_id[id];
          port_comp = comp_mech_port_comp[id];
          port_spring = comp_mech_port_spring[id];
          if (cell->face(f)->boundary_id() == port_id) {

            //n_q_points quadrature points
            std::vector<Tensor<1, dim> > solution_u(n_q_points);
            //Fill the previous vector using get_function_gradients
            fe_face_values[u_fe].get_function_values(local_current_solution, solution_u);

            for (unsigned int q_point = 0; q_point < n_q_points; ++q_point) {
              for (unsigned int i = 0; i < dofs_per_cell; ++i) {
                const int component_i = this->_fe.system_to_component_index(i).first;
                if (component_i != port_comp)
                  continue;
                double Ni = fe_face_values.shape_value(i, q_point);

                cell_rhs(i) -= port_spring * Ni * solution_u[q_point][component_i] * fe_face_values.JxW(q_point);

                for (unsigned int j = 0; j < dofs_per_cell; ++j) {
                  const int component_j = this->_fe.system_to_component_index(j).first;
                  if (component_j != port_comp)
                    continue;
                  double Nj = fe_face_values.shape_value(j, q_point);
                  cell_matrix(i,j) +=
                      port_spring *
                      Ni * Nj *
                      fe_face_values.JxW(q_point);
                }
              }
            }
          }
        }
      }

      cell->get_dof_indices(local_dof_indices);

      // we need to change this in order to allow for inhomogeneous dirichlet bc
      this->_constraints
          .distribute_local_to_global(cell_matrix, cell_rhs, local_dof_indices,this->_system_matrix,
                                      this->_system_rhs);
    }

    this->_system_matrix.compress(VectorOperation::add);
    this->_system_rhs.compress(VectorOperation::add);
  }

  template<int dim>
  void ElasticityNonLin<dim>::_AssembleSystem() {
    TimerOutput::Scope t(this->compute_timer, "ElasticityNonLin<dim>::_AssembleSystem");

    //Compute the current, total solution, i.e. starting value of
    //current load step and current solution_delta
    Vector<double> local_current_solution = _GetTotalSolution(_solution_delta);

    QGauss<dim> quadrature_formula(this->_fe.degree + 1);
    FEValues<dim> fe_values(this->_fe, quadrature_formula,
                            update_values | update_gradients | update_quadrature_points | update_JxW_values);

    const FEValuesExtractors::Vector u_fe(0);

    const unsigned int dofs_per_cell = this->_fe.dofs_per_cell;
    const unsigned int n_q_points = quadrature_formula.size();

    FullMatrix<double> cell_matrix(dofs_per_cell, dofs_per_cell);
    Vector<double> cell_rhs(dofs_per_cell);

    std::vector<types::global_dof_index> local_dof_indices(dofs_per_cell);

    double heaviside_gamma = 1.0;
    bool energy_interpolation = this->data.energy_interpolation;

    for (const auto &cell : this->_dof_handler.active_cell_iterators()) {
      // if cell belong to some other domain, do nothing
      if (!cell->is_locally_owned())
        continue;

      double physical_density = GetPhysicalDensity(this->pseudo_densities[cell->id()], this->data.initial_penalty);

      if(energy_interpolation)
        heaviside_gamma = SmoothedHeavisideProjection(physical_density, this->data.heaviside_beta, this->data.heaviside_threshold, this->data.heaviside_type);

      cell_matrix = 0.0;
      cell_rhs = 0.0;
      fe_values.reinit(cell);

      //Vector to store the gradients of the solution at
      //n_q_points quadrature points
      std::vector<Tensor<2, dim> > solution_grads_u(n_q_points);
      //Fill the previous vector using get_function_gradients
      fe_values[u_fe].get_function_gradients(local_current_solution, solution_grads_u);

      for (unsigned int q = 0; q < n_q_points; ++q) {
        // ------- ENERGY INTERPOLATION ---------------------------
        // The heaviside projection is employed at the kinematic level
        // Therefore, the scaling is applied to the gradient of the solution
        // This is equivalent to applying it directly to the solution
        // The scaling cannot be applied to F directly, because this would also scale the position X.
        Tensor<2, dim> F_def_grad = Physics::Elasticity::Kinematics::F(heaviside_gamma * solution_grads_u[q]);
        SymmetricTensor<2, dim> lin_strain_interpolated = symmetrize((1.0 - heaviside_gamma) * solution_grads_u[q]);
        // --------------------------------------------------------

        // Jacobian check
        double det_F = _nl_mat->GetDeterminantDefoGrad(F_def_grad);
        if (det_F <= 0)
          terminate_loadstep = 1;

        // Non lin quantities
        SymmetricTensor<2, dim> S_sec_pk_stress = _nl_mat->GetSecondPiolaStress(F_def_grad);
        SymmetricTensor<4, dim> L_elasticity_tensor = _nl_mat->GetLagrangianElasticityTensor(F_def_grad);

        // Lin quantities
        SymmetricTensor<2, dim> lin_cauchy_stress = _l_mat->GetCauchyStress(lin_strain_interpolated);
        SymmetricTensor<4, dim> C_elasticity_tensor = _l_mat->GetElasticityTensor();

        //The quadrature weight for the current quadrature point
        const double JxW = fe_values.JxW(q);

        for (unsigned int i = 0; i < dofs_per_cell; ++i) {
          // ---------- ENERGY INTERPOLATION ----------------
          // Apply Heaviside Gamma at this stage to the shape functions
          Tensor<2, dim> shape_gradient_wrt_ref_config_i = heaviside_gamma * fe_values[u_fe].gradient(i, q);
          SymmetricTensor<2, dim> sym_shape_gradient_lin_i = (1.0 - heaviside_gamma) * fe_values[u_fe].symmetric_gradient(i, q);

          // -----------------------------------------------
          SymmetricTensor<2, dim> sym_def_grad_shape_grad_wrt_ref_i = symmetrize(
              transpose(F_def_grad) * shape_gradient_wrt_ref_config_i);

          cell_rhs(i) -= sym_def_grad_shape_grad_wrt_ref_i * S_sec_pk_stress * JxW * physical_density;
          if(energy_interpolation)
            cell_rhs(i) -= sym_shape_gradient_lin_i * lin_cauchy_stress * JxW * physical_density;

          for (unsigned int j = 0; j < dofs_per_cell; ++j) {
            // Apply Heaviside Gamma at this stage to the shape functions
            Tensor<2, dim> shape_gradient_wrt_ref_config_j = heaviside_gamma * fe_values[u_fe].gradient(j, q);
            SymmetricTensor<2, dim> sym_shape_grad_wrt_ref_j_def_grad = symmetrize(
                transpose(shape_gradient_wrt_ref_config_j) * F_def_grad);

            SymmetricTensor<2, dim> sym_shape_gradient_lin_j = (1.0 - heaviside_gamma) * fe_values[u_fe].symmetric_gradient(j, q);

            cell_matrix(i, j) += ((symmetrize(transpose(shape_gradient_wrt_ref_config_i) *
                                              shape_gradient_wrt_ref_config_j) *
                                   S_sec_pk_stress) //geometrical contribution
                                  +
                                  (sym_def_grad_shape_grad_wrt_ref_i * L_elasticity_tensor // The material contribution:
                                   * sym_shape_grad_wrt_ref_j_def_grad))
                                 * JxW * physical_density;

            if(energy_interpolation)
              cell_matrix(i, j) +=
                  sym_shape_gradient_lin_i * C_elasticity_tensor * sym_shape_gradient_lin_j * JxW * physical_density;

          } // end of j loop
        } // end of i loop
      } // end of loop over quadrature points

      cell->get_dof_indices(local_dof_indices);

      this->_constraints
          .distribute_local_to_global(cell_matrix, cell_rhs, local_dof_indices,this->_system_matrix,
                                     this->_system_rhs);

    }// end of loop over cells

    this->_system_matrix.compress(VectorOperation::add);
    this->_system_rhs.compress(VectorOperation::add);

    if(std::find(this->data.responses.begin(), this->data.responses.end(), "compliant_mechanism_maxU") != this->data.responses.end())
      _AssembleSpringSystem();

  } // end of _AssembleSystem function


  template<int dim>
  Vector<double> ElasticityNonLin<dim>::_GetTotalSolution(const LA::MPI::Vector &solution_delta) const {
    LA::MPI::Vector solution_total(this->_solution);
    solution_total += solution_delta;
    Vector<double> local_solution_total(solution_total);
    return local_solution_total;
  }


  template<int dim>
  void ElasticityNonLin<dim>::_AssembleRhs() {
    TimerOutput::Scope t(this->compute_timer,
                         "ElasticityNonLin<dim>::_AssembleRhs");

    this->_external_force = 0.0;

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

    unsigned int neumann_id = 0;
    int neumann_comp = 0;

    // create a list of neumann_id with no repetition of neumann id.
    std::vector<int> unique_neumann_id = this->data.nbc_id;
    sort(unique_neumann_id.begin(), unique_neumann_id.end());
    unique_neumann_id.erase(std::unique(unique_neumann_id.begin(), unique_neumann_id.end()),
                            unique_neumann_id.end());

    {
      //actual run to assemble rhs vector
      for (const auto &cell : this->_dof_handler.active_cell_iterators()) {
        // if cell belong to some other domain, do nothing
        if (!cell->is_locally_owned())
          continue;
        cell_rhs = 0;

        if (cell->at_boundary()) {
          for (unsigned int f = 0; f < GeometryInfo<dim>::faces_per_cell; ++f) {
            fe_face_values.reinit(cell, f);
            for (unsigned int id = 0; id < this->data.nbc_id.size(); ++id) {
              neumann_id = this->data.nbc_id[id];
              neumann_comp = this->data.nbc_comp[id];
              if (cell->face(f)->boundary_id() == neumann_id) {
                for (unsigned int q_point = 0; q_point < n_q_points; ++q_point) {
                  double step_fraction = accum_load + curr_load;
                  double current_load = this->data.nbc_value[id] * step_fraction;
                  for (unsigned int i = 0; i < dofs_per_cell; ++i) {
                    const int component_i = this->_fe.system_to_component_index(i).first;
                    if (component_i == neumann_comp)
                      cell_rhs(i) +=
                          current_load * fe_face_values.shape_value(i, q_point) *
                          fe_face_values.JxW(q_point);
                  }
                }
              }
            }
          }
        }

        cell->get_dof_indices(local_dof_indices);

        FullMatrix<double> dummy_cell_matrix(dofs_per_cell, dofs_per_cell);
        dummy_cell_matrix = 0.0;

        // we need to change this in order to allow for inhomogeneous dirichlet bc
        //constraints.distribute_local_to_global(cell_rhs, local_dof_indices, system_rhs);
        this->_constraints
            .distribute_local_to_global(dummy_cell_matrix, cell_rhs, local_dof_indices,this->_system_matrix,
                                       this->_system_rhs);
        this->_constraints
            .distribute_local_to_global(dummy_cell_matrix, cell_rhs, local_dof_indices,this->_system_matrix,
                                        this->_external_force);
      }
      this->_system_matrix.compress(VectorOperation::add);
      this->_system_rhs.compress(VectorOperation::add);
      this->_external_force.compress(VectorOperation::add);

    }
  }

  template<int dim>
  double ElasticityNonLin<dim>::_GetErrorResidual() {
    TimerOutput::Scope t(this->compute_timer,
                         "ElasticityNonLin<dim>::_GetErrorResidual");

    for (unsigned int i = 0; i < this->_dof_handler.n_dofs(); ++i) {
      if (this->_system_rhs.in_local_range(i)) {
        if (!this->_constraints.is_constrained(i)) {
          _residual(i) =this->_system_rhs(i);
        }
      }
    }

    return _residual.l2_norm();
  }

  template<int dim>
  void ElasticityNonLin<dim>::_SolveNewtonUpdate(LA::MPI::Vector &newton_update) {

    /*reset the vector newton update*/
    newton_update = 0.0;

    LA::MPI::Vector completely_distributed_solution(this->_system_rhs);
    completely_distributed_solution = 0.0;
    this->_constraints.set_zero(completely_distributed_solution);

    this->_SolveLinearSystem(this->_system_matrix, completely_distributed_solution, this->_system_rhs);

    this->_constraints.distribute(completely_distributed_solution);

    newton_update = completely_distributed_solution;
  }

  template<int dim>
  void ElasticityNonLin<dim>::_SolveLoadStepNR() {

    /*A vector used for all the newton increments*/
    _newton_update = 0.0;
    error_NR.Reset();

    newton_iteration = 0;
    if (this->data.verbose)
      this->pcout <<"Load Step: " << load_step <<" | Residual: ";
    for (; newton_iteration < this->data.max_NR_iter; ++newton_iteration) {
      // Reset the tangent matrix and the rhs vector
      this->_system_matrix = 0.0;
      this->_system_rhs = 0.0;

      _SetupConstraints();
      _AssembleSystem();
      terminate_loadstep = Utilities::MPI::sum(terminate_loadstep, this->mpi_communicator);
      if(terminate_loadstep >= 1) {
        if (this->data.verbose)
          this->pcout << "Terminating the load step." << std::endl;
        return;
      }
      _AssembleRhs();

      if (newton_iteration == 0)
        error_NR.Initialize(_GetErrorResidual());

      double error_residual_norm = error_NR.GetNormalizedError(_GetErrorResidual());
      //if (this->data.verbose)
        this->pcout << error_residual_norm << " | \t ";

      /*Problem has to be solved at least once*/
      if (newton_iteration > 0 && error_residual_norm <= this->data.tol_residual_NR)
        break;

      _SolveNewtonUpdate(_newton_update);

      //ADD THE NEWTON INCREMENT TO THE LOAD STEP DELTA solution_delta
      _solution_delta += _newton_update;
    }
    if (this->data.verbose)
      this->pcout << std::endl;
  }

  template<int dim>
  void ElasticityNonLin<dim>::_Postprocess() {

    TimerOutput::Scope t(this->compute_timer, "ElasticityNonLin<dim>::_Postprocess");

    _UpdateQPointHistory();
    this->AssembleSmoothingMatrix();

    if (dim == 2) {
      for (unsigned int i = e_sym_grad_u_11; i <= e_sym_grad_u_22; ++i) {
        _AssembleSmoothingRhs(i);
        this->SolveSmoothingSystem();
        _UpdatePostprocessingData(i);
      }
      for (unsigned int i = e_cauchy_s_11; i <= e_cauchy_s_22; ++i) {
        _AssembleSmoothingRhs(i);
        this->SolveSmoothingSystem();
        _UpdatePostprocessingData(i);
      }
      for (unsigned int i = e_green_lagrange_E_11; i <= e_green_lagrange_E_22; ++i) {
        _AssembleSmoothingRhs(i);
        this->SolveSmoothingSystem();
        _UpdatePostprocessingData(i);
      }
      for (unsigned int i = e_sec_piola_kirchhoff_S_11; i <= e_sec_piola_kirchhoff_S_22; ++i) {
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
      for (unsigned int i = e_cauchy_s_11; i <= e_cauchy_s_33; ++i) {
        _AssembleSmoothingRhs(i);
        this->SolveSmoothingSystem();
        _UpdatePostprocessingData(i);
      }
      for (unsigned int i = e_green_lagrange_E_11; i <= e_green_lagrange_E_33; ++i) {
        _AssembleSmoothingRhs(i);
        this->SolveSmoothingSystem();
        _UpdatePostprocessingData(i);
      }
      for (unsigned int i = e_sec_piola_kirchhoff_S_11; i <= e_sec_piola_kirchhoff_S_33; ++i) {
        _AssembleSmoothingRhs(i);
        this->SolveSmoothingSystem();
        _UpdatePostprocessingData(i);
      }
    }

    unsigned int i = e_strain_energy;
    _AssembleSmoothingRhs(i);
    this->SolveSmoothingSystem();
    _UpdatePostprocessingData(i);

  }

  template<int dim>
  void ElasticityNonLin<dim>::_AssembleSmoothingRhs(unsigned int assembly_flag) {
    this->_smoothing_rhs = 0;

    QGauss<dim> quadrature_formula(this->_smoothing_fe.degree + 1);
    FEValues<dim> fe_values(this->_smoothing_fe, quadrature_formula,
                            update_values | update_quadrature_points | update_JxW_values);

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
          q_value = local_quadrature_points_history[q].sym_grad_u[0][0];
        else if (assembly_flag == e_sym_grad_u_12)
          q_value = local_quadrature_points_history[q].sym_grad_u[0][1];
        else if (assembly_flag == e_sym_grad_u_22)
          q_value = local_quadrature_points_history[q].sym_grad_u[1][1];
        else if (assembly_flag == e_sym_grad_u_13)
          q_value = local_quadrature_points_history[q].sym_grad_u[0][2];
        else if (assembly_flag == e_sym_grad_u_23)
          q_value = local_quadrature_points_history[q].sym_grad_u[1][2];
        else if (assembly_flag == e_sym_grad_u_33)
          q_value = local_quadrature_points_history[q].sym_grad_u[2][2];
        else if (assembly_flag == e_green_lagrange_E_11)
          q_value = local_quadrature_points_history[q].E[0][0];
        else if (assembly_flag == e_green_lagrange_E_12)
          q_value = local_quadrature_points_history[q].E[0][1];
        else if (assembly_flag == e_green_lagrange_E_22)
          q_value = local_quadrature_points_history[q].E[1][1];
        else if (assembly_flag == e_green_lagrange_E_13)
          q_value = local_quadrature_points_history[q].E[0][2];
        else if (assembly_flag == e_green_lagrange_E_23)
          q_value = local_quadrature_points_history[q].E[1][2];
        else if (assembly_flag == e_green_lagrange_E_33)
          q_value = local_quadrature_points_history[q].E[2][2];
        else if (assembly_flag == e_cauchy_s_11)
          q_value = local_quadrature_points_history[q].cauchy_lin[0][0];
        else if (assembly_flag == e_cauchy_s_12)
          q_value = local_quadrature_points_history[q].cauchy_lin[0][1];
        else if (assembly_flag == e_cauchy_s_22)
          q_value = local_quadrature_points_history[q].cauchy_lin[1][1];
        else if (assembly_flag == e_cauchy_s_13)
          q_value = local_quadrature_points_history[q].cauchy_lin[0][2];
        else if (assembly_flag == e_cauchy_s_23)
          q_value = local_quadrature_points_history[q].cauchy_lin[1][2];
        else if (assembly_flag == e_cauchy_s_33)
          q_value = local_quadrature_points_history[q].cauchy_lin[2][2];
        else if (assembly_flag == e_sec_piola_kirchhoff_S_11)
          q_value = local_quadrature_points_history[q].S[0][0];
        else if (assembly_flag == e_sec_piola_kirchhoff_S_12)
          q_value = local_quadrature_points_history[q].S[0][1];
        else if (assembly_flag == e_sec_piola_kirchhoff_S_22)
          q_value = local_quadrature_points_history[q].S[1][1];
        else if (assembly_flag == e_sec_piola_kirchhoff_S_13)
          q_value = local_quadrature_points_history[q].S[0][2];
        else if (assembly_flag == e_sec_piola_kirchhoff_S_23)
          q_value = local_quadrature_points_history[q].S[1][2];
        else if (assembly_flag == e_sec_piola_kirchhoff_S_33)
          q_value = local_quadrature_points_history[q].S[2][2];
        else if (assembly_flag == e_strain_energy)
          q_value = local_quadrature_points_history[q].strain_energy;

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
  void ElasticityNonLin<dim>::_UpdatePostprocessingData(unsigned int assembly_flag) {

    Vector<double> reduced_smoothing_solution(this->_smoothing_solution);
    std::vector<DataComponentInterpretation::DataComponentInterpretation>
        vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

    if (assembly_flag == e_sym_grad_u_11) {
      postprocessing_data.sym_grad_u11.reinit(this->_dof_handler.n_dofs());
      postprocessing_data.sym_grad_u11 = reduced_smoothing_solution;

      std::vector<std::string> vec_names(1, "eps_lin11");

      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_sym_grad_u_12) {
      postprocessing_data.sym_grad_u12.reinit(this->_dof_handler.n_dofs());
      postprocessing_data.sym_grad_u12 = reduced_smoothing_solution;

      std::vector<std::string> vec_names(1, "eps_lin12");
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_sym_grad_u_22) {
      postprocessing_data.sym_grad_u22.reinit(this->_dof_handler.n_dofs());
      postprocessing_data.sym_grad_u22 = reduced_smoothing_solution;

      std::vector<std::string> vec_names(1, "eps_lin22");
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_sym_grad_u_13) {
      postprocessing_data.sym_grad_u13.reinit(this->_dof_handler.n_dofs());
      postprocessing_data.sym_grad_u13 = reduced_smoothing_solution;

      std::vector<std::string> vec_names(1, "eps_lin13");
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_sym_grad_u_23) {
      postprocessing_data.sym_grad_u23.reinit(this->_dof_handler.n_dofs());
      postprocessing_data.sym_grad_u23 = reduced_smoothing_solution;

      std::vector<std::string> vec_names(1, "eps_lin23");
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_sym_grad_u_33) {
      postprocessing_data.sym_grad_u33.reinit(this->_dof_handler.n_dofs());
      postprocessing_data.sym_grad_u33 = reduced_smoothing_solution;

      std::vector<std::string> vec_names(1, "eps_lin33");
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_green_lagrange_E_11) {
        postprocessing_data.E11.reinit(this->_dof_handler.n_dofs());
        postprocessing_data.E11 = reduced_smoothing_solution;

        std::vector<std::string> vec_names(1, "E11");

        bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                         vec_data_component_interpretation,
                                                         &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_green_lagrange_E_12) {
      postprocessing_data.E12.reinit(this->_dof_handler.n_dofs());
      postprocessing_data.E12 = reduced_smoothing_solution;

      std::vector<std::string> vec_names(1, "E12");
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_green_lagrange_E_22) {
      postprocessing_data.E22.reinit(this->_dof_handler.n_dofs());
      postprocessing_data.E22 = reduced_smoothing_solution;

      std::vector<std::string> vec_names(1, "E22");
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_green_lagrange_E_13) {
      postprocessing_data.E13.reinit(this->_dof_handler.n_dofs());
      postprocessing_data.E13 = reduced_smoothing_solution;

      std::vector<std::string> vec_names(1, "E13");
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_green_lagrange_E_23) {
      postprocessing_data.E23.reinit(this->_dof_handler.n_dofs());
      postprocessing_data.E23 = reduced_smoothing_solution;

      std::vector<std::string> vec_names(1, "E23");
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_green_lagrange_E_33) {
      postprocessing_data.E33.reinit(this->_dof_handler.n_dofs());
      postprocessing_data.E33 = reduced_smoothing_solution;

      std::vector<std::string> vec_names(1, "E33");
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);


    } else if (assembly_flag == e_cauchy_s_11) {
    postprocessing_data.cauchy_s_lin11.reinit(this->_dof_handler.n_dofs());
    postprocessing_data.cauchy_s_lin11 = reduced_smoothing_solution;

    std::vector<std::string> vec_names(1, "cauchy_lin11");
    bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                     vec_data_component_interpretation,
                                                     &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_cauchy_s_12) {
      postprocessing_data.cauchy_s_lin12.reinit(this->_dof_handler.n_dofs());
      postprocessing_data.cauchy_s_lin12 = reduced_smoothing_solution;

      std::vector<std::string> vec_names(1, "cauchy_lin12");
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_cauchy_s_22) {
      postprocessing_data.cauchy_s_lin22.reinit(this->_dof_handler.n_dofs());
      postprocessing_data.cauchy_s_lin22 = reduced_smoothing_solution;

      std::vector<std::string> vec_names(1, "cauchy_lin22");
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_cauchy_s_13) {
      postprocessing_data.cauchy_s_lin13.reinit(this->_dof_handler.n_dofs());
      postprocessing_data.cauchy_s_lin13 = reduced_smoothing_solution;

      std::vector<std::string> vec_names(1, "cauchy_lin13");
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_cauchy_s_23) {
      postprocessing_data.cauchy_s_lin23.reinit(this->_dof_handler.n_dofs());
      postprocessing_data.cauchy_s_lin23 = reduced_smoothing_solution;

      std::vector<std::string> vec_names(1, "cauchy_lin23");
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_cauchy_s_33) {
      postprocessing_data.cauchy_s_lin33.reinit(this->_dof_handler.n_dofs());
      postprocessing_data.cauchy_s_lin33 = reduced_smoothing_solution;

      std::vector<std::string> vec_names(1, "cauchy_lin33");
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_sec_piola_kirchhoff_S_11) {
      postprocessing_data.S11.reinit(this->_dof_handler.n_dofs());
      postprocessing_data.S11 = reduced_smoothing_solution;

      std::vector<std::string> vec_names(1, "S11");
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_sec_piola_kirchhoff_S_12) {
      postprocessing_data.S12.reinit(this->_dof_handler.n_dofs());
      postprocessing_data.S12 = reduced_smoothing_solution;

      std::vector<std::string> vec_names(1, "S12");
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_sec_piola_kirchhoff_S_22) {
      postprocessing_data.S22.reinit(this->_dof_handler.n_dofs());
      postprocessing_data.S22 = reduced_smoothing_solution;

      std::vector<std::string> vec_names(1, "S22");
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_sec_piola_kirchhoff_S_13) {
      postprocessing_data.S13.reinit(this->_dof_handler.n_dofs());
      postprocessing_data.S13 = reduced_smoothing_solution;

      std::vector<std::string> vec_names(1, "S13");
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_sec_piola_kirchhoff_S_23) {
      postprocessing_data.S23.reinit(this->_dof_handler.n_dofs());
      postprocessing_data.S23 = reduced_smoothing_solution;

      std::vector<std::string> vec_names(1, "S23");
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_sec_piola_kirchhoff_S_33) {
      postprocessing_data.S33.reinit(this->_dof_handler.n_dofs());
      postprocessing_data.S33 = reduced_smoothing_solution;

      std::vector<std::string> vec_names(1, "S33");
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_strain_energy) {
      postprocessing_data.strain_energy.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.strain_energy = reduced_smoothing_solution;

      std::vector<std::string> vec_names(1, "strain_energy");
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    }
  }

  template<int dim>
  void ElasticityNonLin<dim>::Run(const unsigned int mode) {

    (void) mode;

    accum_load = 0.0;
    load_step = 0;
    curr_load = init_load;

    _SetupSystem();
    _OutputResults(load_step);
    ++load_step;

    while (true) {
    //for (; load_step <= this->data.number_load_steps; ++load_step) {
      this->pcout << "accumulated load : " << accum_load << "; current load: " << curr_load << std::endl;

      /*Always reset the increment vector - not to be mistaken with
      the newton update!!!*/
      _solution_delta = 0.0;

      /*Compute for the current load step the incremental solution using
      Newton-Rapshon*/
      _SolveLoadStepNR();

      // Load step control
      // If no convergence, restart the increment with smaller load
      if (newton_iteration >= this->data.max_NR_iter || terminate_loadstep >= 1) {
        curr_load *= 0.5;
        this->pcout << "No convergence in Newton iterations! Restarting the increment with load: " << curr_load << std::endl;
        terminate_loadstep = 0;
        continue;
      }
      // If converged, compute accumulated load
      accum_load += curr_load;

      // preparing for output.
      std::vector<std::string> rhs_names(dim, "rhs");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          rhs_data_component_interpretation(dim, DataComponentInterpretation::component_is_part_of_vector);
      bvp_output.template PushDataName<LA::MPI::Vector>(this->_system_rhs, rhs_names,
                                                        rhs_data_component_interpretation,
                                                        &this->_dof_handler);

      /*add the converged delta to the solution - not to be mistaken with
      the newton update!!!*/
      this->_solution += _solution_delta;

      // preparing for output.
      std::vector<std::string> sol_names(dim, "sol");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          sol_data_component_interpretation(dim, DataComponentInterpretation::component_is_part_of_vector);
      bvp_output.template PushDataName<LA::MPI::Vector>(this->_solution, sol_names,
                                                                      sol_data_component_interpretation,
                                                                      &this->_dof_handler);
      std::vector<std::string> res_names(dim, "res");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          res_data_component_interpretation(dim, DataComponentInterpretation::component_is_part_of_vector);
      bvp_output.template PushDataName<LA::MPI::Vector>(_residual, res_names,
                                                                      res_data_component_interpretation,
                                                                      &this->_dof_handler);

      _Postprocess();
      _OutputResults(load_step);
      ++load_step;

      if(accum_load >= 1.0)
        break;

      // If convergence is fast, try increasing the load
      if (newton_iteration <= 5)
        curr_load *= 2.;
      // Initial load for each nonlinear BVP is the load that guarantees convergence in the current opt iteration
      // But not the load that is used in the very last load step: 1.0 - accum_load, as this one might be much smaller
      init_load = curr_load;
      if(init_load > 1.)
        init_load = 1.;
      // Make sure the increment does not exceed the total force
      if (curr_load + accum_load > 1.)
        curr_load = 1. - accum_load;
    } // end loop over time steps

    ++opt_iteration;

    if (this->data.verbose)
      this->pcout << "Solved: ElasticityNonLin<dim> " << std::endl;

    this->pcout << "\n \n \t ElasticityNonLin max disp : " << this->_solution.linfty_norm() << std::endl;
  } // end of run


  template<int dim>
  void ElasticityNonLin<dim>::_OutputResults(const unsigned int cycle) {
    TimerOutput::Scope t(this->compute_timer,
                         "ElasticityNonLin<dim>::_OutputResults");

    bvp_output.WriteDataOutput(cycle);

  }

  template<int dim>
  Vector<double> ElasticityNonLin<dim>::GetPostprocessingData(unsigned int &data_flag){
    Vector<double> postprocessing_vector;
    if (data_flag == e_sym_grad_u_11) postprocessing_vector = postprocessing_data.sym_grad_u11;
    else if (data_flag == e_sym_grad_u_12) postprocessing_vector = postprocessing_data.sym_grad_u12;
    else if (data_flag == e_sym_grad_u_22) postprocessing_vector = postprocessing_data.sym_grad_u22;
    else if (data_flag == e_sym_grad_u_13) postprocessing_vector = postprocessing_data.sym_grad_u13;
    else if (data_flag == e_sym_grad_u_23) postprocessing_vector = postprocessing_data.sym_grad_u23;
    else if (data_flag == e_sym_grad_u_33) postprocessing_vector = postprocessing_data.sym_grad_u33;
    else if (data_flag == e_green_lagrange_E_11) postprocessing_vector = postprocessing_data.E11;
    else if (data_flag == e_green_lagrange_E_12) postprocessing_vector = postprocessing_data.E12;
    else if (data_flag == e_green_lagrange_E_22) postprocessing_vector = postprocessing_data.E22;
    else if (data_flag == e_green_lagrange_E_13) postprocessing_vector = postprocessing_data.E13;
    else if (data_flag == e_green_lagrange_E_23) postprocessing_vector = postprocessing_data.E23;
    else if (data_flag == e_green_lagrange_E_33) postprocessing_vector = postprocessing_data.E33;
    else if (data_flag == e_cauchy_s_11) postprocessing_vector = postprocessing_data.cauchy_s_lin11;
    else if (data_flag == e_cauchy_s_12) postprocessing_vector = postprocessing_data.cauchy_s_lin12;
    else if (data_flag == e_cauchy_s_22) postprocessing_vector = postprocessing_data.cauchy_s_lin22;
    else if (data_flag == e_cauchy_s_13) postprocessing_vector = postprocessing_data.cauchy_s_lin13;
    else if (data_flag == e_cauchy_s_23) postprocessing_vector = postprocessing_data.cauchy_s_lin23;
    else if (data_flag == e_cauchy_s_33) postprocessing_vector = postprocessing_data.cauchy_s_lin33;
    else if (data_flag == e_sec_piola_kirchhoff_S_11) postprocessing_vector = postprocessing_data.S11;
    else if (data_flag == e_sec_piola_kirchhoff_S_12) postprocessing_vector = postprocessing_data.S12;
    else if (data_flag == e_sec_piola_kirchhoff_S_22) postprocessing_vector = postprocessing_data.S22;
    else if (data_flag == e_sec_piola_kirchhoff_S_13) postprocessing_vector = postprocessing_data.S13;
    else if (data_flag == e_sec_piola_kirchhoff_S_23) postprocessing_vector = postprocessing_data.S23;
    else if (data_flag == e_sec_piola_kirchhoff_S_33) postprocessing_vector = postprocessing_data.S33;
    else if (data_flag == e_strain_energy) postprocessing_vector = postprocessing_data.strain_energy;
    else throw std::runtime_error( "Incorrect postprocessing data request.");
    return postprocessing_vector;

  }

} // end of StructuralOptimization namespace

template
class StructuralOptimization::ElasticityNonLin<2>;

template
class StructuralOptimization::ElasticityNonLin<3>;
