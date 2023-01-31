// C++ headers

// Deal.II headers

// Project headers
#include <ElastoPlasticLin.h>

namespace StructuralOptimization {

  template<int dim>
  ElastoPlasticLin<dim>::ElastoPlasticLin(Parameter &par_, Mesh<dim> &mesh_)
      :
      BVP_<dim>(par_, mesh_),
      _fe(FE_Q<dim>(par_.data.poly_degree), dim),
      _mat(par_.data),
      bvp_output(par_.data, par_.mpi_communicator, par_.compute_timer, "bvp-EP",  *mesh_.domain_parallel){

    if(par_.data.problem_type != "std" && !par_.data.output_bvp)
      bvp_output.SwitchOffOutput();

  }

  template<int dim>
  ElastoPlasticLin<dim>::~ElastoPlasticLin() {
    this->_dof_handler.clear();
    this->_smoothing_dof_handler.clear();
  }

  template<int dim>
  void ElastoPlasticLin<dim>::_SetupSystem() {
    TimerOutput::Scope t(this->compute_timer, "ElastoPlasticLin<dim>::_SetupSystem");

    this->_dof_handler.distribute_dofs(_fe);

    this->_locally_owned_dofs = this->_dof_handler.locally_owned_dofs();
    DoFTools::extract_locally_relevant_dofs(this->_dof_handler, this->_locally_relevant_dofs);

    this->_solution.reinit(this->_locally_owned_dofs,
                           this->_locally_relevant_dofs,
                           this->mpi_communicator);
    _solution_delta.reinit(this->_locally_owned_dofs,
                           this->_locally_relevant_dofs,
                           this->mpi_communicator);
    this->_system_rhs.reinit(this->_locally_owned_dofs, this->mpi_communicator);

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
    _UpdateQPointHistory();

  } // end of _SetupSystem() function

  template<int dim>
  void ElastoPlasticLin<dim>::_DirichletBC(){
    this->_constraints.clear();
    this->_constraints.reinit(this->_locally_relevant_dofs);
    DoFTools::make_hanging_node_constraints(this->_dof_handler, this->_constraints);

    double disp_dir = 1.0;
//    if(_cycle < (unsigned int)this->data.time_steps)
//      disp_dir = 1.0; // loading
//    else if(_cycle >= (unsigned int)this->data.time_steps && _cycle < 3.0*this->data.time_steps)
//      disp_dir = -1.0; // unloading
//    else
//      disp_dir = 1.0; // loading

    for (unsigned int i = 0; i < this->data.dbc_id.size(); ++i) {
      std::vector<bool> comp_vec(dim);
      comp_vec[this->data.dbc_comp[i]] = true;
      ComponentMask comp_mask(comp_vec);
      double disp = disp_dir * this->data.dbc_value[i]/this->data.time_steps;
      VectorTools::interpolate_boundary_values(this->_dof_handler,
                                               this->data.dbc_id[i],
                                               Functions::ConstantFunction<dim>(disp, dim),
                                               this->_constraints,
                                               comp_mask);
    } // loop over all the given dbc id

    this->_constraints.close();
  }

  template<int dim>
  void ElastoPlasticLin<dim>::_SetupQPointHistory() {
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
  void ElastoPlasticLin<dim>::_UpdateQPointHistory() {

    QGauss<dim> quadrature_formula(_fe.degree + 1);
    FEValues<dim> fe_values(_fe, quadrature_formula,
                            update_values | update_gradients | update_quadrature_points | update_JxW_values);

    std::vector<SymmetricTensor<2, dim>> local_displacement_gradients(quadrature_formula.size());

    const FEValuesExtractors::Vector u_fe(0);

    SymmetricTensor<4, dim> elasticity_tensor = _mat.GetElastoPlasticTangentModulus();

    for (auto &cell : this->_dof_handler.active_cell_iterators()) {
      if (!cell->is_locally_owned())
        continue;

      auto *local_quadrature_points_history = reinterpret_cast<QPointHistory *>(cell->user_pointer());

      for (unsigned int q = 0; q < quadrature_formula.size(); ++q) {
        local_quadrature_points_history[q].elasticity_tensor = elasticity_tensor;
        local_quadrature_points_history[q].sym_grad_U = 0.0;
        local_quadrature_points_history[q].plastic_strain = 0.0;
        local_quadrature_points_history[q].stress = 0.0;
        local_quadrature_points_history[q].alpha = 0.0;
        local_quadrature_points_history[q].residual_stress = 0.0;
        local_quadrature_points_history[q].yield = 0.0;
        local_quadrature_points_history[q].vm_stress = 0.0;
      }
    }
  }

  template<int dim>
  void ElastoPlasticLin<dim>::_AssembleSystem() {
    TimerOutput::Scope t(this->compute_timer, "ElastoPlasticLin<dim>::_AssembleSystem()");

    this->_system_matrix = 0.0;

    const QGauss<dim> quadrature_formula(_fe.degree + 1);
    FEValues<dim> fe_values(_fe, quadrature_formula,
                            update_values | update_gradients | update_quadrature_points | update_JxW_values);

    const FEValuesExtractors::Vector u_fe(0);

    const unsigned int dofs_per_cell = _fe.dofs_per_cell;
    const unsigned int n_q_points = quadrature_formula.size();

    FullMatrix<double> cell_matrix(dofs_per_cell, dofs_per_cell);
    std::vector<types::global_dof_index> local_dof_indices(dofs_per_cell);

    SymmetricTensor<4, dim> elasticity_tensor;

    for (const auto &cell : this->_dof_handler.active_cell_iterators()) {
      // if cell belong to some other domain, do nothing
      if (!cell->is_locally_owned())
        continue;

      auto *local_quadrature_points_history = reinterpret_cast<QPointHistory *>(cell->user_pointer());

      cell_matrix = 0.0;

      fe_values.reinit(cell);

      for (unsigned int q = 0; q < n_q_points; ++q) {
        elasticity_tensor = local_quadrature_points_history[q].elasticity_tensor;

        for (unsigned int i = 0; i < dofs_per_cell; ++i) {
          SymmetricTensor<2, dim> Grad_N_i = symmetrize(fe_values[u_fe].gradient(i, q));
          for (unsigned int j = 0; j < dofs_per_cell; ++j) {
            SymmetricTensor<2, dim> Grad_N_j = symmetrize(fe_values[u_fe].gradient(j, q));
            cell_matrix(i, j) += contract3(Grad_N_i, elasticity_tensor, Grad_N_j) * fe_values.JxW(q);
          } // end of j loop
        } // end of i loop
      } // end of loop over quadrature points

      cell->get_dof_indices(local_dof_indices);

      Vector<double> dummy_cell_rhs(dofs_per_cell);

      this->_constraints.distribute_local_to_global(cell_matrix, dummy_cell_rhs,
                                              local_dof_indices,
                                              this->_system_matrix, this->_system_rhs);

    }// end of loop over cells

    this->_system_matrix.compress(VectorOperation::add);

  } // end of _AssembleSystem function

  
  template<int dim>
  void ElastoPlasticLin<dim>::_AssembleRhs() {
    TimerOutput::Scope t(this->compute_timer,
                         "ElastoPlasticLin<dim>::_AssembleRhs");

    this->_system_rhs = 0.0;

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

    // create a map with neumann id vs load area
    std::map<int, double> neumann_id_area;
    for (auto id: unique_neumann_id)
      neumann_id_area[id] = 0.0;

    for (const auto& cell : this->_dof_handler.active_cell_iterators()) {
      // if cell belong to some other domain, do nothing
      if (!cell->is_locally_owned())
        continue;

      if (cell->at_boundary()) {
        for (unsigned int f = 0; f<GeometryInfo<dim>::faces_per_cell; ++f) {
          fe_face_values.reinit(cell, f);
          for (auto id: unique_neumann_id) {
            if (cell->face(f)->boundary_id()==(unsigned int) id) {
              for (unsigned int q_point = 0; q_point<n_q_points; ++q_point) {
                neumann_id_area[id] += fe_face_values.JxW(q_point);
              }
            }
          }
        }
      }
    }

    double load_dir = 1.0;
//    if(_cycle < this->data.time_steps)
//      load_dir = 1.0; // loading
//    else if(_cycle >= this->data.time_steps && _cycle < 3.0*this->data.time_steps)
//      load_dir = -1.0; // unloading
//    else
//      load_dir = 1.0; // loading



    // create a map with id vs load area
    std::map<int, double> total_neumann_id_area;
    for (auto id: unique_neumann_id) {
      total_neumann_id_area[id] = Utilities::MPI::sum(neumann_id_area[id], this->mpi_communicator);
    }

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
            double neuman_value = load_dir * this->data.nbc_value[id]/this->data.time_steps;
            if (cell->face(f)->boundary_id() == neumann_id) {
              for (unsigned int q_point = 0; q_point < n_q_points; ++q_point) {
                for (unsigned int i = 0; i < dofs_per_cell; ++i) {
                  const int component_i = this->_fe.system_to_component_index(i).first;
                  if (component_i == neumann_comp)
                    cell_rhs(i) +=
                        neuman_value * fe_face_values.shape_value(i, q_point) *
                        fe_face_values.JxW(q_point); // / total_neumann_id_area[neumann_id];
                }
              }
            }
          }
        }
      }

      cell->get_dof_indices(local_dof_indices);

//      FullMatrix<double> dummy_cell_matrix(dofs_per_cell, dofs_per_cell);

      // we need to change this in order to allow for inhomogeneous dirichlet bc
      //constraints.distribute_local_to_global(cell_rhs, local_dof_indices, system_rhs);
      this->_constraints.distribute_local_to_global(/* dummy_cell_matrix, */
                                                    cell_rhs,
                                              local_dof_indices,
                                              /* this->_system_matrix, */
                                              this->_system_rhs);
    }

   this->_system_rhs.compress(VectorOperation::add);

  }

  template<int dim>
  void ElastoPlasticLin<dim>::_SolveSystem() {

    TimerOutput::Scope t(this->compute_timer, "ElastoPlasticLin<dim>::_SolveSystem");

    LA::MPI::Vector completely_distributed_solution(this->_locally_owned_dofs,
                                                    this->mpi_communicator);

    this->_constraints.set_zero(completely_distributed_solution);

    this->_SolveLinearSystem(this->_system_matrix,
                             completely_distributed_solution,
                             this->_system_rhs);

    this->_constraints.distribute(completely_distributed_solution);

    _solution_delta = completely_distributed_solution;

    this->_solution += _solution_delta;

    std::vector<std::string> sol_names(dim, "sol"),
                             rhs_names(dim, "rhs"),
                             delta_sol_names(dim, "delta_sol");

    std::vector<DataComponentInterpretation::DataComponentInterpretation>
        data_component_interpretation(dim, DataComponentInterpretation::component_is_part_of_vector);

    bvp_output.template PushDataName<LA::MPI::Vector>(this->_system_rhs, rhs_names,
                                                      data_component_interpretation,
                                                                    &this->_dof_handler);
    bvp_output.template PushDataName<LA::MPI::Vector>(this->_solution, sol_names,
                                                      data_component_interpretation,
                                                                    &this->_dof_handler);
    bvp_output.template PushDataName<LA::MPI::Vector>(_solution_delta, delta_sol_names,
                                                      data_component_interpretation,
                                                      &this->_dof_handler);

  }

  template<int dim>
  void ElastoPlasticLin<dim>::_Postprocess() {

    TimerOutput::Scope t(this->compute_timer, "ElastoPlasticLin<dim>::_Postprocess");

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
    }
    if(true ){
      unsigned int i = e_von_mises_s;
      _AssembleSmoothingRhs(i);
      this->SolveSmoothingSystem();
      _UpdatePostprocessingData(i);
    }
    {
      unsigned int i = e_alpha;
      _AssembleSmoothingRhs(i);
      this->SolveSmoothingSystem();
      _UpdatePostprocessingData(i);
    }
    {
      unsigned int i = e_residual_stress;
      _AssembleSmoothingRhs(i);
      this->SolveSmoothingSystem();
      _UpdatePostprocessingData(i);
    }
    {
      unsigned int i = e_yield;
      _AssembleSmoothingRhs(i);
      this->SolveSmoothingSystem();
      _UpdatePostprocessingData(i);
    }

  }

  template<int dim>
  void ElastoPlasticLin<dim>::_AssembleSmoothingRhs(unsigned int assembly_flag) {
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
        else if (assembly_flag == e_cauchy_s_11)
          q_value = local_quadrature_points_history[q].stress[0][0];
        else if (assembly_flag == e_cauchy_s_12)
          q_value = local_quadrature_points_history[q].stress[0][1];
        else if (assembly_flag == e_cauchy_s_22)
          q_value = local_quadrature_points_history[q].stress[1][1];
        else if (assembly_flag == e_cauchy_s_13)
          q_value = local_quadrature_points_history[q].stress[0][2];
        else if (assembly_flag == e_cauchy_s_23)
          q_value = local_quadrature_points_history[q].stress[1][2];
        else if (assembly_flag == e_cauchy_s_33)
          q_value = local_quadrature_points_history[q].stress[2][2];
        else if (assembly_flag == e_alpha)
          q_value = local_quadrature_points_history[q].alpha;
        else if (assembly_flag == e_residual_stress)
          q_value = local_quadrature_points_history[q].residual_stress;
        else if (assembly_flag == e_yield)
          q_value = local_quadrature_points_history[q].yield;
        else if (assembly_flag == e_von_mises_s)
          q_value = local_quadrature_points_history[q].vm_stress;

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
  void ElastoPlasticLin<dim>::_RadialReturn(){

    QGauss<dim> quadrature_formula(_fe.degree + 1);
    FEValues<dim> fe_values(_fe, quadrature_formula,
                            update_values | update_gradients | update_quadrature_points | update_JxW_values);

    std::vector<SymmetricTensor<2, dim>> local_displacement_gradients(quadrature_formula.size());

    const FEValuesExtractors::Vector u_fe(0);

    SymmetricTensor<4, dim> elasticity_tensor;
    double max_yield = 0.0, max_dev_stress_norm = 0.0;
    for (auto &cell : this->_dof_handler.active_cell_iterators()) {
      if (!cell->is_locally_owned())
        continue;

      auto *local_quadrature_points_history = reinterpret_cast<QPointHistory *>(cell->user_pointer());

      fe_values.reinit(cell);
      fe_values[u_fe].get_function_symmetric_gradients(this->_solution, local_displacement_gradients);

      for (unsigned int q = 0; q < quadrature_formula.size(); ++q) {
        // // Computing trial values
        // From previous values
        SymmetricTensor<2, dim> plastic_strain_n = local_quadrature_points_history[q].plastic_strain;
        double alpha_n = local_quadrature_points_history[q].alpha;
        // strain
        SymmetricTensor<2, dim> strain = local_displacement_gradients[q];

        // stress
        SymmetricTensor<2, dim> stress_vol = _mat.GetVolumetricStress(strain);
        SymmetricTensor<2, dim> stress_dev_t = _mat.GetDeviatoricStressFromStrain(strain, plastic_strain_n);
        double residual_stresss = _mat.GetResidualStress(alpha_n);
        double yield_func = _mat.GetYieldFunction(stress_dev_t, residual_stresss);

        max_yield = std::max(max_yield, yield_func);
        max_dev_stress_norm = std::max(max_dev_stress_norm, stress_dev_t.norm());

        local_quadrature_points_history[q].sym_grad_U = strain;
        local_quadrature_points_history[q].yield = yield_func;

        if(yield_func <= 0.0){
          local_quadrature_points_history[q].elasticity_tensor = _mat.GetElastoPlasticTangentModulus();
          local_quadrature_points_history[q].plastic_strain = 0.0;
          local_quadrature_points_history[q].alpha = 0.0;
          local_quadrature_points_history[q].residual_stress = residual_stresss;
          local_quadrature_points_history[q].vm_stress = stress_dev_t.norm();
          SymmetricTensor<2, dim> stress = stress_vol + stress_dev_t;
          local_quadrature_points_history[q].stress = stress;
        } else {

          SymmetricTensor<2, dim> dir_stress_dev = stress_dev_t / stress_dev_t.norm();
          double delta_lambda = _mat.GetLagrangeLambda(yield_func);
          double alpha = alpha_n + delta_lambda * std::sqrt(2.0/3.0);
          local_quadrature_points_history[q].alpha = alpha;
          SymmetricTensor<2, dim> strain_plastic = plastic_strain_n + delta_lambda * dir_stress_dev;
          local_quadrature_points_history[q].plastic_strain = strain_plastic;
          SymmetricTensor<2, dim> stress_dev = _mat.GetDeviatoricStressCorrector(stress_dev_t, delta_lambda);
          SymmetricTensor<2, dim> stress = stress_vol + stress_dev;
          local_quadrature_points_history[q].residual_stress = _mat.GetResidualStress(alpha);
          local_quadrature_points_history[q].elasticity_tensor = _mat.GetElastoPlasticTangentModulus(stress_dev, delta_lambda);
          local_quadrature_points_history[q].vm_stress = stress_dev.norm();
          local_quadrature_points_history[q].stress = stress;
        }

      }
      // Compute trial values

    } // end of loop over cells

    this->pcout << "max_yield: " << max_yield << " | max_dev_stress_norm: " << max_dev_stress_norm << std::endl;
  }

  template<int dim>
  void ElastoPlasticLin<dim>::_UpdatePostprocessingData(unsigned int assembly_flag) {

    Vector<double> reduced_smoothing_solution(this->_smoothing_solution);
    std::vector<DataComponentInterpretation::DataComponentInterpretation>
        vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

    if (assembly_flag == e_sym_grad_u_11) {
      postprocessing_data.domain_strain11.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.domain_strain11 = reduced_smoothing_solution;

      std::vector<std::string> vec_names(1, "sym_grad_U_11");
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_sym_grad_u_12) {
      postprocessing_data.domain_strain12.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.domain_strain12 = reduced_smoothing_solution;

      std::vector<std::string> vec_names(1, "sym_grad_U_12");
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_sym_grad_u_22) {
      postprocessing_data.domain_strain22.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.domain_strain22 = reduced_smoothing_solution;

      std::vector<std::string> vec_names(1, "sym_grad_U_22");
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_sym_grad_u_13) {
      postprocessing_data.domain_strain13.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.domain_strain13 = reduced_smoothing_solution;

      std::vector<std::string> vec_names(1, "sym_grad_U_13");
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_sym_grad_u_23) {
      postprocessing_data.domain_strain23.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.domain_strain23 = reduced_smoothing_solution;

      std::vector<std::string> vec_names(1, "sym_grad_U_23");
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_sym_grad_u_33) {
      postprocessing_data.domain_strain33.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.domain_strain33 = reduced_smoothing_solution;

      std::vector<std::string> vec_names(1, "sym_grad_U_33");
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_cauchy_s_11) {
      postprocessing_data.domain_strain11.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.domain_strain11 = reduced_smoothing_solution;

      std::vector<std::string> vec_names(1, "sigma_11");
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_cauchy_s_12) {
      postprocessing_data.domain_strain12.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.domain_strain12 = reduced_smoothing_solution;

      std::vector<std::string> vec_names(1, "sigma_12");
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_cauchy_s_22) {
      postprocessing_data.domain_strain22.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.domain_strain22 = reduced_smoothing_solution;

      std::vector<std::string> vec_names(1, "sigma_22");
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_cauchy_s_13) {
      postprocessing_data.domain_strain13.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.domain_strain13 = reduced_smoothing_solution;

      std::vector<std::string> vec_names(1, "sigma_13");
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_cauchy_s_23) {
      postprocessing_data.domain_strain23.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.domain_strain23 = reduced_smoothing_solution;

      std::vector<std::string> vec_names(1, "sigma_23");
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_cauchy_s_33) {
      postprocessing_data.domain_strain33.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.domain_strain33 = reduced_smoothing_solution;

      std::vector<std::string> vec_names(1, "sigma_33");
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_alpha){
      postprocessing_data.domain_strain33.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.domain_strain33 = reduced_smoothing_solution;

      std::vector<std::string> vec_names(1, "alpha");
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_residual_stress){
      postprocessing_data.domain_strain33.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.domain_strain33 = reduced_smoothing_solution;

      std::vector<std::string> vec_names(1, "residual_stress");
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    }else if (assembly_flag == e_yield){
      postprocessing_data.domain_strain33.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.domain_strain33 = reduced_smoothing_solution;

      std::vector<std::string> vec_names(1, "yield_func");
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    }else if (assembly_flag == e_von_mises_s){
      postprocessing_data.domain_strain33.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.domain_strain33 = reduced_smoothing_solution;

      std::vector<std::string> vec_names(1, "vm_stress");
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    }
  }

  template<int dim>
  void ElastoPlasticLin<dim>::Run(const unsigned int mode) {

    (void) mode;

    _SetupSystem();

//    for(_cycle=0; _cycle<4.0*(unsigned int)this->data.time_steps; ++_cycle) {
    for(cycle=0; cycle<(unsigned int)this->data.time_steps; ++cycle) {
      this->pcout << "_cycle: " << cycle << " | this->data.time_steps: " << this->data.time_steps << std::endl;

      _AssembleRhs();

      _DirichletBC();
      _AssembleSystem();

      _SolveSystem();

      _RadialReturn();

      _Postprocess();

      _OutputResults(cycle);
    }

    if (this->data.verbose) {
      this->pcout << "Solved: ElastoPlasticLin<dim> " << std::endl;
      this->pcout << "\n \n \t ElastoPlasticLin max disp : " << this->_solution.linfty_norm() << std::endl;
    }
  } // end of run

  template<int dim>
  void ElastoPlasticLin<dim>::_OutputResults(const unsigned int cycle) {
    TimerOutput::Scope t(this->compute_timer,
                         "ElastoPlasticLin<dim>::_OutputResults");

    bvp_output.WriteDataOutput(cycle);

  }

  template<int dim>
  Vector<double> ElastoPlasticLin<dim>::GetPostprocessingData(unsigned int &data_flag){
    Vector<double> postprocessing_vector;
    if (data_flag == e_sym_grad_u_11) postprocessing_vector = postprocessing_data.domain_strain11;
    else if (data_flag == e_sym_grad_u_12) postprocessing_vector = postprocessing_data.domain_strain12;
    else if (data_flag == e_sym_grad_u_22) postprocessing_vector = postprocessing_data.domain_strain22;
    else if (data_flag == e_sym_grad_u_13) postprocessing_vector = postprocessing_data.domain_strain13;
    else if (data_flag == e_sym_grad_u_23) postprocessing_vector = postprocessing_data.domain_strain23;
    else if (data_flag == e_sym_grad_u_33) postprocessing_vector = postprocessing_data.domain_strain33;
    else throw std::runtime_error( "Incorrect postprocessing data request.");
    return postprocessing_vector;

  }

} // end of StructuralOptimization namespace

template
class StructuralOptimization::ElastoPlasticLin<2>;

template
class StructuralOptimization::ElastoPlasticLin<3>;
