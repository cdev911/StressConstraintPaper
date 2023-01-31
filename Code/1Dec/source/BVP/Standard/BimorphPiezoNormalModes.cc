// C++ headers

// Deal.II headers

// Project headers
#include <BimorphPiezoNormalModes.h>

namespace StructuralOptimization {

  class TrilinosInverse
  {
  public:
    TrilinosInverse(const TrilinosWrappers::SparseMatrix &A,
                    SolverControl &                  cn,
                    TrilinosWrappers::SolverDirect::AdditionalData additional_data)
        : solver(cn, additional_data)
        , matrix(A)
    { }

    void vmult(TrilinosWrappers::MPI::Vector &      dst,
               const TrilinosWrappers::MPI::Vector &src) const {
      solver.solve(matrix, dst, src);
    }

  private:
    mutable TrilinosWrappers::SolverDirect solver;
    const TrilinosWrappers::SparseMatrix &  matrix;
  };

  class PETScInverse
  {
  public:
    PETScInverse(const PETScWrappers::MPI::SparseMatrix &A,
                 SolverControl &                  cn,
                 const MPI_Comm &mpi_communicator)
        : solver(cn, mpi_communicator)
        , matrix(A)
    { solver.set_symmetric_mode(true); }

    void vmult(PETScWrappers::MPI::Vector &      dst,
               const PETScWrappers::MPI::Vector &src) const {
      solver.solve(matrix, dst, src);
    }

  private:
    mutable PETScWrappers::SparseDirectMUMPS solver;
    const PETScWrappers::MPI::SparseMatrix &  matrix;
  };

  template<int dim>
  BimorphPiezoNormalModes<dim>::BimorphPiezoNormalModes(Parameter &par_, Mesh<dim> &mesh_)
      : BimorphPiezo_<dim>(par_, mesh_),
        _n_modes(par_.data.n_modes),
        _r_evp_output(par_.data, par_.mpi_communicator, par_.compute_timer, "r-bpnm-std", *mesh_.domain),
        _a_evp_output(par_.data, par_.mpi_communicator, par_.compute_timer, "a-bpnm-std", *mesh_.domain){}

  template<int dim>
  BimorphPiezoNormalModes<dim>::~BimorphPiezoNormalModes() {
    this->_dof_handler.clear();
  }

  template<int dim>
  void BimorphPiezoNormalModes<dim>::Run(const unsigned int mode) {
    (void) mode;
    // ---------Short circuit-----------------
    _circuit_type = e_short_circuit;

    // Full setup
    this->_Setup();
    _AssembleStiffnessMass();
    _SolveSystem();
    _CheckMassOrthonormality();

    //-----------Open circuit-----------------
    _circuit_type = e_open_circuit;

    // Partial setup
    this->_SetupConstraints();
    this->_SetupSystem();
    _AssembleStiffnessMass();
    _SolveSystem();
    _CheckMassOrthonormality();
    _OutputResults();

  } // end of run

  template<int dim>
  void BimorphPiezoNormalModes<dim>::_SetupDoFs() {
    GridTools::partition_triangulation(this->n_mpi_processes, this->_tria_domain);
    this->_dof_handler.distribute_dofs(this->_fe_collection);

    std::vector<unsigned int> block_component(dim + 1, 0);
    block_component[dim] = 1;
    DoFRenumbering::component_wise(this->_dof_handler, block_component);
  }

  template<int dim>
  void BimorphPiezoNormalModes<dim>::_SetupSystem() {
    DynamicSparsityPattern dsp(this->_dof_handler.n_dofs());
    DoFTools::make_sparsity_pattern(this->_dof_handler, dsp, this->_constraints, false);

    const std::vector<IndexSet> locally_owned_dofs_per_proc = DoFTools::locally_owned_dofs_per_subdomain(
        this->_dof_handler);
    locally_owned_dofs.clear();
    locally_owned_dofs = locally_owned_dofs_per_proc[this->this_mpi_process];

    dsp.compress();

    // Initialize the matrices in current processor using the sparsity pattern
    _stiffness_matrix.reinit(locally_owned_dofs, locally_owned_dofs, dsp, this->mpi_communicator);
    _mass_matrix.reinit(locally_owned_dofs, locally_owned_dofs, dsp, this->mpi_communicator);

    if (_circuit_type == e_short_circuit) {
      _piezo_resonance_eigenvalues.resize(_n_modes);
      _resonance_arpack_eigenvalues.resize(_n_modes);

      _resonance_arpack_vectors.resize(_n_modes + 1);
      for (unsigned int i = 0; i < _resonance_arpack_vectors.size(); ++i)
        _resonance_arpack_vectors[i].reinit(locally_owned_dofs,
                                            this->mpi_communicator); // without ghost dofs

      _piezo_resonance_eigenvectors.resize(_n_modes);
      for (unsigned int i = 0; i < _piezo_resonance_eigenvectors.size(); ++i)
        _piezo_resonance_eigenvectors[i].reinit(locally_owned_dofs,
                                                this->mpi_communicator); // without ghost dofs
    }

    if (_circuit_type == e_open_circuit) {
      _piezo_antiresonance_eigenvalues.resize(_n_modes);
      _antiresonance_arpack_eigenvalues.resize(_n_modes);

      _antiresonance_arpack_vectors.resize(_n_modes + 1);
      for (unsigned int i = 0; i < _antiresonance_arpack_vectors.size(); ++i)
        _antiresonance_arpack_vectors[i].reinit(locally_owned_dofs,
                                                this->mpi_communicator); // without ghost dofs

      _piezo_antiresonance_eigenvectors.resize(_n_modes);
      for (unsigned int i = 0; i < _piezo_antiresonance_eigenvectors.size(); ++i)
        _piezo_antiresonance_eigenvectors[i].reinit(locally_owned_dofs,
                                                    this->mpi_communicator); // without ghost dofs
    }
  }

  template<int dim>
  void BimorphPiezoNormalModes<dim>::_SetupConstraints() {
    this->_constraints.clear();
    DoFTools::make_hanging_node_constraints(this->_dof_handler, this->_constraints);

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

    // Constrain upper electrode
    // In case of open-circuit, we do not ground this electrode.
    if(_circuit_type == e_open_circuit)
      for (unsigned int id = 1; id < this->_upper_electrode.size(); ++id) {
        this->_constraints.add_line(this->_upper_electrode[id]);
        this->_constraints.add_entry(this->_upper_electrode[id], this->_upper_electrode[0], 1);
      }

    // In case of short-circuit, we ground this electrode.
    else if (_circuit_type == e_short_circuit)
      for (unsigned int id = 0; id < this->_upper_electrode.size(); ++id) {
        this->_constraints.add_line(this->_upper_electrode[id]);
        this->_constraints.set_inhomogeneity(this->_upper_electrode[id], 0);
      }

    // Constrain inner electrodes
    for (unsigned int id = 1; id < this->_inner_electrodes.size(); ++id) {
      this->_constraints.add_line(this->_inner_electrodes[id]);
      this->_constraints.add_entry(this->_inner_electrodes[id], this->_inner_electrodes[0], 1);
    }

    // Ground electrode
    for (unsigned int id = 0; id < this->_lower_electrode.size(); ++id) {
      this->_constraints.add_line(this->_lower_electrode[id]);
      this->_constraints.set_inhomogeneity(this->_lower_electrode[id], 0);
    }

    this->_constraints.close();
  }

  template<int dim>
  void BimorphPiezoNormalModes<dim>::_AssembleStiffnessMass() {
    TimerOutput::Scope t(this->compute_timer, "BimorphPiezoNormalModes<dim>::_AssembleStiffnessMass");

    _stiffness_matrix = 0.0;
    _mass_matrix = 0.0;

    QGauss<dim> quadrature_formula_e(this->_fe_elast.degree + 1);
    QGauss<dim> quadrature_formula_p(this->_fe_piezo.degree + 1);

    hp::QCollection<dim> q_collection;

    q_collection.push_back(quadrature_formula_e); // elast
    q_collection.push_back(quadrature_formula_p); // piezo

    hp::FEValues<dim> hp_fe_values(this->_fe_collection, q_collection,
                                   update_values | update_gradients | update_quadrature_points | update_JxW_values);

    const FEValuesExtractors::Vector u_fe(0);
    const FEValuesExtractors::Scalar phi_fe(dim);

    unsigned int n_q_points;
    FullMatrix<double> cell_stiffness_matrix, cell_mass_matrix;
    std::vector<types::global_dof_index> local_dof_indices;

    SymmetricTensor<4, dim> elasticity_tensor_e = this->_mat_elast.GetElasticityTensorSym();
    SymmetricTensor<4, dim> elasticity_tensor_p = this->_mat_piezo.GetElasticityTensor();
    Tensor<3, dim> piezo_tensor = this->_mat_piezo.GetPiezoTensor();
    SymmetricTensor<2, dim> permittivity_tensor = this->_mat_piezo.GetPermitivityTensorStressCharge();
    double density_e = this->_mat_elast.GetDensity();
    double density_p = this->_mat_piezo.GetDensity();

    for (const auto &cell : this->_dof_handler.active_cell_iterators()) {
      // if cell belong to some other domain, do nothing
      if (cell->subdomain_id() != this->this_mpi_process)
        continue;

      hp_fe_values.reinit(cell);
      const FEValues<dim> &fe_values = hp_fe_values.get_present_fe_values();

      // Depending on the type of material, different number of dofs per cell is returned
      const unsigned int dofs_per_cell = cell->get_fe().dofs_per_cell;

      cell_stiffness_matrix.reinit(dofs_per_cell, dofs_per_cell);
      cell_mass_matrix.reinit(dofs_per_cell, dofs_per_cell);

      n_q_points = fe_values.n_quadrature_points;

      // Elastic material
      if (cell->active_fe_index() == 0) {

        for (unsigned int q = 0; q < n_q_points; ++q) {
          for (unsigned int i = 0; i < dofs_per_cell; ++i) {
            SymmetricTensor<2, dim> Grad_N_i = fe_values[u_fe].symmetric_gradient(i, q);
            Tensor<1, dim> N_i = fe_values[u_fe].value(i, q);
            for (unsigned int j = 0; j < dofs_per_cell; ++j) {
              SymmetricTensor<2, dim> Grad_N_j = fe_values[u_fe].symmetric_gradient(j, q);
              Tensor<1, dim> N_j = fe_values[u_fe].value(j, q);
              cell_stiffness_matrix(i, j) += Grad_N_i * elasticity_tensor_e * Grad_N_j * fe_values.JxW(q);
              cell_mass_matrix(i, j) += density_e * N_i * N_j *fe_values.JxW(q);
            } // end of loop over j
          } // end of loop over i
        } // End of loop over q

      } // End of elastic material

        // Piezoelectric material
      else if (cell->active_fe_index() == 1) {

        // The piezo layers are poled in opposite directions for series connection
        Tensor<3, dim> oriented_piezo_tensor = piezo_tensor;
        if (cell->material_id() == 1)
          oriented_piezo_tensor *= -1;

        for (unsigned int q = 0; q < n_q_points; ++q) {

          // K_uu Assembly
          for (unsigned int i = 0; i < dofs_per_cell; ++i) {
            const unsigned int i_group = this->_fe_piezo.system_to_base_index(i).first.first;

            // K_u_<x> assembly
            if (i_group == e_u_dof) {
              SymmetricTensor<2, dim> Grad_N_i = fe_values[u_fe].symmetric_gradient(i, q);
              Tensor<1, dim> N_i = fe_values[u_fe].value(i, q);
              for (unsigned int j = 0; j < dofs_per_cell; ++j) {
                const unsigned int j_group = this->_fe_piezo.system_to_base_index(j).first.first;

                // K_uu Assembly
                if (j_group == e_u_dof) {
                  SymmetricTensor<2, dim> Grad_N_j = fe_values[u_fe].symmetric_gradient(j, q);
                  Tensor<1, dim> N_j = fe_values[u_fe].value(j, q);
                  cell_stiffness_matrix(i, j) += Grad_N_i * elasticity_tensor_p * Grad_N_j * fe_values.JxW(q);
                  cell_mass_matrix(i, j) += density_p * N_i * N_j * fe_values.JxW(q);
                } // end of j_group condition

                  // K_u_phi Assembly
                else if (j_group == e_phi_dof) {
                  Tensor<1, dim> grad_N_j = fe_values[phi_fe].gradient(j, q);
                  cell_stiffness_matrix(i, j) += contract3(grad_N_j, oriented_piezo_tensor, Grad_N_i) * fe_values.JxW(q);
                } // end of j_group condition

              } // end of loop over j
            } // end of i_group if condition

              // K_phi_<x> assembly
            else if (i_group == e_phi_dof) {
              Tensor<1, dim> grad_N_i = fe_values[phi_fe].gradient(i, q);
              for (unsigned int j = 0; j < dofs_per_cell; ++j) {
                const unsigned int j_group = this->_fe_piezo.system_to_base_index(j).first.first;

                // K_phi_u assembly
                if (j_group == e_u_dof) {
                  Tensor<2, dim> Grad_N_j = fe_values[u_fe].gradient(j, q);
                  cell_stiffness_matrix(i, j) += contract3(grad_N_i, oriented_piezo_tensor, Grad_N_j) * fe_values.JxW(q);
                } // end of j_group condition

                  // K_phi_phi assembly
                else if (j_group == e_phi_dof) {
                  Tensor<1, dim> grad_N_j = fe_values[phi_fe].gradient(j, q);
                  cell_stiffness_matrix(i, j) -= grad_N_i * permittivity_tensor * grad_N_j * fe_values.JxW(q);
                } // end of j_group condition

              } // end of loop over j
            } // end of i_group if condition

          } // end of loop over i

        } // end of loop over quadrature points

      } // End of piezoelectric material

      local_dof_indices.resize(dofs_per_cell);
      cell->get_dof_indices(local_dof_indices);

      this->_constraints.distribute_local_to_global(cell_stiffness_matrix,
                                              local_dof_indices,
                                              _stiffness_matrix);
      this->_constraints.distribute_local_to_global(cell_mass_matrix,
                                                    local_dof_indices,
                                                    _mass_matrix);

    }// end of loop over cells
    _stiffness_matrix.compress(VectorOperation::add);
    _mass_matrix.compress(VectorOperation::add);
  }

  template<int dim>
  void BimorphPiezoNormalModes<dim>::_SolveSystem() {
    TimerOutput::Scope t(this->compute_timer, "BimorphPiezoNormalModes<dim>::_SolveSystem");

    if (this->data.eigensolver != "IRAM/IRLM") {
      throw std::runtime_error("SLEPc not supported in the standard discretization. Please use PArpack package.");
    }

    else if (this->data.eigensolver == "IRAM/IRLM") {
      std::vector<std::complex<double>> lambda(_n_modes);

      static ReductionControl inner_control_c(/*maxiter*/ this->_dof_handler.n_dofs(),
          /*tolerance (global)*/ 1.e-10,
          /*reduce (w.r.t. initial)*/ 1.e-10);

      SolverControl solver_control(this->_dof_handler.n_dofs(), 1e-10,
          /*log_history*/ false,
          /*log_results*/ false);

      const unsigned int num_arnoldi_vectors = 2 * _n_modes + 2;

      PArpackSolver<LA::MPI::Vector>::AdditionalData
          additional_data(num_arnoldi_vectors,
                          PArpackSolver<LA::MPI::Vector>::algebraically_largest,
                          true);

      PArpackSolver<LA::MPI::Vector> eigensolver (solver_control,
                                    this->mpi_communicator,
                                    additional_data);

      eigensolver.reinit(locally_owned_dofs);

      //eigensolver.set_shift(shift);

#ifdef USE_PETSC_LA
      PETScInverse inverse_direct(_stiffness_matrix, solver_control, this->mpi_communicator);
#else
      TrilinosWrappers::SolverDirect::AdditionalData additional_data_direct;
      additional_data_direct.solver_type = "Amesos_Mumps";
      TrilinosInverse inverse_direct(_stiffness_matrix, solver_control, additional_data_direct);
#endif

      if (_circuit_type == e_short_circuit) {
        eigensolver.solve(_stiffness_matrix,
                          _mass_matrix,
                          inverse_direct,
                          lambda,
                          _resonance_arpack_vectors,
                          _resonance_arpack_eigenvalues.size());

        for (unsigned int i = 0; i < _resonance_arpack_vectors.size(); i++)
          this->_constraints.distribute(_resonance_arpack_vectors[i]);

        if (this->this_mpi_process == 0) {
          for (unsigned int i = 0; i < lambda.size(); i++)
            _piezo_resonance_eigenvalues[i] = lambda[i].real();

          for (unsigned int i = 0; i < _piezo_resonance_eigenvalues.size(); ++i)
            std::cout << " Resonance eigenvalue " << i << " : " << _piezo_resonance_eigenvalues[i]
                      << std::endl;
        }
      }
      else if (_circuit_type == e_open_circuit) {
        eigensolver.solve(_stiffness_matrix,
                          _mass_matrix,
                          inverse_direct,
                          lambda,
                          _antiresonance_arpack_vectors,
                          _antiresonance_arpack_eigenvalues.size());

        for (unsigned int i = 0; i < _antiresonance_arpack_vectors.size(); i++)
          this->_constraints.distribute(_antiresonance_arpack_vectors[i]);

        if (this->this_mpi_process == 0) {
          for (unsigned int i = 0; i < lambda.size(); i++)
            _piezo_antiresonance_eigenvalues[i] = lambda[i].real();

          for (unsigned int i = 0; i < _piezo_antiresonance_eigenvalues.size(); ++i)
            std::cout << " Antiresonance eigenvalue " << i << " : " << _piezo_antiresonance_eigenvalues[i]
                      << std::endl;
        }
      }
    }
  }

  template<int dim>
  void BimorphPiezoNormalModes<dim>::_OutputResults() {
    TimerOutput::Scope t(this->compute_timer,
                         "NormalModes<dim>::_OutputResults");

    // Write the eigenvectors
    for (unsigned int i = 0; i < _n_modes; ++i) {

      std::ostringstream vec_file_stream;
      vec_file_stream << "eigvec_" << i;
      std::string vec_file_name = vec_file_stream.str();

      std::ostringstream sca_file_stream;
      sca_file_stream << "pot_" << i;
      std::string sca_file_name = sca_file_stream.str();

      std::vector<std::string> eigvec_names(dim, vec_file_name);
      eigvec_names.push_back(sca_file_name);

      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          sol_data_component_interpretation(dim, DataComponentInterpretation::component_is_part_of_vector);
      sol_data_component_interpretation.push_back(DataComponentInterpretation::component_is_scalar);

      _r_evp_output.template PushDataName<LA::MPI::Vector>(_resonance_arpack_vectors[i], eigvec_names,
                                                                    sol_data_component_interpretation,
                                                                    &this->_dof_handler);
      _a_evp_output.template PushDataName<LA::MPI::Vector>(_antiresonance_arpack_vectors[i], eigvec_names,
                                                                      sol_data_component_interpretation,
                                                                      &this->_dof_handler);
    }

    _r_evp_output.WriteDataOutput();
    _a_evp_output.WriteDataOutput();
  }

  template<int dim>
  void BimorphPiezoNormalModes<dim>::_InitializeEigenvectors() {
    TimerOutput::Scope t(this->compute_timer, "BimorphPiezoNormalModes<dim>::_InitializeEigenvectors");

  }

  template<int dim>
  void BimorphPiezoNormalModes<dim>::_CheckMassOrthonormality() {
    TimerOutput::Scope t(this->compute_timer, "BimorphPiezoNormalModes<dim>::_CheckMassOrthonormality");
/*
    if(_circuit_type == e_short_circuit) {
      LA::MPI::Vector r_Ax(_resonance_arpack_vectors[0]), r_Bx(_resonance_arpack_vectors[0]);
      for (unsigned int i = 0; i < _resonance_arpack_vectors.size()-1; ++i) {
        _mass_matrix.vmult(r_Bx, _resonance_arpack_vectors[i]);

        for (unsigned int j = 0; j < _resonance_arpack_vectors.size()-1; j++) Assert(
            std::abs(_resonance_arpack_vectors[j] * r_Bx - (i == j)) < 1e-4,
            ExcMessage(
                "Resonance eigenvectors " + Utilities::int_to_string(i) +
                " and " + Utilities::int_to_string(j) +
                " are not orthonormal!"));
      }
    }

    if(_circuit_type == e_open_circuit) {
      LA::MPI::Vector a_Ax(_antiresonance_arpack_vectors[0]), a_Bx(_antiresonance_arpack_vectors[0]);
      for (unsigned int i = 0; i < _antiresonance_arpack_vectors.size()-1; ++i) {
        _mass_matrix.vmult(a_Bx, _antiresonance_arpack_vectors[i]);

        for (unsigned int j = 0; j < _antiresonance_arpack_vectors.size()-1; j++) Assert(
            std::abs(_antiresonance_arpack_vectors[j] * a_Bx - (i == j)) < 1e-4,
            ExcMessage(
                "Antiresonance eigenvectors " + Utilities::int_to_string(i) +
                " and " + Utilities::int_to_string(j) +
                " are not orthonormal!"));
      }
    }*/
  }

} // end of StructuralOptimization namespace

template
class StructuralOptimization::BimorphPiezoNormalModes<2>;

template
class StructuralOptimization::BimorphPiezoNormalModes<3>;

