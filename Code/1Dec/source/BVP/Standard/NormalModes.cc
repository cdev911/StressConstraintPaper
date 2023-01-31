// C++ headers

// Deal.II headers

// Project headers
#include <NormalModes.h>

class PreconditionJacobi;
namespace StructuralOptimization {

  template<int dim>
  NormalModes<dim>::NormalModes(Parameter &par_, Mesh<dim> &mesh_)
      :
      BVP_<dim>(par_, mesh_),
      //_tria_domain(tria_domain_),
      _fe(FE_Q<dim>(par_.data.poly_degree), dim),
      _dof_handler(*mesh_.domain),
      _n_modes(par_.data.n_modes),
      _mat(par_.data),
      _bvp_output(par_.data, par_.mpi_communicator, par_.compute_timer, "bvp", *mesh_.domain) {

  }

  template<int dim>
  NormalModes<dim>::~NormalModes() {
    _dof_handler.clear();
  }

  template<int dim>
  void NormalModes<dim>::Run(const unsigned int mode) {
    (void) mode;
    _SetupSystem();
    _AssembleStiffnessMass();
    _CheckSpuriousEigenvalues();
    _InitializeEigenvectors();
    _Solve();
    _OutputResults();
    _CheckMassOrthonormality();
  } // end of run

  template<int dim>
  void NormalModes<dim>::_SetupSystem() {
    TimerOutput::Scope t(this->compute_timer, "NormalModes<dim>::_SetupSystem");

    // Partition the mesh
    GridTools::partition_triangulation(this->n_mpi_processes, this->_tria_domain);

    // Distribute dofs in the handler and renumber subdomainwise
    _dof_handler.distribute_dofs(_fe);
    DoFRenumbering::subdomain_wise(_dof_handler);

    // Extract locally owned dofs for current processor
    std::vector<dealii::IndexSet> locally_owned_dofs_per_processor =
        DoFTools::locally_owned_dofs_per_subdomain(_dof_handler);
    IndexSet locally_owned_dofs = locally_owned_dofs_per_processor[this->this_mpi_process];

    // Setup constraints
    _SetupConstraints();

    // Setup sparsity pattern
    DynamicSparsityPattern dsp(_dof_handler.n_dofs(), _dof_handler.n_dofs());
    DoFTools::make_sparsity_pattern(_dof_handler,
                                    dsp,
                                    _constraints,
                                    false);

    // Initialize the matrices in current processor using the sparsity pattern
    _stiffness_matrix.reinit(locally_owned_dofs, locally_owned_dofs, dsp, this->mpi_communicator);
    _mass_matrix.reinit(locally_owned_dofs, locally_owned_dofs, dsp, this->mpi_communicator);

  } // end of _SetupSystem() function


  template<int dim>
  void NormalModes<dim>::_SetupConstraints() {
    if (this->data.dbc_comp.size() == 0)
      return;

    Assert((*std::max_element(this->data.dbc_comp.begin(), this->data.dbc_comp.end()) < dim),
           ExcMessage(
               "dbc_comp for normal modes problem should be less than dim < dim. Check the dbc_comp vector. "));

    _constraints.clear();
    dealii::DoFTools::make_hanging_node_constraints(_dof_handler, _constraints);
    for (unsigned int i = 0; i < this->data.dbc_id.size(); ++i) {
      std::vector<bool> comp_vec(dim);
      comp_vec[this->data.dbc_comp[i]] = true;
      ComponentMask comp_mask(comp_vec);
      VectorTools::interpolate_boundary_values(_dof_handler,
                                               this->data.dbc_id[i],
                                               Functions::ConstantFunction<dim>(this->data.dbc_value[i], dim),
                                               _constraints,
                                               comp_mask);
    } // loop over all the given dbc id
    _constraints.close();
  }

  template<int dim>
  void NormalModes<dim>::_AssembleStiffnessMass() {
    TimerOutput::Scope t(this->compute_timer, "NormalModes<dim>::_AssembleSystem");

    // ready for assembly
    _stiffness_matrix = 0;
    _mass_matrix = 0;

    dealii::QGauss<dim> quadrature_formula(this->_fe.degree + 1);
    dealii::FEValues<dim> fe_values(_fe,
                                    quadrature_formula,
                                    update_values |
                                    update_gradients |
                                    update_quadrature_points |
                                    update_JxW_values);

    const FEValuesExtractors::Vector u_fe(0);

    const unsigned int dofs_per_cell = _fe.dofs_per_cell;
    const unsigned int n_q_points = quadrature_formula.size();

    dealii::FullMatrix<double> cell_stiffness_matrix(dofs_per_cell, dofs_per_cell);
    dealii::FullMatrix<double> cell_mass_matrix(dofs_per_cell, dofs_per_cell);

    std::vector<dealii::types::global_dof_index> local_dof_indices(dofs_per_cell);

    Tensor<4, dim> elasticity_tensor = _mat.GetElasticityTensor();
    double density = _mat.GetDensity();

    for (const auto &cell : this->_dof_handler.active_cell_iterators())
      if (cell->subdomain_id() == this->this_mpi_process) {
        fe_values.reinit(cell);
        cell_stiffness_matrix = 0;
        cell_mass_matrix = 0;

        for (unsigned int q = 0; q < n_q_points; ++q)
          for (unsigned int i = 0; i < dofs_per_cell; ++i) {
            Tensor<2, dim> Grad_N_i = fe_values[u_fe].gradient(i, q);
            Tensor<1, dim> N_i = fe_values[u_fe].value(i, q);

            for (unsigned int j = 0; j < dofs_per_cell; ++j) {
              Tensor<2, dim> Grad_N_j = fe_values[u_fe].gradient(j, q);
              Tensor<1, dim> N_j = fe_values[u_fe].value(j, q);

              cell_stiffness_matrix(i, j) +=
                  contract3(Grad_N_i, elasticity_tensor, Grad_N_j) * fe_values.JxW(q);
              cell_mass_matrix(i, j) += density * N_i * N_j * fe_values.JxW(q);
            } // end of j loop
          } // end of i loop

        cell->get_dof_indices(local_dof_indices);

        _constraints.distribute_local_to_global(cell_stiffness_matrix,
                                                local_dof_indices,
                                                _stiffness_matrix);
        _constraints.distribute_local_to_global(cell_mass_matrix,
                                                local_dof_indices,
                                                _mass_matrix);
      }

    _stiffness_matrix.compress(VectorOperation::add);
    _mass_matrix.compress(VectorOperation::add);

  } // end of _AssembleSystem function


  template<int dim>
  void NormalModes<dim>::_Solve() {
    TimerOutput::Scope t(this->compute_timer, "NormalModes<dim>::_SolveSystem");

    // Define the eigensolver
    dealii::SolverControl eigensolver_control(this->data.eps_iter_limit,
                                              this->data.eps_tol, false, false);
    std::unique_ptr<SLEPcWrappers::SolverBase> eigensolver;

    if (this->data.eigensolver == "KrylovSchur") {
      eigensolver = std::make_unique<SLEPcWrappers::SolverKrylovSchur>(eigensolver_control, this->mpi_communicator);
    } else if (this->data.eigensolver == "GeneralizedDavidson") {
      eigensolver = std::make_unique<SLEPcWrappers::SolverGeneralizedDavidson>(eigensolver_control,
                                                                               this->mpi_communicator);
    } else if (this->data.eigensolver == "JacobiDavidson") {
      eigensolver = std::make_unique<SLEPcWrappers::SolverJacobiDavidson>(eigensolver_control, this->mpi_communicator);
    } else if (this->data.eigensolver == "Lanczos") {
      eigensolver = std::make_unique<SLEPcWrappers::SolverLanczos>(eigensolver_control, this->mpi_communicator);
    } else {
      AssertThrow(false, ExcMessage("not supported eigensolver"));
      // Make compiler happy and not complaining about noninitialized variables
      eigensolver = std::make_unique<SLEPcWrappers::SolverKrylovSchur>(eigensolver_control, this->mpi_communicator);
    }

    // Spectral transformation
    if (this->data.spectral_transformation != "None") {
      PETScWrappers::set_option_value("-st_type", this->data.spectral_transformation);
      if (this->data.spectral_transformation == "sinvert" || this->data.spectral_transformation == "shift")
        if (this->data.shift_parameter != "0")
          PETScWrappers::set_option_value("-st_shift", this->data.shift_parameter);
    }
    // KSP linear solver for the spectral transformation
    PETScWrappers::set_option_value("-st_ksp_type", this->data.ksp_type);

    // Preconditioner for the spectral transformation
    PETScWrappers::set_option_value("-st_pc_type", this->data.preconditioner);

    // No spectral transformations for Generalized Davidson and Jacobi Davidson
    if (this->data.eigensolver == "GeneralizedDavidson" || this->data.eigensolver == "JacobiDavidson")
      PETScWrappers::set_option_value("-st_type", "precond");

    // The Generalized Davidson solver is preconditioned, therefore we do not set a linear solver
    if (this->data.eigensolver == "GeneralizedDavidson")
      PETScWrappers::set_option_value("-st_ksp_type", "preonly");

    // Options for the KSP linear solver
    PETScWrappers::set_option_value("-st_ksp_max_it", this->data.ksp_max_it);
    PETScWrappers::set_option_value("-st_ksp_tol", this->data.ksp_tol);

    // Set the initial vector. This is optional, if not done the initial vector is set to random values
    if (this->data.initial_space)
      eigensolver->set_initial_space(_eigenvectors);

    // EPS_TARGET_MAGNITUDE used together with a spectral transformation
    eigensolver->set_which_eigenpairs(EPS_TARGET_MAGNITUDE);

    // Generalized Hermitian Eigenvalue Problem
    eigensolver->set_problem_type(EPS_GHEP);

    eigensolver->solve(_stiffness_matrix,
                       _mass_matrix,
                       _eigenvalues,
                       _eigenvectors,
                       _n_modes);

    if (this->this_mpi_process == 0) {
      std::cout << "N of iterations eigensolver: " << eigensolver_control.last_step() << std::endl;
      //std::cout << "N of iterations linear solver: " << linear_solver_control.last_step() << std::endl;
    }
  }

  template<int dim>
  void NormalModes<dim>::_OutputResults() {
    TimerOutput::Scope t(this->compute_timer,
                         "NormalModes<dim>::_OutputResults");

    if (this->this_mpi_process == 0)
      for (unsigned int i = 0; i < _eigenvalues.size(); ++i)
        std::cout << "      Eigenvalue " << i << " : " << _eigenvalues[i]
                  << std::endl;

    // Write the eigenvectors
    for (unsigned int i = 0; i < _eigenvectors.size(); ++i) {

      std::ostringstream vec_file_stream;
      vec_file_stream << "eigvec_" << i;
      std::string vec_file_name = vec_file_stream.str();

      std::vector<std::string> eigvec_names(dim, vec_file_name);
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          sol_data_component_interpretation(dim, DataComponentInterpretation::component_is_part_of_vector);

      _bvp_output.template PushDataName<PETScWrappers::MPI::Vector>(_eigenvectors[i], eigvec_names,
                                                                    sol_data_component_interpretation,
                                                                    &_dof_handler);
    }

    _bvp_output.WriteDataOutput();
  }

  template<int dim>
  void NormalModes<dim>::_CheckSpuriousEigenvalues() {
    TimerOutput::Scope t(this->compute_timer, "NormalModes<dim>::_CheckSpuriousEigenvalues");

    // Before leaving the function, we calculate spurious eigenvalues, introduced to the system
    // by zero Dirichlet constraints. As discussed in the introduction, the use of Dirichlet
    // boundary conditions coupled with the fact that the degrees of freedom located at the
    // boundary of the domain remain part of the linear system we solve, introduces a number
    // of spurious eigenvalues. Below, we output the interval within which they all lie to
    // ensure that we can ignore them should they show up in our computations.
    std::vector<IndexSet> locally_owned_dofs_per_processor =
        DoFTools::locally_owned_dofs_per_subdomain(_dof_handler);
    IndexSet locally_owned_dofs = locally_owned_dofs_per_processor[this->this_mpi_process];

    double min_spurious_eigenvalue = std::numeric_limits<double>::max(),
        max_spurious_eigenvalue = -std::numeric_limits<double>::max();

    bool has_constraints = false;
    double id;
    for (unsigned int i = 0; i < locally_owned_dofs.n_elements(); ++i) {
      id = locally_owned_dofs.nth_index_in_set(i);

      if (_constraints.is_constrained(id)) {
        has_constraints = true;
        const double ev = _stiffness_matrix(id, id) / _mass_matrix(id, id);
        min_spurious_eigenvalue = std::min(min_spurious_eigenvalue, ev);
        max_spurious_eigenvalue = std::max(max_spurious_eigenvalue, ev);
      }
    }
    if (has_constraints)
      std::cout << "   Spurious eigenvalues are all in the interval "
                << "[" << min_spurious_eigenvalue << ","
                << max_spurious_eigenvalue << "]" << std::endl;
  }

  template<int dim>
  void NormalModes<dim>::_InitializeEigenvectors() {
    TimerOutput::Scope t(this->compute_timer, "NormalModes<dim>::_InitializeEigenvectors");

    std::vector<IndexSet> locally_owned_dofs_per_processor =
        DoFTools::locally_owned_dofs_per_subdomain(_dof_handler);
    IndexSet locally_owned_dofs = locally_owned_dofs_per_processor[this->this_mpi_process];


    Vector<double> diag_ratio(locally_owned_dofs.n_elements());
    for (unsigned int i = 0; i < locally_owned_dofs.n_elements(); ++i) {
      double id = locally_owned_dofs.nth_index_in_set(i);
      diag_ratio[i] = _stiffness_matrix(id, id) / _mass_matrix(id, id);
    }

    std::vector<std::pair<unsigned int, double>> min_values(_n_modes,
                                                            std::pair<unsigned int, double>(0,
                                                                                            std::numeric_limits<double>::max()));
    for (unsigned int i = 0; i < locally_owned_dofs.n_elements(); ++i) {
      for (unsigned int j = 1; j <= _n_modes; ++j) {
        if (diag_ratio[i] < min_values[_n_modes - j].second) {
          if (j == 1) {
            min_values[_n_modes - j].first = i;
            min_values[_n_modes - j].second = diag_ratio[i];
          } else {
            min_values[_n_modes - j + 1].first = min_values[_n_modes - j].first;
            min_values[_n_modes - j + 1].second = min_values[_n_modes - j].second;
            min_values[_n_modes - j].first = i;
            min_values[_n_modes - j].second = diag_ratio[i];
          }
        } else
          continue;
      }
    }

    _eigenvectors.resize(_n_modes);
    for (unsigned int i = 0; i < _n_modes; ++i) {
      _eigenvectors[i].reinit(locally_owned_dofs,
                              this->mpi_communicator); // without ghost

      for (unsigned int j = 0; j < locally_owned_dofs.n_elements(); ++j) {
        double id = locally_owned_dofs.nth_index_in_set(j);
        if (i == 0)
          _eigenvectors[i][id] = _mass_matrix(id, id);
        else {
          if (j == min_values[i - 1].first)
            _eigenvectors[i][id] = min_values[i - 1].second;
          else
            _eigenvectors[i][id] = 0.0;
        }
      }
      _eigenvectors[i].compress(dealii::VectorOperation::insert);
    }
    _eigenvalues.resize(_n_modes);
  }

  template<int dim>
  void NormalModes<dim>::_CheckMassOrthonormality() {
    TimerOutput::Scope t(this->compute_timer, "NormalModes<dim>::_CheckMassOrthonormality");

    PETScWrappers::MPI::Vector Ax(_eigenvectors[0]), Bx(_eigenvectors[0]);
    for (unsigned int i = 0; i < _eigenvectors.size(); ++i) {
      _mass_matrix.vmult(Bx, _eigenvectors[i]);

      for (unsigned int j = 0; j < _eigenvectors.size(); j++) Assert(std::abs(_eigenvectors[j] * Bx - (i == j)) < 1e-4,
                                                                     ExcMessage(
                                                                         "Eigenvectors " + Utilities::int_to_string(i) +
                                                                         " and " + Utilities::int_to_string(j) +
                                                                         " are not orthonormal!"));


      _stiffness_matrix.vmult(Ax, _eigenvectors[i]);
      Ax.add(-1.0 * _eigenvalues[i], Bx);
      Assert(Ax.l2_norm() < 1e-4,
             ExcMessage(Utilities::to_string(Ax.l2_norm())));
    }
  }


} // End of StructuralOptimization namespace

template
class StructuralOptimization::NormalModes<2>;

template
class StructuralOptimization::NormalModes<3>;