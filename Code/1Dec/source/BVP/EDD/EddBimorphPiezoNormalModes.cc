// C++ headers

// Deal.II headers
#include <deal.II/lac/linear_operator.h>

// Project headers
#include <EddBimorphPiezoNormalModes.h>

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
  EddBimorphPiezoNormalModes<dim>::EddBimorphPiezoNormalModes(Parameter &par_, Mesh<dim> &mesh_)
      :
      EddBimorphPiezo_<dim>(par_, mesh_),
      mpi_communicator(par_.mpi_communicator),
      n_mpi_processes(par_.n_mpi_processes),
      this_mpi_process(par_.this_mpi_process),
      pcout(par_.pcout),
      compute_timer(par_.compute_timer),
      r_evp_output(par_.data, par_.mpi_communicator, par_.compute_timer, "edd-R-BPNM", *mesh_.base),
      a_evp_output(par_.data, par_.mpi_communicator, par_.compute_timer, "edd-A-BPNM", *mesh_.base) {
    if ( par_.data.problem_type != "edd" ) {
      r_evp_output.SwitchOffOutput();
      a_evp_output.SwitchOffOutput();
    }
  }

  template<int dim>
  EddBimorphPiezoNormalModes<dim>::~EddBimorphPiezoNormalModes() {
    this->_dof_handler_base.clear();
    this->_dof_handler_shape.clear();
  }

  template<int dim>
  void EddBimorphPiezoNormalModes<dim>::Run() {

    // ---------Short circuit-----------------
    _circuit_type = e_short_circuit;

    // Full setup
    this->_Setup();
    _AssembleStiffnessMass();
    _SolveSystem();
    //_CheckSpuriousEigenvalues();
    _Postprocess();
    //-----------Open circuit-----------------
    _circuit_type = e_open_circuit;

    // Partial setup
    _SetupConstraints();
    _SetupSystem();
    this->SetupSmoothingSystem();
    _SetupQPointHistory();
    _AssembleStiffnessMass();
    _SolveSystem();
    //_CheckSpuriousEigenvalues();
    _Postprocess();

    _OutputResults();

    if (this->data.verbose)
      pcout << "Solved: EddBimorphPiezoNormalModes<dim> " << std::endl;
  } // end of run

  template<int dim>
  Vector<double> EddBimorphPiezoNormalModes<dim>::GetPostprocessingData(unsigned int &data_flag) {

    // First, create separate vectors to store the data from resonance and antiresonance problems.
    Vector<double> postprocessing_vector;

    if (data_flag == e_sym_grad_eigvec_11 || data_flag == e_sym_grad_u_11)
      postprocessing_vector = r_postprocessing_data.sym_grad_eigvec_11;
    else if (data_flag == (e_sym_grad_eigvec_11 + e_post_offset))
      postprocessing_vector = a_postprocessing_data.sym_grad_eigvec_11;

    else if (data_flag == e_sym_grad_eigvec_12 || data_flag == e_sym_grad_u_12)
      postprocessing_vector = r_postprocessing_data.sym_grad_eigvec_12;
    else if (data_flag == (e_sym_grad_eigvec_12 + e_post_offset))
      postprocessing_vector = a_postprocessing_data.sym_grad_eigvec_12;

    else if (data_flag == e_sym_grad_eigvec_22 || data_flag == e_sym_grad_u_22)
      postprocessing_vector = r_postprocessing_data.sym_grad_eigvec_22;
    else if (data_flag == (e_sym_grad_eigvec_22 + e_post_offset))
      postprocessing_vector = a_postprocessing_data.sym_grad_eigvec_22;

    else if (data_flag == e_sym_grad_eigvec_13 || data_flag == e_sym_grad_u_13)
      postprocessing_vector = r_postprocessing_data.sym_grad_eigvec_13;
    else if (data_flag == (e_sym_grad_eigvec_13 + e_post_offset))
      postprocessing_vector = a_postprocessing_data.sym_grad_eigvec_13;

    else if (data_flag == e_sym_grad_eigvec_23 || data_flag == e_sym_grad_u_23)
      postprocessing_vector = r_postprocessing_data.sym_grad_eigvec_23;
    else if (data_flag == (e_sym_grad_eigvec_23 + e_post_offset))
      postprocessing_vector = a_postprocessing_data.sym_grad_eigvec_23;

    else if (data_flag == e_sym_grad_eigvec_33 || data_flag == e_sym_grad_u_33)
      postprocessing_vector = r_postprocessing_data.sym_grad_eigvec_33;
    else if (data_flag == (e_sym_grad_eigvec_33 + e_post_offset))
      postprocessing_vector = a_postprocessing_data.sym_grad_eigvec_33;

    else if (data_flag == e_pseudo_stress_11 || data_flag == e_cauchy_s_11)
      postprocessing_vector = r_postprocessing_data.sym_grad_eigvec_11;
    else if (data_flag == (e_pseudo_stress_11 + e_post_offset))
      postprocessing_vector = a_postprocessing_data.sym_grad_eigvec_11;

    else if (data_flag == e_pseudo_stress_12 || data_flag == e_cauchy_s_12)
      postprocessing_vector = r_postprocessing_data.sym_grad_eigvec_12;
    else if (data_flag == (e_pseudo_stress_12 + e_post_offset))
      postprocessing_vector = a_postprocessing_data.sym_grad_eigvec_12;

    else if (data_flag == e_pseudo_stress_22 || data_flag == e_cauchy_s_22)
      postprocessing_vector = r_postprocessing_data.sym_grad_eigvec_22;
    else if (data_flag == (e_pseudo_stress_22 + e_post_offset))
      postprocessing_vector = a_postprocessing_data.sym_grad_eigvec_22;

    else if (data_flag == e_pseudo_stress_13 || data_flag == e_cauchy_s_13)
      postprocessing_vector = r_postprocessing_data.sym_grad_eigvec_13;
    else if (data_flag == (e_pseudo_stress_13 + e_post_offset))
      postprocessing_vector = a_postprocessing_data.sym_grad_eigvec_13;

    else if (data_flag == e_pseudo_stress_23 || data_flag == e_cauchy_s_23)
      postprocessing_vector = r_postprocessing_data.sym_grad_eigvec_23;
    else if (data_flag == (e_pseudo_stress_23 + e_post_offset))
      postprocessing_vector = a_postprocessing_data.sym_grad_eigvec_23;

    else if (data_flag == e_pseudo_stress_33 || data_flag == e_cauchy_s_33)
      postprocessing_vector = r_postprocessing_data.sym_grad_eigvec_33;
    else if (data_flag == (e_pseudo_stress_33 + e_post_offset))
      postprocessing_vector = a_postprocessing_data.sym_grad_eigvec_33;

    else if (data_flag == e_eigvec_1)
      postprocessing_vector = r_postprocessing_data.eigvec_1;
    else if (data_flag == (e_eigvec_1 + e_post_offset))
      postprocessing_vector = a_postprocessing_data.eigvec_1;

    else if (data_flag == e_eigvec_2)
      postprocessing_vector = r_postprocessing_data.eigvec_2;
    else if (data_flag == (e_eigvec_2 + e_post_offset))
      postprocessing_vector = a_postprocessing_data.eigvec_2;

    else if (data_flag == e_eigvec_3)
      postprocessing_vector = r_postprocessing_data.eigvec_3;
    else if (data_flag == (e_eigvec_3 + e_post_offset))
      postprocessing_vector = a_postprocessing_data.eigvec_3;

    else if (data_flag == e_grad_eigpotential_1)
      postprocessing_vector = r_postprocessing_data.grad_eigpotential_1;
    else if (data_flag == (e_grad_eigpotential_1 + e_post_offset))
      postprocessing_vector = a_postprocessing_data.grad_eigpotential_1;

    else if (data_flag == e_grad_eigpotential_2)
      postprocessing_vector = r_postprocessing_data.grad_eigpotential_2;
    else if (data_flag == (e_grad_eigpotential_2 + e_post_offset))
      postprocessing_vector = a_postprocessing_data.grad_eigpotential_2;

    else if (data_flag == e_grad_eigpotential_3)
      postprocessing_vector = r_postprocessing_data.grad_eigpotential_3;
    else if (data_flag == (e_grad_eigpotential_3 + e_post_offset))
      postprocessing_vector = a_postprocessing_data.grad_eigpotential_3;

    else if (data_flag == e_eigpotential)
      postprocessing_vector = r_postprocessing_data.eigpotential;
    else if (data_flag == (e_eigpotential + e_post_offset))
      postprocessing_vector = a_postprocessing_data.eigpotential;

    else if (data_flag == e_strain_energy)
      postprocessing_vector = r_postprocessing_data.eigpotential;
    else if (data_flag == (e_strain_energy + e_post_offset))
      postprocessing_vector = a_postprocessing_data.eigpotential;

    else std::cerr << "Incorrect postprocessing data request." << std::endl;

    return postprocessing_vector;
  }

  template<int dim>
  void EddBimorphPiezoNormalModes<dim>::GetAllOutputData(DataOutput<dim, BaseTriaType<dim>, hp::DoFHandler<dim>> &output) {

    Vector<float> mat_id(this->_tria_base.n_active_cells());
    unsigned int counter = 0;
    for (const auto &cell : this->_tria_base.active_cell_iterators()) {
      if (!cell->is_locally_owned()) {
        ++counter;
        continue;
      }
      mat_id[counter] = cell->material_id();
      ++counter;
    }

    std::vector<std::string> data_names(1, "mat_id");
    std::vector<DataComponentInterpretation::DataComponentInterpretation>
        data_component_interpretation(DataComponentInterpretation::component_is_scalar);
    output.template PushDataName<Vector<float>>(mat_id, data_names, data_component_interpretation,
                                                &this->_dof_handler_base);

    // Write the eigenvectors
    for (unsigned int i = 0; i < this->_n_modes; ++i) {

      std::ostringstream r_vec_file_stream;
      r_vec_file_stream << "r_eigvec_" << i;
      std::string r_vec_file_name = r_vec_file_stream.str();

      std::ostringstream r_sca_file_stream;
      r_sca_file_stream << "r_eigpot_" << i;
      std::string r_sca_file_name = r_sca_file_stream.str();

      std::ostringstream a_vec_file_stream;
      a_vec_file_stream << "a_eigvec_" << i;
      std::string a_vec_file_name = a_vec_file_stream.str();

      std::ostringstream a_sca_file_stream;
      a_sca_file_stream << "a_eigpot_" << i;
      std::string a_sca_file_name = a_sca_file_stream.str();

      std::vector<std::string> r_eigvec_names(dim, r_vec_file_name);
      r_eigvec_names.push_back(r_sca_file_name);

      std::vector<std::string> a_eigvec_names(dim, a_vec_file_name);
      a_eigvec_names.push_back(a_sca_file_name);

      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          r_data_component_interpretation(dim, DataComponentInterpretation::component_is_part_of_vector),
          a_data_component_interpretation(dim, DataComponentInterpretation::component_is_part_of_vector);

      r_data_component_interpretation.push_back(DataComponentInterpretation::component_is_scalar); // for potential
      a_data_component_interpretation.push_back(DataComponentInterpretation::component_is_scalar); // for potential

      output.template PushDataName<LA::MPI::Vector>(this->_piezo_resonance_eigenvectors[i], r_eigvec_names,
                                                                  r_data_component_interpretation,
                                                                  &this->_dof_handler_base);
      output.template PushDataName<LA::MPI::Vector>(this->_piezo_antiresonance_eigenvectors[i],
                                                                  a_eigvec_names,
                                                                  a_data_component_interpretation,
                                                                  &this->_dof_handler_base);
    }

  }// end of function

  template<int dim>
  void EddBimorphPiezoNormalModes<dim>::_SetupConstraints() {

    this->_constraints.clear();
    this->shape_constraints.clear();

    // From deal.ii test- trillinos_step-27.cc
#ifdef DEBUG
    // We did not think about hp constraints on ghost cells yet.
    // Thus, we are content with verifying their consistency for now.
    IndexSet locally_active_dofs;
    DoFTools::extract_locally_active_dofs(this->_dof_handler_base, locally_active_dofs);

    AssertThrow(this->_constraints.is_consistent_in_parallel(
        this->_dof_handler_base.locally_owned_dofs_per_processor(),
        locally_active_dofs,
        mpi_communicator,
        /*verbose=*/true),
                ExcMessage(
                    "AffineConstraints object contains inconsistencies!"));
#endif

    DoFTools::make_hanging_node_constraints(this->_dof_handler_base, this->_constraints);
    DoFTools::make_hanging_node_constraints(this->_dof_handler_shape, this->shape_constraints);
    PROJ_MPI_BARRIER

    // We create another constraints object to build the electrode constraints, since there might be some
    // conflicts with the hanging node constraints. We resolve these conflicts by prioritizing
    // the electrode constraints using the flag "right_object_wins" in the merge function.
    AffineConstraints<double> electrode_constraints;

    // Constrain upper electrode in case of open circuit configuration.
    // In case of short circuit, this electrode will be grounded using the penalty method
    if (_circuit_type == e_open_circuit)
      for (unsigned int id = 0; id < this->_upper_electrode.size() - 1; ++id) {
        electrode_constraints.add_line(this->_upper_electrode[id]);
        electrode_constraints.add_entry(this->_upper_electrode[id], this->_upper_electrode[this->_upper_electrode.size() - 1], 1);
      }

    else if (_circuit_type == e_short_circuit)
      for (unsigned int id = 0; id < this->_upper_electrode.size(); ++id) {
        electrode_constraints.add_line(this->_upper_electrode[id]);
        electrode_constraints.set_inhomogeneity(this->_upper_electrode[id], 0);
      }

    // Constrain inner electrodes
    for (unsigned int id = 0; id < this->_inner_electrodes.size() - 1; ++id) {
      electrode_constraints.add_line(this->_inner_electrodes[id]);
      electrode_constraints.add_entry(this->_inner_electrodes[id], this->_inner_electrodes[this->_inner_electrodes.size() - 1], 1);
    }

    for (unsigned int id = 0; id < this->_lower_electrode.size(); ++id) {
      electrode_constraints.add_line(this->_lower_electrode[id]);
      electrode_constraints.set_inhomogeneity(this->_lower_electrode[id], 0);
    }

    this->_constraints.merge(electrode_constraints, AffineConstraints<double>::MergeConflictBehavior::right_object_wins);

    PROJ_MPI_BARRIER
    this->_constraints.close();

    // Shape constraints
    unsigned int dof_index;
    Point<dim> vertex;
    double comp = 0;

    for (const auto &shape_cell : this->_dof_handler_shape.active_cell_iterators()) {
      for (unsigned int id = 0; id < this->data.non_design_id.size(); ++id) {

        if (shape_cell->material_id() == (unsigned int) this->data.non_design_id[id]) {
          comp = this->data.non_design_comp[id];

          for (unsigned int v = 0; v < GeometryInfo<dim>::vertices_per_face; ++v) {
            dof_index = shape_cell->vertex_dof_index(v, comp);
            this->shape_constraints.add_line(dof_index);
            this->shape_constraints.set_inhomogeneity(dof_index, 0);
          }
        }
      }

      // Proof mass is non-design
      if (this->data.proof_mass)
        if(this->_PointIsProofMass(shape_cell->center()))
          for (unsigned int v = 0; v < GeometryInfo<dim>::vertices_per_face; ++v)
            for (comp = 0; comp < dim; ++comp) {
              dof_index = shape_cell->vertex_dof_index(v, comp);
              this->shape_constraints.add_line(dof_index);
              this->shape_constraints.set_inhomogeneity(dof_index, 0);
            }
    }

    this->shape_constraints.close();
  }

  template<int dim>
  void EddBimorphPiezoNormalModes<dim>::_SetupSystem() {

    this->_n_modes = this->data.n_modes;

    this->_locally_owned_dofs.clear();
    this->_locally_relevant_dofs.clear();
    this->_locally_owned_dofs = this->_dof_handler_base.locally_owned_dofs();
    DoFTools::extract_locally_relevant_dofs(this->_dof_handler_base, this->_locally_relevant_dofs);

    // Setup sparsity pattern
    DynamicSparsityPattern dsp(this->_locally_relevant_dofs);
    DoFTools::make_sparsity_pattern(this->_dof_handler_base, dsp, this->_constraints, true);

    SparsityTools::distribute_sparsity_pattern(
        dsp,
        this->_locally_owned_dofs,
        mpi_communicator,
        this->_locally_relevant_dofs);

    // Initialize the matrices in current processor using the sparsity pattern
    this->_piezo_stiffness_matrix.reinit(this->_locally_owned_dofs, this->_locally_owned_dofs, dsp, mpi_communicator);
    this->_piezo_mass_matrix.reinit(this->_locally_owned_dofs, this->_locally_owned_dofs, dsp, mpi_communicator);

    if (_circuit_type == e_short_circuit) {
      this->_piezo_resonance_eigenvalues.resize(this->_n_modes);
      this->_piezo_resonance_eigenvectors.resize(this->_n_modes + 1);
      for (unsigned int i = 0; i < this->_piezo_resonance_eigenvectors.size(); ++i)
        this->_piezo_resonance_eigenvectors[i].reinit(this->_locally_owned_dofs, mpi_communicator); // without ghost dofs

    }

    if (_circuit_type == e_open_circuit) {
      this->_piezo_antiresonance_eigenvalues.resize(this->_n_modes);
      this->_piezo_antiresonance_eigenvectors.resize(this->_n_modes + 1);
      for (unsigned int i = 0; i < this->_piezo_antiresonance_eigenvectors.size(); ++i)
        this->_piezo_antiresonance_eigenvectors[i].reinit(this->_locally_owned_dofs, mpi_communicator); // without ghost dofs
    }
  }

  template<int dim>
  void EddBimorphPiezoNormalModes<dim>::_SetupQPointHistory() {
    std::vector<QPointHistory> tmp;
    tmp.swap(quadrature_point_history);

    // TODO: Make sure if we need another quadrature for piezo element
    QGauss<dim> solid_quadrature(this->_fe_solid_elast.degree + 1);
    quadrature_point_history.resize(this->_tria_base.n_active_cells() * solid_quadrature.size());

    unsigned int history_index = 0;
    for (auto &cell : this->_tria_base.active_cell_iterators()) {
      if (!cell->is_locally_owned()) {
        history_index += solid_quadrature.size();
        continue;
      }
      cell->set_user_pointer(&quadrature_point_history[history_index]);
      history_index += solid_quadrature.size();
    }
  }

  template<int dim>
  void EddBimorphPiezoNormalModes<dim>::_UpdateQPointHistory() {
    const QGauss<dim> quadrature(this->_fe_solid_elast.degree + 1);

    hp::QCollection<dim> q_collection;
    q_collection.push_back(quadrature);
    q_collection.push_back(quadrature);
    q_collection.push_back(quadrature);

    std::vector<Tensor<1, dim>> local_eigenvectors(quadrature.size());
    std::vector<SymmetricTensor<2, dim>> local_eigvec_gradients(quadrature.size());

    std::vector<double> local_eigenpotentials(quadrature.size());
    std::vector<Tensor<1, dim>> local_eigenpotential_gradients(quadrature.size());

    hp::FEValues<dim> fe_values_hp(this->_fe_collection, q_collection,
                                   update_values | update_quadrature_points | update_JxW_values | update_gradients);

    const FEValuesExtractors::Vector u_fe(0);
    const FEValuesExtractors::Scalar phi_fe(dim);

    Vector<double> eigenvector(_circuit_type == e_short_circuit
            ? this->_piezo_resonance_eigenvectors[0] : this->_piezo_antiresonance_eigenvectors[0]);

    SymmetricTensor<4, dim> elasticity_tensor_substrate = this->_mat_elast.GetElasticityTensorSym();
    SymmetricTensor<4, dim> elasticity_tensor_piezo = this->_mat_piezo.GetElasticityTensor();

    for (auto &cell : this->_dof_handler_base.active_cell_iterators()) {
      if (!cell->is_locally_owned()) {
        continue;
      }

      SymmetricTensor<4, dim>
          elasticity_tensor(cell->active_fe_index() == 1 ? elasticity_tensor_substrate : elasticity_tensor_piezo);

      auto *local_quadrature_points_history = reinterpret_cast<QPointHistory *>(cell->user_pointer());

      fe_values_hp.reinit(cell);
      const FEValues<dim> &fe_values = fe_values_hp.get_present_fe_values();

      fe_values[u_fe].get_function_symmetric_gradients(eigenvector, local_eigvec_gradients);
      fe_values[u_fe].get_function_values(eigenvector, local_eigenvectors);
      fe_values[phi_fe].get_function_gradients(eigenvector, local_eigenpotential_gradients);
      fe_values[phi_fe].get_function_values(eigenvector, local_eigenpotentials);

      for (unsigned int q = 0; q < quadrature.size(); ++q) {
        local_quadrature_points_history[q].sym_grad_eigvec = local_eigvec_gradients[q];
        local_quadrature_points_history[q].pseudo_stress = elasticity_tensor * local_eigvec_gradients[q];
        local_quadrature_points_history[q].strain_energy = local_eigvec_gradients[q] * local_quadrature_points_history[q].pseudo_stress;
        local_quadrature_points_history[q].eigvec = local_eigenvectors[q];
        local_quadrature_points_history[q].grad_eigpotential = local_eigenpotential_gradients[q];
        local_quadrature_points_history[q].eigpotential = local_eigenpotentials[q];
      }
    }
  }

  template<int dim>
  void EddBimorphPiezoNormalModes<dim>::_AssembleStiffnessMass() {
    TimerOutput::Scope t(this->compute_timer, "EddBimorphPiezoNormalModes<dim>::_AssembleSystem");

    // Reset the stiffness matrix and the mass matrix
    this->_piezo_stiffness_matrix = 0.0;
    this->_piezo_mass_matrix = 0.0;

    // 2 different quadrature rules for inside and boundary cells,
    // For the inside cells, std quadrature formula,
    // For the boundary cells, we consider higher number of quadrature points
    QGauss<dim> quadrature_formula_inside(this->_fe_solid_elast.degree + 1);
    QGauss<dim> quadrature_formula_boundary(this->data.cut_cell_quadrature);
    QGauss<dim> quadrature_formula_void(this->_fe_solid_elast.degree + 1);

    // We have 2 QCollection, for inside and boundary cells,
    // There are 3 FESystems in our problem, void, solid elastic and solid piezoelectric.
    // Remember the statement in constructor, in collection the first item is void, the next are solids.
    hp::QCollection<dim> q_collection_inside, q_collection_boundary;

    q_collection_inside.push_back(quadrature_formula_void); // void cells
    q_collection_inside.push_back(quadrature_formula_inside); // elastic cells
    q_collection_inside.push_back(quadrature_formula_inside); // piezo cells

    q_collection_boundary.push_back(quadrature_formula_void); // void cells
    q_collection_boundary.push_back(quadrature_formula_boundary); // elastic cells
    q_collection_boundary.push_back(quadrature_formula_boundary); // piezo cells

    // FEValues for inside
    hp::FEValues<dim> fe_values_hp_inside(this->_fe_collection, q_collection_inside,
                                          update_values | update_gradients | update_quadrature_points |
                                          update_JxW_values);

    // FEValues for boundary
    hp::FEValues<dim> fe_values_hp_boundary(this->_fe_collection, q_collection_boundary,
                                            update_values | update_gradients | update_quadrature_points |
                                            update_JxW_values);

    const FEValuesExtractors::Vector u_fe(0);
    const FEValuesExtractors::Scalar phi_fe(dim);

    // The weak material contribution applied to these Gauss points of the boundary cells, which lay outside
    // of the shape
    double q_point_contribution;
    Point<dim> q_point; // This is used to determine if the q_point is inside or outside shape.

    // Variable to collect local cell contribution.
    FullMatrix<double> cell_stiffness_matrix;
    FullMatrix<double> cell_mass_matrix;

    std::vector<types::global_dof_index> local_dof_indices;

    SymmetricTensor<4, dim> elasticity_tensor_substrate = this->_mat_elast.GetElasticityTensor();
    SymmetricTensor<4, dim> elasticity_tensor_piezo = this->_mat_piezo.GetElasticityTensor();
    Tensor<3, dim> piezo_tensor = this->_mat_piezo.GetPiezoTensor();
    SymmetricTensor<2, dim> permittivity_tensor = this->_mat_piezo.GetPermitivityTensorStressCharge();

    const double density_substrate = this->_mat_elast.GetDensity();
    const double density_piezo = this->_mat_piezo.GetDensity();

    for (const auto &cell : this->_dof_handler_base.active_cell_iterators()) {
      // if cell belong to some other domain, do nothing
      if (!cell->is_locally_owned())
        continue;

      // Check if the cell is inside the domain, so after this condition we do not have to worry about the outside cells.
      if (EddTools::CellIsInside<dim>(cell)) {

        fe_values_hp_inside.reinit(cell);
        fe_values_hp_boundary.reinit(cell);

        const unsigned int dofs_per_cell = cell->get_fe().dofs_per_cell;

        cell_stiffness_matrix.reinit(dofs_per_cell, dofs_per_cell);
        cell_mass_matrix.reinit(dofs_per_cell, dofs_per_cell);

        // Inner cell
        if (cell->material_id() == e_inside_cell || cell->material_id() == e_boundary_electrode_cell) {

          const FEValues<dim> &fe_values_inside = fe_values_hp_inside.get_present_fe_values();

          // Inner element quadrature rule
          for (unsigned int q = 0; q < fe_values_inside.n_quadrature_points; ++q) {

            // Substrate - purely elastic elements
            if (cell->active_fe_index() == 1) {

              // Decide wether we deal with substrate or proof mass based on user flag
              // Case when an inside element is partially a proof mass - just change the density
              double density = density_substrate;
              if(this->data.proof_mass && (cell->user_flag_set() ||
                  this->_PointIsProofMass(fe_values_inside.quadrature_point(q))))
                density = this->data.proof_mass_density;

              for (unsigned int i = 0; i < dofs_per_cell; ++i) {
                SymmetricTensor<2, dim> Grad_N_i = fe_values_inside[u_fe].symmetric_gradient(i, q);
                Tensor<1, dim> N_i = fe_values_inside[u_fe].value(i, q);
                for (unsigned int j = 0; j < dofs_per_cell; ++j) {
                  SymmetricTensor<2, dim> Grad_N_j = fe_values_inside[u_fe].symmetric_gradient(j, q);
                  Tensor<1, dim> N_j = fe_values_inside[u_fe].value(j, q);
                  cell_stiffness_matrix(i, j) += Grad_N_i * elasticity_tensor_substrate * Grad_N_j * fe_values_inside.JxW(q);
                  cell_mass_matrix(i, j) += density * N_i * N_j *fe_values_inside.JxW(q);
                } // end of loop over j
              } // end of loop over i

            } // end of active_fe_index == 1

            // Piezoelectric elements
            if (cell->active_fe_index() == 2) {

              // The piezo layers are poled in opposite directions for series connection
              Tensor<3, dim> oriented_piezo_tensor = piezo_tensor;
              if (cell->user_flag_set())
                oriented_piezo_tensor *= -1;

              // Case when an inside element is partially a proof mass - just change the density
              double density = density_piezo;
              if(this->data.proof_mass && this->_PointIsProofMass(fe_values_inside.quadrature_point(q)))
                density = this->data.proof_mass_density;

              // K_u_u and K_u_phi Assembly
              for (unsigned int i = 0; i < dofs_per_cell; ++i) {
                const unsigned int i_group = this->_fe_solid_piezo.system_to_base_index(i).first.first;
                if (i_group == e_u_dof) {
                  SymmetricTensor<2, dim> Grad_N_i = fe_values_inside[u_fe].symmetric_gradient(i, q);
                  Tensor<1, dim> N_i = fe_values_inside[u_fe].value(i, q);
                  for (unsigned int j = 0; j < dofs_per_cell; ++j) {
                    const unsigned int j_group = this->_fe_solid_piezo.system_to_base_index(j).first.first;
                    // K_u_u assembly
                    if (j_group == e_u_dof) {
                      SymmetricTensor<2, dim> Grad_N_j = fe_values_inside[u_fe].symmetric_gradient(j, q);
                      Tensor<1, dim> N_j = fe_values_inside[u_fe].value(j, q);
                      cell_stiffness_matrix(i, j) += Grad_N_i * elasticity_tensor_piezo * Grad_N_j *
                                           fe_values_inside.JxW(q);
                      cell_mass_matrix(i, j) += density * N_i * N_j * fe_values_inside.JxW(q);
                    } // end of j_group condition
                    // K_u_phi assembly
                    if (j_group == e_phi_dof) {
                      Tensor<1, dim> grad_N_j = fe_values_inside[phi_fe].gradient(j, q);

                      // Instead of a calling the "scalar_product()" function to double contract the non-symmetric
                      // tensor of rank 2 (grad_N_j * oriented_piezo_tensor) with a symmetric tensor of rank 2
                      // (Grad_N_i), we first symmetrize the non-symmetric tensor and then apply the * operator
                      // to double contract two symmetric tensors. This somehow gives a performance gain of around
                      // 10% for the whole assembly process
                      cell_stiffness_matrix(i, j) +=
                          symmetrize(grad_N_j * oriented_piezo_tensor) * Grad_N_i * fe_values_inside.JxW(q);
                    } // end of j_group condition
                  } // end of loop over j
                } // end of i_group if condition
              } // end of loop over i

              // K_phi_u K_phi_phi Assembly
              for (unsigned int i = 0; i < dofs_per_cell; ++i) {
                const unsigned int i_group = this->_fe_solid_piezo.system_to_base_index(i).first.first;
                if (i_group == e_phi_dof) {
                  Tensor<1, dim> grad_N_i = fe_values_inside[phi_fe].gradient(i, q);
                  for (unsigned int j = 0; j < dofs_per_cell; ++j) {
                    const unsigned int j_group = this->_fe_solid_piezo.system_to_base_index(j).first.first;
                    // K_phi_u Assembly
                    if (j_group == e_u_dof) {
                      SymmetricTensor<2, dim> Grad_N_j = fe_values_inside[u_fe].symmetric_gradient(j, q);
                      cell_stiffness_matrix(i, j) +=
                          symmetrize(grad_N_i * oriented_piezo_tensor) * Grad_N_j * fe_values_inside.JxW(q);

                    } // end of j_group condition
                    // K_phi_phi Assembly
                    if (j_group == e_phi_dof) {
                      Tensor<1, dim> grad_N_j = fe_values_inside[phi_fe].gradient(j, q);
                      cell_stiffness_matrix(i, j) -= grad_N_i * permittivity_tensor * grad_N_j *
                                           fe_values_inside.JxW(q);
                    } // end of j_group condition
                  } // end of loop over j
                } // end of i_group if condition
              } // end of loop over i
            } // end of active_fe_index == 2
          } // end of loop over quadrature points
        } // end of inner cell

        // Boundary cell
        if (cell->material_id() == e_boundary_cell) {

          const FEValues<dim> &fe_values_boundary = fe_values_hp_boundary.get_present_fe_values();

          // Boundary cell quadrature rule : Gauss-point oversampling
          for (unsigned int q = 0; q < fe_values_boundary.n_quadrature_points; ++q) {

            // Check if the quadrature point is inside or outside the shape
            // Assign weak material contribution to outside points
            q_point = fe_values_boundary.quadrature_point(q);
            q_point_contribution = 1;
            if (!GeometryAlgorithms::PointInShape(q_point, this->_tria_shape, this->min_face_length_base))
              q_point_contribution = this->data.weak_material;

            // Substrate - purely elastic elements
            if (cell->active_fe_index() == 1) {

              // Decide wether we deal with substrate or proof mass based on user flag
              // Case when an inside element is partially a proof mass - just change the density
              double density = density_substrate;
              if(this->data.proof_mass && (cell->user_flag_set() ||
                 this->_PointIsProofMass(fe_values_boundary.quadrature_point(q))))
                density = this->data.proof_mass_density;

              for (unsigned int i = 0; i < dofs_per_cell; ++i) {
                SymmetricTensor<2, dim> Grad_N_i = fe_values_boundary[u_fe].symmetric_gradient(i, q);
                Tensor<1, dim> N_i = fe_values_boundary[u_fe].value(i, q);
                for (unsigned int j = 0; j < dofs_per_cell; ++j) {
                  SymmetricTensor<2, dim> Grad_N_j = fe_values_boundary[u_fe].symmetric_gradient(j, q);
                  Tensor<1, dim> N_j = fe_values_boundary[u_fe].value(j, q);
                  cell_stiffness_matrix(i, j) += Grad_N_i * elasticity_tensor_substrate * Grad_N_j *
                                       fe_values_boundary.JxW(q) * q_point_contribution;
                  cell_mass_matrix(i, j) += density * N_i * N_j
                      * fe_values_boundary.JxW(q) * q_point_contribution;
                } // end of loop over j
              } // end of loop over i

            } // end of active_fe_index == 1

            // Piezoelectric elements
            if (cell->active_fe_index() == 2) {

              // The piezo layers are poled in opposite directions for series connection
              Tensor<3, dim> oriented_piezo_tensor = piezo_tensor;
              if (cell->user_flag_set())
                oriented_piezo_tensor *= -1;

              // Case when an inside element is partially a proof mass - just change the density
              double density = density_piezo;
              if(this->data.proof_mass && this->_PointIsProofMass(fe_values_boundary.quadrature_point(q)))
                density = this->data.proof_mass_density;

              // K_u_u and K_u_phi Assembly
              for (unsigned int i = 0; i < dofs_per_cell; ++i) {
                const unsigned int i_group = this->_fe_solid_piezo.system_to_base_index(i).first.first;
                if (i_group == e_u_dof) {
                  SymmetricTensor<2, dim> Grad_N_i = fe_values_boundary[u_fe].symmetric_gradient(i, q);
                  Tensor<1, dim> N_i = fe_values_boundary[u_fe].value(i, q);
                  for (unsigned int j = 0; j < dofs_per_cell; ++j) {
                    const unsigned int j_group = this->_fe_solid_piezo.system_to_base_index(j).first.first;
                    // K_u_u assembly
                    if (j_group == e_u_dof) {
                      SymmetricTensor<2, dim> Grad_N_j = fe_values_boundary[u_fe].symmetric_gradient(j, q);
                      Tensor<1, dim> N_j = fe_values_boundary[u_fe].value(j, q);
                      cell_stiffness_matrix(i, j) += Grad_N_i * elasticity_tensor_piezo * Grad_N_j *
                                           fe_values_boundary.JxW(q) * q_point_contribution;
                      cell_mass_matrix(i, j) += density * N_i * N_j
                                                * fe_values_boundary.JxW(q) * q_point_contribution;
                    } // end of j_group condition
                    // K_u_phi assembly
                    if (j_group == e_phi_dof) {
//                                        q_point_contribution *= this->data.unit_conversion_multiplier;
                      Tensor<1, dim> grad_N_j = fe_values_boundary[phi_fe].gradient(j, q);
                      cell_stiffness_matrix(i, j) +=
                          symmetrize(grad_N_j * oriented_piezo_tensor) * Grad_N_i *
                          fe_values_boundary.JxW(q) * q_point_contribution;
                    } // end of j_group condition
                  } // end of loop over j
                } // end of i_group if condition
              } // end of loop over i

              // K_phi_u K_phi_phi Assembly
              for (unsigned int i = 0; i < dofs_per_cell; ++i) {
                const unsigned int i_group = this->_fe_solid_piezo.system_to_base_index(i).first.first;
                if (i_group == e_phi_dof) {
//                                q_point_contribution *= this->data.unit_conversion_multiplier;
                  Tensor<1, dim> grad_N_i = fe_values_boundary[phi_fe].gradient(i, q);
                  for (unsigned int j = 0; j < dofs_per_cell; ++j) {
                    const unsigned int j_group = this->_fe_solid_piezo.system_to_base_index(j).first.first;
                    // K_phi_u Assembly
                    if (j_group == e_u_dof) {
                      SymmetricTensor<2, dim> Grad_N_j = fe_values_boundary[u_fe].symmetric_gradient(j, q);
                      cell_stiffness_matrix(i, j) +=
                          symmetrize(grad_N_i * oriented_piezo_tensor) * Grad_N_j *
                          fe_values_boundary.JxW(q) * q_point_contribution;
                    } // end of j_group condition
                    // K_phi_phi Assembly
                    if (j_group == e_phi_dof) {
//                                        q_point_contribution *= this->data.unit_conversion_multiplier;
                      Tensor<1, dim> grad_N_j = fe_values_boundary[phi_fe].gradient(j, q);
                      cell_stiffness_matrix(i, j) -= grad_N_i * permittivity_tensor * grad_N_j *
                                           fe_values_boundary.JxW(q) * q_point_contribution;
                    } // end of j_group condition
                  } // end of loop over j
                } // end of i_group if condition
              } // end of loop over i
            } // end of active FE index == 2

          } // end of loop over quadrature points
        }// end of cell->material_id() == 1

        local_dof_indices.resize(cell->get_fe().dofs_per_cell);
        cell->get_dof_indices(local_dof_indices);

        this->_constraints.distribute_local_to_global(cell_stiffness_matrix,
                                                      local_dof_indices,
                                                      this->_piezo_stiffness_matrix);
        this->_constraints.distribute_local_to_global(cell_mass_matrix,
                                                      local_dof_indices,
                                                      this->_piezo_mass_matrix);


      }// end of _CellIsInside()
    }// end of loop over cells

    // Add the PenaltyMatrix to enforce Dirichlet boundary condition.
    _DirichletPenaltyMatrix();

    this->_piezo_stiffness_matrix.compress(VectorOperation::add);
    this->_piezo_mass_matrix.compress(VectorOperation::add);

    for (unsigned int i = 0; i < this->_locally_owned_dofs.n_elements(); ++i) {
      double id = this->_locally_owned_dofs.nth_index_in_set(i);

      if (this->_constraints.is_constrained(id)) {
        this->_piezo_stiffness_matrix.set(id,id,1.0);
        this->_piezo_mass_matrix.set(id,id,1e-3);
      }
    }

    this->_piezo_stiffness_matrix.compress(VectorOperation::insert);
    this->_piezo_mass_matrix.compress(VectorOperation::insert);
  }

  template<>
  void EddBimorphPiezoNormalModes<2>::_DirichletPenaltyMatrix() {
    types::material_id dirichlet_id;
    Point<2> v1, v2, segment_p1, segment_p2;
    FullMatrix<double> cell_penalty_matrix;
    std::vector<unsigned int> local_dof_indices;

    // Segment normal for boundary integral of the internal energy terms
    Tensor<1, 2> shape_cell_normal;
    Point<2> test_p;

    typename hp::DoFHandler<2>::active_cell_iterator base_cell = _dof_handler_base.begin_active();

    SymmetricTensor<4, 2> elasticity_tensor_substrate = _mat_elast.GetElasticityTensor();
    SymmetricTensor<4, 2> elasticity_tensor_piezo = _mat_piezo.GetElasticityTensor();
    //Tensor<3, 2> piezo_tensor = _mat_piezo.GetPiezoTensor();
    SymmetricTensor<2, 2> permittivity_tensor = _mat_piezo.GetPermitivityTensorStressCharge();
    const double elasticity_substrate_norm = elasticity_tensor_substrate.norm();
    const double elasticity_piezo_norm = elasticity_tensor_piezo.norm();
    const double permittivity_norm = permittivity_tensor.norm();

    const double segment_penalty = data.penalty;

    // Loop over dirichlet boundary condition
    for (unsigned int id = 0; id < this->data.dbc_id.size(); ++id) {
      dirichlet_id = this->data.dbc_id[id];

      for (auto shape_cell : this->_dof_handler_shape.active_cell_iterators()) {
        if (shape_cell->material_id() == dirichlet_id) {
          v1 = shape_cell->vertex(0);
          v2 = shape_cell->vertex(1);

          // ---------------------Segment normal-----------------------------------
          shape_cell_normal[0] = v2[1] - v1[1];
          shape_cell_normal[1] = v1[0] - v2[0];
          shape_cell_normal /= shape_cell_normal.norm();
          for (unsigned int d = 0; d < 2; ++d) {
            test_p[d] = shape_cell_normal[d];
          }

          test_p *= this->min_face_length_base;
          test_p += shape_cell->center();

          if (GeometryAlgorithms::PointInShape(test_p, this->_tria_shape,
                                               this->min_face_length_base))
            shape_cell_normal *= -1;
          //----------------------------------------------------------------------

          // loop over base cells that are intersected by corresponding dirichlet id
          for (unsigned int c = 0; c < this->boundary_cell_assignment[dirichlet_id].size(); ++c) {
            base_cell = this->boundary_cell_assignment[dirichlet_id][c];
            if (!base_cell->is_locally_owned())
              continue;

            // check if this particular cell is intersected with the shape cell.
            if (EddTools::BaseCellIsCutByShapeCell(base_cell, v1, v2)) {
              // Find the segment of line v1-v2 is insterseted by base_cell, the segment is made of point segment_p1-segment-p2
              EddTools::DetermineCellIntersectionSegment(base_cell, v1, v2, segment_p1, segment_p2);

              // Integrate_cell_penalty_matrix
              unsigned int dofs_per_cell = base_cell->get_fe().dofs_per_cell;

              Point<2> tmp_unit_q_point, tmp_q_point;
              std::vector<Point<2> > unit_q_points;
              std::vector<double> unit_q_weights;

              double frac, d_ext;
              double segment_jacobian, segment_gauss_weight;
              unsigned int dirichlet_comp, component_index_i, component_index_j;

              const unsigned int n_q_points = 2;
              const double frac_1 = 0.2113249;
              const double frac_2 = 0.7886751;

              cell_penalty_matrix.reinit(dofs_per_cell, dofs_per_cell);
              unit_q_points.clear();
              unit_q_weights.clear();

              // determine location of quadrature points within unit cell
              for (unsigned int q = 0; q < n_q_points; ++q) {
                frac = frac_1;
                if (q == 1)
                  frac = frac_2;

                tmp_q_point = (1 - frac) * segment_p1;
                tmp_q_point += frac * segment_p2;

                if (!base_cell->point_inside(tmp_q_point))
                  CERR_DEBUG << "integration point not within cell domain.." << std::endl;

                for (unsigned int d = 0; d < 2; ++d) {
                  d_ext = 2 * std::abs((base_cell->center()[d] - base_cell->vertex(0)[d]));
                  tmp_unit_q_point[d] = (tmp_q_point[d] - base_cell->vertex(0)[d]) / d_ext;
                }

                unit_q_points.push_back(tmp_unit_q_point);
                unit_q_weights.push_back(0.5);
              }

              segment_jacobian = segment_p1.distance(segment_p2);
              segment_gauss_weight = .5;

              dirichlet_comp = this->data.dbc_comp[id];

              // To define fe object with user defined quadratue points and values
              Quadrature<2> unit_quadrature(unit_q_points, unit_q_weights);

              hp::QCollection<2> q_collection_boundary;

              q_collection_boundary.push_back(unit_quadrature); // void cells
              q_collection_boundary.push_back(unit_quadrature); // elastic cells
              q_collection_boundary.push_back(unit_quadrature); // piezo cells

              hp::FEValues<2> fe_values_boundary(this->_fe_collection, q_collection_boundary,
                                                 update_values | update_gradients | update_quadrature_points | update_JxW_values);

              const FEValuesExtractors::Vector u_fe(0);
              const FEValuesExtractors::Scalar phi_fe(2);

              fe_values_boundary.reinit(base_cell);

              const FEValues<2> &fe_values = fe_values_boundary.get_present_fe_values();

              // integrate quadrature point contributions
              for (unsigned int q = 0; q < n_q_points; ++q) {
                tmp_unit_q_point = unit_q_points[q];

                // Substrate - purely elastic elements
                // For the substrate and piezoelectric layers we use different FESystem
                if (base_cell->active_fe_index() == 1) {

                  for (unsigned int i = 0; i < dofs_per_cell; ++i) {

                    component_index_i = this->_fe_solid_elast.system_to_component_index(i).first;

                    if (component_index_i == dirichlet_comp) {
                      Tensor<1, 2> N_i = fe_values[u_fe].value(i, q);

                      for (unsigned int j = 0; j < dofs_per_cell; ++j) {
                        component_index_j = this->_fe_solid_elast.system_to_component_index(j).first;

                        if (component_index_j == dirichlet_comp) {
                          Tensor<1, 2> N_j = fe_values[u_fe].value(j, q);
                          //SymmetricTensor<2, 2> Grad_N_j = fe_values[u_fe].symmetric_gradient(j, q);

                          cell_penalty_matrix(i, j) +=
                              - N_i * N_j * segment_penalty * segment_gauss_weight * elasticity_substrate_norm *
                              segment_jacobian;
                          /*- N_i * (elasticity_tensor_substrate * Grad_N_j) * shape_cell_normal *
                          segment_gauss_weight * segment_jacobian;*/
                        }
                      }
                    }
                  }
                }

                // Piezoelectric elements
                if (base_cell->active_fe_index() == 2) {

                  for (unsigned int i = 0; i < dofs_per_cell; ++i) {
                    const unsigned int i_group = this->_fe_solid_piezo.system_to_base_index(i).first.first;

                    // Dirichlet penalty for displacement DoFs
                    if (i_group == e_u_dof) {
                      component_index_i = this->_fe_solid_piezo.system_to_component_index(i).first;

                      if (component_index_i == dirichlet_comp) {
                        Tensor<1, 2> N_i = fe_values[u_fe].value(i, q);

                        for (unsigned int j = 0; j < dofs_per_cell; ++j) {
                          component_index_j = this->_fe_solid_piezo.system_to_component_index(j).first;

                          if (component_index_j == dirichlet_comp) {
                            Tensor<1, 2> N_j = fe_values[u_fe].value(j, q);
                            //SymmetricTensor<2, 2> Grad_N_j = fe_values[u_fe].symmetric_gradient(j, q);

                            cell_penalty_matrix(i, j) +=
                                - N_i * N_j * segment_penalty * segment_gauss_weight * elasticity_piezo_norm *
                                segment_jacobian;
                            /*- N_i * (elasticity_tensor_piezo * Grad_N_j) * shape_cell_normal *
                              segment_gauss_weight * segment_jacobian;*/
                          }
                        }
                      }
                    }

                    // Dirichlet penalty for potential DoFs
                    if (i_group == e_phi_dof) {

                      component_index_i = this->_fe_solid_piezo.system_to_component_index(i).first;

                      if (component_index_i == dirichlet_comp) {
                        double N_i = fe_values[phi_fe].value(i, q);

                        for (unsigned int j = 0; j < dofs_per_cell; ++j) {
                          component_index_j = this->_fe_solid_piezo.system_to_component_index(j).first;

                          if (component_index_j == dirichlet_comp) {
                            double N_j = fe_values[phi_fe].value(j, q);
                            //Tensor<1, 2> grad_N_j = fe_values[phi_fe].gradient(j, q);

                            cell_penalty_matrix(i, j) +=
                                - N_i * N_j * segment_penalty * segment_gauss_weight * permittivity_norm *
                                segment_jacobian;
                            //- N_i * (permittivity_tensor * grad_N_j) * shape_cell_normal * segment_gauss_weight * segment_jacobian;
                          }
                        }
                      }
                    }
                  }
                }
              }

              // add to system matrix..
              local_dof_indices.resize(base_cell->get_fe().dofs_per_cell);
              base_cell->get_dof_indices(local_dof_indices);

              this->_constraints.distribute_local_to_global(cell_penalty_matrix,
                                                            local_dof_indices,
                                                            this->_piezo_stiffness_matrix);

            }
          } // end of loop over base cell map
        } // end of if cell is dirichlet cell
      } // end of loop over shape cells
    } // end of loop over dirichlet id
  }

  template<>
  void EddBimorphPiezoNormalModes<3>::_DirichletPenaltyMatrix() {
    types::material_id dirichlet_id;
    Point<3> v1, v2, v3;
    Point<3> dummy_p1, dummy_p2;
    FullMatrix<double> cell_penalty_matrix;
    std::vector<unsigned int> local_dof_indices;
    std::vector<Point<3> > tmp_intersection_vertices;
    std::vector<std::vector<Point<3> > > subtriangulation;

    typename hp::DoFHandler<3>::active_cell_iterator base_cell = _dof_handler_base.begin_active();

    // Tria normal
    Point<3> test_p;
    Tensor<1, 3> tria_normal;

    SymmetricTensor<4, 3> elasticity_tensor_substrate = this->_mat_elast.GetElasticityTensor();
    SymmetricTensor<4, 3> elasticity_tensor_piezo = this->_mat_piezo.GetElasticityTensor();
    // Tensor<3, 3> piezo_tensor = _mat_piezo.GetPiezoTensor();
    SymmetricTensor<2, 3> permittivity_tensor = this->_mat_piezo.GetPermitivityTensorStressCharge();
    const double elasticity_substrate_norm = elasticity_tensor_substrate.norm();
    const double elasticity_piezo_norm = elasticity_tensor_piezo.norm();
    const double permittivity_norm = permittivity_tensor.norm();

    const double segment_penalty = data.penalty;

    // Loop over dirichlet boundary condition
    for (unsigned int id = 0; id < this->data.dbc_id.size(); ++id) {
      dirichlet_id = this->data.dbc_id[id];

      for (auto shape_cell : this->_dof_handler_shape.active_cell_iterators()) {
        if (shape_cell->material_id() == dirichlet_id) {

          for (unsigned int tria = 0; tria < 2; ++tria) {
            v1 = shape_cell->vertex(0);

            if (tria == 0) {
              v2 = shape_cell->vertex(1);
              v3 = shape_cell->vertex(3);
            } else if (tria > 0) {
              v2 = shape_cell->vertex(3);
              v3 = shape_cell->vertex(2);
            }

            //--------------Tria normal-------------------
            tria_normal = cross_product_3d(v2-v1, v3-v1);
            tria_normal /= tria_normal.norm();
            for (unsigned int d = 0; d < 3; ++d) {
              test_p[d] = tria_normal[d];
            }
            test_p *= this->min_face_length_base;
            test_p += (v1 + v2 + v3) / 3.0;

            if (GeometryAlgorithms::PointInShape(test_p, this->_tria_shape,
                                                 this->min_face_length_base))
              tria_normal *= -1;
            //-------------------------------------------------

            // loop over hda cells that are intersected by corresponding dirichlet id
            for (unsigned int c = 0; c < this->boundary_cell_assignment[dirichlet_id].size(); ++c) {
              base_cell = this->boundary_cell_assignment[dirichlet_id][c];
              if (!base_cell->is_locally_owned())
                continue;

              if (EddTools::BaseCellIsCutByShapeTria(base_cell, v1, v2, v3, tmp_intersection_vertices))
                if (tmp_intersection_vertices.size() > 2) {
                  EddTools::TriangulateIntersectionVertices(tmp_intersection_vertices, subtriangulation);

                  // Integrate_cell_penalty_matrix
                  unsigned int dofs_per_cell = base_cell->get_fe().dofs_per_cell;

                  cell_penalty_matrix.reinit(dofs_per_cell, dofs_per_cell);

                  std::vector<Point<3> > tmp_tria;
                  std::vector<Point<3> > unit_q_points;
                  std::vector<double> unit_q_weights;
                  Tensor<1, 3> edge_a, edge_b, edge_c;
                  Point<3> q_point, unit_q_point;
                  unsigned int component_index_i, component_index_j;
                  double len_a, len_b, len_c, s;
                  double tmp_area, d_ext;

                  const unsigned int n_q_points = 3;
                  double gauss_weight = 1.0 / 3.0;
//                                    double unit_tria_area = 0.5;
                  unsigned int dirichlet_comp = data.dbc_comp[id];

                  // loop over subtriangulation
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

                    // determine quadrature point locations within unit cell
                    unit_q_points.clear();
                    unit_q_weights.clear();
                    for (unsigned int q = 0; q < n_q_points; ++q) {
                      if (q == 0)
                        q_point = 0.5 * (tmp_tria[0] + tmp_tria[1]);
                      else if (q == 1)
                        q_point = 0.5 * (tmp_tria[0] + tmp_tria[2]);
                      else if (q == 2)
                        q_point = 0.5 * (tmp_tria[1] + tmp_tria[2]);

                      for (unsigned int d = 0; d < 3; ++d) {
                        d_ext = 2 *
                                std::abs((base_cell->center()[d] - base_cell->vertex(0)[d]));
                        unit_q_point[d] = (q_point[d] - base_cell->vertex(0)[d]) / d_ext;
                      }

                      unit_q_points.push_back(unit_q_point);
                      unit_q_weights.push_back(gauss_weight);
                    }

                    // To define fe object with user defined quadratue points and values
                    Quadrature<3> unit_quadrature(unit_q_points, unit_q_weights);

                    hp::QCollection<3> q_collection_boundary;

                    q_collection_boundary.push_back(unit_quadrature); // void cells
                    q_collection_boundary.push_back(unit_quadrature); // elastic cells
                    q_collection_boundary.push_back(unit_quadrature); // piezo cells

                    hp::FEValues<3> fe_values_boundary(this->_fe_collection, q_collection_boundary,
                                                       update_values | update_gradients | update_quadrature_points | update_JxW_values);

                    const FEValuesExtractors::Vector u_fe(0);
                    const FEValuesExtractors::Scalar phi_fe(3);

                    fe_values_boundary.reinit(base_cell);

                    const FEValues<3> &fe_values = fe_values_boundary.get_present_fe_values();

                    // loop over quadrature points of current tria and integrate penalty matrix contribution
                    for (unsigned int q = 0; q < n_q_points; ++q) {
                      unit_q_point = unit_q_points[q];

                      // Substrate - purely elastic elements
                      // For the substrate and piezoelectric layers we use different FESystem
                      if (base_cell->active_fe_index() == 1) {

                        for (unsigned int i = 0; i < dofs_per_cell; ++i) {
                          component_index_i = this->_fe_solid_elast.system_to_component_index(i).first;

                          if (component_index_i == dirichlet_comp) {
                            Tensor<1, 3> N_i = fe_values[u_fe].value(i, q);
                            //SymmetricTensor<2, 3> Grad_N_i = fe_values[u_fe].symmetric_gradient(i, q);

                            for (unsigned int j = 0; j < dofs_per_cell; ++j) {
                              component_index_j = this->_fe_solid_elast.system_to_component_index(j).first;

                              if (component_index_j == dirichlet_comp) {
                                Tensor<1, 3> N_j = fe_values[u_fe].value(j, q);
                                //SymmetricTensor<2, 3> Grad_N_j = fe_values[u_fe].symmetric_gradient(j, q);

                                cell_penalty_matrix(i, j) +=
                                    - N_i * N_j * segment_penalty * elasticity_substrate_norm * gauss_weight *
                                    tmp_area;
                                /*- N_i * (elasticity_tensor_substrate * Grad_N_j) * tria_normal *
                                gauss_weight * tmp_area
                                - N_j * (elasticity_tensor_substrate * Grad_N_i) * tria_normal *
                                gauss_weight * tmp_area;*/
                              }
                            }
                          }
                        }
                      }

                      // Piezoelectric elements
                      if (base_cell->active_fe_index() == 2) {

                        for (unsigned int i = 0; i < dofs_per_cell; ++i) {
                          const unsigned int i_group = this->_fe_solid_piezo.system_to_base_index(i).first.first;

                          // Dirichlet penalty applied to the displacement DoFs
                          if (i_group == e_u_dof) {
                            component_index_i = this->_fe_solid_piezo.system_to_component_index(i).first;

                            if (component_index_i == dirichlet_comp) {
                              Tensor<1, 3> N_i = fe_values[u_fe].value(i, q);
                              //SymmetricTensor<2, 3> Grad_N_i = fe_values[u_fe].symmetric_gradient(i, q);

                              for (unsigned int j = 0; j < dofs_per_cell; ++j) {
                                component_index_j = this->_fe_solid_piezo.system_to_component_index(
                                    j).first;

                                if (component_index_j == dirichlet_comp) {
                                  Tensor<1, 3> N_j = fe_values[u_fe].value(j, q);
                                  //SymmetricTensor<2, 3> Grad_N_j = fe_values[u_fe].symmetric_gradient(j, q);

                                  cell_penalty_matrix(i, j) +=
                                      - N_i * N_j * segment_penalty * elasticity_piezo_norm * gauss_weight *
                                      tmp_area;
                                  /*- N_i * (elasticity_tensor_piezo * Grad_N_j) * tria_normal *
                                  gauss_weight * tmp_area
                                  - N_j * (elasticity_tensor_piezo * Grad_N_i) * tria_normal *
                                  gauss_weight * tmp_area;*/
                                }
                              }
                            }
                          }

                          if (i_group == e_phi_dof) {
                            component_index_i = this->_fe_solid_piezo.system_to_component_index(i).first;

                            if (component_index_i == dirichlet_comp) {
                              double N_i = fe_values[phi_fe].value(i, q);
                              //Tensor<1, 3> grad_N_i = fe_values[phi_fe].gradient(i, q);

                              for (unsigned int j = 0; j < dofs_per_cell; ++j) {
                                component_index_j = this->_fe_solid_piezo.system_to_component_index(
                                    j).first;

                                if (component_index_j == dirichlet_comp) {
                                  double N_j = fe_values[phi_fe].value(j, q);
                                  //Tensor<1, 3> grad_N_j = fe_values[phi_fe].gradient(j, q);

                                  cell_penalty_matrix(i, j) +=
                                      - N_i * N_j * segment_penalty * permittivity_norm * gauss_weight *
                                      tmp_area;
                                  /*- N_i * (permittivity_tensor * grad_N_j) * tria_normal * gauss_weight * tmp_area
                                  - N_j * (permittivity_tensor * grad_N_i) * tria_normal * gauss_weight * tmp_area;*/
                                }
                              }
                            }
                          }
                        }
                      }
                    }
                  }

                  if (subtriangulation.empty())
                    std::cout << "subtriangulation.size(): " << subtriangulation.size()
                              << std::endl;

                  // add to system matrix..
                  local_dof_indices.resize(base_cell->get_fe().dofs_per_cell);
                  base_cell->get_dof_indices(local_dof_indices);

                  this->_constraints.distribute_local_to_global(cell_penalty_matrix,
                                                                local_dof_indices,
                                                                this->_piezo_stiffness_matrix);
                }
            }
          }
        }
      }
    }
  }

  template<int dim>
  void EddBimorphPiezoNormalModes<dim>::_SolveSystem() {
    TimerOutput::Scope t(this->compute_timer, "EddBimorphPiezoNormalModes<dim>::_SolveSystem");

    if (this->data.eigensolver != "IRAM/IRLM") {
#ifdef USE_PETSC_LA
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

      // Define a preconditioner
      // For direct solvers use: lu
      std::unique_ptr<PETScWrappers::PreconditionerBase> preconditioner;
      if (this->data.preconditioner == "lu")
        preconditioner = std::make_unique<PETScWrappers::PreconditionLU>(this->_piezo_stiffness_matrix);
      else
        throw std::runtime_error("Wrong preconditioner for the eigenvalue problem.");

      SolverControl linear_solver_control (this->_dof_handler_base.n_dofs(), std::stod(this->data.ksp_tol), false, false);

      // Define a linear solver
      // We initialize MUMPS solver separately to set symmetric mode
      std::unique_ptr<PETScWrappers::SolverBase> linear_solver;
      std::unique_ptr<PETScWrappers::SparseDirectMUMPS> mumps_solver;
      mumps_solver = std::make_unique<PETScWrappers::SparseDirectMUMPS>(linear_solver_control, mpi_communicator);
      mumps_solver->initialize(*preconditioner);
      mumps_solver->set_symmetric_mode(true);

      // Initialize the linear solver object with a chosen linear solver
      // Direct: MUMPS
      if (this->data.ksp_type == "mumps") {
        linear_solver = std::move(mumps_solver);
      }
      else {
        throw std::runtime_error("Wrong linear solver for the eigenvalue problem.");
      }

      // Define spectral transformation
      std::unique_ptr<SLEPcWrappers::TransformationBase> spectral_transformation;

      if (this->data.spectral_transformation == "shift") {
        spectral_transformation = std::make_unique<SLEPcWrappers::TransformationShift>(mpi_communicator);
        spectral_transformation->set_solver(*linear_solver);
        eigensolver->set_transformation(*spectral_transformation);
      }
      else if (this->data.spectral_transformation == "sinvert") {
       SLEPcWrappers::TransformationShiftInvert::AdditionalData add_data(std::stod(this->data.shift_parameter));
       spectral_transformation = std::make_unique<SLEPcWrappers::TransformationShiftInvert>(mpi_communicator, add_data);
       spectral_transformation->set_solver(*linear_solver);
       eigensolver->set_transformation(*spectral_transformation);
      }
      else {
        throw std::runtime_error("Either wrong or not supported spectral transformation for eigenvalue solver.");
      }

      // Set the initial vector. This is optional, if not done the initial vector is set to random values
      if (this->data.initial_space)
        eigensolver->set_initial_space(this->_eigenvectors);

      // EPS_TARGET_MAGNITUDE used together with a spectral transformation
      eigensolver->set_which_eigenpairs(EPS_TARGET_MAGNITUDE);

      // Generalized Hermitian Eigenvalue Problem
      eigensolver->set_problem_type(EPS_GHEP);

      if (_circuit_type == e_short_circuit) {
        eigensolver->solve(this->_piezo_stiffness_matrix,
                           this->_piezo_mass_matrix,
                           this->_piezo_resonance_eigenvalues,
                           this->_piezo_resonance_eigenvectors,
                           this->_n_modes);

        if (this->data.verbose)
          if (this->this_mpi_process == 0) {
            for (unsigned int i = 0; i < this->_piezo_resonance_eigenvalues.size(); ++i)
              std::cout << " Resonance eigenvalue " << i << " : " << this->_piezo_resonance_eigenvalues[i]
                        << std::endl;
            //std::cout << "N of iterations eigensolver: " << eigensolver_control.last_step() << std::endl;
            //std::cout << "N of iterations linear solver: " << linear_solver_control.last_step() << std::endl;
          }

        for (unsigned int mode = 0; mode < this->_n_modes; ++mode)
          this->_constraints.distribute(this->_piezo_resonance_eigenvectors[mode]);
      }

      else if (_circuit_type == e_open_circuit) {
        eigensolver->solve(this->_piezo_stiffness_matrix,
                          this->_piezo_mass_matrix,
                           this->_piezo_antiresonance_eigenvalues,
                          this->_piezo_antiresonance_eigenvectors,
                          this->_n_modes);

        for (unsigned int i = 0; i < this->_piezo_antiresonance_eigenvectors.size(); i++)
          this->_constraints.distribute(this->_piezo_antiresonance_eigenvectors[i]);

        if(this->data.verbose)
          if (this->this_mpi_process == 0) {
            for (unsigned int i = 0; i < this->_piezo_antiresonance_eigenvalues.size(); ++i)
              std::cout << " Antiresonance eigenvalue " << i << " : " << this->_piezo_antiresonance_eigenvalues[i]
                        << std::endl;
            //std::cout << "N of iterations eigensolver: " << eigensolver_control.last_step() << std::endl;
            //std::cout << "N of iterations linear solver: " << linear_solver_control.last_step() << std::endl;
          }
      }
#else
      throw std::runtime_error("Normal Modes not implemented for Trilinos.");
#endif
    }

    else if (this->data.eigensolver == "IRAM/IRLM") {
      std::vector<std::complex<double>> lambda(this->_n_modes);

      static ReductionControl inner_control_c(/*maxiter*/ this->_dof_handler_base.n_dofs(),
          /*tolerance (global)*/ 1.e-10,
          /*reduce (w.r.t. initial)*/ 1.e-10);

      SolverControl solver_control(this->_dof_handler_base.n_dofs(), 1e-10,
          /*log_history*/ false,
          /*log_results*/ false);

      const unsigned int num_arnoldi_vectors = 2 * this->_n_modes + 2;

      PArpackSolver<LA::MPI::Vector>::AdditionalData
          additional_data(num_arnoldi_vectors,
                          PArpackSolver<LA::MPI::Vector>::largest_magnitude,
                          true);

      PArpackSolver<LA::MPI::Vector> eigensolver (inner_control_c,
                                                  mpi_communicator,
                                                  additional_data);

      eigensolver.reinit(this->_locally_owned_dofs);

      for (unsigned int i = 0; i < this->_n_modes; ++i)
        this->_piezo_resonance_eigenvectors[i] = PetscScalar();

      this->_piezo_resonance_eigenvectors[0] = 1.;

      eigensolver.set_initial_vector(this->_piezo_resonance_eigenvectors[0]);

#ifdef USE_PETSC_LA
      PETScInverse inverse_direct(this->_piezo_stiffness_matrix, solver_control, mpi_communicator);
#else
      TrilinosWrappers::SolverDirect::AdditionalData additional_data_direct;
      additional_data_direct.solver_type = "Amesos_Mumps";
      TrilinosInverse inverse_direct(this->_piezo_stiffness_matrix, inner_control_c, additional_data_direct);
#endif

      if (_circuit_type == e_short_circuit) {

        eigensolver.solve(this->_piezo_stiffness_matrix,
                          this->_piezo_mass_matrix,
                          inverse_direct,
                          lambda,
                          this->_piezo_resonance_eigenvectors,
                          this->_n_modes);

        for (unsigned int i = 0; i < this->_piezo_resonance_eigenvectors.size(); i++)
          this->_constraints.distribute(this->_piezo_resonance_eigenvectors[i]);

        for (unsigned int i = 0; i < lambda.size(); i++)
          this->_piezo_resonance_eigenvalues[i] = lambda[i].real();

        if(this->data.verbose)
          if (this->this_mpi_process == 0) {
            for (unsigned int i = 0; i < this->_piezo_resonance_eigenvalues.size(); ++i)
              std::cout << " Resonance eigenvalue " << i << " : " << this->_piezo_resonance_eigenvalues[i]
                      << std::endl;
        }
      }
      else if (_circuit_type == e_open_circuit) {
        eigensolver.solve(this->_piezo_stiffness_matrix,
                          this->_piezo_mass_matrix,
                          inverse_direct,
                          lambda,
                          this->_piezo_antiresonance_eigenvectors,
                          this->_n_modes);

        for (unsigned int i = 0; i < this->_piezo_antiresonance_eigenvectors.size(); i++)
          this->_constraints.distribute(this->_piezo_antiresonance_eigenvectors[i]);

        for (unsigned int i = 0; i < lambda.size(); i++)
          this->_piezo_antiresonance_eigenvalues[i] = lambda[i].real();

        if(this->data.verbose)
          if (this->this_mpi_process == 0) {
            for (unsigned int i = 0; i < this->_piezo_antiresonance_eigenvalues.size(); ++i)
              std::cout << " Antiresonance eigenvalue " << i << " : " << this->_piezo_antiresonance_eigenvalues[i]
                      << std::endl;
        }
      }
    }
  }

  template<int dim>
  void EddBimorphPiezoNormalModes<dim>::_OutputResults() {
    TimerOutput::Scope t(this->compute_timer,
                         "EddBimorphPiezoNormalModes<dim>::_OutputResults");

    // pushing data to output vector
    Vector<float> mat_id(this->_tria_base.n_active_cells());
    Vector<float> active_fe_indices(this->_tria_base.n_active_cells());
    unsigned int counter = 0;
    for (const auto &cell : this->_dof_handler_base.active_cell_iterators()) {
      if (!cell->is_locally_owned()) {
        ++counter;
        continue;
      }
      mat_id[counter] = cell->material_id();
      active_fe_indices[counter] = cell->active_fe_index();
      ++counter;
    }

    // Write the eigenvectors
    for (unsigned int i = 0; i < this->_n_modes; ++i) {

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

      r_evp_output.template PushDataName<LA::MPI::Vector>(this->_piezo_resonance_eigenvectors[i], eigvec_names,
                                                                   sol_data_component_interpretation,
                                                                   &this->_dof_handler_base);
      a_evp_output.template PushDataName<LA::MPI::Vector>(this->_piezo_antiresonance_eigenvectors[i], eigvec_names,
                                                                        sol_data_component_interpretation,
                                                                        &this->_dof_handler_base);
    }

    std::vector<std::string> data_names(1, "mat_id");
    std::vector<DataComponentInterpretation::DataComponentInterpretation>
        data_component_interpretation(DataComponentInterpretation::component_is_scalar);
    r_evp_output.template PushDataName<Vector<float>>(mat_id, data_names, data_component_interpretation,
                                                    &this->_dof_handler_base);
    a_evp_output.template PushDataName<Vector<float>>(mat_id, data_names, data_component_interpretation,
                                                      &this->_dof_handler_base);

    std::vector<std::string> data_names_active_fe(1, "active_fe_index");
    r_evp_output.template PushDataName<Vector<float>>(active_fe_indices, data_names_active_fe,
                                                    data_component_interpretation,
                                                    &this->_dof_handler_base);
    a_evp_output.template PushDataName<Vector<float>>(active_fe_indices, data_names_active_fe,
                                                      data_component_interpretation,
                                                      &this->_dof_handler_base);

    r_evp_output.WriteDataOutput();
    a_evp_output.WriteDataOutput();

  }

  template<int dim>
  void EddBimorphPiezoNormalModes<dim>::_Postprocess() {
    TimerOutput::Scope t(this->compute_timer, "EddBimorphPiezoNormalModes<dim>::_Postprocess");

    _UpdateQPointHistory();
    this->AssembleSmoothingMatrix();

    SolverControl solver_control(1000, 1e-10);
    PETScWrappers::SparseDirectMUMPS solver(solver_control, mpi_communicator);
    solver.set_symmetric_mode(true);

    if (dim == 2) {
      for (unsigned int i = e_sym_grad_eigvec_11; i <= e_sym_grad_eigvec_22; ++i) {
        _AssembleSmoothingRhs(i);
        this->SolveSmoothingSystem();
        _UpdatePostprocessingData(i);
      }

      for (unsigned int i = e_pseudo_stress_11; i <= e_pseudo_stress_22; ++i) {
        _AssembleSmoothingRhs(i);
        this->SolveSmoothingSystem();
        _UpdatePostprocessingData(i);
      }

      for (unsigned int i = e_eigvec_1; i <= e_eigvec_2; ++i) {
        _AssembleSmoothingRhs(i);
        this->SolveSmoothingSystem();
        _UpdatePostprocessingData(i);
      }

      for (unsigned int i = e_grad_eigpotential_1; i <= e_grad_eigpotential_2; ++i) {
        _AssembleSmoothingRhs(i);
        this->SolveSmoothingSystem();
        _UpdatePostprocessingData(i);
      }
    }

    if (dim == 3) {
      for (unsigned int i = e_sym_grad_eigvec_11; i <= e_sym_grad_eigvec_33; ++i) {
        _AssembleSmoothingRhs(i);
        this->SolveSmoothingSystem();
        _UpdatePostprocessingData(i);
      }

      for (unsigned int i = e_pseudo_stress_11; i <= e_pseudo_stress_33; ++i) {
        _AssembleSmoothingRhs(i);
        this->SolveSmoothingSystem();
        _UpdatePostprocessingData(i);
      }

      for (unsigned int i = e_eigvec_1; i <= e_eigvec_3; ++i) {
        _AssembleSmoothingRhs(i);
        this->SolveSmoothingSystem();
        _UpdatePostprocessingData(i);
      }

      for (unsigned int i = e_grad_eigpotential_1; i <= e_grad_eigpotential_3; ++i) {
        _AssembleSmoothingRhs(i);
        this->SolveSmoothingSystem();
        _UpdatePostprocessingData(i);
      }
    }

    unsigned int i = e_eigpotential;
    _AssembleSmoothingRhs(i);
    this->SolveSmoothingSystem();
    _UpdatePostprocessingData(i);

    _AssembleSmoothingRhs(e_strain_energy);
    this->SolveSmoothingSystem();
    _UpdatePostprocessingData(e_strain_energy);
  }

  template<int dim>
  void EddBimorphPiezoNormalModes<dim>::_AssembleSmoothingRhs(unsigned int assembly_flag) {

    this->_smoothing_rhs = 0;

    const QGauss<dim> void_quadrature(this->_smoothing_fe_void.degree + 1);
    const QGauss<dim> solid_quadrature(this->_smoothing_fe_solid.degree + 1);

    hp::QCollection<dim> q_collection;
    q_collection.push_back(void_quadrature);
    q_collection.push_back(solid_quadrature);

    hp::FEValues<dim> fe_values_hp(this->_smoothing_fe_collection, q_collection,
                                   update_values | update_quadrature_points | update_JxW_values);

    Vector<double> cell_rhs;
    std::vector<unsigned int> local_dof_indices;
    double q_value;

    for (auto &cell : this->_smoothing_dof_handler.active_cell_iterators()) {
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

          if (assembly_flag == e_sym_grad_eigvec_11)
            q_value = local_quadrature_points_history[q].sym_grad_eigvec[0][0];
          else if (assembly_flag == e_sym_grad_eigvec_12)
            q_value = local_quadrature_points_history[q].sym_grad_eigvec[0][1];
          else if (assembly_flag == e_sym_grad_eigvec_22)
            q_value = local_quadrature_points_history[q].sym_grad_eigvec[1][1];

          else if (assembly_flag == e_sym_grad_eigvec_13)
            q_value = local_quadrature_points_history[q].sym_grad_eigvec[0][2];
          else if (assembly_flag == e_sym_grad_eigvec_23)
            q_value = local_quadrature_points_history[q].sym_grad_eigvec[1][2];
          else if (assembly_flag == e_sym_grad_eigvec_33)
            q_value = local_quadrature_points_history[q].sym_grad_eigvec[2][2];

          else if (assembly_flag == e_pseudo_stress_11)
            q_value = local_quadrature_points_history[q].pseudo_stress[0][0];
          else if (assembly_flag == e_pseudo_stress_12)
            q_value = local_quadrature_points_history[q].pseudo_stress[0][1];
          else if (assembly_flag == e_pseudo_stress_22)
            q_value = local_quadrature_points_history[q].pseudo_stress[1][1];

          else if (assembly_flag == e_pseudo_stress_13)
            q_value = local_quadrature_points_history[q].pseudo_stress[0][2];
          else if (assembly_flag == e_pseudo_stress_23)
            q_value = local_quadrature_points_history[q].pseudo_stress[1][2];
          else if (assembly_flag == e_pseudo_stress_33)
            q_value = local_quadrature_points_history[q].pseudo_stress[2][2];

          else if (assembly_flag == e_eigvec_1)
            q_value = local_quadrature_points_history[q].eigvec[0];
          else if (assembly_flag == e_eigvec_2)
            q_value = local_quadrature_points_history[q].eigvec[1];
          else if (assembly_flag == e_eigvec_3)
            q_value = local_quadrature_points_history[q].eigvec[2];

          else if (assembly_flag == e_grad_eigpotential_1)
            q_value = local_quadrature_points_history[q].grad_eigpotential[0];
          else if (assembly_flag == e_grad_eigpotential_2)
            q_value = local_quadrature_points_history[q].grad_eigpotential[1];
          else if (assembly_flag == e_grad_eigpotential_3)
            q_value = local_quadrature_points_history[q].grad_eigpotential[2];

          else if (assembly_flag == e_eigpotential)
            q_value = local_quadrature_points_history[q].eigpotential;

          else if (assembly_flag == e_strain_energy)
            q_value = local_quadrature_points_history[q].strain_energy;

          for (unsigned int i = 0; i < dofs_per_cell; ++i) {
            cell_rhs(i) += q_value * fe_values.shape_value(i, q) * fe_values.JxW(q);
          }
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
  void EddBimorphPiezoNormalModes<dim>::_UpdatePostprocessingData(unsigned int assembly_flag) {

    Vector<double> reduced_smoothing_solution(this->_smoothing_solution);

    if (assembly_flag == e_sym_grad_eigvec_11) {
      if (_circuit_type == e_short_circuit) {
        r_postprocessing_data.sym_grad_eigvec_11.reinit(this->_dof_handler_base.n_dofs());
        r_postprocessing_data.sym_grad_eigvec_11 = reduced_smoothing_solution;

        std::vector<std::string> vec_names(1, "sym_grad_eigvec_11");
        std::vector<DataComponentInterpretation::DataComponentInterpretation>
            vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

        r_evp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                           vec_data_component_interpretation,
                                                           &this->_smoothing_dof_handler);
      }
      else if (_circuit_type == e_open_circuit) {
        a_postprocessing_data.sym_grad_eigvec_11.reinit(this->_dof_handler_base.n_dofs());
        a_postprocessing_data.sym_grad_eigvec_11 = reduced_smoothing_solution;

        std::vector<std::string> vec_names(1, "sym_grad_eigvec_11");
        std::vector<DataComponentInterpretation::DataComponentInterpretation>
            vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

        a_evp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                           vec_data_component_interpretation,
                                                           &this->_smoothing_dof_handler);
      }

    } else if (assembly_flag == e_sym_grad_eigvec_12) {
      if (_circuit_type == e_short_circuit) {
        r_postprocessing_data.sym_grad_eigvec_12.reinit(this->_dof_handler_base.n_dofs());
        r_postprocessing_data.sym_grad_eigvec_12 = reduced_smoothing_solution;

        std::vector<std::string> vec_names(1, "sym_grad_eigvec_12");
        std::vector<DataComponentInterpretation::DataComponentInterpretation>
            vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

        r_evp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                           vec_data_component_interpretation,
                                                           &this->_smoothing_dof_handler);
      }
      else if (_circuit_type == e_open_circuit) {
        a_postprocessing_data.sym_grad_eigvec_12.reinit(this->_dof_handler_base.n_dofs());
        a_postprocessing_data.sym_grad_eigvec_12 = reduced_smoothing_solution;

        std::vector<std::string> vec_names(1, "sym_grad_eigvec_12");
        std::vector<DataComponentInterpretation::DataComponentInterpretation>
            vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

        a_evp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                           vec_data_component_interpretation,
                                                           &this->_smoothing_dof_handler);
      }

    } else if (assembly_flag == e_sym_grad_eigvec_22) {
      if (_circuit_type == e_short_circuit) {
        r_postprocessing_data.sym_grad_eigvec_22.reinit(this->_dof_handler_base.n_dofs());
        r_postprocessing_data.sym_grad_eigvec_22 = reduced_smoothing_solution;

        std::vector<std::string> vec_names(1, "sym_grad_eigvec_22");
        std::vector<DataComponentInterpretation::DataComponentInterpretation>
            vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

        r_evp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                           vec_data_component_interpretation,
                                                           &this->_smoothing_dof_handler);
      }
      else if (_circuit_type == e_open_circuit) {
        a_postprocessing_data.sym_grad_eigvec_22.reinit(this->_dof_handler_base.n_dofs());
        a_postprocessing_data.sym_grad_eigvec_22 = reduced_smoothing_solution;

        std::vector<std::string> vec_names(1, "sym_grad_eigvec_22");
        std::vector<DataComponentInterpretation::DataComponentInterpretation>
            vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

        a_evp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                           vec_data_component_interpretation,
                                                           &this->_smoothing_dof_handler);
      }

    } else if (assembly_flag == e_sym_grad_eigvec_13) {
      if (_circuit_type == e_short_circuit) {
        r_postprocessing_data.sym_grad_eigvec_13.reinit(this->_dof_handler_base.n_dofs());
        r_postprocessing_data.sym_grad_eigvec_13 = reduced_smoothing_solution;

        std::vector<std::string> vec_names(1, "sym_grad_eigvec_13");
        std::vector<DataComponentInterpretation::DataComponentInterpretation>
            vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

        r_evp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                           vec_data_component_interpretation,
                                                           &this->_smoothing_dof_handler);
      }
      else if (_circuit_type == e_open_circuit) {
        a_postprocessing_data.sym_grad_eigvec_13.reinit(this->_dof_handler_base.n_dofs());
        a_postprocessing_data.sym_grad_eigvec_13 = reduced_smoothing_solution;

        std::vector<std::string> vec_names(1, "sym_grad_eigvec_13");
        std::vector<DataComponentInterpretation::DataComponentInterpretation>
            vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

        a_evp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                           vec_data_component_interpretation,
                                                           &this->_smoothing_dof_handler);
      }

    } else if (assembly_flag == e_sym_grad_eigvec_23) {
      if (_circuit_type == e_short_circuit) {
        r_postprocessing_data.sym_grad_eigvec_23.reinit(this->_dof_handler_base.n_dofs());
        r_postprocessing_data.sym_grad_eigvec_23 = reduced_smoothing_solution;

        std::vector<std::string> vec_names(1, "sym_grad_eigvec_23");
        std::vector<DataComponentInterpretation::DataComponentInterpretation>
            vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

        r_evp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                           vec_data_component_interpretation,
                                                           &this->_smoothing_dof_handler);
      }
      else if (_circuit_type == e_open_circuit) {
        a_postprocessing_data.sym_grad_eigvec_23.reinit(this->_dof_handler_base.n_dofs());
        a_postprocessing_data.sym_grad_eigvec_23 = reduced_smoothing_solution;

        std::vector<std::string> vec_names(1, "sym_grad_eigvec_23");
        std::vector<DataComponentInterpretation::DataComponentInterpretation>
            vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

        a_evp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                           vec_data_component_interpretation,
                                                           &this->_smoothing_dof_handler);
      }

    } else if (assembly_flag == e_sym_grad_eigvec_33) {
      if (_circuit_type == e_short_circuit) {
        r_postprocessing_data.sym_grad_eigvec_33.reinit(this->_dof_handler_base.n_dofs());
        r_postprocessing_data.sym_grad_eigvec_33 = reduced_smoothing_solution;

        std::vector<std::string> vec_names(1, "sym_grad_eigvec_33");
        std::vector<DataComponentInterpretation::DataComponentInterpretation>
            vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

        r_evp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                           vec_data_component_interpretation,
                                                           &this->_smoothing_dof_handler);
      }
      else if (_circuit_type == e_open_circuit) {
        a_postprocessing_data.sym_grad_eigvec_33.reinit(this->_dof_handler_base.n_dofs());
        a_postprocessing_data.sym_grad_eigvec_33 = reduced_smoothing_solution;

        std::vector<std::string> vec_names(1, "sym_grad_eigvec_33");
        std::vector<DataComponentInterpretation::DataComponentInterpretation>
            vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

        a_evp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                           vec_data_component_interpretation,
                                                           &this->_smoothing_dof_handler);
      }

    } else if (assembly_flag == e_pseudo_stress_11) {
      if (_circuit_type == e_short_circuit) {
        r_postprocessing_data.pseudo_stress_11.reinit(this->_dof_handler_base.n_dofs());
        r_postprocessing_data.pseudo_stress_11 = reduced_smoothing_solution;

        std::vector<std::string> vec_names(1, "pseudo_stress_11");
        std::vector<DataComponentInterpretation::DataComponentInterpretation>
            vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

        r_evp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                           vec_data_component_interpretation,
                                                           &this->_smoothing_dof_handler);
      }
      else if (_circuit_type == e_open_circuit) {
        a_postprocessing_data.pseudo_stress_11.reinit(this->_dof_handler_base.n_dofs());
        a_postprocessing_data.pseudo_stress_11 = reduced_smoothing_solution;

        std::vector<std::string> vec_names(1, "pseudo_stress_11");
        std::vector<DataComponentInterpretation::DataComponentInterpretation>
            vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

        a_evp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                           vec_data_component_interpretation,
                                                           &this->_smoothing_dof_handler);
      }

    } else if (assembly_flag == e_pseudo_stress_12) {
      if (_circuit_type == e_short_circuit) {
        r_postprocessing_data.pseudo_stress_12.reinit(this->_dof_handler_base.n_dofs());
        r_postprocessing_data.pseudo_stress_12 = reduced_smoothing_solution;

        std::vector<std::string> vec_names(1, "pseudo_stress_12");
        std::vector<DataComponentInterpretation::DataComponentInterpretation>
            vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

        r_evp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                           vec_data_component_interpretation,
                                                           &this->_smoothing_dof_handler);
      }
      else if (_circuit_type == e_open_circuit) {
        a_postprocessing_data.pseudo_stress_12.reinit(this->_dof_handler_base.n_dofs());
        a_postprocessing_data.pseudo_stress_12 = reduced_smoothing_solution;

        std::vector<std::string> vec_names(1, "pseudo_stress_12");
        std::vector<DataComponentInterpretation::DataComponentInterpretation>
            vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

        a_evp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                           vec_data_component_interpretation,
                                                           &this->_smoothing_dof_handler);
      }

    } else if (assembly_flag == e_pseudo_stress_22) {
      if (_circuit_type == e_short_circuit) {
        r_postprocessing_data.pseudo_stress_22.reinit(this->_dof_handler_base.n_dofs());
        r_postprocessing_data.pseudo_stress_22 = reduced_smoothing_solution;

        std::vector<std::string> vec_names(1, "pseudo_stress_22");
        std::vector<DataComponentInterpretation::DataComponentInterpretation>
            vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

        r_evp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                           vec_data_component_interpretation,
                                                           &this->_smoothing_dof_handler);
      }
      else if (_circuit_type == e_open_circuit) {
        a_postprocessing_data.pseudo_stress_22.reinit(this->_dof_handler_base.n_dofs());
        a_postprocessing_data.pseudo_stress_22 = reduced_smoothing_solution;

        std::vector<std::string> vec_names(1, "pseudo_stress_22");
        std::vector<DataComponentInterpretation::DataComponentInterpretation>
            vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

        a_evp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                           vec_data_component_interpretation,
                                                           &this->_smoothing_dof_handler);
      }

    } else if (assembly_flag == e_pseudo_stress_13) {
      if (_circuit_type == e_short_circuit) {
        r_postprocessing_data.pseudo_stress_13.reinit(this->_dof_handler_base.n_dofs());
        r_postprocessing_data.pseudo_stress_13 = reduced_smoothing_solution;

        std::vector<std::string> vec_names(1, "pseudo_stress_13");
        std::vector<DataComponentInterpretation::DataComponentInterpretation>
            vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

        r_evp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                           vec_data_component_interpretation,
                                                           &this->_smoothing_dof_handler);
      }
      else if (_circuit_type == e_open_circuit) {
        a_postprocessing_data.pseudo_stress_13.reinit(this->_dof_handler_base.n_dofs());
        a_postprocessing_data.pseudo_stress_13 = reduced_smoothing_solution;

        std::vector<std::string> vec_names(1, "pseudo_stress_13");
        std::vector<DataComponentInterpretation::DataComponentInterpretation>
            vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

        a_evp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                           vec_data_component_interpretation,
                                                           &this->_smoothing_dof_handler);
      }

    } else if (assembly_flag == e_pseudo_stress_23) {
      if (_circuit_type == e_short_circuit) {
        r_postprocessing_data.pseudo_stress_23.reinit(this->_dof_handler_base.n_dofs());
        r_postprocessing_data.pseudo_stress_23 = reduced_smoothing_solution;

        std::vector<std::string> vec_names(1, "pseudo_stress_23");
        std::vector<DataComponentInterpretation::DataComponentInterpretation>
            vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

        r_evp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                           vec_data_component_interpretation,
                                                           &this->_smoothing_dof_handler);
      }
      else if (_circuit_type == e_open_circuit) {
        a_postprocessing_data.pseudo_stress_23.reinit(this->_dof_handler_base.n_dofs());
        a_postprocessing_data.pseudo_stress_23 = reduced_smoothing_solution;

        std::vector<std::string> vec_names(1, "pseudo_stress_23");
        std::vector<DataComponentInterpretation::DataComponentInterpretation>
            vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

        a_evp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                           vec_data_component_interpretation,
                                                           &this->_smoothing_dof_handler);
      }

    } else if (assembly_flag == e_pseudo_stress_33) {
      if (_circuit_type == e_short_circuit) {
        r_postprocessing_data.pseudo_stress_33.reinit(this->_dof_handler_base.n_dofs());
        r_postprocessing_data.pseudo_stress_33 = reduced_smoothing_solution;

        std::vector<std::string> vec_names(1, "pseudo_stress_33");
        std::vector<DataComponentInterpretation::DataComponentInterpretation>
            vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

        r_evp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                           vec_data_component_interpretation,
                                                           &this->_smoothing_dof_handler);
      }
      else if (_circuit_type == e_open_circuit) {
        a_postprocessing_data.pseudo_stress_33.reinit(this->_dof_handler_base.n_dofs());
        a_postprocessing_data.pseudo_stress_33 = reduced_smoothing_solution;

        std::vector<std::string> vec_names(1, "pseudo_stress_33");
        std::vector<DataComponentInterpretation::DataComponentInterpretation>
            vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

        a_evp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                           vec_data_component_interpretation,
                                                           &this->_smoothing_dof_handler);
      }

    } else if (assembly_flag == e_eigvec_1) {
      if (_circuit_type == e_short_circuit) {
        r_postprocessing_data.eigvec_1.reinit(this->_smoothing_dof_handler.n_dofs());
        r_postprocessing_data.eigvec_1 = reduced_smoothing_solution;

        std::vector<std::string> sol_names(1, "eigvec_0_1");
        std::vector<DataComponentInterpretation::DataComponentInterpretation>
            sol_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

        r_evp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, sol_names,
                                                           sol_data_component_interpretation,
                                                           &this->_smoothing_dof_handler);
      }
      else if (_circuit_type == e_open_circuit) {
        a_postprocessing_data.eigvec_1.reinit(this->_smoothing_dof_handler.n_dofs());
        a_postprocessing_data.eigvec_1 = reduced_smoothing_solution;

        std::vector<std::string> sol_names(1, "eigvec_0_1");
        std::vector<DataComponentInterpretation::DataComponentInterpretation>
            sol_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

        a_evp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, sol_names,
                                                           sol_data_component_interpretation,
                                                           &this->_smoothing_dof_handler);
      }

    } else if (assembly_flag == e_eigvec_2) {
      if (_circuit_type == e_short_circuit) {
        r_postprocessing_data.eigvec_2.reinit(this->_smoothing_dof_handler.n_dofs());
        r_postprocessing_data.eigvec_2 = reduced_smoothing_solution;

        std::vector<std::string> sol_names(1, "eigvec_0_2");
        std::vector<DataComponentInterpretation::DataComponentInterpretation>
            sol_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

        r_evp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, sol_names,
                                                           sol_data_component_interpretation,
                                                           &this->_smoothing_dof_handler);
      }
      else if (_circuit_type == e_open_circuit) {
        a_postprocessing_data.eigvec_2.reinit(this->_smoothing_dof_handler.n_dofs());
        a_postprocessing_data.eigvec_2 = reduced_smoothing_solution;

        std::vector<std::string> sol_names(1, "eigvec_0_2");
        std::vector<DataComponentInterpretation::DataComponentInterpretation>
            sol_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

        a_evp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, sol_names,
                                                           sol_data_component_interpretation,
                                                           &this->_smoothing_dof_handler);
      }

    } else if (assembly_flag == e_eigvec_3) {
      if (_circuit_type == e_short_circuit) {
        r_postprocessing_data.eigvec_3.reinit(this->_smoothing_dof_handler.n_dofs());
        r_postprocessing_data.eigvec_3 = reduced_smoothing_solution;

        std::vector<std::string> sol_names(1, "eigvec_0_3");
        std::vector<DataComponentInterpretation::DataComponentInterpretation>
            sol_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

        r_evp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, sol_names,
                                                           sol_data_component_interpretation,
                                                           &this->_smoothing_dof_handler);
      }
      else if (_circuit_type == e_open_circuit) {
        a_postprocessing_data.eigvec_3.reinit(this->_smoothing_dof_handler.n_dofs());
        a_postprocessing_data.eigvec_3 = reduced_smoothing_solution;

        std::vector<std::string> sol_names(1, "eigvec_0_3");
        std::vector<DataComponentInterpretation::DataComponentInterpretation>
            sol_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

        a_evp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, sol_names,
                                                           sol_data_component_interpretation,
                                                           &this->_smoothing_dof_handler);
      }
    } else if (assembly_flag == e_grad_eigpotential_1) {
      if (_circuit_type == e_short_circuit) {
        r_postprocessing_data.grad_eigpotential_1.reinit(this->_smoothing_dof_handler.n_dofs());
        r_postprocessing_data.grad_eigpotential_1 = reduced_smoothing_solution;

        std::vector<std::string> sol_names(1, "grad_eigpotential_1");
        std::vector<DataComponentInterpretation::DataComponentInterpretation>
            sol_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

        r_evp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, sol_names,
                                                           sol_data_component_interpretation,
                                                           &this->_smoothing_dof_handler);
      }
      else if (_circuit_type == e_open_circuit) {
        a_postprocessing_data.grad_eigpotential_1.reinit(this->_smoothing_dof_handler.n_dofs());
        a_postprocessing_data.grad_eigpotential_1 = reduced_smoothing_solution;

        std::vector<std::string> sol_names(1, "grad_eigpotential_1");
        std::vector<DataComponentInterpretation::DataComponentInterpretation>
            sol_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

        a_evp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, sol_names,
                                                           sol_data_component_interpretation,
                                                           &this->_smoothing_dof_handler);
      }
    } else if (assembly_flag == e_grad_eigpotential_2) {
      if (_circuit_type == e_short_circuit) {
        r_postprocessing_data.grad_eigpotential_2.reinit(this->_smoothing_dof_handler.n_dofs());
        r_postprocessing_data.grad_eigpotential_2 = reduced_smoothing_solution;

        std::vector<std::string> sol_names(1, "grad_eigpotential_2");
        std::vector<DataComponentInterpretation::DataComponentInterpretation>
            sol_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

        r_evp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, sol_names,
                                                           sol_data_component_interpretation,
                                                           &this->_smoothing_dof_handler);
      }
      else if (_circuit_type == e_open_circuit) {
        a_postprocessing_data.grad_eigpotential_2.reinit(this->_smoothing_dof_handler.n_dofs());
        a_postprocessing_data.grad_eigpotential_2 = reduced_smoothing_solution;

        std::vector<std::string> sol_names(1, "grad_eigpotential_2");
        std::vector<DataComponentInterpretation::DataComponentInterpretation>
            sol_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

        a_evp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, sol_names,
                                                           sol_data_component_interpretation,
                                                           &this->_smoothing_dof_handler);
      }
    } else if (assembly_flag == e_grad_eigpotential_3) {
      if (_circuit_type == e_short_circuit) {
        r_postprocessing_data.grad_eigpotential_3.reinit(this->_smoothing_dof_handler.n_dofs());
        r_postprocessing_data.grad_eigpotential_3 = reduced_smoothing_solution;

        std::vector<std::string> sol_names(1, "grad_eigpotential_3");
        std::vector<DataComponentInterpretation::DataComponentInterpretation>
            sol_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

        r_evp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, sol_names,
                                                           sol_data_component_interpretation,
                                                           &this->_smoothing_dof_handler);
      }
      else if (_circuit_type == e_open_circuit) {
        a_postprocessing_data.grad_eigpotential_3.reinit(this->_smoothing_dof_handler.n_dofs());
        a_postprocessing_data.grad_eigpotential_3 = reduced_smoothing_solution;

        std::vector<std::string> sol_names(1, "grad_eigpotential_3");
        std::vector<DataComponentInterpretation::DataComponentInterpretation>
            sol_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

        a_evp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, sol_names,
                                                           sol_data_component_interpretation,
                                                           &this->_smoothing_dof_handler);
      }
    } else if (assembly_flag == e_eigpotential) {
      if (_circuit_type == e_short_circuit) {
        r_postprocessing_data.eigpotential.reinit(this->_smoothing_dof_handler.n_dofs());
        r_postprocessing_data.eigpotential = reduced_smoothing_solution;

        std::vector<std::string> sol_names(1, "eigpotential_0");
        std::vector<DataComponentInterpretation::DataComponentInterpretation>
            sol_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

        r_evp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, sol_names,
                                                           sol_data_component_interpretation,
                                                           &this->_smoothing_dof_handler);
      }
      else if (_circuit_type == e_open_circuit) {
        a_postprocessing_data.eigpotential.reinit(this->_smoothing_dof_handler.n_dofs());
        a_postprocessing_data.eigpotential = reduced_smoothing_solution;

        std::vector<std::string> sol_names(1, "eigpotential_0");
        std::vector<DataComponentInterpretation::DataComponentInterpretation>
            sol_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

        a_evp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, sol_names,
                                                           sol_data_component_interpretation,
                                                           &this->_smoothing_dof_handler);
      }
    } else if (assembly_flag == e_strain_energy) {
      if (_circuit_type == e_short_circuit) {
        r_postprocessing_data.strain_energy.reinit(this->_smoothing_dof_handler.n_dofs());
        r_postprocessing_data.strain_energy = reduced_smoothing_solution;

        std::vector<std::string> sol_names(1, "strain_energy_0");
        std::vector<DataComponentInterpretation::DataComponentInterpretation>
            sol_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

        r_evp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, sol_names,
                                                           sol_data_component_interpretation,
                                                           &this->_smoothing_dof_handler);
      }
      else if (_circuit_type == e_open_circuit) {
        a_postprocessing_data.strain_energy.reinit(this->_smoothing_dof_handler.n_dofs());
        a_postprocessing_data.strain_energy = reduced_smoothing_solution;

        std::vector<std::string> sol_names(1, "strain_energy_0");
        std::vector<DataComponentInterpretation::DataComponentInterpretation>
            sol_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

        a_evp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, sol_names,
                                                           sol_data_component_interpretation,
                                                           &this->_smoothing_dof_handler);
      }
    }
  }

} // end of StructuralOptimization namespace

template
class StructuralOptimization::EddBimorphPiezoNormalModes<2>;

template
class StructuralOptimization::EddBimorphPiezoNormalModes<3>;

