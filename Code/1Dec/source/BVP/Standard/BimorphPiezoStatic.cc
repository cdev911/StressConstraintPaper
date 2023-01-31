// C++ headers

// Deal.II headers

// Project headers
#include <BimorphPiezoStatic.h>

namespace StructuralOptimization {

  template<int dim>
  BimorphPiezoStatic<dim>::BimorphPiezoStatic(Parameter &par_, Mesh<dim> &mesh_)
      : BimorphPiezo_<dim>(par_, mesh_),
        bvp_output(par_.data, par_.mpi_communicator, par_.compute_timer, "bvp-bps", *mesh_.domain) {}

  template<int dim>
  BimorphPiezoStatic<dim>::~BimorphPiezoStatic() {
    this->_dof_handler.clear();
  }

  template<int dim>
  void BimorphPiezoStatic<dim>::_SetupSystem() {
    DynamicSparsityPattern dsp(this->_dof_handler.n_dofs(), this->_dof_handler.n_dofs());
    DoFTools::make_sparsity_pattern(this->_dof_handler, dsp, this->_constraints, false);

    const std::vector<IndexSet> locally_owned_dofs_per_proc = DoFTools::locally_owned_dofs_per_subdomain(
        this->_dof_handler);
    const IndexSet locally_owned_dofs = locally_owned_dofs_per_proc[this->this_mpi_process];

   this->_system_matrix.reinit(locally_owned_dofs, locally_owned_dofs, dsp, this->mpi_communicator);
    _solution.reinit(locally_owned_dofs, this->mpi_communicator);
   this->_system_rhs.reinit(locally_owned_dofs, this->mpi_communicator);
  }

  template<int dim>
  void BimorphPiezoStatic<dim>::_AssembleSystem() {
    TimerOutput::Scope t(this->compute_timer, "BimorphPiezoStatic<dim>::_AssembleSystem");

   this->_system_matrix = 0.0;
   this->_system_rhs = 0.0;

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
    FullMatrix<double> cell_matrix;
    std::vector<types::global_dof_index> local_dof_indices;

    SymmetricTensor<4, dim> elasticity_tensor_e = this->_mat_elast.GetElasticityTensorSym();
    SymmetricTensor<4, dim> elasticity_tensor_p = this->_mat_piezo.GetElasticityTensor();
    Tensor<3, dim> piezo_tensor = this->_mat_piezo.GetPiezoTensor();
    SymmetricTensor<2, dim> permittivity_tensor = this->_mat_piezo.GetPermitivityTensorStressCharge();

    for (const auto &cell : this->_dof_handler.active_cell_iterators()) {
      // if cell belong to some other domain, do nothing
      if (cell->subdomain_id() != this->this_mpi_process)
        continue;

      hp_fe_values.reinit(cell);
      const FEValues<dim> &fe_values = hp_fe_values.get_present_fe_values();

      // Depending on the type of material, different number of dofs per cell is returned
      const unsigned int dofs_per_cell = cell->get_fe().dofs_per_cell;

      cell_matrix.reinit(dofs_per_cell, dofs_per_cell);

      n_q_points = fe_values.n_quadrature_points;

      // Elastic material
      if (cell->active_fe_index() == 0) {

        for (unsigned int q = 0; q < n_q_points; ++q) {
          for (unsigned int i = 0; i < dofs_per_cell; ++i) {
            SymmetricTensor<2, dim> Grad_N_i = fe_values[u_fe].symmetric_gradient(i, q);
            for (unsigned int j = 0; j < dofs_per_cell; ++j) {
              SymmetricTensor<2, dim> Grad_N_j = fe_values[u_fe].symmetric_gradient(j, q);
              cell_matrix(i, j) += Grad_N_i * elasticity_tensor_e * Grad_N_j * fe_values.JxW(q);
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
              for (unsigned int j = 0; j < dofs_per_cell; ++j) {
                const unsigned int j_group = this->_fe_piezo.system_to_base_index(j).first.first;

                // K_uu Assembly
                if (j_group == e_u_dof) {
                  SymmetricTensor<2, dim> Grad_N_j = fe_values[u_fe].symmetric_gradient(j, q);
                  cell_matrix(i, j) += Grad_N_i * elasticity_tensor_p * Grad_N_j * fe_values.JxW(q);
                } // end of j_group condition

                  // K_u_phi Assembly
                else if (j_group == e_phi_dof) {
                  Tensor<1, dim> grad_N_j = fe_values[phi_fe].gradient(j, q);
                  cell_matrix(i, j) += contract3(grad_N_j, oriented_piezo_tensor, Grad_N_i) * fe_values.JxW(q);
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
                  cell_matrix(i, j) += contract3(grad_N_i, oriented_piezo_tensor, Grad_N_j) * fe_values.JxW(q);
                } // end of j_group condition

                  // K_phi_phi assembly
                else if (j_group == e_phi_dof) {
                  Tensor<1, dim> grad_N_j = fe_values[phi_fe].gradient(j, q);
                  cell_matrix(i, j) -= grad_N_i * permittivity_tensor * grad_N_j * fe_values.JxW(q);
                } // end of j_group condition

              } // end of loop over j
            } // end of i_group if condition

          } // end of loop over i

        } // end of loop over quadrature points

      } // End of piezoelectric material

      local_dof_indices.resize(dofs_per_cell);
      cell->get_dof_indices(local_dof_indices);

      Vector<double> dummy_cell_rhs(dofs_per_cell);
      dummy_cell_rhs = 0.0;

      this->_constraints.distribute_local_to_global(cell_matrix, dummy_cell_rhs, local_dof_indices,this->_system_matrix,
                                             this->_system_rhs);
    }// end of loop over cells
   this->_system_matrix.compress(VectorOperation::add);
   this->_system_rhs.compress(VectorOperation::add);
  }

  template<int dim>
  void BimorphPiezoStatic<dim>::_AssembleRhs() {
    TimerOutput::Scope t(this->compute_timer,
                         "BimorphPiezoStatic<dim>::_AssembleRhs");

    // if no neumann boundary condition, do nothing.
    if (this->data.nbc_id.size() == 0)
      return;

    const QGauss<dim - 1> face_quadrature_e(this->_fe_elast.degree * 2 + 1);
    const QGauss<dim - 1> face_quadrature_p(this->_fe_piezo.degree * 2 + 1);

    hp::QCollection<dim - 1> q_face_collection;

    q_face_collection.push_back(face_quadrature_e);
    q_face_collection.push_back(face_quadrature_p);


    hp::FEFaceValues<dim> hp_fe_face_values(this->_fe_collection, q_face_collection,
                                            update_values | update_quadrature_points | update_JxW_values);

    unsigned int n_q_points;
    std::vector<unsigned int> local_dof_indices;
    Vector<double> cell_rhs;
    FullMatrix<double> dummy_cell_matrix;

    unsigned int neumann_id = 0;
    int neumann_comp = 0;

    PROJ_MPI_BARRIER

    //actual run to assemble rhs vector
    for (const auto &cell : this->_dof_handler.active_cell_iterators()) {
      // if cell belong to some other domain, do nothing
      if (cell->subdomain_id() != this->this_mpi_process)
        continue;

      const unsigned int dofs_per_cell = cell->get_fe().dofs_per_cell;
      cell_rhs.reinit(dofs_per_cell);
      dummy_cell_matrix.reinit(dofs_per_cell, dofs_per_cell);

      if (cell->at_boundary()) {
        for (unsigned int f = 0; f < GeometryInfo<dim>::faces_per_cell; ++f) {

          hp_fe_face_values.reinit(cell, f);
          const FEFaceValues<dim> &fe_face_values = hp_fe_face_values.get_present_fe_values();
          n_q_points = fe_face_values.n_quadrature_points;

          for (unsigned int id = 0; id < this->data.nbc_id.size(); ++id) {
            neumann_id = this->data.nbc_id[id];
            neumann_comp = this->data.nbc_comp[id];
            if (cell->face(f)->boundary_id() == neumann_id) {
              for (unsigned int q_point = 0; q_point < n_q_points; ++q_point) {
                for (unsigned int i = 0; i < dofs_per_cell; ++i) {

                  int component_i;
                  if (cell->active_fe_index() == 0)
                    component_i = this->_fe_elast.system_to_component_index(i).first;
                  else
                    component_i = this->_fe_piezo.system_to_component_index(i).first;

                  if (component_i == neumann_comp)
                    cell_rhs(i) +=
                        this->data.nbc_value[id] * fe_face_values.shape_value(i, q_point) *
                        fe_face_values.JxW(q_point);
                }
              }
            }
          }
        }
      }
      local_dof_indices.resize(dofs_per_cell);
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
  void BimorphPiezoStatic<dim>::_SolveSystem() {
    TimerOutput::Scope t(this->compute_timer, "BimorphPiezoStatic<dim>::_SolveSystem");

    LA::MPI::Vector completely_distributed_solution(this->_system_rhs);
    completely_distributed_solution = 0.0;
    this->_constraints.set_zero(completely_distributed_solution);

    //_constraints.set_zero(_solution);

    this->_SolveLinearSystem(this->_system_matrix, completely_distributed_solution,this->_system_rhs);

    //Vector<double> localized_solution(_solution);

    this->_constraints.distribute(completely_distributed_solution);

    _solution = completely_distributed_solution;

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
    bvp_output.template PushDataName<LA::MPI::Vector>(_solution, sol_names,
                                                                    sol_data_component_interpretation,
                                                                    &this->_dof_handler);

  }

  template<int dim>
  void BimorphPiezoStatic<dim>::Run(const unsigned int mode) {
    (void) mode;
    this->_Setup();
    _AssembleSystem();
    _AssembleRhs();
    _SolveSystem();
    _OutputResults();
  } // end of run

  template<int dim>
  void BimorphPiezoStatic<dim>::_OutputResults() {
    TimerOutput::Scope t(this->compute_timer, "BimorphPiezoStatic<dim>::_OutputResults");
    bvp_output.WriteDataOutput();
  }

} // end of StructuralOptimization namespace

template
class StructuralOptimization::BVP_<2>;

template
class StructuralOptimization::BVP_<3>;

template
class StructuralOptimization::BimorphPiezoStatic<2>;

template
class StructuralOptimization::BimorphPiezoStatic<3>;

