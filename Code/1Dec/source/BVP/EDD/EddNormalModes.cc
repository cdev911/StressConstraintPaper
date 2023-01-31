// C++ headers

// Deal.II headers

// Project headers
#include <EddNormalModes.h>

namespace StructuralOptimization {

  template<int dim>
  EddNormalModes<dim>::EddNormalModes(Parameter &par_, Mesh<dim> &mesh_)
      :
      EddBVP_<dim>(par_, mesh_),
      mpi_communicator(par_.mpi_communicator),
      n_mpi_processes(par_.n_mpi_processes),
      this_mpi_process(par_.this_mpi_process),
      pcout(par_.pcout),
      compute_timer(par_.compute_timer),
      _fe_void(FE_Nothing<dim>(), dim),
      _fe_solid(FE_Q<dim>(par_.data.poly_degree), dim),
      _fe_shape(FE_Q<dim - 1, dim>(1), dim),
      _mat(par_.data),
      bvp_output(par_.data, par_.mpi_communicator, par_.compute_timer, "edd", *mesh_.base) {
    // From this point remember in all collections the first item is void and the 2nd item is solid.
    _fe_collection.push_back(_fe_void);
    _fe_collection.push_back(_fe_solid);

    if ( par_.data.problem_type != "edd" )
      bvp_output.SwitchOffOutput();

  }

  template<int dim>
  EddNormalModes<dim>::~EddNormalModes() {
    this->_dof_handler_base.clear();
    this->_dof_handler_shape.clear();
    this->_smoothing_dof_handler.clear();
  }

  template<int dim>
  void EddNormalModes<dim>::Run() {
    _SetupSystem();
    _AssembleStiffnessMass();
    _InitializeEigenvectors();
    _Solve();
    _Postprocess();
    _OutputResults();
  } // end of run

  template<int dim>
  void EddNormalModes<dim>::_SetupSystem() {

    TimerOutput::Scope t(compute_timer, "EddNormalModes<dim>::_SetupSystem");

    this->_n_modes = this->data.n_modes;

    // Setting active fe index
    /** Loop over all the cells in hp_dof_handler_hold_all and check if cell
    * is outside or inside using the _cell_is_outside(cell) or _cell_is_inside(cell)
    * function and set the flag cell->set_active_fe_index(0) or cell->set_active_fe_index(1)*/
    for (const auto &cell : this->_dof_handler_base.active_cell_iterators()) {
      if (!cell->is_locally_owned())
        continue;
      if (EddTools::CellIsOutside<dim>(cell))
        cell->set_active_fe_index(0);
      else if (EddTools::CellIsInside<dim>(cell))
        cell->set_active_fe_index(1);
      else
        std::cerr << __FILE__ << ":" << __LINE__ << "| Cell is neither inside nor outside" << std::endl;
    }

    this->_dof_handler_base.distribute_dofs(_fe_collection);
    this->_dof_handler_shape.distribute_dofs(_fe_shape);

    // Locally owned and locally relevant dofs
    this->_locally_owned_dofs = this->_dof_handler_base.locally_owned_dofs();
    DoFTools::extract_locally_relevant_dofs(this->_dof_handler_base, this->_locally_relevant_dofs);

    // Setup constraints
    this->_constraints.clear();
    this->shape_constraints.clear();

    this->_constraints.reinit(this->_locally_relevant_dofs);

    DoFTools::make_hanging_node_constraints(this->_dof_handler_base, this->_constraints);
    DoFTools::make_hanging_node_constraints(this->_dof_handler_shape, this->shape_constraints);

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
        true),
                ExcMessage(
                    "AffineConstraints object contains inconsistencies!"));
#endif

    this->_constraints.close();

    // Setup sparsity pattern
    DynamicSparsityPattern dsp(this->_locally_relevant_dofs);
    DoFTools::make_sparsity_pattern(this->_dof_handler_base, dsp, this->_constraints, true);

    SparsityTools::distribute_sparsity_pattern(
        dsp,
        this->_locally_owned_dofs,
        mpi_communicator,
        this->_locally_relevant_dofs);

    // Initialize the matrices in current processor using the sparsity pattern
    this->_stiffness_matrix.reinit(this->_locally_owned_dofs, this->_locally_owned_dofs, dsp, this->mpi_communicator);
    this->_mass_matrix.reinit(this->_locally_owned_dofs, this->_locally_owned_dofs, dsp, this->mpi_communicator);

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
    }
    this->shape_constraints.close();

    this->SetupSmoothingSystem();
    _SetupQPointHistory();
  } // end of _SetupSystem() function

  template<int dim>
  void EddNormalModes<dim>::_SetupQPointHistory() {
    std::vector<QPointHistory> tmp;
    tmp.swap(quadrature_point_history);

    QGauss<dim> solid_quadrature(this->_fe_solid.degree + 1);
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
  void EddNormalModes<dim>::_UpdateQPointHistory() {
    const QGauss<dim> void_quadrature(_fe_solid.degree + 1);
    const QGauss<dim> solid_quadrature(_fe_solid.degree + 1);

    hp::QCollection<dim> q_collection;
    q_collection.push_back(void_quadrature);
    q_collection.push_back(solid_quadrature);

    std::vector<Tensor<1, dim>> local_eigenvectors(solid_quadrature.size());
    std::vector<SymmetricTensor<2, dim>> local_eigvec_gradients(solid_quadrature.size());

    hp::FEValues<dim> fe_values_hp(_fe_collection, q_collection,
                                   update_values | update_quadrature_points | update_JxW_values | update_gradients);

    const FEValuesExtractors::Vector vec_extractor(0);

    Vector<double> eigenvector(this->_eigenvectors[0]);

    for (auto &cell : this->_dof_handler_base.active_cell_iterators()) {
      if (!cell->is_locally_owned()) {
        continue;
      }
      auto *local_quadrature_points_history = reinterpret_cast<QPointHistory *>(cell->user_pointer());

      fe_values_hp.reinit(cell);
      const FEValues<dim> &fe_values = fe_values_hp.get_present_fe_values();

      fe_values[vec_extractor].get_function_symmetric_gradients(eigenvector, local_eigvec_gradients);
      fe_values[vec_extractor].get_function_values(eigenvector, local_eigenvectors);

      for (unsigned int q = 0; q < solid_quadrature.size(); ++q) {
        local_quadrature_points_history[q].phi_grad = local_eigvec_gradients[q];
        local_quadrature_points_history[q].eigvec = local_eigenvectors[q];
      }
    }
  }

  template<>
  void EddNormalModes<2>::_DirichletPenaltyMatrix() {
    types::material_id dirichlet_id;
    Point<2> v1, v2, segment_p1, segment_p2;
    FullMatrix<double> cell_penalty_matrix;
    //Vector<double> cell_penalty_rhs;
    std::vector<unsigned int> local_dof_indices;

    typename hp::DoFHandler<2>::active_cell_iterator base_cell = _dof_handler_base.begin_active();

    // Loop over dirichlet boundary condition
    for (unsigned int id = 0; id < this->data.dbc_id.size(); ++id) {
      dirichlet_id = this->data.dbc_id[id];

      for (auto shape_cell : this->_dof_handler_shape.active_cell_iterators()) {
        if (shape_cell->material_id() == dirichlet_id) {
          v1 = shape_cell->vertex(0);
          v2 = shape_cell->vertex(1);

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

              double N_i, N_j, frac, d_ext;
              double segment_jacobian, segment_gauss_weight, segment_penalty;
              unsigned int dirichlet_comp, component_index_i, component_index_j;
              //double dirichlet_value;

              const unsigned int n_q_points = 2;
              const double frac_1 = 0.2113249;
              const double frac_2 = 0.7886751;

              cell_penalty_matrix.reinit(dofs_per_cell, dofs_per_cell);
              //cell_penalty_rhs.reinit(dofs_per_cell);
              unit_q_points.clear();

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
              }

              segment_jacobian = segment_p1.distance(segment_p2);
              segment_gauss_weight = .5;
              segment_penalty = data.penalty;

              dirichlet_comp = this->data.dbc_comp[id];
              //dirichlet_value = this->data.dbc_value[id];

              // integrate quadrature point contributions
              for (unsigned int q = 0; q < n_q_points; ++q) {
                tmp_unit_q_point = unit_q_points[q];

                for (unsigned int i = 0; i < dofs_per_cell; ++i) {
                  component_index_i = this->_fe_solid.system_to_component_index(i).first;
                  N_i = this->_fe_solid.shape_value(i, tmp_unit_q_point);
                  if (component_index_i == dirichlet_comp) {
                    /*cell_penalty_rhs(i) +=
                            N_i * dirichlet_value * segment_penalty * segment_gauss_weight *
                            segment_jacobian;*/

                    for (unsigned int j = 0; j < dofs_per_cell; ++j) {
                      component_index_j = this->_fe_solid.system_to_component_index(j).first;
                      N_j = this->_fe_solid.shape_value(j, tmp_unit_q_point);
                      if (component_index_j == dirichlet_comp) {
                        cell_penalty_matrix(i, j) +=
                            N_i * N_j * segment_penalty * segment_gauss_weight *
                            segment_jacobian;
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
                                                            this->_stiffness_matrix);

            }
          } // end of loop over base cell map
        } // end of if cell is dirichlet cell
      } // end of loop over shape cells
    } // end of loop over dirichlet id
  }

  template<>
  void EddNormalModes<3>::_DirichletPenaltyMatrix() {

    types::material_id dirichlet_id;
    Point<3> v1, v2, v3;
    Point<3> dummy_p1, dummy_p2;
    FullMatrix<double> cell_penalty_matrix;
    //Vector<double> cell_penalty_rhs;
    std::vector<unsigned int> local_dof_indices;
    std::vector<Point<3> > tmp_intersection_vertices;
    std::vector<std::vector<Point<3> > > subtriangulation;

    typename hp::DoFHandler<3>::active_cell_iterator base_cell = _dof_handler_base.begin_active();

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

            // loop over base cells that are intersected by corresponding dirichlet id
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
                  //cell_penalty_rhs.reinit(dofs_per_cell);

                  std::vector<Point<3> > tmp_tria;
                  std::vector<Point<3> > unit_q_points;
                  Tensor<1, 3> edge_a, edge_b, edge_c;
                  Point<3> q_point, unit_q_point;
                  unsigned int component_index_i, component_index_j;
                  double len_a, len_b, len_c, s;
                  double tmp_area, d_ext, N_i, N_j;

                  const unsigned int n_q_points = 3;
                  double gauss_weight = 1.0 / 3.0;
                  //double unit_tria_area = 0.5;
                  double segment_penalty = data.penalty;
                  unsigned int dirichlet_comp = data.dbc_comp[id];
                  //double dirichlet_value = data.dbc_value[id];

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
                    }

                    // loop over quadrature points of current tria and integrate penalty matrix contribution
                    for (unsigned int q = 0; q < n_q_points; ++q) {
                      unit_q_point = unit_q_points[q];

                      for (unsigned int i = 0; i < dofs_per_cell; ++i) {
                        component_index_i = this->_fe_solid.system_to_component_index(i).first;
                        N_i = this->_fe_solid.shape_value(i, unit_q_point);

                        if (component_index_i == dirichlet_comp) {
                          /*cell_penalty_rhs(i) +=
                                  N_i * dirichlet_value * segment_penalty * gauss_weight *
                                  tmp_area;*/

                          for (unsigned int j = 0; j < dofs_per_cell; ++j) {
                            component_index_j = this->_fe_solid.system_to_component_index(
                                j).first;
                            N_j = this->_fe_solid.shape_value(j, unit_q_point);
                            if (component_index_j == dirichlet_comp) {
                              cell_penalty_matrix(i, j) +=
                                  N_i * N_j * segment_penalty * gauss_weight *
                                  tmp_area;
                            }
                          }
                        }
                      }
                    }
                  }

                  if (subtriangulation.size() < 1)
                    std::cout << "subtriangulation.size(): " << subtriangulation.size()
                              << std::endl;

                  // add to system matrix..
                  local_dof_indices.resize(base_cell->get_fe().dofs_per_cell);
                  base_cell->get_dof_indices(local_dof_indices);

                  this->_constraints.distribute_local_to_global(cell_penalty_matrix,
                                                                local_dof_indices,
                                                                this->_stiffness_matrix);
                }
            }
          }
        }
      } // end of loop over shape cells
    } // end of loop over dirichlet id
  } // end of _DirichletPenaltyMatrix function

  template<int dim>
  void EddNormalModes<dim>::_AssembleStiffnessMass() {
    TimerOutput::Scope t(this->compute_timer, "EddNormalModes<dim>::_AssembleStiffnessMass");

    // Reset the system matrix and rhs vector
    this->_stiffness_matrix = 0.0;
    this->_mass_matrix = 0.0;

    // 2 different quadrature rules for inside and boundary cells,
    // For the inside cells, std quadrature formula,
    // For the boundary cells, we consider higher number of quadrature points
    QGauss<dim> quadrature_formula_inside(this->_fe_solid.degree + 1);
    QGauss<dim> quadrature_formula_void(1);
    QGauss<dim> quadrature_formula_boundary(this->data.cut_cell_quadrature);

    // We have 2 QCollection, for inside and boundary cells,
    // There are 2 FESystems in our problem, void and solid.
    // Remember the statement in constructor, in collection the first item is void, the next is solid.
    hp::QCollection<dim> q_collection_inside, q_collection_boundary;

    q_collection_inside.push_back(quadrature_formula_void); // void cells
    q_collection_inside.push_back(quadrature_formula_inside); // solid cells

    q_collection_boundary.push_back(quadrature_formula_void); // void cells
    q_collection_boundary.push_back(quadrature_formula_boundary); // solid cells

    // FEValues for inside
    hp::FEValues<dim> fe_values_hp_inside(this->_fe_collection, q_collection_inside,
                                          update_values | update_gradients | update_quadrature_points |
                                          update_JxW_values);

    // FEValues for boundary
    hp::FEValues<dim> fe_values_hp_boundary(this->_fe_collection, q_collection_boundary,
                                            update_values | update_gradients | update_quadrature_points |
                                            update_JxW_values);

    const FEValuesExtractors::Vector u_extractor(0);

    // Weak material contribution. 1 for inside q_points, 10e-3 or similar for outside q_points.
    double q_point_contribution;
    Point<dim> q_point; // This is used to determine if the q_point is inside or outside shape.

    unsigned int dofs_per_cell = this->_fe_solid.dofs_per_cell;

    // Variable to collect local cell contribution.
    FullMatrix<double> cell_stiffness_matrix(dofs_per_cell, dofs_per_cell);
    FullMatrix<double> cell_mass_matrix(dofs_per_cell, dofs_per_cell);

    std::vector<types::global_dof_index> local_dof_indices(dofs_per_cell);

    Tensor<4, dim> elasticity_tensor = _mat.GetElasticityTensor();
    const double density = _mat.GetDensity();

    for (const auto &cell : this->_dof_handler_base.active_cell_iterators()) {
      // if cell belong to some other domain, do nothing
      if (!cell->is_locally_owned())
        continue;

      cell_stiffness_matrix = 0.0;
      cell_mass_matrix = 0.0;

      fe_values_hp_inside.reinit(cell);
      fe_values_hp_boundary.reinit(cell);

      // Check if the cell is inside the domain, so after this condition we do not have to worry about the outside cells.
      if (EddTools::CellIsInside<dim>(cell)) {
        // Check if the cell is not boundary.
        if (cell->material_id() != e_boundary_cell) {
          const FEValues<dim> &fe_values_inside = fe_values_hp_inside.get_present_fe_values();

          for (unsigned int q = 0; q < fe_values_inside.n_quadrature_points; ++q) {
            for (unsigned int i = 0; i < dofs_per_cell; ++i) {
              Tensor<2, dim> Grad_N_i = fe_values_inside[u_extractor].gradient(i, q);
              Tensor<1, dim> N_i = fe_values_inside[u_extractor].value(i, q);
              for (unsigned int j = 0; j < dofs_per_cell; ++j) {
                Tensor<2, dim> Grad_N_j = fe_values_inside[u_extractor].gradient(j, q);
                Tensor<1, dim> N_j = fe_values_inside[u_extractor].value(j, q);
                cell_stiffness_matrix(i, j) +=
                    contract3(Grad_N_i, elasticity_tensor, Grad_N_j) * fe_values_inside.JxW(q);
                cell_mass_matrix(i, j) += density * N_i * N_j * fe_values_inside.JxW(q);

              }
            }
          } // end of loop over quadrature points
        }// end of cell->material_id() != 1

        // base cells intersected by shape: gauss-point oversampling
        if (cell->material_id() == e_boundary_cell) {

          const FEValues<dim> &fe_values_boundary = fe_values_hp_boundary.get_present_fe_values();
          for (unsigned int q = 0; q < fe_values_boundary.n_quadrature_points; ++q) {
            q_point = fe_values_boundary.quadrature_point(q);
            q_point_contribution = 1;

            if (!GeometryAlgorithms::PointInShape(q_point, this->_tria_shape, this->min_face_length_base))
              q_point_contribution = this->data.weak_material;

            for (unsigned int i = 0; i < dofs_per_cell; ++i) {
              Tensor<2, dim> Grad_N_i = fe_values_boundary[u_extractor].gradient(i, q);
              Tensor<1, dim> N_i = fe_values_boundary[u_extractor].value(i, q);
              for (unsigned int j = 0; j < dofs_per_cell; ++j) {
                Tensor<2, dim> Grad_N_j = fe_values_boundary[u_extractor].gradient(j, q);
                Tensor<1, dim> N_j = fe_values_boundary[u_extractor].value(j, q);
                cell_stiffness_matrix(i, j) +=
                    contract3(Grad_N_i, elasticity_tensor, Grad_N_j) * fe_values_boundary.JxW(q) *
                    q_point_contribution;
                cell_mass_matrix(i, j) += density * N_i * N_j * fe_values_boundary.JxW(q) *
                                          q_point_contribution;

              }
            }
          } // end of loop over quadrature points
        }// end of cell->material_id() == 1

        local_dof_indices.resize(cell->get_fe().dofs_per_cell);
        cell->get_dof_indices(local_dof_indices);

        this->_constraints.distribute_local_to_global(cell_stiffness_matrix,
                                                      local_dof_indices,
                                                      this->_stiffness_matrix);
        this->_constraints.distribute_local_to_global(cell_mass_matrix,
                                                      local_dof_indices,
                                                      this->_mass_matrix);

      }// end of _CellIsInside()

    }// end of loop over cells

    // Add the PenaltyMatrix to enforce Dirichlet boundary condition.
    _DirichletPenaltyMatrix();

    this->_stiffness_matrix.compress(VectorOperation::add);
    this->_mass_matrix.compress(VectorOperation::add);

  } // end of _AssembleSystem function

  template<int dim>
  void EddNormalModes<dim>::_Solve() {
    TimerOutput::Scope t(this->compute_timer, "EddNormalModes<dim>::_Solve");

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
      eigensolver->set_initial_space(this->_eigenvectors);

    // EPS_TARGET_MAGNITUDE used together with a spectral transformation
    eigensolver->set_which_eigenpairs(EPS_TARGET_MAGNITUDE);

    // Generalized Hermitian Eigenvalue Problem
    eigensolver->set_problem_type(EPS_GHEP);

    eigensolver->solve(this->_stiffness_matrix,
                       this->_mass_matrix,
                       this->_eigenvalues,
                       this->_eigenvectors,
                       this->_n_modes);

    for (unsigned int mode = 0; mode < this->_n_modes; ++mode)
      this->_constraints.distribute(this->_eigenvectors[mode]);

    if (this->this_mpi_process == 0) {
      std::cout << "N of iterations eigensolver: " << eigensolver_control.last_step() << std::endl;
      //std::cout << "N of iterations linear solver: " << linear_solver_control.last_step() << std::endl;
    }
#else
    std::cout << "Normal Modes not implemented for Trilinos." << std::endl;
#endif

  }

  template<int dim>
  void EddNormalModes<dim>::_Postprocess() {

    TimerOutput::Scope t(this->compute_timer, "EddNormalModes<dim>::_Postprocess");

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

      for (unsigned int i = e_eigvec_1; i <= e_eigvec_2; ++i) {
        _AssembleSmoothingRhs(i);
        this->SolveSmoothingSystem();
        _UpdatePostprocessingData(i);
      }
    }

    if (dim == 3) {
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

      for (unsigned int i = e_eigvec_1; i <= e_eigvec_3; ++i) {
        _AssembleSmoothingRhs(i);
        this->SolveSmoothingSystem();
        _UpdatePostprocessingData(i);
      }
    }
    _AssembleSmoothingRhs(e_strain_energy);
    this->SolveSmoothingSystem();
    _UpdatePostprocessingData(e_strain_energy);
  }

  template<int dim>
  void EddNormalModes<dim>::_AssembleSmoothingRhs(unsigned int assembly_flag) {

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

          if (assembly_flag == e_sym_grad_u_11)
            q_value = local_quadrature_points_history[q].phi_grad[0][0];
          else if (assembly_flag == e_sym_grad_u_12)
            q_value = local_quadrature_points_history[q].phi_grad[0][1];
          else if (assembly_flag == e_sym_grad_u_22)
            q_value = local_quadrature_points_history[q].phi_grad[1][1];

          else if (assembly_flag == e_sym_grad_u_13)
            q_value = local_quadrature_points_history[q].phi_grad[0][2];
          else if (assembly_flag == e_sym_grad_u_23)
            q_value = local_quadrature_points_history[q].phi_grad[1][2];
          else if (assembly_flag == e_sym_grad_u_33)
            q_value = local_quadrature_points_history[q].phi_grad[2][2];

          else if (assembly_flag == e_cauchy_s_11)
            q_value = local_quadrature_points_history[q].s[0][0];
          else if (assembly_flag == e_cauchy_s_12)
            q_value = local_quadrature_points_history[q].s[0][1];
          else if (assembly_flag == e_cauchy_s_22)
            q_value = local_quadrature_points_history[q].s[1][1];

          else if (assembly_flag == e_cauchy_s_13)
            q_value = local_quadrature_points_history[q].s[0][2];
          else if (assembly_flag == e_cauchy_s_23)
            q_value = local_quadrature_points_history[q].s[1][2];
          else if (assembly_flag == e_cauchy_s_33)
            q_value = local_quadrature_points_history[q].s[2][2];

          else if (assembly_flag == e_eigvec_1)
            q_value = local_quadrature_points_history[q].eigvec[0];
          else if (assembly_flag == e_eigvec_2)
            q_value = local_quadrature_points_history[q].eigvec[1];
          else if (assembly_flag == e_eigvec_3)
            q_value = local_quadrature_points_history[q].eigvec[2];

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
  void EddNormalModes<dim>::_UpdatePostprocessingData(unsigned int assembly_flag) {

    Vector<double> reduced_smoothing_solution(this->_smoothing_solution);

    if (assembly_flag == e_sym_grad_u_11) {
      postprocessing_data.base_phi_grad_11.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.base_phi_grad_11 = reduced_smoothing_solution;

      std::vector<std::string> sol_names(1, "phi_grad_11");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          sol_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, sol_names,
                                                       sol_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_sym_grad_u_12) {
      postprocessing_data.base_phi_grad_12.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.base_phi_grad_12 = reduced_smoothing_solution;

      std::vector<std::string> sol_names(1, "phi_grad_12");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          sol_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, sol_names,
                                                       sol_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_sym_grad_u_22) {
      postprocessing_data.base_phi_grad_22.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.base_phi_grad_22 = reduced_smoothing_solution;

      std::vector<std::string> sol_names(1, "phi_grad_22");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          sol_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, sol_names,
                                                       sol_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_sym_grad_u_13) {
      postprocessing_data.base_phi_grad_13.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.base_phi_grad_13 = reduced_smoothing_solution;

      std::vector<std::string> sol_names(1, "phi_grad_13");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          sol_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, sol_names,
                                                       sol_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_sym_grad_u_23) {
      postprocessing_data.base_phi_grad_23.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.base_phi_grad_23 = reduced_smoothing_solution;

      std::vector<std::string> sol_names(1, "phi_grad_23");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          sol_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, sol_names,
                                                       sol_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_sym_grad_u_33) {
      postprocessing_data.base_phi_grad_33.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.base_phi_grad_33 = reduced_smoothing_solution;

      std::vector<std::string> sol_names(1, "phi_grad_33");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          sol_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, sol_names,
                                                       sol_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_cauchy_s_11) {
      postprocessing_data.base_s_11.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.base_s_11 = reduced_smoothing_solution;

      std::vector<std::string> sol_names(1, "s_11");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          sol_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, sol_names,
                                                       sol_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_cauchy_s_12) {
      postprocessing_data.base_s_12.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.base_s_12 = reduced_smoothing_solution;

      std::vector<std::string> sol_names(1, "s_12");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          sol_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, sol_names,
                                                       sol_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_cauchy_s_22) {
      postprocessing_data.base_s_22.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.base_s_22 = reduced_smoothing_solution;

      std::vector<std::string> sol_names(1, "s_22");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          sol_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, sol_names,
                                                       sol_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_cauchy_s_13) {
      postprocessing_data.base_s_13.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.base_s_13 = reduced_smoothing_solution;

      std::vector<std::string> sol_names(1, "s_13");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          sol_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, sol_names,
                                                       sol_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_cauchy_s_23) {
      postprocessing_data.base_s_23.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.base_s_23 = reduced_smoothing_solution;

      std::vector<std::string> sol_names(1, "s_23");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          sol_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, sol_names,
                                                       sol_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_cauchy_s_33) {
      postprocessing_data.base_s_33.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.base_s_33 = reduced_smoothing_solution;

      std::vector<std::string> sol_names(1, "s_33");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          sol_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, sol_names,
                                                       sol_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);
    } else if (assembly_flag == e_eigvec_1) {
      postprocessing_data.eigvec_1.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.eigvec_1 = reduced_smoothing_solution;

      std::vector<std::string> sol_names(1, "eigvec_0_1");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          sol_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, sol_names,
                                                       sol_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_eigvec_2) {
      postprocessing_data.eigvec_2.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.eigvec_2 = reduced_smoothing_solution;

      std::vector<std::string> sol_names(1, "eigvec_0_2");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          sol_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, sol_names,
                                                       sol_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_eigvec_3) {
      postprocessing_data.eigvec_3.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.eigvec_3 = reduced_smoothing_solution;

      std::vector<std::string> sol_names(1, "eigvec_0_3");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          sol_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, sol_names,
                                                       sol_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);
    } else if (assembly_flag == e_strain_energy) {
      postprocessing_data.base_strain_energy.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.base_strain_energy = reduced_smoothing_solution;

      std::vector<std::string> sol_names(1, "strain_energy");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          sol_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, sol_names,
                                                       sol_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);
    }
  }

  template<int dim>
  void EddNormalModes<dim>::_OutputResults() {

    // pushing data to output vector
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
    bvp_output.template PushDataName<Vector<float>>(mat_id, data_names, data_component_interpretation,
                                                    &this->_dof_handler_base);

    if (this->this_mpi_process == 0)
      for (unsigned int i = 0; i < this->_eigenvalues.size(); ++i)
        std::cout << "      Eigenvalue " << i << " : " << this->_eigenvalues[i]
                  << std::endl;

    // Write the eigenvectors
    for (unsigned int i = 0; i < this->_eigenvectors.size(); ++i) {

      std::ostringstream vec_file_stream;
      vec_file_stream << "EigVec_" << i;
      std::string vec_file_name = vec_file_stream.str();

      std::vector<std::string> eigvec_names(dim, vec_file_name);
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          sol_data_component_interpretation(dim, DataComponentInterpretation::component_is_part_of_vector);

      bvp_output.template PushDataName<LA::MPI::Vector>(this->_eigenvectors[i], eigvec_names,
                                                                   sol_data_component_interpretation,
                                                                   &this->_dof_handler_base);
    }

    bvp_output.WriteDataOutput();
  }

  template<int dim>
  void EddNormalModes<dim>::_InitializeEigenvectors() {
    TimerOutput::Scope t(this->compute_timer, "EddNormalModes<dim>::_InitializeEigenvectors");

    Vector<double> diag_ratio(this->_locally_owned_dofs.n_elements());
    for (unsigned int i = 0; i < this->_locally_owned_dofs.n_elements(); ++i) {
      double id = this->_locally_owned_dofs.nth_index_in_set(i);
      diag_ratio[i] = this->_stiffness_matrix(id, id) / this->_mass_matrix(id, id);
    }

    std::vector<std::pair<unsigned int, double>> min_values(this->_n_modes, std::pair<unsigned int, double>(0,
                                                                                                            std::numeric_limits<double>::max()));
    for (unsigned int i = 0; i < this->_locally_owned_dofs.n_elements(); ++i) {
      for (unsigned int j = 1; j <= this->_n_modes; ++j) {
        if (diag_ratio[i] < min_values[this->_n_modes - j].second) {
          if (j == 1) {
            min_values[this->_n_modes - j].first = i;
            min_values[this->_n_modes - j].second = diag_ratio[i];
          } else {
            min_values[this->_n_modes - j + 1].first = min_values[this->_n_modes - j].first;
            min_values[this->_n_modes - j + 1].second = min_values[this->_n_modes - j].second;
            min_values[this->_n_modes - j].first = i;
            min_values[this->_n_modes - j].second = diag_ratio[i];
          }
        } else
          continue;
      }
    }

    this->_eigenvectors.resize(this->_n_modes);
    for (unsigned int i = 0; i < this->_n_modes; ++i) {
      this->_eigenvectors[i].reinit(this->_locally_owned_dofs,
                                    this->mpi_communicator); // without ghost

      for (unsigned int j = 0; j < this->_locally_owned_dofs.n_elements(); ++j) {
        double id = this->_locally_owned_dofs.nth_index_in_set(j);
        if (i == 0)
          this->_eigenvectors[i][id] = this->_mass_matrix(id, id);
        else {
          if (j == min_values[i - 1].first)
            this->_eigenvectors[i][id] = min_values[i - 1].second;
          else
            this->_eigenvectors[i][id] = 0.0;
        }
      }
      this->_eigenvectors[i].compress(dealii::VectorOperation::insert);
    }
    this->_eigenvalues.resize(this->_n_modes);
  }

  template<int dim>
  Vector<double> EddNormalModes<dim>::GetPostprocessingData(unsigned int &data_flag) {
    Vector<double> postprocessing_vector;
    if (data_flag == e_sym_grad_u_11) postprocessing_vector = postprocessing_data.base_phi_grad_11;
    else if (data_flag == e_sym_grad_u_12) postprocessing_vector = postprocessing_data.base_phi_grad_12;
    else if (data_flag == e_sym_grad_u_22) postprocessing_vector = postprocessing_data.base_phi_grad_22;
    else if (data_flag == e_sym_grad_u_13) postprocessing_vector = postprocessing_data.base_phi_grad_13;
    else if (data_flag == e_sym_grad_u_23) postprocessing_vector = postprocessing_data.base_phi_grad_23;
    else if (data_flag == e_sym_grad_u_33) postprocessing_vector = postprocessing_data.base_phi_grad_33;
    else if (data_flag == e_cauchy_s_11) postprocessing_vector = postprocessing_data.base_s_11;
    else if (data_flag == e_cauchy_s_12) postprocessing_vector = postprocessing_data.base_s_12;
    else if (data_flag == e_cauchy_s_22) postprocessing_vector = postprocessing_data.base_s_22;
    else if (data_flag == e_cauchy_s_13) postprocessing_vector = postprocessing_data.base_s_13;
    else if (data_flag == e_cauchy_s_23) postprocessing_vector = postprocessing_data.base_s_23;
    else if (data_flag == e_cauchy_s_33) postprocessing_vector = postprocessing_data.base_s_33;
    else if (data_flag == e_eigvec_1) postprocessing_vector = postprocessing_data.eigvec_1;
    else if (data_flag == e_eigvec_2) postprocessing_vector = postprocessing_data.eigvec_2;
    else if (data_flag == e_eigvec_3) postprocessing_vector = postprocessing_data.eigvec_3;
    else if (data_flag == e_strain_energy) postprocessing_vector = postprocessing_data.base_strain_energy;
    else throw std::runtime_error("Incorrect postprocessing data request.");
    return postprocessing_vector;
  }

  template<int dim>
  void EddNormalModes<dim>::GetAllOutputData(DataOutput<dim, BaseTriaType<dim>, hp::DoFHandler<dim>> &output) {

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

  }// end of function

  template<int dim>
  hp::FECollection<dim> EddNormalModes<dim>::GetBaseFE() {
    return _fe_collection;
  }

} // End of StructuralOptimization namespace

template
class StructuralOptimization::EddNormalModes<2>;

template
class StructuralOptimization::EddNormalModes<3>;
