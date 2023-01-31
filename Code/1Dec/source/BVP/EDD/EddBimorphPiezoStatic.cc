
// C++ headers

// Deal.II headers

// Project headers
#include <EddBimorphPiezoStatic.h>

namespace StructuralOptimization {

  template<int dim>
  EddBimorphPiezoStatic<dim>::EddBimorphPiezoStatic(Parameter &par_, Mesh<dim> &mesh_)
      :
      EddBimorphPiezo_<dim>(par_, mesh_),
      mpi_communicator(par_.mpi_communicator),
      n_mpi_processes(par_.n_mpi_processes),
      this_mpi_process(par_.this_mpi_process),
      pcout(par_.pcout),
      compute_timer(par_.compute_timer),
      bvp_output(par_.data, par_.mpi_communicator, par_.compute_timer, "edd-BPS", *mesh_.base) {
    if ( par_.data.problem_type != "edd" )
      bvp_output.SwitchOffOutput();
  }

  template<int dim>
  EddBimorphPiezoStatic<dim>::~EddBimorphPiezoStatic() {
    this->_dof_handler_base.clear();
    this->_dof_handler_shape.clear();
  }

  template<int dim>
  void EddBimorphPiezoStatic<dim>::_SetupConstraints() {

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

    // Constrain ungrounded electrode
    for (unsigned int id = 0; id < this->_upper_electrode.size() - 1; ++id) {
      electrode_constraints.add_line(this->_upper_electrode[id]);
      electrode_constraints.add_entry(this->_upper_electrode[id], this->_upper_electrode[this->_upper_electrode.size() - 1], 1);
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
    }

    this->shape_constraints.close();
  }

  template<int dim>
  void EddBimorphPiezoStatic<dim>::_SetupSystem() {

    // Now we get the locally owned dofs, that is the dofs that our local
    // to this processor. These dofs corresponding entries in the
    // matrix and vectors that we will write to.
    this->_locally_owned_dofs = this->_dof_handler_base.locally_owned_dofs();

    // In addition to the locally owned dofs, we also need the the locally
    // relevant dofs.  These are the dofs that have read access to and we
    // need in order to do computations on our processor, but, that
    // we do not have the ability to write to.
    DoFTools::extract_locally_relevant_dofs(this->_dof_handler_base, this->_locally_relevant_dofs);

    DynamicSparsityPattern dsp(this->_locally_relevant_dofs);
    DoFTools::make_sparsity_pattern(this->_dof_handler_base, dsp, this->_constraints, true);

    SparsityTools::distribute_sparsity_pattern(dsp,
                                               this->_locally_owned_dofs,
                                               mpi_communicator,
                                               this->_locally_relevant_dofs);
    this->_system_matrix.reinit(this->_locally_owned_dofs, this->_locally_owned_dofs, dsp, mpi_communicator);

    this->_system_rhs.reinit(this->_locally_owned_dofs, mpi_communicator);
    this->_solution.reinit(this->_locally_owned_dofs, this->_locally_relevant_dofs, mpi_communicator);

  } // end of _SetupSystem() function

  template<int dim>
  void EddBimorphPiezoStatic<dim>::_SetupQPointHistory() {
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
  void EddBimorphPiezoStatic<dim>::_UpdateQPointHistory() {
    const QGauss<dim> quadrature(this->_fe_solid_elast.degree + 1);

    hp::QCollection<dim> q_collection;
    q_collection.push_back(quadrature);
    q_collection.push_back(quadrature);
    q_collection.push_back(quadrature);

    std::vector<SymmetricTensor<2, dim>> local_displacement_gradients(quadrature.size());
    std::vector<Tensor<1, dim>> local_potential_gradients(quadrature.size());

    hp::FEValues<dim> fe_values_hp(this->_fe_collection, q_collection,
                                   update_values | update_quadrature_points | update_JxW_values | update_gradients);

    const FEValuesExtractors::Vector u_fe(0);
    const FEValuesExtractors::Scalar phi_fe(dim);

    for (auto &cell : this->_dof_handler_base.active_cell_iterators()) {
      if (!cell->is_locally_owned()) {
        continue;
      }
      auto *local_quadrature_points_history = reinterpret_cast<QPointHistory *>(cell->user_pointer());

      fe_values_hp.reinit(cell);
      const FEValues<dim> &fe_values = fe_values_hp.get_present_fe_values();
      fe_values[u_fe].get_function_symmetric_gradients(this->_solution, local_displacement_gradients);

      for (unsigned int q = 0; q < quadrature.size(); ++q) {
        SymmetricTensor<2, dim> sym_grad_U_ = local_displacement_gradients[q];
        local_quadrature_points_history[q].sym_grad_U = sym_grad_U_;
      }

      // Postprocessing of piezoelectric elements additionally involves data corresponding to potential DoF
      if (cell->active_fe_index() == 2) {

        fe_values[phi_fe].get_function_gradients(this->_solution, local_potential_gradients);

        for (unsigned int q = 0; q < quadrature.size(); ++q) {
          Tensor<1, dim> grad_phi_ = local_potential_gradients[q];
          local_quadrature_points_history[q].grad_phi = grad_phi_;
        }
      }

        // For purely elastic elements, assign the data corresponding to potential DoF with 0.0
      else if (cell->active_fe_index() == 1) {
        for (unsigned int q = 0; q < quadrature.size(); ++q) {
          local_quadrature_points_history[q].grad_phi = 0.0;
        }
      }
    }
  }


  template<>
  void EddBimorphPiezoStatic<2>::_DirichletPenaltyMatrix() {
    types::material_id dirichlet_id;
    Point<2> v1, v2, segment_p1, segment_p2;
    FullMatrix<double> cell_penalty_matrix;
    Vector<double> cell_penalty_rhs;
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
              double dirichlet_value = 0.0;

              const unsigned int n_q_points = 2;
              const double frac_1 = 0.2113249;
              const double frac_2 = 0.7886751;

              cell_penalty_matrix.reinit(dofs_per_cell, dofs_per_cell);
              cell_penalty_rhs.reinit(dofs_per_cell);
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
              dirichlet_value = this->data.dbc_value[id];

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

                      cell_penalty_rhs(i) +=
                          - N_i[component_index_i] * dirichlet_value * segment_penalty * elasticity_substrate_norm *
                          segment_gauss_weight * segment_jacobian;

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

                        cell_penalty_rhs(i) +=
                            N_i[component_index_i] * dirichlet_value * segment_penalty * elasticity_piezo_norm * segment_gauss_weight *
                            segment_jacobian;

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

                        cell_penalty_rhs(i) +=
                            N_i * dirichlet_value * segment_penalty * segment_gauss_weight * permittivity_norm *
                            segment_jacobian;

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
                                                            cell_penalty_rhs,
                                                            local_dof_indices,
                                                            this->_system_matrix,
                                                            this->_system_rhs);

            }
          } // end of loop over base cell map
        } // end of if cell is dirichlet cell
      } // end of loop over shape cells
    } // end of loop over dirichlet id

  }

  template<>
  void EddBimorphPiezoStatic<3>::_DirichletPenaltyMatrix() {

    types::material_id dirichlet_id;
    Point<3> v1, v2, v3;
    Point<3> dummy_p1, dummy_p2;
    FullMatrix<double> cell_penalty_matrix;
    Vector<double> cell_penalty_rhs;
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
                  cell_penalty_rhs.reinit(dofs_per_cell);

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
                  double dirichlet_value = data.dbc_value[id];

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

                            cell_penalty_rhs(i) +=
                                - N_i[component_index_i] * dirichlet_value * segment_penalty * elasticity_substrate_norm * gauss_weight *
                                tmp_area;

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

                              cell_penalty_rhs(i) +=
                                  N_i[component_index_i] * dirichlet_value * segment_penalty * elasticity_piezo_norm *
                                  gauss_weight * tmp_area;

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

                              cell_penalty_rhs(i) +=
                                  N_i * dirichlet_value * segment_penalty * permittivity_norm * gauss_weight *
                                  tmp_area;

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

                  Vector<double> dummy_cell_rhs(dofs_per_cell);
                  dummy_cell_rhs = 0.0;
                  this->_constraints.distribute_local_to_global(cell_penalty_matrix,
                                                                cell_penalty_rhs,
                                                                local_dof_indices,
                                                                this->_system_matrix,
                                                                this->_system_rhs);
                }
            }
          }
        }
      } // end of loop over shape cells
    } // end of loop over dirichlet id
  } // end of _DirichletPenaltyMatrix function

  template<int dim>
  void EddBimorphPiezoStatic<dim>::_AssembleSystem() {
    TimerOutput::Scope t(this->compute_timer, "EddBimorphPiezoStatic<dim>::_AssembleSystem");

    // Reset the system matrix and rhs vector
    this->_system_matrix = 0.0;
    this->_system_rhs = 0.0;

    // 2 different quadrature rules for inside and boundary cells,
    // For the inside cells, std quadrature formula,
    // For the boundary cells, we consider higher number of quadrature points
    QGauss<dim> quadrature_formula_inside(this->_fe_solid_elast.degree + 1);
    QGauss<dim> quadrature_formula_boundary(this->data.cut_cell_quadrature);

    // We have 2 QCollection, for inside and boundary cells,
    // There are 3 FESystems in our problem, void, solid elastic and solid piezoelectric.
    // Remember the statement in constructor, in collection the first item is void, the next are solids.
    hp::QCollection<dim> q_collection_inside, q_collection_boundary;

    q_collection_inside.push_back(quadrature_formula_inside); // void cells
    q_collection_inside.push_back(quadrature_formula_inside); // elastic cells
    q_collection_inside.push_back(quadrature_formula_inside); // piezo cells

    q_collection_boundary.push_back(quadrature_formula_inside); // void cells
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
    FullMatrix<double> cell_matrix;

    std::vector<types::global_dof_index> local_dof_indices;

    SymmetricTensor<4, dim> elasticity_tensor_substrate = this->_mat_elast.GetElasticityTensor();
    SymmetricTensor<4, dim> elasticity_tensor_piezo = this->_mat_piezo.GetElasticityTensor();
    Tensor<3, dim> piezo_tensor = this->_mat_piezo.GetPiezoTensor();
    SymmetricTensor<2, dim> permittivity_tensor = this->_mat_piezo.GetPermitivityTensorStressCharge();

    for (const auto &cell : this->_dof_handler_base.active_cell_iterators()) {
      // if cell belong to some other domain, do nothing
      if (!cell->is_locally_owned())
        continue;

      // Check if the cell is inside the domain, so after this condition we do not have to worry about the outside cells.
      if (EddTools::CellIsInside<dim>(cell)) {

        fe_values_hp_inside.reinit(cell);
        fe_values_hp_boundary.reinit(cell);

        const unsigned int dofs_per_cell = cell->get_fe().dofs_per_cell;

        cell_matrix.reinit(dofs_per_cell, dofs_per_cell);

        // Inner cell
        if (cell->material_id() == e_inside_cell || cell->material_id() == e_boundary_electrode_cell) {

          const FEValues<dim> &fe_values_inside = fe_values_hp_inside.get_present_fe_values();

          // Inner element quadrature rule
          for (unsigned int q = 0; q < fe_values_inside.n_quadrature_points; ++q) {

            // Substrate - purely elastic elements
            if (cell->active_fe_index() == 1) {

              for (unsigned int i = 0; i < dofs_per_cell; ++i) {
                SymmetricTensor<2, dim> Grad_N_i = fe_values_inside[u_fe].symmetric_gradient(i, q);
                for (unsigned int j = 0; j < dofs_per_cell; ++j) {
                  SymmetricTensor<2, dim> Grad_N_j = fe_values_inside[u_fe].symmetric_gradient(j, q);
                  cell_matrix(i, j) += Grad_N_i * elasticity_tensor_substrate * Grad_N_j * fe_values_inside.JxW(q);
                } // end of loop over j
              } // end of loop over i

            } // end of active_fe_index == 1

            // Piezoelectric elements
            if (cell->active_fe_index() == 2) {

              // The piezo layers are poled in opposite directions for series connection
              Tensor<3, dim> oriented_piezo_tensor = piezo_tensor;
              if (cell->user_flag_set())
                oriented_piezo_tensor *= -1;

              // K_u_u and K_u_phi Assembly
              for (unsigned int i = 0; i < dofs_per_cell; ++i) {
                const unsigned int i_group = this->_fe_solid_piezo.system_to_base_index(i).first.first;
                if (i_group == e_u_dof) {
                  SymmetricTensor<2, dim> Grad_N_i = fe_values_inside[u_fe].symmetric_gradient(i, q);
                  for (unsigned int j = 0; j < dofs_per_cell; ++j) {
                    const unsigned int j_group = this->_fe_solid_piezo.system_to_base_index(j).first.first;
                    // K_u_u assembly
                    if (j_group == e_u_dof) {
                      SymmetricTensor<2, dim> Grad_N_j = fe_values_inside[u_fe].symmetric_gradient(j, q);
                      cell_matrix(i, j) += Grad_N_i * elasticity_tensor_piezo * Grad_N_j *
                                           fe_values_inside.JxW(q);
                    } // end of j_group condition
                    // K_u_phi assembly
                    if (j_group == e_phi_dof) {
                      Tensor<1, dim> grad_N_j = fe_values_inside[phi_fe].gradient(j, q);

                      // Instead of a calling the "scalar_product()" function to double contract the non-symmetric
                      // tensor of rank 2 (grad_N_j * oriented_piezo_tensor) with a symmetric tensor of rank 2
                      // (Grad_N_i), we first symmetrize the non-symmetric tensor and then apply the * operator
                      // to double contract two symmetric tensors. This somehow gives a performance gain of around
                      // 10% for the whole assembly process
                      cell_matrix(i, j) +=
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
                      cell_matrix(i, j) +=
                          symmetrize(grad_N_i * oriented_piezo_tensor) * Grad_N_j * fe_values_inside.JxW(q);
                    } // end of j_group condition
                    // K_phi_phi Assembly
                    if (j_group == e_phi_dof) {
                      Tensor<1, dim> grad_N_j = fe_values_inside[phi_fe].gradient(j, q);
                      cell_matrix(i, j) -= grad_N_i * permittivity_tensor * grad_N_j *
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

              for (unsigned int i = 0; i < dofs_per_cell; ++i) {
                SymmetricTensor<2, dim> Grad_N_i = fe_values_boundary[u_fe].symmetric_gradient(i, q);
                for (unsigned int j = 0; j < dofs_per_cell; ++j) {
                  SymmetricTensor<2, dim> Grad_N_j = fe_values_boundary[u_fe].symmetric_gradient(j, q);
                  cell_matrix(i, j) += Grad_N_i * elasticity_tensor_substrate * Grad_N_j *
                      fe_values_boundary.JxW(q) * q_point_contribution;
                } // end of loop over j
              } // end of loop over i

            } // end of active_fe_index == 1

            // Piezoelectric elements
            if (cell->active_fe_index() == 2) {

              // The piezo layers are poled in opposite directions for series connection
              Tensor<3, dim> oriented_piezo_tensor = piezo_tensor;
              if (cell->user_flag_set())
                oriented_piezo_tensor *= -1;

              // K_u_u and K_u_phi Assembly
              for (unsigned int i = 0; i < dofs_per_cell; ++i) {
                const unsigned int i_group = this->_fe_solid_piezo.system_to_base_index(i).first.first;
                if (i_group == e_u_dof) {
                  SymmetricTensor<2, dim> Grad_N_i = fe_values_boundary[u_fe].symmetric_gradient(i, q);
                  for (unsigned int j = 0; j < dofs_per_cell; ++j) {
                    const unsigned int j_group = this->_fe_solid_piezo.system_to_base_index(j).first.first;
                    // K_u_u assembly
                    if (j_group == e_u_dof) {
                      SymmetricTensor<2, dim> Grad_N_j = fe_values_boundary[u_fe].symmetric_gradient(j, q);
                      cell_matrix(i, j) += Grad_N_i * elasticity_tensor_piezo * Grad_N_j *
                                           fe_values_boundary.JxW(q) * q_point_contribution;
                    } // end of j_group condition
                    // K_u_phi assembly
                    if (j_group == e_phi_dof) {
//                                        q_point_contribution *= this->data.unit_conversion_multiplier;
                      Tensor<1, dim> grad_N_j = fe_values_boundary[phi_fe].gradient(j, q);
                      cell_matrix(i, j) +=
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
                      cell_matrix(i, j) +=
                          symmetrize(grad_N_i * oriented_piezo_tensor) * Grad_N_j *
                          fe_values_boundary.JxW(q) * q_point_contribution;
                    } // end of j_group condition
                    // K_phi_phi Assembly
                    if (j_group == e_phi_dof) {
//                                        q_point_contribution *= this->data.unit_conversion_multiplier;
                      Tensor<1, dim> grad_N_j = fe_values_boundary[phi_fe].gradient(j, q);
                      cell_matrix(i, j) -= grad_N_i * permittivity_tensor * grad_N_j *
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

        Vector<double> dummy_cell_rhs(dofs_per_cell);
        dummy_cell_rhs = 0.0;

        this->_constraints.distribute_local_to_global(cell_matrix,
                                                      dummy_cell_rhs,
                                                      local_dof_indices,
                                                      this->_system_matrix,
                                                      this->_system_rhs);


      }// end of _CellIsInside()
    }// end of loop over cells

    // Add the PenaltyMatrix to enforce Dirichlet boundary condition.
    _DirichletPenaltyMatrix();

    this->_system_matrix.compress(VectorOperation::add);
    this->_system_rhs.compress(VectorOperation::add);

  } // end of _AssembleSystem function


  template<>
  void EddBimorphPiezoStatic<2>::_IntegrateCellRhs(typename hp::DoFHandler<2>::active_cell_iterator &cell,
                                                   Point<2> &segment_p1, Point<2> &segment_p2,
                                                   std::vector<std::vector<Point<2>>> &subtriangulation,
                                                   unsigned int &id,
                                                   Vector<double> &rhs) {
    (void)subtriangulation;

    unsigned int dofs_per_cell = cell->get_fe().dofs_per_cell;

    rhs.reinit(dofs_per_cell);

    Point<2> tmp_unit_q_point, tmp_q_point;
    std::vector<Point<2> > unit_q_points;

    double N_i, frac, d_ext;
    double segment_jacobian, segment_gauss_weight, neumann_magnitude;
    unsigned int neumann_comp, component_index;

    const unsigned int n_q_points = 2;
    const double frac_1 = 0.2113249;
    const double frac_2 = 0.7886751;

    unit_q_points.clear();

    // determine location of quadrature points within unit cell
    for (unsigned int q = 0; q < n_q_points; ++q) {
      frac = frac_1;
      if (q == 1)
        frac = frac_2;

      tmp_q_point = (1 - frac) * segment_p1;
      tmp_q_point += frac * segment_p2;

      if (!cell->point_inside(tmp_q_point))
        std::cout << "integration point not within cell domain.." << std::endl;

      // Todo this is only valid for base cells aligned with principal coordinate system
      for (unsigned int d = 0; d < 2; ++d) {
        d_ext = 2 * std::abs((cell->center()[d] - cell->vertex(0)[d]));
        tmp_unit_q_point[d] = (tmp_q_point[d] - cell->vertex(0)[d]) / d_ext;
      }

      unit_q_points.push_back(tmp_unit_q_point);
    }

    segment_jacobian = segment_p1.distance(segment_p2);
    segment_gauss_weight = .5;


    neumann_comp = data.nbc_comp[id];
    // For the electrical neumann boundary condition there is a negative sign.
    neumann_magnitude = this->data.nbc_value[id];


    // integrate quadrature point contributions
    for (unsigned int q = 0; q < n_q_points; ++q) {
      tmp_unit_q_point = unit_q_points[q];

      // Purely elastic elements
      // We use different FESystem for purely elastic and piezoelectric elements
      if (cell->active_fe_index() == 1) {

        for (unsigned int i = 0; i < dofs_per_cell; ++i) {
          component_index = this->_fe_solid_elast.system_to_component_index(i).first;
          if (component_index == neumann_comp) {
            N_i = this->_fe_solid_elast.shape_value(i, tmp_unit_q_point);
            rhs(i) += N_i * neumann_magnitude * segment_gauss_weight * segment_jacobian;
          }
        }

      }

      // Piezoelectric elements
      if (cell->active_fe_index() == 2) {

        for (unsigned int i = 0; i < dofs_per_cell; ++i) {
          component_index = this->_fe_solid_piezo.system_to_component_index(i).first;
          if (component_index == neumann_comp) {
            N_i = this->_fe_solid_piezo.shape_value(i, tmp_unit_q_point);
            rhs(i) += N_i * neumann_magnitude * segment_gauss_weight * segment_jacobian;
          }
        }

      }
    }
  }

  template<>
  void EddBimorphPiezoStatic<3>::_IntegrateCellRhs(typename hp::DoFHandler<3>::active_cell_iterator &cell,
                                                   Point<3> &segment_p1, Point<3> &segment_p2,
                                                   std::vector<std::vector<Point<3>>> &subtriangulation,
                                                   unsigned int &id,
                                                   Vector<double> &rhs) {
    // dim=3 --> ignore segment_p1, segment_p2 input
    segment_p1 = segment_p2;

    unsigned int dofs_per_cell = cell->get_fe().dofs_per_cell;

    rhs.reinit(dofs_per_cell);

    std::vector<Point<3> > tmp_tria;
    std::vector<Point<3> > unit_q_points;
    Tensor<1, 3> edge_a, edge_b, edge_c;
    Point<3> q_point, unit_q_point;
    unsigned int component_index;
    double len_a, len_b, len_c, s;
    double tmp_area, d_ext, N_i;

    const unsigned int n_q_points = 3;
    double gauss_weight = 1.0 / 3.0;
    double unit_tria_area = 0.5;
    double neumann_magnitude = data.nbc_value[id];
    std::vector<double> vec_neumann_magnitude;
    double tmp_value = 0.0;
    unsigned int neumann_comp = data.nbc_comp[id];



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
      vec_neumann_magnitude.clear();
      for (unsigned int q = 0; q < n_q_points; ++q) {
        if (q == 0)
          q_point = 0.5 * (tmp_tria[0] + tmp_tria[1]);
        else if (q == 1)
          q_point = 0.5 * (tmp_tria[0] + tmp_tria[2]);
        else if (q == 2)
          q_point = 0.5 * (tmp_tria[1] + tmp_tria[2]);

        for (unsigned int d = 0; d < 3; ++d) {
          d_ext = 2 * std::abs((cell->center()[d] - cell->vertex(0)[d]));
          unit_q_point[d] = (q_point[d] - cell->vertex(0)[d]) / d_ext;
        }

        tmp_value *= neumann_magnitude;
        vec_neumann_magnitude.push_back(tmp_value);

        unit_q_points.push_back(unit_q_point);
      }

      neumann_magnitude = this->data.nbc_value[id];
      neumann_comp = data.nbc_comp[id];

      // loop over quadrature points of current tria and integrate rhs contribution
      for (unsigned int q = 0; q < n_q_points; ++q) {
        unit_q_point = unit_q_points[q];

        // Purely elastic elements
        // We use different FESystem for purely elastic and piezoelectric elements
        if (cell->active_fe_index() == 1) {

          for (unsigned int i = 0; i < dofs_per_cell; ++i) {
            component_index = this->_fe_solid_elast.system_to_component_index(i).first;
            if (component_index == neumann_comp) {
              N_i = this->_fe_solid_elast.shape_value(i, unit_q_point);
              rhs(i) += N_i * neumann_magnitude * gauss_weight * unit_tria_area * tmp_area;
            }
          }

        }

        // Piezoelectric elements
        if (cell->active_fe_index() == 2) {

          for (unsigned int i = 0; i < dofs_per_cell; ++i) {
            component_index = this->_fe_solid_piezo.system_to_component_index(i).first;
            if (component_index == neumann_comp) {
              N_i = this->_fe_solid_piezo.shape_value(i, unit_q_point);
              rhs(i) += N_i * neumann_magnitude * gauss_weight * unit_tria_area * tmp_area;
            }
          }

        }
      }
    }
  }

  template<>
  void EddBimorphPiezoStatic<2>::_AssembleRhs() {
    TimerOutput::Scope t(this->compute_timer,
                         "EddBimorphPiezoStatic<dim>::_AssembleRhs");

    Vector<double> cell_rhs;
    std::vector<unsigned int> local_dof_indices;
    Point<2> v1, v2, segment_p1, segment_p2;
    std::vector<std::vector<Point<2>>> dummy_subtriangulation;

    unsigned int neumann_id = 0;

    typename hp::DoFHandler<2>::active_cell_iterator base_cell = _dof_handler_base.begin_active();

    // computing load area.
    // create a list of neumann_id with no repetation of nemann id.
    std::vector<int> unique_neumann_id = this->data.nbc_id;
    sort(unique_neumann_id.begin(), unique_neumann_id.end());
    unique_neumann_id.erase(std::unique(unique_neumann_id.begin(), unique_neumann_id.end()),
                            unique_neumann_id.end());

    // create a map with neumann id vs load area
    std::map<int, double> nemann_id_area;
    for (auto neumann_id: unique_neumann_id)
      nemann_id_area[neumann_id] = 0.0;

    for (const auto &shape_cell : this->_dof_handler_shape.active_cell_iterators()) {
      for (auto neumann_id: unique_neumann_id) {
        if (shape_cell->material_id() == (unsigned int) neumann_id) {
          nemann_id_area[neumann_id] += shape_cell->measure();
        }
      }
    }


    // loop over neumann boundary
    for (unsigned int id = 0; id < data.nbc_id.size(); ++id) {
      neumann_id = data.nbc_id[id];

      for (const auto &shape_cell : this->_dof_handler_shape.active_cell_iterators()) {
        if (shape_cell->material_id() == neumann_id) {
          v1 = shape_cell->vertex(0);
          v2 = shape_cell->vertex(1);

          for (unsigned int c = 0; c < this->boundary_cell_assignment[neumann_id].size(); ++c) {
            base_cell = this->boundary_cell_assignment[neumann_id][c];

            if (!base_cell->is_locally_owned())
              continue;

            if (EddTools::BaseCellIsCutByShapeCell(base_cell, v1, v2)) {
              // determine segment_p1 and segment_p2
              EddTools::DetermineCellIntersectionSegment(base_cell, v1, v2, segment_p1, segment_p2);

              // integrate cell contribution from segment_p1 to segment_p2..
              _IntegrateCellRhs(base_cell, segment_p1, segment_p2, dummy_subtriangulation, id, cell_rhs);

              cell_rhs /= nemann_id_area[neumann_id];

              // add cell contribution to system rhs
              local_dof_indices.resize(base_cell->get_fe().dofs_per_cell);
              base_cell->get_dof_indices(local_dof_indices);
              this->_constraints.distribute_local_to_global(cell_rhs, local_dof_indices, this->_system_rhs);
            }
          }
        }
      }
    }

    this->_system_rhs.compress(VectorOperation::add);

  }

  template<>
  void EddBimorphPiezoStatic<3>::_AssembleRhs() {
    TimerOutput::Scope t(this->compute_timer,
                         "EddBimorphPiezoStatic<dim>::_AssembleRhs");

    Vector<double> cell_rhs;
    std::vector<unsigned int> local_dof_indices;
    std::vector<Point<3> > tmp_intersection_vertices;
    std::vector<std::vector<Point<3>>> subtriangulation;
    Point<3> v1, v2, v3;
    Point<3> dummy_p1, dummy_p2;
    Tensor<1, 3> edge_a, edge_b, edge_c;
    double len_a, len_b, len_c, s;

    unsigned int neumann_id = 0;

    typename hp::DoFHandler<3>::active_cell_iterator base_cell = _dof_handler_base.begin_active();

    // computing load area.
    // create a list of neumann_id with no repetation of nemann id.
    std::vector<int> unique_neumann_id = this->data.nbc_id;
    sort(unique_neumann_id.begin(), unique_neumann_id.end());
    unique_neumann_id.erase(std::unique(unique_neumann_id.begin(), unique_neumann_id.end()),
                            unique_neumann_id.end());

    // create a map with neumann id vs load area
    std::map<int, double> nemann_id_area;
    for (auto neumann_id: unique_neumann_id)
      nemann_id_area[neumann_id] = 0.0;

    for (const auto &shape_cell : this->_dof_handler_shape.active_cell_iterators()) {
      for (auto neumann_id: unique_neumann_id) {
        if (shape_cell->material_id() == (unsigned int) neumann_id) {
          for (unsigned int tria = 0; tria < 2; ++tria) {
            v1 = shape_cell->vertex(0);

            if (tria == 0) {
              v2 = shape_cell->vertex(1);
              v3 = shape_cell->vertex(3);
            } else if (tria > 0) {
              v2 = shape_cell->vertex(3);
              v3 = shape_cell->vertex(2);
            }

            edge_a = v2 - v1;
            edge_b = v3 - v1;
            edge_c = v3 - v2;

            len_a = edge_a.norm();
            len_b = edge_b.norm();
            len_c = edge_c.norm();

            s = 0.5 * (len_a + len_b + len_c);
            nemann_id_area[neumann_id] += std::pow(s * (s - len_a) * (s - len_b) * (s - len_c), 0.5);
          }
        }
      }
    }

    // loop over neumann boundary
    for (unsigned int id = 0; id < data.nbc_id.size(); ++id) {
      neumann_id = data.nbc_id[id];

      for (const auto &shape_cell : this->_dof_handler_shape.active_cell_iterators()) {
        if (shape_cell->material_id() == neumann_id) {
          for (unsigned int tria = 0; tria < 2; ++tria) {
            v1 = shape_cell->vertex(0);

            if (tria == 0) {
              v2 = shape_cell->vertex(1);
              v3 = shape_cell->vertex(3);
            } else if (tria > 0) {
              v2 = shape_cell->vertex(3);
              v3 = shape_cell->vertex(2);
            }

            for (unsigned int c = 0; c < this->boundary_cell_assignment[neumann_id].size(); ++c) {
              base_cell = this->boundary_cell_assignment[neumann_id][c];

              if (!base_cell->is_locally_owned())
                continue;

              if (EddTools::BaseCellIsCutByShapeTria(base_cell, v1, v2, v3, tmp_intersection_vertices))
                if (tmp_intersection_vertices.size() > 2) {
                  EddTools::TriangulateIntersectionVertices(tmp_intersection_vertices, subtriangulation);
                  _IntegrateCellRhs(base_cell, dummy_p1, dummy_p2, subtriangulation, id, cell_rhs);

                  cell_rhs /= nemann_id_area[neumann_id];
                  if (subtriangulation.size() < 1)
                    std::cout << "subtriangulation.size(): " << subtriangulation.size()
                              << std::endl;

                  // add cell contribution to system rhs
                  local_dof_indices.resize(base_cell->get_fe().dofs_per_cell);
                  base_cell->get_dof_indices(local_dof_indices);
                  this->_constraints.distribute_local_to_global(cell_rhs, local_dof_indices,
                                                                this->_system_rhs);
                }
            }
          }
        }
      }
    }

    this->_system_rhs.compress(VectorOperation::add);

  }

  template<int dim>
  void EddBimorphPiezoStatic<dim>::_SolveSystem() {
    TimerOutput::Scope t(this->compute_timer, "EddBimorphPiezoStatic<dim>::_SolveSystem");

    LA::MPI::Vector completely_distributed_solution(this->_system_rhs);
    completely_distributed_solution = 0.0;
    this->_constraints.set_zero(completely_distributed_solution);

    this->SolveLinearSystem(this->_system_matrix, completely_distributed_solution, this->_system_rhs);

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
                                                                    &this->_dof_handler_base);
    bvp_output.template PushDataName<LA::MPI::Vector>(this->_solution, sol_names,
                                                                    sol_data_component_interpretation,
                                                                    &this->_dof_handler_base);

  }


  template<int dim>
  void EddBimorphPiezoStatic<dim>::_Postprocess() {

    TimerOutput::Scope t(this->compute_timer, "EddBimorphPiezoStatic<dim>::_Postprocess");

    _UpdateQPointHistory();
    this->AssembleSmoothingMatrix();

    if (dim == 2) {
      for (unsigned int i = e_sym_grad_u_11; i <= e_sym_grad_u_22; ++i) {
        _AssembleSmoothingRhs(i);
        this->SolveSmoothingSystem();
        _UpdatePostprocessingData(i);
      }
      for (unsigned int i = e_grad_potential_1; i <= e_grad_potential_2; ++i) {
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
      for (unsigned int i = e_grad_potential_1; i <= e_grad_potential_3; ++i) {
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
  void EddBimorphPiezoStatic<dim>::_AssembleSmoothingRhs(unsigned int assembly_flag) {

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
      this->_smoothing_constraints.distribute_local_to_global(cell_rhs, local_dof_indices, this->_smoothing_rhs);
    }
    this->_smoothing_rhs.compress(VectorOperation::add);
  }

  template<int dim>
  void EddBimorphPiezoStatic<dim>::_UpdatePostprocessingData(unsigned int assembly_flag) {

    Vector<double> reduced_smoothing_solution(this->_smoothing_solution);

    if (assembly_flag == e_sym_grad_u_11) {
      postprocessing_data.base_sym_grad_U_11.reinit(this->_dof_handler_base.n_dofs());
      postprocessing_data.base_sym_grad_U_11 = reduced_smoothing_solution;

      std::vector<std::string> vec_names(1, "sym_grad_U_11");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_sym_grad_u_12) {
      postprocessing_data.base_sym_grad_U_12.reinit(this->_dof_handler_base.n_dofs());
      postprocessing_data.base_sym_grad_U_12 = reduced_smoothing_solution;

      std::vector<std::string> vec_names(1, "sym_grad_U_12");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_sym_grad_u_22) {
      postprocessing_data.base_sym_grad_U_22.reinit(this->_dof_handler_base.n_dofs());
      postprocessing_data.base_sym_grad_U_22 = reduced_smoothing_solution;

      std::vector<std::string> vec_names(1, "sym_grad_U_22");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_grad_potential_1) {
      postprocessing_data.base_grad_phi_1.reinit(this->_dof_handler_base.n_dofs());
      postprocessing_data.base_grad_phi_1 = reduced_smoothing_solution;

      std::vector<std::string> vec_names(1, "grad_phi_1");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_grad_potential_2) {
      postprocessing_data.base_grad_phi_2.reinit(this->_dof_handler_base.n_dofs());
      postprocessing_data.base_grad_phi_2 = reduced_smoothing_solution;

      std::vector<std::string> vec_names(1, "grad_phi_2");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_sym_grad_u_13) {
      postprocessing_data.base_sym_grad_U_13.reinit(this->_dof_handler_base.n_dofs());
      postprocessing_data.base_sym_grad_U_13 = reduced_smoothing_solution;

      std::vector<std::string> vec_names(1, "sym_grad_U_13");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_sym_grad_u_23) {
      postprocessing_data.base_sym_grad_U_23.reinit(this->_dof_handler_base.n_dofs());
      postprocessing_data.base_sym_grad_U_23 = reduced_smoothing_solution;

      std::vector<std::string> vec_names(1, "sym_grad_U_23");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_sym_grad_u_33) {
      postprocessing_data.base_sym_grad_U_33.reinit(this->_dof_handler_base.n_dofs());
      postprocessing_data.base_sym_grad_U_33 = reduced_smoothing_solution;

      std::vector<std::string> vec_names(1, "sym_grad_U_33");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_grad_potential_3) {
      postprocessing_data.base_grad_phi_3.reinit(this->_dof_handler_base.n_dofs());
      postprocessing_data.base_grad_phi_3 = reduced_smoothing_solution;

      std::vector<std::string> vec_names(1, "grad_phi_3");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    }
  }


  template<int dim>
  void EddBimorphPiezoStatic<dim>::Run() {

    unsigned int ts = 0;
    double time = 0, dt = 100, end_time = 1;
    this->_Setup();
    _OutputResults(ts);
    ++ts;

    for (; time <= end_time; ++ts, time += dt) {

      _AssembleSystem();
      _AssembleRhs();
      _SolveSystem();
      //_Postprocess();
      _OutputResults(ts);
    } // end loop over time steps
    if (this->data.verbose)
      pcout << "Solved: EddBimorphPiezoStatic<dim> " << std::endl;
  } // end of run

  template<int dim>
  Vector<double> EddBimorphPiezoStatic<dim>::GetPostprocessingData(unsigned int &data_flag) {
    Vector<double> postprocessing_vector;
    if (data_flag == e_sym_grad_u_11) postprocessing_vector = postprocessing_data.base_sym_grad_U_11;
    else if (data_flag == e_sym_grad_u_12) postprocessing_vector = postprocessing_data.base_sym_grad_U_12;
    else if (data_flag == e_sym_grad_u_22) postprocessing_vector = postprocessing_data.base_sym_grad_U_22;
    else if (data_flag == e_sym_grad_u_13) postprocessing_vector = postprocessing_data.base_sym_grad_U_13;
    else if (data_flag == e_sym_grad_u_23) postprocessing_vector = postprocessing_data.base_sym_grad_U_23;
    else if (data_flag == e_sym_grad_u_33) postprocessing_vector = postprocessing_data.base_sym_grad_U_33;
    else if (data_flag == e_grad_potential_1) postprocessing_vector = postprocessing_data.base_grad_phi_1;
    else if (data_flag == e_grad_potential_2) postprocessing_vector = postprocessing_data.base_grad_phi_2;
    else if (data_flag == e_grad_potential_3) postprocessing_vector = postprocessing_data.base_grad_phi_3;
    else std::cerr << "Incorrect postprocessing data request." << std::endl;
    return postprocessing_vector;
  }


  template<int dim>
  void EddBimorphPiezoStatic<dim>::_OutputResults(const unsigned int cycle) {
    TimerOutput::Scope t(this->compute_timer,
                         "EddBimorphPiezoStatic<dim>::_OutputResults");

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

    std::vector<std::string> data_names(1, "mat_id");
    std::vector<DataComponentInterpretation::DataComponentInterpretation>
        data_component_interpretation(DataComponentInterpretation::component_is_scalar);
    bvp_output.template PushDataName<Vector<float>>(mat_id, data_names, data_component_interpretation,
                                                    &this->_dof_handler_base);

    std::vector<std::string> data_names_active_fe(1, "active_fe_index");
    bvp_output.template PushDataName<Vector<float>>(active_fe_indices, data_names_active_fe,
                                                    data_component_interpretation,
                                                    &this->_dof_handler_base);

    bvp_output.WriteDataOutput(cycle);

  }

} // end of StructuralOptimization namespace

template
class StructuralOptimization::EddBimorphPiezoStatic<2>;

template
class StructuralOptimization::EddBimorphPiezoStatic<3>;
