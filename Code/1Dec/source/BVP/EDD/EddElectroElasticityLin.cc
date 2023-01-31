// C++ headers

// Deal.II headers

// Project headers
#include <EddElectroElasticityLin.h>

namespace StructuralOptimization {

  template<int dim>
  EddElectroElasticityLin<dim>::EddElectroElasticityLin(Parameter &par_, Mesh<dim> &mesh_)
      :
      EddBVP_<dim>(par_, mesh_),
      mpi_communicator(par_.mpi_communicator),
      n_mpi_processes(par_.n_mpi_processes),
      this_mpi_process(par_.this_mpi_process),
      pcout(par_.pcout),
      compute_timer(par_.compute_timer),
      _fe_void(FE_Nothing<dim>(), dim, // displacement
               FE_Nothing<dim>(), 1),  // potential,
      _fe_solid(FE_Q<dim>(par_.data.poly_degree), dim, // displacement
                FE_Q<dim>(par_.data.poly_degree), 1),  // potential,
      _fe_shape(FE_Q<dim - 1, dim>(1), dim),
      _mat(par_.data),
      bvp_output(par_.data, par_.mpi_communicator, par_.compute_timer, "edd-LEE", *mesh_.base) {
    // From this point remember in all collections the first item is void and the 2nd item is solid.
    _fe_collection.push_back(_fe_void);
    _fe_collection.push_back(_fe_solid);

    if ( par_.data.problem_type != "edd" )
      bvp_output.SwitchOffOutput();

  }

  template<int dim>
  EddElectroElasticityLin<dim>::~EddElectroElasticityLin() {
    this->_dof_handler_base.clear();
    this->_dof_handler_shape.clear();
    this->_smoothing_dof_handler.clear();
  }

  template<int dim>
  void EddElectroElasticityLin<dim>::_SetupElectrodes() {
    _inside_electrode.clear();
    _outside_electrode.clear();

    unsigned int potential_dof = dim;

    std::vector<bool> dof_touched(this->_dof_handler_base.n_dofs());

    typename hp::DoFHandler<dim>::active_cell_iterator base_cell = this->_dof_handler_base.begin_active();

    // Loop over electrode boundary condition
    for (const auto & e_id : this->data.ec_id) {

      for (auto shape_cell : this->_dof_handler_shape.active_cell_iterators()) {
        if ((int)shape_cell->material_id() == e_id) {

          // loop over base cells that are intersected by corresponding electrode id
          for (unsigned int c = 0; c < this->boundary_cell_assignment[e_id].size(); ++c) {
            base_cell = this->boundary_cell_assignment[e_id][c];

            for (unsigned int v = 0; v < GeometryInfo<dim>::vertices_per_cell; ++v) {
              unsigned int dof_index = base_cell->vertex_dof_index(v, potential_dof, base_cell->active_fe_index());
              if (dof_touched[dof_index])
                continue;
              dof_touched[dof_index] = true;

              if(GeometryAlgorithms::PointInShape(base_cell->vertex(v), this->_tria_shape, this->min_face_length_base))
                _inside_electrode.push_back(dof_index);
              else
                _outside_electrode.push_back(dof_index);
            } // loop over cell vertices
          } // end of loop over base cells
        } // end of if dirichlet_id
      } // end of loop over shape cells
    } // end of loop over Boundary ID
    PROJ_MPI_BARRIER
  }

  template<int dim>
  void EddElectroElasticityLin<dim>::_SetupSystem() {

    TimerOutput::Scope t(compute_timer, "EddElectroElasticityLin<dim>::_SetupSystem");

    // Setting active fe index
    /** Loop over all the cells in hp_dof_handler_hold_all and check if cell
    * is outside or inside using the _cell_is_outside(cell) or _cell_is_inside(cell)
    * function and set the flag cell->set_active_fe_index(0) or cell->set_active_fe_index(1)*/
    for (const auto &cell : this->_dof_handler_base.active_cell_iterators()) {
      if (!cell->is_locally_owned())
        continue;
      if(cell->material_id() == e_outside_cell)
        continue;
      if (EddTools::CellIsOutside<dim>(cell))
        cell->set_active_fe_index(0);
      else if (EddTools::CellIsInside<dim>(cell))
        cell->set_active_fe_index(1);
      else
        std::cerr << __FILE__ << ":" << __LINE__ << "| Cell is neither inside nor outside" << std::endl;
    }
    this->_dof_handler_base.distribute_dofs(this->_fe_collection);
    this->_dof_handler_shape.distribute_dofs(this->_fe_shape);

    // Now we get the locally owned dofs, that is the dofs that our local
    // to this processor. These dofs corresponding entries in the
    // matrix and vectors that we will write to.
    this->_locally_owned_dofs = this->_dof_handler_base.locally_owned_dofs();

    // In additon to the locally owned dofs, we also need the the locally
    // relevant dofs.  These are the dofs that have read access to and we
    // need in order to do computations on our processor, but, that
    // we do not have the ability to write to.
    DoFTools::extract_locally_relevant_dofs(this->_dof_handler_base, this->_locally_relevant_dofs);

    this->_solution.reinit(this->_locally_owned_dofs, this->_locally_relevant_dofs, mpi_communicator);
    this->_system_rhs.reinit(this->_locally_owned_dofs, mpi_communicator);

    // Postprocessing smoothing vectors
    this->_smoothing_solution.reinit(this->_locally_owned_dofs, this->_locally_relevant_dofs, mpi_communicator);
    this->_smoothing_rhs.reinit(this->_locally_owned_dofs, mpi_communicator);

    this->_constraints.clear();
    this->shape_constraints.clear();

//    this->_constraints.reinit(this->_locally_relevant_dofs);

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
        /*verbose=*/true),
                ExcMessage(
                    "AffineConstraints object contains inconsistencies!"));
#endif

    if(this->data.ec_id.size() != 0) {
      // Electrode constraint
      _SetupElectrodes();
      // We create another constraints object to build the electrode constraints, since there might be some
      // conflicts with the hanging node constraints. We resolve these conflicts by prioritizing
      // the electrode constraints using the flag "right_object_wins" in the merge function.
      AffineConstraints<double> electrode_constraints;
      // inside electrode
      for (unsigned int id = 0; id < _inside_electrode.size() - 1 ; ++id) {
        electrode_constraints.add_line(_inside_electrode[id]);
        electrode_constraints.add_entry(_inside_electrode[id], _inside_electrode[_inside_electrode.size() - 1], 1);
      }
      // outside electrodes
      for (unsigned int id = 0; id < _outside_electrode.size() - 1 ; ++id) {
        electrode_constraints.add_line(_outside_electrode[id]);
        electrode_constraints.add_entry(_outside_electrode[id], _outside_electrode[_outside_electrode.size() - 1], 1);
      }
      electrode_constraints.close();
      this->_constraints.merge(electrode_constraints,
                               AffineConstraints<double>::MergeConflictBehavior::right_object_wins);
    }
    PROJ_MPI_BARRIER
    this->_constraints.close();

    DynamicSparsityPattern dsp(this->_locally_relevant_dofs);
    DoFTools::make_sparsity_pattern(this->_dof_handler_base, dsp, this->_constraints, true);
    SparsityTools::distribute_sparsity_pattern(dsp,
                                               this->_locally_owned_dofs,
                                               mpi_communicator,
                                               this->_locally_relevant_dofs);
    this->_system_matrix.reinit(this->_locally_owned_dofs, this->_locally_owned_dofs, dsp, mpi_communicator);

    // Postprocessing smoothing matrix
    this->_smoothing_matrix.reinit(this->_locally_owned_dofs, this->_locally_owned_dofs, dsp, mpi_communicator);

    unsigned int dof_index;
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
  void EddElectroElasticityLin<dim>::_SetupQPointHistory() {
    std::vector<QPointHistory> tmp;
    tmp.swap(quadrature_point_history);

    QGauss<dim> solid_quadrature(_fe_solid.degree + 1);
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
  void EddElectroElasticityLin<dim>::_UpdateQPointHistory() {
    const QGauss<dim> void_quadrature(_fe_solid.degree + 1);
    const QGauss<dim> solid_quadrature(_fe_solid.degree + 1);

    hp::QCollection<dim> q_collection;
    q_collection.push_back(void_quadrature);
    q_collection.push_back(solid_quadrature);

    std::vector<SymmetricTensor<2, dim>> local_displacement_gradients(solid_quadrature.size());
    std::vector<Tensor<1, dim>> local_potential_gradients(solid_quadrature.size());

    hp::FEValues<dim> fe_values_hp(_fe_collection, q_collection,
                                   update_values | update_quadrature_points | update_JxW_values | update_gradients);

    const FEValuesExtractors::Vector u_fe(0);
    const FEValuesExtractors::Scalar phi_fe(dim);

    SymmetricTensor<4, dim> elasticity_tensor = _mat.GetElasticityTensor();
    SymmetricTensor<2, dim> permittivity_tensor = _mat.GetPermitivityTensorStressCharge();

    for (auto &cell : this->_dof_handler_base.active_cell_iterators()) {
      if (!cell->is_locally_owned())
        continue;
      if(cell->material_id() == e_outside_cell)
        continue;
      auto *local_quadrature_points_history = reinterpret_cast<QPointHistory *>(cell->user_pointer());

      fe_values_hp.reinit(cell);
      const FEValues<dim> &fe_values = fe_values_hp.get_present_fe_values();
      fe_values[u_fe].get_function_symmetric_gradients(this->_solution, local_displacement_gradients);
      fe_values[phi_fe].get_function_gradients(this->_solution, local_potential_gradients);

      for (unsigned int q = 0; q < solid_quadrature.size(); ++q) {
        SymmetricTensor<2, dim> sym_grad_U_ = local_displacement_gradients[q];
        Tensor<1, dim> grad_phi_ = local_potential_gradients[q];
        local_quadrature_points_history[q].sym_grad_U = sym_grad_U_;
        local_quadrature_points_history[q].grad_phi = grad_phi_;
        double strain_energy_at_q = 0.5 * contract3(sym_grad_U_, elasticity_tensor, sym_grad_U_);
        double electric_energy_at_q = 0.5 * contract3(grad_phi_, permittivity_tensor, grad_phi_);
        local_quadrature_points_history[q].strain_energy = strain_energy_at_q;
        local_quadrature_points_history[q].electric_energy = electric_energy_at_q;
      }
    }
  }


  template<>
  void EddElectroElasticityLin<2>::_DirichletPenaltyMatrix() {
    types::material_id dirichlet_id;
    Point<2> v1, v2, segment_p1, segment_p2;
    FullMatrix<double> cell_penalty_matrix;
    Vector<double> cell_penalty_rhs;
    std::vector<unsigned int> local_dof_indices;

    const double permittivity_norm = _mat.GetPermitivityTensorNorm();
    const double elasticity_norm = _mat.GetElasticityTensorNorm();

    typename hp::DoFHandler<2>::active_cell_iterator base_cell = this->_dof_handler_base.begin_active();

    // Loop over dirichlet boundary condition
    for (unsigned int id = 0; id < this->data.dbc_id.size(); ++id) {
      dirichlet_id = this->data.dbc_id[id];

      for (auto shape_cell : this->_dof_handler_shape.active_cell_iterators()) {
        if (shape_cell->material_id() == dirichlet_id) {
          v1 = shape_cell->vertex(0);
          v2 = shape_cell->vertex(1);

          // loop over hda cells that are intersected by corresponding dirichlet id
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
              double segment_jacobian, segment_gauss_weight;
              unsigned int dirichlet_comp, component_index_i, component_index_j;
              double dirichlet_value = 0.0;

              const unsigned int n_q_points = 2;
              const double frac_1 = 0.2113249;
              const double frac_2 = 0.7886751;

              cell_penalty_matrix.reinit(dofs_per_cell, dofs_per_cell);
              cell_penalty_rhs.reinit(dofs_per_cell);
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

              dirichlet_comp = this->data.dbc_comp[id];
              dirichlet_value = this->data.dbc_value[id];

              // integrate quadrature point contributions
              for (unsigned int q = 0; q < n_q_points; ++q) {
                tmp_unit_q_point = unit_q_points[q];

                for (unsigned int i = 0; i < dofs_per_cell; ++i) {
                  const unsigned int i_group = _fe_solid.system_to_base_index(i).first.first;
                  double segment_penalty = data.penalty;
                  if (i_group == e_phi_dof)
                    segment_penalty *= permittivity_norm;
                  else if(i_group == e_u_dof)
                    segment_penalty *= elasticity_norm;

                  component_index_i = _fe_solid.system_to_component_index(i).first;
                  N_i = _fe_solid.shape_value(i, tmp_unit_q_point);
                  if (component_index_i == dirichlet_comp) {
                    cell_penalty_rhs(i) +=
                        N_i * dirichlet_value * segment_penalty * segment_gauss_weight *
                        segment_jacobian;

                    for (unsigned int j = 0; j < dofs_per_cell; ++j) {
                      component_index_j = _fe_solid.system_to_component_index(j).first;
                      N_j = _fe_solid.shape_value(j, tmp_unit_q_point);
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
  void EddElectroElasticityLin<3>::_DirichletPenaltyMatrix() {

    types::material_id dirichlet_id;
    Point<3> v1, v2, v3;
    Point<3> dummy_p1, dummy_p2;
    FullMatrix<double> cell_penalty_matrix;
    Vector<double> cell_penalty_rhs;
    std::vector<unsigned int> local_dof_indices;
    std::vector<Point<3> > tmp_intersection_vertices;
    std::vector<std::vector<Point<3> > > subtriangulation;

    const double permittivity_norm = _mat.GetPermitivityTensorNorm();
    const double elasticity_norm = _mat.GetElasticityTensorNorm();

    typename hp::DoFHandler<3>::active_cell_iterator base_cell = this->_dof_handler_base.begin_active();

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
                  Tensor<1, 3> edge_a, edge_b, edge_c;
                  Point<3> q_point, unit_q_point;
                  unsigned int component_index_i, component_index_j;
                  double len_a, len_b, len_c, s;
                  double tmp_area, d_ext, N_i, N_j;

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
                        const unsigned int i_group = _fe_solid.system_to_base_index(i).first.first;
                        double segment_penalty = data.penalty;
                        if (i_group == e_phi_dof)
                          segment_penalty *= permittivity_norm;
                        else if(i_group == e_u_dof)
                          segment_penalty *= elasticity_norm;

                        component_index_i = _fe_solid.system_to_component_index(i).first;
                        N_i = _fe_solid.shape_value(i, unit_q_point);

                        if (component_index_i == dirichlet_comp) {
                          cell_penalty_rhs(i) -=
                              N_i * dirichlet_value * segment_penalty * gauss_weight *
                              tmp_area;

                          for (unsigned int j = 0; j < dofs_per_cell; ++j) {
                            component_index_j = _fe_solid.system_to_component_index(
                                j).first;
                            N_j = _fe_solid.shape_value(j, unit_q_point);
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

  template<>
  void EddElectroElasticityLin<2>::_SpringStiffnessMatrix() {

    throw std::runtime_error("refer EddElasticityLin<2>::_SpringStiffnessMatrix and fix this.");
//
//    types::material_id spring_id;
//    Point<2> v1, v2, segment_p1, segment_p2;
//    FullMatrix<double> cell_penalty_matrix;
//    std::vector<unsigned int> local_dof_indices;
//
//    typename hp::DoFHandler<2>::active_cell_iterator base_cell = this->_dof_handler_base.begin_active();
//
//    // Loop over spring locations.
//    for (unsigned int id = 0; id < this->data.fi_bnd_id.size(); ++id) {
//      spring_id = this->data.fi_bnd_id[id];
//      for (auto shape_cell : this->_dof_handler_shape.active_cell_iterators()) {
//        if (shape_cell->material_id() == spring_id) {
//          v1 = shape_cell->vertex(0);
//          v2 = shape_cell->vertex(1);
//
//          // loop over hda cells that are intersected by corresponding spring id
//          for (unsigned int c = 0; c < this->boundary_cell_assignment[spring_id].size(); ++c) {
//            base_cell = this->boundary_cell_assignment[spring_id][c];
//            if (!base_cell->is_locally_owned())
//              continue;
//
//            // check if this particular cell is intersected with the shape cell.
//            if (EddTools::BaseCellIsCutByShapeCell(base_cell, v1, v2)) {
//              // Find the segment of line v1-v2 is insterseted by base_cell, the segment is made of point segment_p1-segment-p2
//              EddTools::DetermineCellIntersectionSegment(base_cell, v1, v2, segment_p1, segment_p2);
//
//              // Integrate_cell_penalty_matrix
//              unsigned int dofs_per_cell = base_cell->get_fe().dofs_per_cell;
//
//              Point<2> tmp_unit_q_point, tmp_q_point;
//              std::vector<Point<2> > unit_q_points;
//
//              double N_i, N_j, frac, d_ext;
//              double segment_jacobian, segment_gauss_weight;
//              unsigned int spring_comp, component_index_i, component_index_j;
//              double spring_value = 0.0;
//
//              const unsigned int n_q_points = 2;
//              const double frac_1 = 0.2113249;
//              const double frac_2 = 0.7886751;
//
//              cell_penalty_matrix.reinit(dofs_per_cell, dofs_per_cell);
//              unit_q_points.clear();
//
//              // determine location of quadrature points within unit cell
//              for (unsigned int q = 0; q < n_q_points; ++q) {
//                frac = frac_1;
//                if (q == 1)
//                  frac = frac_2;
//
//                tmp_q_point = (1 - frac) * segment_p1;
//                tmp_q_point += frac * segment_p2;
//
//                if (!base_cell->point_inside(tmp_q_point))
//                  CERR_DEBUG << "integration point not within cell domain.." << std::endl;
//
//                for (unsigned int d = 0; d < 2; ++d) {
//                  d_ext = 2 * std::abs((base_cell->center()[d] - base_cell->vertex(0)[d]));
//                  tmp_unit_q_point[d] = (tmp_q_point[d] - base_cell->vertex(0)[d]) / d_ext;
//                }
//
//                unit_q_points.push_back(tmp_unit_q_point);
//              }
//
//              segment_jacobian = segment_p1.distance(segment_p2);
//              segment_gauss_weight = .5;
//
//              spring_comp = this->data.fi_comp[id];
//              spring_value = this->data.fi_spring_const[id];
//
//              // integrate quadrature point contributions
//              for (unsigned int q = 0; q < n_q_points; ++q) {
//                tmp_unit_q_point = unit_q_points[q];
//
//                for (unsigned int i = 0; i < dofs_per_cell; ++i) {
//                  const unsigned int i_group = _fe_solid.system_to_base_index(i).first.first;
//                  if (i_group == e_u_dof){
//                    component_index_i = _fe_solid.system_to_component_index(i).first;
//                    N_i = _fe_solid.shape_value(i, tmp_unit_q_point);
//                    if (component_index_i == spring_comp) {
//                      for (unsigned int j = 0; j < dofs_per_cell; ++j) {
//                        const unsigned int j_group = _fe_solid.system_to_base_index(j).first.first;
//                        if (j_group == e_u_dof){
//                          component_index_j = _fe_solid.system_to_component_index(j).first;
//                          N_j = _fe_solid.shape_value(j, tmp_unit_q_point);
//                          if (component_index_j == spring_comp) {
//                            cell_penalty_matrix(i, j) -=
//                                spring_value * N_i * N_j * segment_gauss_weight *
//                                segment_jacobian;
//                          }
//                        } // if j_group == e_u_dof
//                      } // end of loop over j
//                    }
//                  } // if i_group == e_u_dof
//                } // end of loop over i
//              }
//
//              // add to system matrix..
//              local_dof_indices.resize(base_cell->get_fe().dofs_per_cell);
//              base_cell->get_dof_indices(local_dof_indices);
//
//              this->_constraints.distribute_local_to_global(cell_penalty_matrix,
//                                                            local_dof_indices,
//                                                            this->_system_matrix);
//
//            }
//          } // end of loop over base cell map
//        } // end of if cell is spring cell
//      } // end of loop over shape cells
//    } // end of loop over spring id

  }

  template<>
  void EddElectroElasticityLin<3>::_SpringStiffnessMatrix() {

    throw std::runtime_error("refer EddElasticityLin<3>::_SpringStiffnessMatrix and fix this.");
//
//    types::material_id spring_id;
//    Point<3> v1, v2, v3;
//    Point<3> dummy_p1, dummy_p2;
//    FullMatrix<double> cell_penalty_matrix;
//    std::vector<unsigned int> local_dof_indices;
//    std::vector<Point<3> > tmp_intersection_vertices;
//    std::vector<std::vector<Point<3> > > subtriangulation;
//
//    typename hp::DoFHandler<3>::active_cell_iterator base_cell = this->_dof_handler_base.begin_active();
//
//    // Loop over dirichlet boundary condition
//    for (unsigned int id = 0; id < this->data.fi_bnd_id.size(); ++id) {
//      spring_id = this->data.fi_bnd_id[id];
//
//      for (auto shape_cell : this->_dof_handler_shape.active_cell_iterators()) {
//        if (shape_cell->material_id() == spring_id) {
//
//          for (unsigned int tria = 0; tria < 2; ++tria) {
//            v1 = shape_cell->vertex(0);
//
//            if (tria == 0) {
//              v2 = shape_cell->vertex(1);
//              v3 = shape_cell->vertex(3);
//            } else if (tria > 0) {
//              v2 = shape_cell->vertex(3);
//              v3 = shape_cell->vertex(2);
//            }
//
//            // loop over hda cells that are intersected by corresponding spring id
//            for (unsigned int c = 0; c < this->boundary_cell_assignment[spring_id].size(); ++c) {
//              base_cell = this->boundary_cell_assignment[spring_id][c];
//              if (!base_cell->is_locally_owned())
//                continue;
//
//              if (EddTools::BaseCellIsCutByShapeTria(base_cell, v1, v2, v3, tmp_intersection_vertices))
//                if (tmp_intersection_vertices.size() > 2) {
//                  EddTools::TriangulateIntersectionVertices(tmp_intersection_vertices, subtriangulation);
//
//                  // Integrate_cell_penalty_matrix
//                  unsigned int dofs_per_cell = base_cell->get_fe().dofs_per_cell;
//
//                  cell_penalty_matrix.reinit(dofs_per_cell, dofs_per_cell);
//
//                  std::vector<Point<3> > tmp_tria;
//                  std::vector<Point<3> > unit_q_points;
//                  Tensor<1, 3> edge_a, edge_b, edge_c;
//                  Point<3> q_point, unit_q_point;
//                  unsigned int component_index_i, component_index_j;
//                  double len_a, len_b, len_c, s;
//                  double tmp_area, d_ext, N_i, N_j;
//
//                  const unsigned int n_q_points = 3;
//                  double gauss_weight = 1.0 / 3.0;
////                                    double unit_tria_area = 0.5;
//                  unsigned int spring_comp = data.fi_comp[id];
//                  double spring_value = data.fi_spring_const[id];
//
//                  // loop over subtriangulation
//                  for (unsigned int tria = 0; tria < subtriangulation.size(); ++tria) {
//                    // get current tria
//                    tmp_tria = subtriangulation[tria];
//
//                    edge_a = tmp_tria[1] - tmp_tria[0];
//                    edge_b = tmp_tria[2] - tmp_tria[0];
//                    edge_c = tmp_tria[2] - tmp_tria[1];
//
//                    len_a = edge_a.norm();
//                    len_b = edge_b.norm();
//                    len_c = edge_c.norm();
//
//                    // evaluate area of current tria
//                    s = 0.5 * (len_a + len_b + len_c);
//                    tmp_area = std::pow(s * (s - len_a) * (s - len_b) * (s - len_c), 0.5);
//
//                    // determine quadrature point locations within unit cell
//                    unit_q_points.clear();
//                    for (unsigned int q = 0; q < n_q_points; ++q) {
//                      if (q == 0)
//                        q_point = 0.5 * (tmp_tria[0] + tmp_tria[1]);
//                      else if (q == 1)
//                        q_point = 0.5 * (tmp_tria[0] + tmp_tria[2]);
//                      else if (q == 2)
//                        q_point = 0.5 * (tmp_tria[1] + tmp_tria[2]);
//
//                      for (unsigned int d = 0; d < 3; ++d) {
//                        d_ext = 2 *
//                                std::abs((base_cell->center()[d] - base_cell->vertex(0)[d]));
//                        unit_q_point[d] = (q_point[d] - base_cell->vertex(0)[d]) / d_ext;
//                      }
//
//                      unit_q_points.push_back(unit_q_point);
//                    }
//
//                    // loop over quadrature points of current tria and integrate penalty matrix contribution
//                    for (unsigned int q = 0; q < n_q_points; ++q) {
//                      unit_q_point = unit_q_points[q];
//
//                      for (unsigned int i = 0; i < dofs_per_cell; ++i) {
//                        const unsigned int i_group = _fe_solid.system_to_base_index(i).first.first;
//                        if (i_group == e_u_dof){
//                          component_index_i = _fe_solid.system_to_component_index(i).first;
//                          N_i = _fe_solid.shape_value(i, unit_q_point);
//
//                          if (component_index_i == spring_comp) {
//                            for (unsigned int j = 0; j < dofs_per_cell; ++j) {
//                              const unsigned int j_group = _fe_solid.system_to_base_index(j).first.first;
//                              if (j_group == e_u_dof) {
//                                component_index_j = _fe_solid.system_to_component_index(j).first;
//                                N_j = _fe_solid.shape_value(j, unit_q_point);
//                                if (component_index_j == spring_comp) {
//                                  cell_penalty_matrix(i, j) -=
//                                      spring_value * N_i * N_j * gauss_weight *
//                                      tmp_area;
//                                }
//                              }
//                            } // end of loop over j
//                          }
//                        }
//                      } // end of loop over i
//                    }
//                  }
//
//                  if (subtriangulation.size() < 1)
//                    std::cout << "subtriangulation.size(): " << subtriangulation.size()
//                              << std::endl;
//
//                  // add to system matrix..
//                  local_dof_indices.resize(base_cell->get_fe().dofs_per_cell);
//                  base_cell->get_dof_indices(local_dof_indices);
//
//                  Vector<double> dummy_cell_rhs(dofs_per_cell);
//                  dummy_cell_rhs = 0.0;
//                  this->_constraints.distribute_local_to_global(cell_penalty_matrix,
//                                                                local_dof_indices,
//                                                                this->_system_matrix);
//                }
//            }
//          }
//        }
//      } // end of loop over shape cells
//    } // end of loop over dirichlet id
  } // end of _SpringStiffnessMatrix function


  template<int dim>
  void EddElectroElasticityLin<dim>::_AssembleSystem() {
    TimerOutput::Scope t(this->compute_timer, "EddElectroElasticityLin<dim>::_AssembleSystem");

    // Reset the system matrix and rhs vector
    this->_system_matrix = 0.0;
    this->_system_rhs = 0.0;

    // 2 different quadrature rules for inside and boundary cells,
    // For the inside cells, std quadrature formula,
    // For the boundary cells, we consider higher number of quadrature points
    QGauss<dim> quadrature_formula_inside(_fe_solid.degree + 1);
    QGauss<dim> quadrature_formula_boundary(this->data.cut_cell_quadrature);

    // We have 2 QCollection, for inside and boundary cells,
    // There are 2 FESystems in our problem, void and solid.
    // Remember the statement in constructor, in collection the first item is void, the next is solid.
    hp::QCollection<dim> q_collection_inside, q_collection_boundary;

    q_collection_inside.push_back(quadrature_formula_inside); // void cells
    q_collection_inside.push_back(quadrature_formula_inside); // solid cells

    q_collection_boundary.push_back(quadrature_formula_inside); // void cells
    q_collection_boundary.push_back(quadrature_formula_boundary); // solid cells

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

    double q_point_contribution; // TODO: Comments.
    Point<dim> q_point; // This is used to determine if the q_point is inside or outside shape.

    unsigned int dofs_per_cell = _fe_solid.dofs_per_cell; // TODO: Do you need it here??

    // Variable to collect local cell contribution.
    FullMatrix<double> cell_matrix(dofs_per_cell, dofs_per_cell);
    Vector<double> dummy_cell_rhs(dofs_per_cell);

    std::vector<types::global_dof_index> local_dof_indices(dofs_per_cell);

    SymmetricTensor<4, dim> elasticity_tensor = _mat.GetElasticityTensor();
    Tensor<3, dim> piezo_tensor = _mat.GetPiezoTensor();
    SymmetricTensor<2, dim> permittivity_tensor = _mat.GetPermitivityTensorStressCharge();

    for (const auto &cell : this->_dof_handler_base.active_cell_iterators()) {
      // if cell belong to some other domain, do nothing
      if (!cell->is_locally_owned())
        continue;
      if(cell->material_id() == e_outside_cell)
        continue;
      cell_matrix = 0.0;
      dummy_cell_rhs = 0.0;

      fe_values_hp_inside.reinit(cell);
      fe_values_hp_boundary.reinit(cell);

      // Check if the cell is inside the domain, so after this condition we do not have to worry about the outside cells.
      if (EddTools::CellIsInside<dim>(cell)) {
        // Check if the cell is not boundary.
        if (cell->material_id() != e_boundary_cell) {

          const FEValues<dim> &fe_values_inside = fe_values_hp_inside.get_present_fe_values();

          for (unsigned int q = 0; q < fe_values_inside.n_quadrature_points; ++q) {

            // K_u_u and K_u_phi Assembly
            for (unsigned int i = 0; i < dofs_per_cell; ++i) {
              const unsigned int i_group = _fe_solid.system_to_base_index(i).first.first;
              if (i_group == e_u_dof) {
                SymmetricTensor<2, dim> Grad_N_i = fe_values_inside[u_fe].symmetric_gradient(i, q);
                for (unsigned int j = 0; j < dofs_per_cell; ++j) {
                  const unsigned int j_group = _fe_solid.system_to_base_index(j).first.first;
                  // K_u_u assembly
                  if (j_group == e_u_dof) {
                    SymmetricTensor<2, dim> Grad_N_j = fe_values_inside[u_fe].symmetric_gradient(j, q);
                    cell_matrix(i, j) += Grad_N_i * elasticity_tensor * Grad_N_j *
                                         fe_values_inside.JxW(q);
                  } // end of j_group condition
                  // K_u_phi assembly
                  if (j_group == e_phi_dof) {
                    Tensor<1, dim> grad_N_j = fe_values_inside[phi_fe].gradient(j, q);
                    cell_matrix(i, j) +=
                        contract3(grad_N_j, piezo_tensor, Grad_N_i) * fe_values_inside.JxW(q);
                  } // end of j_group condition
                } // end of loop over j
              } // end of i_group if condition
            } // end of loop over i

            // K_phi_u K_phi_phi Assembly
            for (unsigned int i = 0; i < dofs_per_cell; ++i) {
              const unsigned int i_group = _fe_solid.system_to_base_index(i).first.first;
              if (i_group == e_phi_dof) {
                Tensor<1, dim> grad_N_i = fe_values_inside[phi_fe].gradient(i, q);
                for (unsigned int j = 0; j < dofs_per_cell; ++j) {
                  const unsigned int j_group = _fe_solid.system_to_base_index(j).first.first;
                  // K_phi_u Assembly
                  if (j_group == e_u_dof) {
                    SymmetricTensor<2, dim> Grad_N_j = fe_values_inside[u_fe].symmetric_gradient(j, q);
                    cell_matrix(i, j) +=
                        contract3(grad_N_i, piezo_tensor, Grad_N_j) * fe_values_inside.JxW(q);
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


          } // end of loop over quadrature points
        }// end of cell->material_id() != 1

        // hda cells intersected by shape: gauss-point oversampling
        if (cell->material_id() == e_boundary_cell) {
          const FEValues<dim> &fe_values_boundary = fe_values_hp_boundary.get_present_fe_values();
          for (unsigned int q = 0; q < fe_values_boundary.n_quadrature_points; ++q) {
            q_point = fe_values_boundary.quadrature_point(q);
            q_point_contribution = 1;

            if (!GeometryAlgorithms::PointInShape(q_point, this->_tria_shape, this->min_face_length_base))
              q_point_contribution = this->data.weak_material;

            // K_u_u and K_u_phi Assembly
            for (unsigned int i = 0; i < dofs_per_cell; ++i) {
              const unsigned int i_group = _fe_solid.system_to_base_index(i).first.first;
              if (i_group == e_u_dof) {
                SymmetricTensor<2, dim> Grad_N_i = fe_values_boundary[u_fe].symmetric_gradient(i, q);
                for (unsigned int j = 0; j < dofs_per_cell; ++j) {
                  const unsigned int j_group = _fe_solid.system_to_base_index(j).first.first;
                  // K_u_u assembly
                  if (j_group == e_u_dof) {
                    SymmetricTensor<2, dim> Grad_N_j = fe_values_boundary[u_fe].symmetric_gradient(j, q);
                    cell_matrix(i, j) += Grad_N_i * elasticity_tensor * Grad_N_j *
                                         fe_values_boundary.JxW(q) * q_point_contribution;
                  } // end of j_group condition
                  // K_u_phi assembly
                  if (j_group == e_phi_dof) {
//                                        q_point_contribution *= this->data.unit_conversion_multiplier;
                    Tensor<1, dim> grad_N_j = fe_values_boundary[phi_fe].gradient(j, q);
                    cell_matrix(i, j) += contract3(grad_N_j, piezo_tensor, Grad_N_i) *
                                         fe_values_boundary.JxW(q) * q_point_contribution;
                  } // end of j_group condition
                } // end of loop over j
              } // end of i_group if condition
            } // end of loop over i

            // K_phi_u K_phi_phi Assembly
            for (unsigned int i = 0; i < dofs_per_cell; ++i) {
              const unsigned int i_group = _fe_solid.system_to_base_index(i).first.first;
              if (i_group == e_phi_dof) {
//                                q_point_contribution *= this->data.unit_conversion_multiplier;
                Tensor<1, dim> grad_N_i = fe_values_boundary[phi_fe].gradient(i, q);
                for (unsigned int j = 0; j < dofs_per_cell; ++j) {
                  const unsigned int j_group = _fe_solid.system_to_base_index(j).first.first;
                  // K_phi_u Assembly
                  if (j_group == e_u_dof) {
                    SymmetricTensor<2, dim> Grad_N_j = fe_values_boundary[u_fe].symmetric_gradient(j, q);
                    cell_matrix(i, j) += contract3(grad_N_i, piezo_tensor, Grad_N_j) *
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

          } // end of loop over quadrature points
        }// end of cell->material_id() == 1

        local_dof_indices.resize(cell->get_fe().dofs_per_cell);
        cell->get_dof_indices(local_dof_indices);

        this->_constraints.distribute_local_to_global(cell_matrix,
                                                      dummy_cell_rhs,
                                                      local_dof_indices,
                                                      this->_system_matrix,
                                                      this->_system_rhs);


      }// end of _CellIsInside()
    }// end of loop over cells

    // Add the PenaltyMatrix to enforce Dirichlet boundary condition.
    _DirichletPenaltyMatrix();

    if(std::find(this->data.responses.begin(), this->data.responses.end(), "eeFIDisplacement") != this->data.responses.end())
      _SpringStiffnessMatrix();

    this->_system_matrix.compress(VectorOperation::add);
    this->_system_rhs.compress(VectorOperation::add);

  } // end of _AssembleSystem function


  template<>
  void EddElectroElasticityLin<2>::_IntegrateCellRhs(typename hp::DoFHandler<2>::active_cell_iterator &cell,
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

      // Todo this is only valid for hda cells aligned with principal coordinate system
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

      for (unsigned int i = 0; i < dofs_per_cell; ++i) {
        component_index = _fe_solid.system_to_component_index(i).first;
        if (component_index == neumann_comp) {
          N_i = _fe_solid.shape_value(i, tmp_unit_q_point);
          rhs(i) += N_i * neumann_magnitude * segment_gauss_weight * segment_jacobian;
        }
      }
    }
  }

  template<>
  void EddElectroElasticityLin<3>::_IntegrateCellRhs(typename hp::DoFHandler<3>::active_cell_iterator &cell,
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

        for (unsigned int i = 0; i < dofs_per_cell; ++i) {
          component_index = _fe_solid.system_to_component_index(i).first;
          if (component_index == neumann_comp) {
            N_i = _fe_solid.shape_value(i, unit_q_point);
            rhs(i) += N_i * neumann_magnitude * gauss_weight * unit_tria_area * tmp_area;
          }
        }
      }
    }
  }

  template<>
  void EddElectroElasticityLin<2>::_AssembleRhs() {
    TimerOutput::Scope t(this->compute_timer,
                         "EddElectroElasticityLin<dim>::_AssembleRhs");

    Vector<double> cell_rhs;
    std::vector<unsigned int> local_dof_indices;
    Point<2> v1, v2, segment_p1, segment_p2;
    std::vector<std::vector<Point<2>>> dummy_subtriangulation;

    unsigned int neumann_id = 0;

    typename hp::DoFHandler<2>::active_cell_iterator base_cell = _dof_handler_base.begin_active();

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
  void EddElectroElasticityLin<3>::_AssembleRhs() {
    TimerOutput::Scope t(this->compute_timer,
                         "EddElectroElasticityLin<dim>::_AssembleRhs");

    Vector<double> cell_rhs;
    std::vector<unsigned int> local_dof_indices;
    std::vector<Point<3> > tmp_intersection_vertices;
    std::vector<std::vector<Point<3>>> subtriangulation;
    Point<3> v1, v2, v3;
    Point<3> dummy_p1, dummy_p2;


    unsigned int neumann_id = 0;

    typename hp::DoFHandler<3>::active_cell_iterator base_cell = _dof_handler_base.begin_active();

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
  void EddElectroElasticityLin<dim>::_SolveSystem() {
    TimerOutput::Scope t(this->compute_timer, "EddElectroElasticityLin<dim>::_SolveSystem");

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
  void EddElectroElasticityLin<dim>::_Postprocess() {

    TimerOutput::Scope t(this->compute_timer, "EddElectroElasticityLin<dim>::_Postprocess");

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
    unsigned int enum_index = e_von_mises_s;
    _AssembleSmoothingRhs(enum_index);
    this->SolveSmoothingSystem();
    _UpdatePostprocessingData(enum_index);
  }


  template<int dim>
  void EddElectroElasticityLin<dim>::_AssembleSmoothingRhs(unsigned int assembly_flag) {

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
      if (!cell->is_locally_owned())
        continue;
      if(cell->material_id() == e_outside_cell)
        continue;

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

          else if (assembly_flag == e_strain_energy)
            q_value = local_quadrature_points_history[q].strain_energy;
          else if (assembly_flag == e_electric_energy)
            q_value = local_quadrature_points_history[q].electric_energy;

          else if (assembly_flag == e_von_mises_s){
            SymmetricTensor<2,dim> stress, elastic_stress, neg_electric_stress;
            double_contract(elastic_stress,_mat.GetElasticityTensor(), local_quadrature_points_history[q].sym_grad_U);
            neg_electric_stress = symmetrize(_mat.GetPiezoTensor() * local_quadrature_points_history[q].grad_phi);
            stress = elastic_stress + neg_electric_stress;
            q_value = std::sqrt((3/2)*scalar_product(stress, stress)
                                - 0.5 * std::pow(trace(stress),2));
          }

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
  void EddElectroElasticityLin<dim>::_UpdatePostprocessingData(unsigned int assembly_flag) {

    Vector<double> reduced_smoothing_solution(this->_smoothing_solution);

    if (assembly_flag == e_sym_grad_u_11) {
      postprocessing_data.base_sym_grad_U_11.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.base_sym_grad_U_11 = reduced_smoothing_solution;

      std::vector<std::string> vec_names(1, "sym_grad_U_11");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_sym_grad_u_12) {
      postprocessing_data.base_sym_grad_U_12.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.base_sym_grad_U_12 = reduced_smoothing_solution;

      std::vector<std::string> vec_names(1, "sym_grad_U_12");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_sym_grad_u_22) {
      postprocessing_data.base_sym_grad_U_22.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.base_sym_grad_U_22 = reduced_smoothing_solution;

      std::vector<std::string> vec_names(1, "sym_grad_U_22");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_grad_potential_1) {
      postprocessing_data.base_grad_phi_1.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.base_grad_phi_1 = reduced_smoothing_solution;

      std::vector<std::string> vec_names(1, "grad_phi_1_disp");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_grad_potential_2) {
      postprocessing_data.base_grad_phi_2.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.base_grad_phi_2 = reduced_smoothing_solution;

      std::vector<std::string> vec_names(1, "grad_phi_2_disp");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_sym_grad_u_13) {
      postprocessing_data.base_sym_grad_U_13.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.base_sym_grad_U_13 = reduced_smoothing_solution;

      std::vector<std::string> vec_names(1, "sym_grad_U_13");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_sym_grad_u_23) {
      postprocessing_data.base_sym_grad_U_23.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.base_sym_grad_U_23 = reduced_smoothing_solution;

      std::vector<std::string> vec_names(1, "sym_grad_U_23");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_sym_grad_u_33) {
      postprocessing_data.base_sym_grad_U_33.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.base_sym_grad_U_33 = reduced_smoothing_solution;

      std::vector<std::string> vec_names(1, "sym_grad_U_33");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_grad_potential_3) {
      postprocessing_data.base_grad_phi_3.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.base_grad_phi_3 = reduced_smoothing_solution;

      std::vector<std::string> vec_names(1, "grad_phi_3_disp");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_strain_energy) {
      postprocessing_data.base_strain_energy.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.base_strain_energy = reduced_smoothing_solution;

      std::vector<std::string> vec_names(1, "strain_energy");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_electric_energy) {
      postprocessing_data.base_electric_energy.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.base_electric_energy = reduced_smoothing_solution;

      std::vector<std::string> vec_names(1, "electric_energy");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    } else if (assembly_flag == e_von_mises_s) {
      postprocessing_data.base_vm_stress.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.base_vm_stress = reduced_smoothing_solution;

      std::vector<std::string> vec_names(1, "vm_stress");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);
      bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                       vec_data_component_interpretation,
                                                       &this->_smoothing_dof_handler);

    }
  }


  template<int dim>
  void EddElectroElasticityLin<dim>::Run() {

    unsigned int ts = 0;
    double time = 0, dt = 100, end_time = 1;
    _SetupSystem();
    _OutputResults(ts);
    ++ts;

    for (; time <= end_time; ++ts, time += dt) {

      _AssembleSystem();
      _AssembleRhs();
      _SolveSystem();

      _Postprocess();
      _OutputResults(ts);
    } // end loop over time steps
    if (this->data.verbose)
      pcout << "Solved: EddElectroElasticityLin<dim> " << std::endl;
  } // end of run

  template<int dim>
  Vector<double> EddElectroElasticityLin<dim>::GetPostprocessingData(unsigned int &data_flag) {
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
    else if (data_flag == e_strain_energy) postprocessing_vector = postprocessing_data.base_strain_energy;
    else if (data_flag == e_electric_energy) postprocessing_vector = postprocessing_data.base_electric_energy;
    else if (data_flag == e_von_mises_s) postprocessing_vector = postprocessing_data.base_vm_stress;
    else std::cerr << "Incorrect postprocessing data request." << std::endl;
    return postprocessing_vector;
  }

  template<int dim>
  hp::FECollection<dim> EddElectroElasticityLin<dim>::GetBaseFE() {
    return _fe_collection;
  }

  template<int dim>
  void EddElectroElasticityLin<dim>::_OutputResults(const unsigned int cycle) {
    TimerOutput::Scope t(this->compute_timer,
                         "EddElectroElasticityLin<dim>::_OutputResults");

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

    bvp_output.WriteDataOutput(cycle);

  }

} // end of StructuralOptimization namespace

template
class StructuralOptimization::EddElectroElasticityLin<2>;

template
class StructuralOptimization::EddElectroElasticityLin<3>;
