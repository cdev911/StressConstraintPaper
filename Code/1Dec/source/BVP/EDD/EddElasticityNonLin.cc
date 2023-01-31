// C++ headers

// Deal.II headers

// Project headers
#include <EddElasticityNonLin.h>

namespace StructuralOptimization {

  template<int dim>
  EddElasticityNonLin<dim>::EddElasticityNonLin(Parameter &par_, Mesh<dim> &mesh_)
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
      bvp_output(par_.data, par_.mpi_communicator, par_.compute_timer, "edd-NLE", *mesh_.base) {
    // From this point remember in all collections the first item is void and the 2nd item is solid.
    _fe_collection.push_back(_fe_void);
    _fe_collection.push_back(_fe_solid);

    if (this->data.material_law == "NeoHooke")
      _nl_mat = std::make_unique<MaterialNeoHookeCompressible<dim>>(par_.data);
    else if (this->data.material_law == "StVenant")
      _nl_mat = std::make_unique<MaterialStVenant<dim>>(par_.data);
    else
      throw std::runtime_error("invalid non linear material");

    _l_mat = std::make_unique<MaterialLinElastic<dim>>(par_.data);

    if ( par_.data.problem_type != "edd"  && !par_.data.output_bvp)
      bvp_output.SwitchOffOutput();

  }

  template<int dim>
  EddElasticityNonLin<dim>::~EddElasticityNonLin() {
    this->_dof_handler_base.clear();
    this->_dof_handler_shape.clear();
    this->_smoothing_dof_handler.clear();
  }

  template<int dim>
  void EddElasticityNonLin<dim>::_SetupSystem() {

    TimerOutput::Scope t(compute_timer, "EddElasticityNonLin<dim>::_SetupSystem");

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

    this->_dof_handler_base.distribute_dofs(_fe_collection);
    this->_dof_handler_shape.distribute_dofs(_fe_shape);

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
    this->_external_force.reinit(this->_locally_owned_dofs, mpi_communicator);

    _solution_delta.reinit(this->_locally_owned_dofs, this->_locally_relevant_dofs, mpi_communicator);
    _newton_update.reinit(this->_locally_owned_dofs, this->_locally_relevant_dofs, mpi_communicator);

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
        /*verbose=*/true),
                ExcMessage(
                    "AffineConstraints object contains inconsistencies!"));
#endif

    this->_constraints.close();

    DynamicSparsityPattern dsp(this->_locally_relevant_dofs);
    DoFTools::make_sparsity_pattern(this->_dof_handler_base, dsp, this->_constraints, true);
    SparsityTools::distribute_sparsity_pattern(
        dsp,
        this->_locally_owned_dofs,
        mpi_communicator,
        this->_locally_relevant_dofs);
    this->_system_matrix.reinit(this->_locally_owned_dofs, this->_locally_owned_dofs, dsp, mpi_communicator);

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
  void EddElasticityNonLin<dim>::_SetupQPointHistory() {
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
  void EddElasticityNonLin<dim>::_UpdateQPointHistory() {
    const QGauss<dim> void_quadrature(_fe_solid.degree + 1);
    const QGauss<dim> solid_quadrature(_fe_solid.degree + 1);

    hp::QCollection<dim> q_collection;
    q_collection.push_back(void_quadrature);
    q_collection.push_back(solid_quadrature);

    std::vector<Tensor<2, dim>> local_displacement_gradients(solid_quadrature.size());

    hp::FEValues<dim> fe_values_hp(_fe_collection, q_collection,
                                   update_values | update_quadrature_points | update_JxW_values | update_gradients);

    const FEValuesExtractors::Vector u_extractor(0);

    SymmetricTensor<2, dim> E, S, cauchy, sym_grad_U;

    for (auto &cell : this->_dof_handler_base.active_cell_iterators()) {
      if (!cell->is_locally_owned())
        continue;
      if(cell->material_id() == e_outside_cell)
        continue;
      auto *local_quadrature_points_history = reinterpret_cast<QPointHistory *>(cell->user_pointer());

      fe_values_hp.reinit(cell);
      const FEValues<dim> &fe_values = fe_values_hp.get_present_fe_values();
      fe_values[u_extractor].get_function_gradients(this->_solution, local_displacement_gradients);

      bool should_get_density_data = (this->data.problem_type == "couple");

      double heaviside_gamma = 1.0;
      double physical_density;
      if(should_get_density_data) {
        physical_density = GetPhysicalDensity(this->pseudo_densities[cell->id()], this->data.initial_penalty);
        if (this->data.energy_interpolation)
          heaviside_gamma = SmoothedHeavisideProjection(physical_density, this->data.heaviside_beta,
                                                        this->data.heaviside_threshold, this->data.heaviside_type);
      }

      for (unsigned int q = 0; q < solid_quadrature.size(); ++q) {
        sym_grad_U = heaviside_gamma * symmetrize(local_displacement_gradients[q]);
        Tensor<2, dim> F_def_grad = Physics::Elasticity::Kinematics::F(heaviside_gamma * local_displacement_gradients[q]);
        E = _nl_mat->GetGreenLagrangeStrain(F_def_grad);

        if(should_get_density_data && (cell->material_id() == e_inside_cell) ) {
          S = _nl_mat->GetSecondPiolaStress(F_def_grad, this->pseudo_densities[cell->id()], this->penalty);
          cauchy =  _nl_mat->GetCauchyStress(F_def_grad, this->pseudo_densities[cell->id()], this->penalty);
        } else {
          S = _nl_mat->GetSecondPiolaStress(F_def_grad);
          cauchy =  _nl_mat->GetCauchyStress(F_def_grad);
        }

        local_quadrature_points_history[q].sym_grad_U = sym_grad_U;
        local_quadrature_points_history[q].F = F_def_grad;
        local_quadrature_points_history[q].E = E;
        local_quadrature_points_history[q].S = S;
        local_quadrature_points_history[q].cauchy_s = cauchy;
        local_quadrature_points_history[q].strain_energy = 0.5*E*S;
      }
    }
  }

  template<int dim>
  double EddElasticityNonLin<dim>::_GetErrorResidual() {

    return this->_system_rhs.l2_norm();

  }

  template<int dim>
  Vector<double>
  EddElasticityNonLin<dim>::_GetTotalSolution(const LA::MPI::Vector &solution_delta) const {
    LA::MPI::Vector solution_total(this->_solution);
    solution_total += solution_delta;
    Vector<double> local_solution_total(solution_total);
    return local_solution_total;
  }

  template<>
  void EddElasticityNonLin<2>::_DirichletPenaltyMatrix() {
    Point<2> v1, v2, segment_p1, segment_p2;
    FullMatrix<double> cell_penalty_matrix;
    Vector<double> cell_penalty_rhs;
    std::vector<unsigned int> local_dof_indices;

    Vector<double> local_current_solution = _GetTotalSolution(_solution_delta);

    typename hp::DoFHandler<2>::active_cell_iterator base_cell = _dof_handler_base.begin_active();

    // Loop over dirichlet boundary condition
    for (unsigned int id = 0; id < this->data.dbc_id.size(); ++id) {
      types::material_id dirichlet_id = this->data.dbc_id[id];
      unsigned int dirichlet_comp = this->data.dbc_comp[id];

      // Automatic stepping
      double step_fraction = curr_load + accum_load;
      double current_dirichlet = this->data.dbc_value[id] * step_fraction;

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
              std::vector<double> unit_q_weights;

              double frac, d_ext;
              double segment_jacobian, segment_gauss_weight, segment_penalty;
              unsigned int component_index_i, component_index_j;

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

              // To define fe object with user defined quadratue points and values
              Quadrature<2> unit_quadrature(unit_q_points, unit_q_weights);
              FEValues<2> fe_values(_fe_solid, unit_quadrature,
                                    update_values | update_gradients | update_quadrature_points | update_JxW_values);
              fe_values.reinit(base_cell);
              const FEValuesExtractors::Vector u_fe(0);

              std::vector<Tensor<1, 2> > solution_u(fe_values.n_quadrature_points);
              fe_values[u_fe].get_function_values(local_current_solution, solution_u);

              std::vector<Tensor<2, 2> > solution_grads_u(fe_values.n_quadrature_points);
              fe_values[u_fe].get_function_gradients(local_current_solution, solution_grads_u);

              // ---------------------------------------------------------------------
              // integrate quadrature point contributions
              for (unsigned int q = 0; q < n_q_points; ++q) {
                tmp_unit_q_point = unit_q_points[q];

                //Tensor<1, 2> solution_at_q = solution_u[q];
                Tensor<2, 2> F_def_grad = Physics::Elasticity::Kinematics::F(solution_grads_u[q]);
                SymmetricTensor<4, 2> L_elasticity_tensor = _nl_mat->GetLagrangianElasticityTensor(F_def_grad);

                segment_penalty = data.penalty * L_elasticity_tensor.norm();
                for (unsigned int i = 0; i < dofs_per_cell; ++i) {
                  component_index_i = _fe_solid.system_to_component_index(i).first;

                  if (component_index_i == dirichlet_comp) {
                    Tensor<1,2> N_i = fe_values[u_fe].value(i,q);
                    Tensor<1,2> vector_dirichlet;
                    vector_dirichlet[dirichlet_comp] = current_dirichlet;
                    cell_penalty_rhs(i) -=
                        N_i * (solution_u[q] - vector_dirichlet) * segment_penalty * segment_gauss_weight * segment_jacobian;


                    for (unsigned int j = 0; j < dofs_per_cell; ++j) {
                      component_index_j = _fe_solid.system_to_component_index(j).first;

                      if (component_index_j == dirichlet_comp) {
                        Tensor<1,2> N_j = fe_values[u_fe].value(j,q);
                        cell_penalty_matrix(i, j) += N_i * N_j * segment_penalty * segment_gauss_weight * segment_jacobian;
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
  void EddElasticityNonLin<3>::_DirichletPenaltyMatrix() {

    Point<3> v1, v2, v3;
    FullMatrix<double> cell_penalty_matrix;
    Vector<double> cell_penalty_rhs;
    std::vector<unsigned int> local_dof_indices;
    Vector<double> local_current_solution = _GetTotalSolution(_solution_delta);
    std::vector<Point<3> > tmp_intersection_vertices;
    std::vector<std::vector<Point<3> > > subtriangulation;

    typename hp::DoFHandler<3>::active_cell_iterator base_cell = _dof_handler_base.begin_active();

    // Loop over dirichlet boundary condition
    for (unsigned int id = 0; id < this->data.dbc_id.size(); ++id) {
      types::material_id dirichlet_id = this->data.dbc_id[id];
      unsigned int dirichlet_comp = this->data.dbc_comp[id];

      // Automatic stepping
      double step_fraction = curr_load + accum_load;
      double current_dirichlet = this->data.dbc_value[id] * step_fraction;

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
                  cell_penalty_rhs.reinit(dofs_per_cell);

                  std::vector<Point<3> > tmp_tria;
                  std::vector<Point<3> > unit_q_points;
                  std::vector<double > unit_q_weights;
                  Tensor<1, 3> edge_a, edge_b, edge_c;
                  Point<3> q_point, unit_q_point;
                  unsigned int component_index_i, component_index_j;
                  double len_a, len_b, len_c, s;
                  double tmp_area, d_ext;
                  Tensor<1,3> N_i, N_j;


                  const unsigned int n_q_points = 3;
                  double gauss_weight = 1.0 / 3.0;
                  //double unit_tria_area = 0.5;
                  double segment_penalty;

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
                    FEValues<3> fe_values(_fe_solid, unit_quadrature,
                                          update_values | update_gradients | update_quadrature_points | update_JxW_values);
                    fe_values.reinit(base_cell);
                    const FEValuesExtractors::Vector u_fe(0);

                    std::vector<Tensor<1, 3> > solution_u(fe_values.n_quadrature_points);
                    fe_values[u_fe].get_function_values(local_current_solution, solution_u);

                    std::vector<Tensor<2, 3> > solution_grads_u(fe_values.n_quadrature_points);
                    fe_values[u_fe].get_function_gradients(local_current_solution, solution_grads_u);

                    // loop over quadrature points of current tria and integrate penalty matrix contribution
                    for (unsigned int q = 0; q < n_q_points; ++q) {
                      unit_q_point = unit_q_points[q];

                      // ---------------------------------------------------------------------
                      Tensor<1, 3> tria_normal;
                      // Setup segment normal - orientation doesn't matter in this specific case
                      // since we multiply with the normal twice and end up with a scalar value
                      tria_normal = cross_product_3d(edge_a, edge_b);
                      tria_normal /= tria_normal.norm();

                      Point<3> test_p;
                      for (unsigned int d = 0; d < 3; ++d) {
                        test_p[d] = tria_normal[d];
                      }
                      test_p *= this->min_face_length_base;
                      test_p += (tmp_tria[0] + tmp_tria[1] + tmp_tria[2])/3.0;

                      if (GeometryAlgorithms::PointInShape(test_p, this->_tria_shape,
                                                           this->min_face_length_base))
                        tria_normal *= -1;
                      // ---------------------------------------------------------------------

                      Tensor<1, 3> solution_at_q = solution_u[q];
                      Tensor<2, 3> F_def_grad = Physics::Elasticity::Kinematics::F(solution_grads_u[q]);
                      SymmetricTensor<4, 3> E_elasticity_tensor = _nl_mat->GetLagrangianElasticityTensor(F_def_grad);

                      segment_penalty = data.penalty * E_elasticity_tensor.norm();

                      for (unsigned int i = 0; i < dofs_per_cell; ++i) {
                        component_index_i = _fe_solid.system_to_component_index(i).first;

                        if (component_index_i == dirichlet_comp) {
                          N_i = fe_values[u_fe].value(i, q);
                          Tensor<1,3> U_dirichlet = solution_at_q;
                          U_dirichlet[component_index_i] -= current_dirichlet;
                          cell_penalty_rhs(i) -= N_i * U_dirichlet * segment_penalty * gauss_weight * tmp_area;

                          for (unsigned int j = 0; j < dofs_per_cell; ++j) {
                            component_index_j = _fe_solid.system_to_component_index(j).first;
                            if (component_index_j == dirichlet_comp) {
                              N_j = fe_values[u_fe].value(j, q);
                              cell_penalty_matrix(i, j) += N_i * N_j * segment_penalty * gauss_weight * tmp_area;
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
  void EddElasticityNonLin<2>::_SpringStiffnessMatrix() {

    Vector<double> local_current_solution = _GetTotalSolution(_solution_delta);

    //    types::material_id spring_id;
    Point<2> v1, v2, segment_p1, segment_p2;
    FullMatrix<double> cell_penalty_matrix;
    std::vector<unsigned int> local_dof_indices;
    Vector<double> cell_rhs;

    std::vector<int> comp_mech_port_id = this->data.comp_mech_in_bnd_id;
    comp_mech_port_id.insert(comp_mech_port_id.end(), this->data.comp_mech_out_bnd_id.begin(), this->data.comp_mech_out_bnd_id.end());

    std::vector<int> comp_mech_port_comp = this->data.comp_mech_in_comp;
    comp_mech_port_comp.insert(comp_mech_port_comp.end(), this->data.comp_mech_out_comp.begin(), this->data.comp_mech_out_comp.end());

    std::vector<double> comp_mech_port_spring = this->data.comp_mech_in_spring;
    comp_mech_port_spring.insert(comp_mech_port_spring.end(), this->data.comp_mech_out_spring.begin(), this->data.comp_mech_out_spring.end());

    unsigned int port_id = 0;
    unsigned int port_comp = 0;
    double port_spring = 0.;

    typename hp::DoFHandler<2>::active_cell_iterator base_cell = _dof_handler_base.begin_active();

    // Loop over spring boundary condition
    for (unsigned int id = 0; id < comp_mech_port_id.size(); ++id) {

      port_id = comp_mech_port_id[id];
      port_comp = comp_mech_port_comp[id];
      port_spring = comp_mech_port_spring[id];

      for (auto shape_cell : this->_dof_handler_shape.active_cell_iterators()) {
        if (shape_cell->material_id() == port_id) {
          v1 = shape_cell->vertex(0);
          v2 = shape_cell->vertex(1);

          // loop over base cells that are intersected by corresponding dirichlet id
          for (unsigned int c = 0; c < this->boundary_cell_assignment[port_id].size(); ++c) {
            base_cell = this->boundary_cell_assignment[port_id][c];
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

              double N_i, N_j, frac, d_ext;
              double segment_jacobian, segment_gauss_weight;
              unsigned int component_index_i, component_index_j;

              const unsigned int n_q_points = 2;
              const double frac_1 = 0.2113249;
              const double frac_2 = 0.7886751;

              cell_penalty_matrix.reinit(dofs_per_cell, dofs_per_cell);
              cell_rhs.reinit(dofs_per_cell);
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

              // To define fe object with user defined quadratue points and values
              Quadrature<2> unit_quadrature(unit_q_points, unit_q_weights);
              FEValues<2> fe_values(_fe_solid, unit_quadrature,
                                    update_values | update_gradients | update_quadrature_points | update_JxW_values);
              fe_values.reinit(base_cell);
              const FEValuesExtractors::Vector u_fe(0);

              std::vector<Tensor<1, 2> > solution_u(fe_values.n_quadrature_points);
              fe_values[u_fe].get_function_values(local_current_solution, solution_u);

// integrate quadrature point contributions
              for (unsigned int q = 0; q < n_q_points; ++q) {
                tmp_unit_q_point = unit_q_points[q];

                for (unsigned int i = 0; i < dofs_per_cell; ++i) {
                  component_index_i = _fe_solid.system_to_component_index(i).first;
                  if (component_index_i == port_comp) {
                    N_i = _fe_solid.shape_value(i, tmp_unit_q_point);
                    cell_rhs(i) -= port_spring * N_i * solution_u[q][component_index_i] * segment_gauss_weight * segment_jacobian;
                    for (unsigned int j = 0; j < dofs_per_cell; ++j) {
                      component_index_j = _fe_solid.system_to_component_index(j).first;
                      if (component_index_j == port_comp) {
                        N_j = _fe_solid.shape_value(j, tmp_unit_q_point);
                        cell_penalty_matrix(i, j) +=
                            port_spring *
                            N_i * N_j *
                            segment_gauss_weight *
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
                                                            cell_rhs,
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
  void EddElasticityNonLin<3>::_SpringStiffnessMatrix() {

    Vector<double> local_current_solution = _GetTotalSolution(_solution_delta);

    Point<3> v1, v2, v3;
    Point<3> dummy_p1, dummy_p2;
    FullMatrix<double> cell_penalty_matrix;
    Vector<double> cell_rhs;
    std::vector<unsigned int> local_dof_indices;
    std::vector<Point<3> > tmp_intersection_vertices;
    std::vector<std::vector<Point<3> > > subtriangulation;

    std::vector<int> comp_mech_port_id = this->data.comp_mech_in_bnd_id;
    comp_mech_port_id.insert(comp_mech_port_id.end(), this->data.comp_mech_out_bnd_id.begin(), this->data.comp_mech_out_bnd_id.end());

    std::vector<int> comp_mech_port_comp = this->data.comp_mech_in_comp;
    comp_mech_port_comp.insert(comp_mech_port_comp.end(), this->data.comp_mech_out_comp.begin(), this->data.comp_mech_out_comp.end());

    std::vector<double> comp_mech_port_spring = this->data.comp_mech_in_spring;
    comp_mech_port_spring.insert(comp_mech_port_spring.end(), this->data.comp_mech_out_spring.begin(), this->data.comp_mech_out_spring.end());

    unsigned int port_id = 0;
    unsigned int port_comp = 0;
    double port_spring = 0.;

    typename hp::DoFHandler<3>::active_cell_iterator base_cell = _dof_handler_base.begin_active();

    // Loop over spring boundary condition
    for (unsigned int id = 0; id < comp_mech_port_id.size(); ++id) {

      port_id = comp_mech_port_id[id];
      port_comp = comp_mech_port_comp[id];
      port_spring = comp_mech_port_spring[id];

      for (auto shape_cell : this->_dof_handler_shape.active_cell_iterators()) {
        if (shape_cell->material_id() == port_id) {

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
            for (unsigned int c = 0; c < this->boundary_cell_assignment[port_id].size(); ++c) {
              base_cell = this->boundary_cell_assignment[port_id][c];
              if (!base_cell->is_locally_owned())
                continue;

              if (EddTools::BaseCellIsCutByShapeTria(base_cell, v1, v2, v3, tmp_intersection_vertices))
                if (tmp_intersection_vertices.size() > 2) {
                  EddTools::TriangulateIntersectionVertices(tmp_intersection_vertices, subtriangulation);

// Integrate_cell_penalty_matrix
                  unsigned int dofs_per_cell = base_cell->get_fe().dofs_per_cell;

                  cell_penalty_matrix.reinit(dofs_per_cell, dofs_per_cell);
                  cell_rhs.reinit(dofs_per_cell);

                  std::vector<Point<3> > tmp_tria;
                  std::vector<Point<3> > unit_q_points;
                  std::vector<double> unit_q_weights;
                  Tensor<1, 3> edge_a, edge_b, edge_c;
                  Point<3> q_point, unit_q_point;
                  unsigned int component_index_i, component_index_j;
                  double len_a, len_b, len_c, s;
                  double tmp_area, d_ext, N_i, N_j;

                  const unsigned int n_q_points = 3;
                  double gauss_weight = 1.0 / 3.0;
//double unit_tria_area = 0.5;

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
                      unit_q_weights.push_back(1.0 / 3.0);
                    }

                    // To define fe object with user defined quadratue points and values
                    Quadrature<3> unit_quadrature(unit_q_points, unit_q_weights);
                    FEValues<3> fe_values(_fe_solid, unit_quadrature,
                                          update_values | update_gradients | update_quadrature_points | update_JxW_values);
                    fe_values.reinit(base_cell);
                    const FEValuesExtractors::Vector u_fe(0);

                    std::vector<Tensor<1, 3> > solution_u(fe_values.n_quadrature_points);
                    fe_values[u_fe].get_function_values(local_current_solution, solution_u);

// loop over quadrature points of current tria and integrate penalty matrix contribution
                    for (unsigned int q = 0; q < n_q_points; ++q) {
                      unit_q_point = unit_q_points[q];

                      for (unsigned int i = 0; i < dofs_per_cell; ++i) {
                        component_index_i = _fe_solid.system_to_component_index(i).first;
                        if (component_index_i == port_comp) {
                          N_i = _fe_solid.shape_value(i, unit_q_point);
                          cell_rhs(i) -= port_spring * N_i * solution_u[q][component_index_i] * gauss_weight * tmp_area;
                          for (unsigned int j = 0; j < dofs_per_cell; ++j) {
                            component_index_j = _fe_solid.system_to_component_index(j).first;
                            if (component_index_j == port_comp) {
                              N_j = _fe_solid.shape_value(j, unit_q_point);
                              cell_penalty_matrix(i, j) -=
                                  port_spring * N_i * N_j * gauss_weight *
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
                                                                cell_rhs,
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
  void EddElasticityNonLin<dim>::_AssembleSystem() {
    TimerOutput::Scope t(this->compute_timer, "EddElasticityNonLin<dim>::_AssembleSystem");

    bool should_get_density_data = (this->data.problem_type == "couple");
    //Compute the current, total solution, i.e. starting value of
    //current load step and current solution_delta
    Vector<double> local_current_solution = _GetTotalSolution(_solution_delta);

    // 2 different quadrature rules for inside and boundary cells,
    // For the inside cells, std quadrature formula,
    // For the boundary cells, we consider higher number of quadrature points
    QGauss<dim> quadrature_formula_inside(_fe_solid.degree + 1);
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

    const FEValuesExtractors::Vector u_fe(0);

    // Weak material contribution. 1 for inside q_points, 10e-3 or similar for outside q_points.
    double q_point_contribution;
    Point<dim> q_point; // This is used to determine if the q_point is inside or outside shape.

    unsigned int dofs_per_cell = _fe_solid.dofs_per_cell;

    // Variable to collect local cell contribution.
    FullMatrix<double> cell_matrix(dofs_per_cell, dofs_per_cell);
    Vector<double> cell_rhs(dofs_per_cell);

    std::vector<types::global_dof_index> local_dof_indices(dofs_per_cell);

    double heaviside_gamma = 1.0;
    bool energy_interpolation = this->data.energy_interpolation;

    for (const auto &cell : this->_dof_handler_base.active_cell_iterators()) {
      // if cell belong to some other domain, do nothing
      if (!cell->is_locally_owned())
        continue;

      if(cell->material_id() == e_outside_cell) {
        if(should_get_density_data)
          this->pseudo_densities[cell->id()] = -1e-20;
        continue;
      }

      cell_matrix = 0.0;
      cell_rhs = 0.0;

      fe_values_hp_inside.reinit(cell);
      fe_values_hp_boundary.reinit(cell);

      // Check if the cell is inside the domain, so after this condition we do not have to worry about the outside cells.
      if (EddTools::CellIsInside<dim>(cell)) {
        // Check if the cell is not boundary.
        if (cell->material_id() != e_boundary_cell) {

          double physical_density = 1.0;

          if(should_get_density_data) {
            this->penalty = this->data.initial_penalty;
            physical_density = GetPhysicalDensity(this->pseudo_densities[cell->id()], this->penalty);

            if(energy_interpolation)
              heaviside_gamma = SmoothedHeavisideProjection(physical_density, this->data.heaviside_beta, this->data.heaviside_threshold, this->data.heaviside_type);
          }

          const FEValues<dim> &fe_values_inside = fe_values_hp_inside.get_present_fe_values();
          //Vector to store the gradients of the solution at
          //n_q_points quadrature points
          std::vector<Tensor<2, dim> > solution_grads_u(fe_values_inside.n_quadrature_points);
          //Fill the previous vector using get_function_gradients
          fe_values_inside[u_fe].get_function_gradients(local_current_solution, solution_grads_u);

          for (unsigned int q = 0; q < fe_values_inside.n_quadrature_points; ++q) {
            // ------- ENERGY INTERPOLATION ---------------------------
            // The heaviside projection is employed at the kinematic level
            // Therefore, the scaling is applied to the gradient of the solution
            // This is equivalent to applying it directly to the solution
            // The scaling cannot be applied to F directly, because this would also scale the position X.
            Tensor<2, dim> F_def_grad = Physics::Elasticity::Kinematics::F(heaviside_gamma * solution_grads_u[q]);
            SymmetricTensor<2, dim> lin_strain_interpolated = symmetrize((1.0 - heaviside_gamma) * solution_grads_u[q]);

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
            const double JxW = fe_values_inside.JxW(q);

            for (unsigned int i = 0; i < dofs_per_cell; ++i) {
              // ---------- ENERGY INTERPOLATION ----------------
              // Apply Heaviside Gamma at this stage to the shape functions
              Tensor<2, dim> shape_gradient_wrt_ref_config_i = heaviside_gamma * fe_values_inside[u_fe].gradient(i, q);
              SymmetricTensor<2, dim> sym_shape_gradient_lin_i = (1.0 - heaviside_gamma) * fe_values_inside[u_fe].symmetric_gradient(i, q);

              SymmetricTensor<2, dim> sym_def_grad_shape_grad_wrt_ref_i = symmetrize(
                  transpose(F_def_grad) * shape_gradient_wrt_ref_config_i);

              cell_rhs(i) -= sym_def_grad_shape_grad_wrt_ref_i * S_sec_pk_stress * JxW;
              if(energy_interpolation)
                cell_rhs(i) -= sym_shape_gradient_lin_i * lin_cauchy_stress * JxW;

              for (unsigned int j = 0; j < dofs_per_cell; ++j) {
                // Apply Heaviside Gamma at this stage to the shape functions
                Tensor<2, dim> shape_gradient_wrt_ref_config_j = heaviside_gamma * fe_values_inside[u_fe].gradient(j, q);
                SymmetricTensor<2, dim> sym_shape_gradient_lin_j = (1.0 - heaviside_gamma) * fe_values_inside[u_fe].symmetric_gradient(j, q);

                SymmetricTensor<2, dim> sym_shape_grad_wrt_ref_j_def_grad = symmetrize(
                    transpose(shape_gradient_wrt_ref_config_j) * F_def_grad);

                cell_matrix(i, j) += ((symmetrize(transpose(shape_gradient_wrt_ref_config_j) *
                                                  shape_gradient_wrt_ref_config_i) *
                                       S_sec_pk_stress) //geometrical contribution
                                      + (sym_def_grad_shape_grad_wrt_ref_i *
                                         L_elasticity_tensor // The material contribution:
                                         * sym_shape_grad_wrt_ref_j_def_grad))
                                     * JxW;


                if(energy_interpolation)
                  cell_matrix(i, j) +=
                      sym_shape_gradient_lin_i * C_elasticity_tensor * sym_shape_gradient_lin_j * JxW;
              } // end of j loop
            } // end of i loop
          } // end of loop over quadrature points

          // Check if we deal with pseudo densities
          // TODO: Do we need this?
          if(should_get_density_data) {
            this->cell_stiffness_matrices[cell->id()] = cell_matrix;
            cell_matrix *= physical_density;
            cell_rhs *= physical_density;
          }

        }// end of cell->material_id() != 1

        // base cells intersected by shape: gauss-point oversampling
        if (cell->material_id() == e_boundary_cell) {

          if(should_get_density_data)
            this->pseudo_densities[cell->id()] = 1.0 + 1e-20;

          const FEValues<dim> &fe_values_boundary = fe_values_hp_boundary.get_present_fe_values();

          //Vector to store the gradients of the solution at
          //n_q_points quadrature points
          std::vector<Tensor<2, dim> > solution_grads_u(fe_values_boundary.n_quadrature_points);
          //Fill the previous vector using get_function_gradients
          fe_values_boundary[u_fe].get_function_gradients(local_current_solution, solution_grads_u);

          for (unsigned int q = 0; q < fe_values_boundary.n_quadrature_points; ++q) {

            q_point = fe_values_boundary.quadrature_point(q);
            q_point_contribution = 1;

            if (!GeometryAlgorithms::PointInShape(q_point, this->_tria_shape, this->min_face_length_base))
              q_point_contribution = this->data.weak_material;

            Tensor<2, dim> F_def_grad = Physics::Elasticity::Kinematics::F(solution_grads_u[q]);

            // Jacobian check
            double det_F = _nl_mat->GetDeterminantDefoGrad(F_def_grad);
            if (det_F <= 0)
              terminate_loadstep = 1;

            SymmetricTensor<2, dim> S_sec_pk_stress = _nl_mat->GetSecondPiolaStress(F_def_grad);
            SymmetricTensor<4, dim> L_elasticity_tensor = _nl_mat->GetLagrangianElasticityTensor(F_def_grad);

            //The quadrature weight for the current quadrature point
            const double JxW = fe_values_boundary.JxW(q);

            for (unsigned int i = 0; i < dofs_per_cell; ++i) {
              //Assemble system_rhs contribution
              Tensor<2, dim> shape_gradient_wrt_ref_config_i = fe_values_boundary[u_fe].gradient(i, q);
              SymmetricTensor<2, dim> sym_def_grad_shape_grad_wrt_ref_i = symmetrize(
                  transpose(F_def_grad) * shape_gradient_wrt_ref_config_i);

              cell_rhs(i) -=
                  sym_def_grad_shape_grad_wrt_ref_i * S_sec_pk_stress * JxW * q_point_contribution;

              for (unsigned int j = 0; j < dofs_per_cell; ++j) {
                Tensor<2, dim> shape_gradient_wrt_ref_config_j = fe_values_boundary[u_fe].gradient(j, q);
                SymmetricTensor<2, dim> sym_shape_grad_wrt_ref_j_def_grad = symmetrize(
                    transpose(shape_gradient_wrt_ref_config_j) * F_def_grad);

                cell_matrix(i, j) += ((symmetrize(transpose(shape_gradient_wrt_ref_config_j) *
                                                  shape_gradient_wrt_ref_config_i) *
                                       S_sec_pk_stress) //geometrical contribution
                                      + (sym_def_grad_shape_grad_wrt_ref_i *
                                         L_elasticity_tensor // The material contribution:
                                         * sym_shape_grad_wrt_ref_j_def_grad))
                                     * JxW
                                     * q_point_contribution;

              }
            }
          } // end of loop over quadrature points
        }// end of cell->material_id() == 1

        local_dof_indices.resize(cell->get_fe().dofs_per_cell);
        cell->get_dof_indices(local_dof_indices);

        this->_constraints.distribute_local_to_global(cell_matrix,
                                                      cell_rhs,
                                                      local_dof_indices,
                                                      this->_system_matrix,
                                                      this->_system_rhs);

      }// end of _CellIsInside()

    }// end of loop over cells

    // Add the PenaltyMatrix to enforce Dirichlet boundary condition.
    _DirichletPenaltyMatrix();

    if(std::find_if(this->data.responses.begin(), this->data.responses.end(), [](std::string response ) {return response == "compliant_mechanism_local_stress" || response == "compliant_mechanism_maxU";}) != this->data.responses.end())
      _SpringStiffnessMatrix();

    this->_system_matrix.compress(VectorOperation::add);
    this->_system_rhs.compress(VectorOperation::add);

  } // end of _AssembleSystem function


  template<>
  void EddElasticityNonLin<2>::_IntegrateCellRhs(typename hp::DoFHandler<2>::active_cell_iterator &cell,
                                                 Point<2> &segment_p1, Point<2> &segment_p2,
                                                 std::vector<std::vector<Point<2>>> &subtriangulation,
                                                 unsigned int &id,
                                                 Vector<double> &rhs) {
    (void) subtriangulation;

    unsigned int dofs_per_cell = cell->get_fe().dofs_per_cell;

    rhs.reinit(dofs_per_cell);

    Point<2> tmp_unit_q_point, tmp_q_point;
    std::vector<Point<2> > unit_q_points;

    double N_i, frac, d_ext;
    double segment_jacobian, segment_gauss_weight;
    unsigned int neumann_comp, component_index;

    const unsigned int n_q_points = 2;
    const double frac_1 = 0.2113249;
    const double frac_2 = 0.7886751;

    unit_q_points.clear();

    double step_fraction = accum_load + curr_load;
    double current_load = data.nbc_value[id] * step_fraction;
    neumann_comp = data.nbc_comp[id];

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

    // integrate quadrature point contributions
    for (unsigned int q = 0; q < n_q_points; ++q) {
      tmp_unit_q_point = unit_q_points[q];

      for (unsigned int i = 0; i < dofs_per_cell; ++i) {
        component_index = _fe_solid.system_to_component_index(i).first;
        if (component_index == neumann_comp) {
          N_i = _fe_solid.shape_value(i, tmp_unit_q_point);
          rhs(i) += N_i * current_load * segment_gauss_weight * segment_jacobian;
        }
      }
    }
  }

  template<>
  void EddElasticityNonLin<3>::_IntegrateCellRhs(typename hp::DoFHandler<3>::active_cell_iterator &cell,
                                                 Point<3> &segment_p1, Point<3> &segment_p2,
                                                 std::vector<std::vector<Point<3>>> &subtriangulation,
                                                 unsigned int &id,
                                                 Vector<double> &rhs) {
    // dim=3 --> ignore segment_p1, segment_p2 input
    (void) segment_p1, (void) segment_p2;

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

    double step_fraction = accum_load + curr_load;
    double current_load = data.nbc_value[id] * step_fraction;
    std::vector<double> vec_current_load;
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
      vec_current_load.clear();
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

        tmp_value *= current_load;
        vec_current_load.push_back(tmp_value);

        unit_q_points.push_back(unit_q_point);
      }

      // loop over quadrature points of current tria and integrate rhs contribution
      for (unsigned int q = 0; q < n_q_points; ++q) {
        unit_q_point = unit_q_points[q];

        for (unsigned int i = 0; i < dofs_per_cell; ++i) {
          component_index = _fe_solid.system_to_component_index(i).first;
          if (component_index == neumann_comp) {
            N_i = _fe_solid.shape_value(i, unit_q_point);
            rhs(i) += N_i * current_load * gauss_weight * unit_tria_area * tmp_area;
          }
        }
      }
    }

  }

  template<>
  void EddElasticityNonLin<2>::_AssembleRhs() {
    TimerOutput::Scope t(this->compute_timer,
                         "EddElasticityNonLin<dim>::_AssembleRhs");

    this->_external_force = 0.0;

    Vector<double> cell_rhs;
    std::vector<unsigned int> local_dof_indices;
    Point<2> v1, v2, segment_p1, segment_p2;
    std::vector<std::vector<Point<2>>> dummy_subtriangulation;

    typename hp::DoFHandler<2>::active_cell_iterator base_cell = _dof_handler_base.begin_active();


    // loop over neumann boundary
    for (unsigned int id = 0; id < data.nbc_id.size(); ++id) {

      unsigned int neumann_id = data.nbc_id[id];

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
              this->_constraints.distribute_local_to_global(cell_rhs, local_dof_indices, this->_external_force);
            }
          }

        }
      }
    }

    this->_system_rhs.compress(VectorOperation::add);
    this->_external_force.compress(VectorOperation::add);

  }

  template<>
  void EddElasticityNonLin<3>::_AssembleRhs() {
    TimerOutput::Scope t(this->compute_timer,
                         "EddElasticityNonLin<dim>::_AssembleRhs");

    this->_external_force = 0.0;

    Vector<double> cell_rhs;
    std::vector<unsigned int> local_dof_indices;
    std::vector<Point<3> > tmp_intersection_vertices;
    std::vector<std::vector<Point<3>>> subtriangulation;
    Point<3> v1, v2, v3;
    Point<3> dummy_p1, dummy_p2;

    typename hp::DoFHandler<3>::active_cell_iterator base_cell = _dof_handler_base.begin_active();

    // loop over neumann boundary
    for (unsigned int id = 0; id < data.nbc_id.size(); ++id) {
      unsigned int neumann_id = data.nbc_id[id];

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
                  if (subtriangulation.size() < 1)
                    std::cout << "subtriangulation.size(): " << subtriangulation.size()
                              << std::endl;

                  // add cell contribution to system rhs
                  local_dof_indices.resize(base_cell->get_fe().dofs_per_cell);
                  base_cell->get_dof_indices(local_dof_indices);
                  this->_constraints.distribute_local_to_global(cell_rhs, local_dof_indices,
                                                                this->_system_rhs);
                  this->_constraints.distribute_local_to_global(cell_rhs, local_dof_indices,
                                                                this->_external_force);
                }
            }
          }
        }
      }
    }

    this->_system_rhs.compress(VectorOperation::add);
    this->_external_force.compress(VectorOperation::add);

  }


  template<int dim>
  void EddElasticityNonLin<dim>::_SolveNewtonUpdate(LA::MPI::Vector &newton_update) {

    TimerOutput::Scope t(compute_timer, "EddElasticityNonLin<dim>::_SolveNewtonUpdate");

    LA::MPI::Vector completely_distributed_solution(this->_system_rhs);
    completely_distributed_solution = 0.0;
    this->_constraints.set_zero(completely_distributed_solution);

    this->SolveLinearSystem(this->_system_matrix, completely_distributed_solution, this->_system_rhs,
                            this->data.solver_name);

    this->_constraints.distribute(completely_distributed_solution);

    newton_update = completely_distributed_solution;
  }

  template<int dim>
  void EddElasticityNonLin<dim>::_Postprocess() {

    TimerOutput::Scope t(this->compute_timer, "EddElasticityNonLin<dim>::_Postprocess");

    _UpdateQPointHistory();
    this->AssembleSmoothingMatrix();

    if (dim == 2) {

      for (unsigned int i = e_sym_grad_u_11; i <= e_sym_grad_u_22; ++i) {
        _AssembleSmoothingRhs(i);
        this->SolveSmoothingSystem();
        _UpdatePostprocessingData(i);
      }

      for (unsigned int i = e_green_lagrange_E_11; i <= e_green_lagrange_E_22; ++i) {
        _AssembleSmoothingRhs(i);
        this->SolveSmoothingSystem();
        _UpdatePostprocessingData(i);
      }

      for (unsigned int i = e_def_grad_F_11; i <= e_def_grad_F_22; ++i) {
        _AssembleSmoothingRhs(i);
        this->SolveSmoothingSystem();
        _UpdatePostprocessingData(i);
      }

      for (unsigned int i = e_sec_piola_kirchhoff_S_11; i <= e_sec_piola_kirchhoff_S_22; ++i) {
        _AssembleSmoothingRhs(i);
        this->SolveSmoothingSystem();
        _UpdatePostprocessingData(i);
      }

      for (unsigned int i = e_cauchy_s_11; i <= e_cauchy_s_22; ++i) {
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

      for (unsigned int i = e_green_lagrange_E_11; i <= e_green_lagrange_E_33; ++i) {
        _AssembleSmoothingRhs(i);
        this->SolveSmoothingSystem();
        _UpdatePostprocessingData(i);
      }

      for (unsigned int i = e_def_grad_F_11; i <= e_def_grad_F_33; ++i) {
        _AssembleSmoothingRhs(i);
        this->SolveSmoothingSystem();
        _UpdatePostprocessingData(i);
      }

      for (unsigned int i = e_sec_piola_kirchhoff_S_11; i <= e_sec_piola_kirchhoff_S_33; ++i) {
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

    unsigned int enum_index = e_strain_energy;
    _AssembleSmoothingRhs(enum_index);
    this->SolveSmoothingSystem();
    _UpdatePostprocessingData(enum_index);

    enum_index = e_von_mises_s;
    _AssembleSmoothingRhs(enum_index);
    this->SolveSmoothingSystem();
    _UpdatePostprocessingData(enum_index);

  }

  template<int dim>
  void EddElasticityNonLin<dim>::_AssembleSmoothingRhs(unsigned int assembly_flag) {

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

          else if (assembly_flag == e_sym_grad_u_13)
            q_value = local_quadrature_points_history[q].sym_grad_U[0][2];
          else if (assembly_flag == e_sym_grad_u_23)
            q_value = local_quadrature_points_history[q].sym_grad_U[1][2];
          else if (assembly_flag == e_sym_grad_u_33)
            q_value = local_quadrature_points_history[q].sym_grad_U[2][2];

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

          else if (assembly_flag == e_def_grad_F_11)
            q_value = local_quadrature_points_history[q].F[0][0];
          else if (assembly_flag == e_def_grad_F_12)
            q_value = local_quadrature_points_history[q].F[0][1];
          else if (assembly_flag == e_def_grad_F_21)
            q_value = local_quadrature_points_history[q].F[1][0];
          else if (assembly_flag == e_def_grad_F_22)
            q_value = local_quadrature_points_history[q].F[1][1];

          else if (assembly_flag == e_def_grad_F_13)
            q_value = local_quadrature_points_history[q].F[0][2];
          else if (assembly_flag == e_def_grad_F_23)
            q_value = local_quadrature_points_history[q].F[1][2];
          else if (assembly_flag == e_def_grad_F_31)
            q_value = local_quadrature_points_history[q].F[2][0];
          else if (assembly_flag == e_def_grad_F_32)
            q_value = local_quadrature_points_history[q].F[2][1];
          else if (assembly_flag == e_def_grad_F_33)
            q_value = local_quadrature_points_history[q].F[2][2];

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

          else if (assembly_flag == e_cauchy_s_11)
            q_value = local_quadrature_points_history[q].cauchy_s[0][0];
          else if (assembly_flag == e_cauchy_s_12)
            q_value = local_quadrature_points_history[q].cauchy_s[0][1];
          else if (assembly_flag == e_cauchy_s_22)
            q_value = local_quadrature_points_history[q].cauchy_s[1][1];

          else if (assembly_flag == e_cauchy_s_13)
            q_value = local_quadrature_points_history[q].cauchy_s[0][2];
          else if (assembly_flag == e_cauchy_s_23)
            q_value = local_quadrature_points_history[q].cauchy_s[1][2];
          else if (assembly_flag == e_cauchy_s_33)
            q_value = local_quadrature_points_history[q].cauchy_s[2][2];

          else if (assembly_flag == e_strain_energy)
            q_value = local_quadrature_points_history[q].strain_energy;

          else if (assembly_flag == e_von_mises_s)
            q_value = _nl_mat->GetVonMisesStress(local_quadrature_points_history[q].F);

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
  void EddElasticityNonLin<dim>::_UpdatePostprocessingData(unsigned int assembly_flag) {

    Vector<double> reduced_smoothing_solution(this->_smoothing_solution);

    std::vector<DataComponentInterpretation::DataComponentInterpretation>
        vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);

    std::vector<std::string> vec_names;

    if (assembly_flag == e_sym_grad_u_11) {
      postprocessing_data.sym_grad_U11.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.sym_grad_U11 = reduced_smoothing_solution;
      vec_names.emplace_back("sym_grad_U11");

    } else if (assembly_flag == e_sym_grad_u_12) {
      postprocessing_data.sym_grad_U12.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.sym_grad_U12 = reduced_smoothing_solution;
      vec_names.emplace_back( "sym_grad_U12");

    } else if (assembly_flag == e_sym_grad_u_22) {
      postprocessing_data.sym_grad_U22.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.sym_grad_U22 = reduced_smoothing_solution;
      vec_names.emplace_back( "sym_grad_U22");

    } else if (assembly_flag == e_sym_grad_u_13) {
      postprocessing_data.sym_grad_U13.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.sym_grad_U13 = reduced_smoothing_solution;
      vec_names.emplace_back( "sym_grad_U13");

    } else if (assembly_flag == e_sym_grad_u_23) {
      postprocessing_data.sym_grad_U23.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.sym_grad_U23 = reduced_smoothing_solution;
      vec_names.emplace_back( "sym_grad_U23");

    } else if (assembly_flag == e_sym_grad_u_33) {
      postprocessing_data.sym_grad_U33.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.sym_grad_U33 = reduced_smoothing_solution;
      vec_names.emplace_back("sym_grad_U33");

    } else if (assembly_flag == e_green_lagrange_E_11) {
      postprocessing_data.E11.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.E11 = reduced_smoothing_solution;
      vec_names.emplace_back("E11");

    } else if (assembly_flag == e_green_lagrange_E_12) {
      postprocessing_data.E12.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.E12 = reduced_smoothing_solution;
      vec_names.emplace_back( "E12");

    } else if (assembly_flag == e_green_lagrange_E_22) {
      postprocessing_data.E22.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.E22 = reduced_smoothing_solution;
      vec_names.emplace_back( "E22");

    } else if (assembly_flag == e_green_lagrange_E_13) {
      postprocessing_data.E13.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.E13 = reduced_smoothing_solution;
      vec_names.emplace_back( "E13");

    } else if (assembly_flag == e_green_lagrange_E_23) {
      postprocessing_data.E23.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.E23 = reduced_smoothing_solution;
      vec_names.emplace_back( "E23");

    } else if (assembly_flag == e_green_lagrange_E_33) {
      postprocessing_data.E33.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.E33 = reduced_smoothing_solution;
      vec_names.emplace_back("E33");

    } else if (assembly_flag == e_def_grad_F_11) {
      postprocessing_data.F11.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.F11 = reduced_smoothing_solution;
      vec_names.emplace_back("F11");

    } else if (assembly_flag == e_def_grad_F_12) {
      postprocessing_data.F12.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.F12 = reduced_smoothing_solution;
      vec_names.emplace_back("F12");

    }else if (assembly_flag == e_def_grad_F_21) {
      postprocessing_data.F21.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.F21 = reduced_smoothing_solution;
      vec_names.emplace_back("F21");

    } else if (assembly_flag == e_def_grad_F_22) {
      postprocessing_data.F22.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.F22 = reduced_smoothing_solution;
      vec_names.emplace_back("F22");

    } else if (assembly_flag == e_def_grad_F_13) {
      postprocessing_data.F13.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.F13 = reduced_smoothing_solution;
      vec_names.emplace_back("F13");

    } else if (assembly_flag == e_def_grad_F_23) {
      postprocessing_data.F23.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.F23 = reduced_smoothing_solution;
      vec_names.emplace_back( "F23");

    } else if (assembly_flag == e_def_grad_F_31) {
      postprocessing_data.F31.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.F31 = reduced_smoothing_solution;
      vec_names.emplace_back("F31");

    } else if (assembly_flag == e_def_grad_F_32) {
      postprocessing_data.F32.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.F32 = reduced_smoothing_solution;
      vec_names.emplace_back("F32");

    } else if (assembly_flag == e_def_grad_F_33) {
      postprocessing_data.F33.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.F33 = reduced_smoothing_solution;
      vec_names.emplace_back( "F33");

    } else if (assembly_flag == e_sec_piola_kirchhoff_S_11) {
      postprocessing_data.S11.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.S11 = reduced_smoothing_solution;
      vec_names.emplace_back( "S11");

    } else if (assembly_flag == e_sec_piola_kirchhoff_S_12) {
      postprocessing_data.S12.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.S12 = reduced_smoothing_solution;
      vec_names.emplace_back( "S12");

    } else if (assembly_flag == e_sec_piola_kirchhoff_S_22) {
      postprocessing_data.S22.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.S22 = reduced_smoothing_solution;
      vec_names.emplace_back( "S22");

    } else if (assembly_flag == e_sec_piola_kirchhoff_S_13) {
      postprocessing_data.S13.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.S13 = reduced_smoothing_solution;
      vec_names.emplace_back( "S13");

    } else if (assembly_flag == e_sec_piola_kirchhoff_S_23) {
      postprocessing_data.S23.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.S23 = reduced_smoothing_solution;
      vec_names.emplace_back( "S23");

    } else if (assembly_flag == e_sec_piola_kirchhoff_S_33) {
      postprocessing_data.S33.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.S33 = reduced_smoothing_solution;
      vec_names.emplace_back( "S33");

    } else if (assembly_flag == e_cauchy_s_11) {
      postprocessing_data.cauchy11.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.cauchy11 = reduced_smoothing_solution;
      vec_names.emplace_back( "cauchy11");

    } else if (assembly_flag == e_cauchy_s_12) {
      postprocessing_data.cauchy12.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.cauchy12 = reduced_smoothing_solution;
      vec_names.emplace_back( "cauchy12");

    } else if (assembly_flag == e_cauchy_s_22) {
      postprocessing_data.cauchy22.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.cauchy22 = reduced_smoothing_solution;
      vec_names.emplace_back( "cauchy22");

    } else if (assembly_flag == e_cauchy_s_13) {
      postprocessing_data.cauchy13.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.cauchy13 = reduced_smoothing_solution;
      vec_names.emplace_back( "cauchy13");

    } else if (assembly_flag == e_cauchy_s_23) {
      postprocessing_data.cauchy23.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.cauchy23 = reduced_smoothing_solution;
      vec_names.emplace_back( "cauchy23");

    } else if (assembly_flag == e_cauchy_s_33) {
      postprocessing_data.cauchy33.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.cauchy33 = reduced_smoothing_solution;
      vec_names.emplace_back( "cauchy33");

    } else if (assembly_flag == e_strain_energy) {
      postprocessing_data.strain_energy.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.strain_energy = reduced_smoothing_solution;
      vec_names.emplace_back( "strain_energy");

    } else if (assembly_flag == e_von_mises_s) {
      postprocessing_data.vm_stress.reinit(this->_smoothing_dof_handler.n_dofs());
      postprocessing_data.vm_stress = reduced_smoothing_solution;
      vec_names.emplace_back("vm_stress");

    }

    bvp_output.template PushDataName<Vector<double>>(reduced_smoothing_solution, vec_names,
                                                     vec_data_component_interpretation,
                                                     &this->_smoothing_dof_handler);
  }

  template<int dim>
  void EddElasticityNonLin<dim>::_UpdateShapePostprocessingData(unsigned int assembly_flag) {

    std::vector<DataComponentInterpretation::DataComponentInterpretation>
        shape_component_interpretation(1, DataComponentInterpretation::component_is_scalar);
    std::vector<std::string> output_names;

    if (assembly_flag == e_von_mises_s) {
      shape_postprocessing_data.shape_vm_stress.reinit(this->_shape_smoothing_dof_handler.n_dofs());
      shape_postprocessing_data.shape_vm_stress = this->_shape_smoothing_solution;

      output_names.clear(); output_names.emplace_back("vm_stress");

    } else{
      std::string err = (std::string)__FILE__ + ":" + std::to_string(__LINE__) + " Incorrect assembly flag";
      throw std::runtime_error(err);
    }

    this->_smooth_shape_output.template PushDataName<Vector<double>>(this->_shape_smoothing_solution, output_names,
                                                                     shape_component_interpretation,
                                                                     &this->_shape_smoothing_dof_handler);
  }


  template<int dim>
  void EddElasticityNonLin<dim>::_SolveLoadStepNR() {

    /*A vector used for all the newton increments*/
    _newton_update = 0.0;
    error_NR.Reset();

    newton_iteration = 0;
    if (this->data.verbose)
      pcout <<"Load Step: " << load_step <<" | Residual: ";
    for (; newton_iteration < this->data.max_NR_iter; ++newton_iteration) {
      // Reset the tangent matrix and the rhs vector
      this->_system_matrix = 0.0;
      this->_system_rhs = 0.0;

      _AssembleSystem();
      terminate_loadstep = Utilities::MPI::sum(terminate_loadstep, mpi_communicator);
      if(terminate_loadstep >= 1)
        return;
      _AssembleRhs();

      if (newton_iteration == 0) {
        error_NR.Initialize(_GetErrorResidual());
      }
      double error_residual_norm = error_NR.GetNormalizedError(_GetErrorResidual());

      if (this->data.verbose)
        pcout << error_residual_norm << " | \t ";

      /*Problem has to be solved at least once*/
      if (newton_iteration > 0 && error_residual_norm <= this->data.tol_residual_NR) {
        break;
      }
      _SolveNewtonUpdate(_newton_update);

      //ADD THE NEWTION INCREMENT TO THE LOAD STEP DELTA solution_delta
      _solution_delta += _newton_update;

    }

    if (this->data.verbose)
      pcout << std::endl;

  }


  template<int dim>
  void EddElasticityNonLin<dim>::Run() {

    accum_load = 0.0;
    load_step = 0;
    curr_load = init_load;

    _SetupSystem();

    while(true) {
      this->pcout << "accumulated load : " << accum_load << "; current load: " << curr_load << std::endl;

      /*Always reset the increment vector - not to be mistaken with
      the newton update!!!*/
      _solution_delta = 0.0;

      /*Compute for the current load step the incremental solution using
      Newton-Rapshon*/
      _SolveLoadStepNR();

      // Convergence check, distortion check
      // If no convergence, restart the increment with smaller load
      if (newton_iteration >= this->data.max_NR_iter || terminate_loadstep >= 1) {
        curr_load *= 0.5;
        if(curr_load < 1.e-5)
          throw std::runtime_error("Load step is too small! The problem is unsolvable.");
        this->pcout << "No convergence in Newton iterations! Restarting the increment with load: " << curr_load << std::endl;
        terminate_loadstep = 0;
        continue;
      }
      // If converged, compute accumulated load
      accum_load += curr_load;

      /*add the converged delta to the solution - not to be mistaken with
      the newton update!!!*/
      this->_solution += _solution_delta;

      ++load_step;

      if(accum_load >= 1.0)
        break;

      // Load step control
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

    _Postprocess();
    _OutputResults(opt_iteration);
    _PostprocessShape();

    ++opt_iteration;

  } // end of run

  template<int dim>
  Vector<double> EddElasticityNonLin<dim>::GetPostprocessingData(unsigned int &data_flag) {
    Vector<double> postprocessing_vector;
    if (data_flag == e_sym_grad_u_11) postprocessing_vector = postprocessing_data.sym_grad_U11;
    else if (data_flag == e_sym_grad_u_12) postprocessing_vector = postprocessing_data.sym_grad_U12;
    else if (data_flag == e_sym_grad_u_22) postprocessing_vector = postprocessing_data.sym_grad_U22;
    else if (data_flag == e_sym_grad_u_13) postprocessing_vector = postprocessing_data.sym_grad_U13;
    else if (data_flag == e_sym_grad_u_23) postprocessing_vector = postprocessing_data.sym_grad_U23;
    else if (data_flag == e_sym_grad_u_33) postprocessing_vector = postprocessing_data.sym_grad_U33;
    else if (data_flag == e_green_lagrange_E_11) postprocessing_vector = postprocessing_data.E11;
    else if (data_flag == e_green_lagrange_E_12) postprocessing_vector = postprocessing_data.E12;
    else if (data_flag == e_green_lagrange_E_22) postprocessing_vector = postprocessing_data.E22;
    else if (data_flag == e_green_lagrange_E_13) postprocessing_vector = postprocessing_data.E13;
    else if (data_flag == e_green_lagrange_E_23) postprocessing_vector = postprocessing_data.E23;
    else if (data_flag == e_green_lagrange_E_33) postprocessing_vector = postprocessing_data.E33;
    else if (data_flag == e_def_grad_F_11) postprocessing_vector = postprocessing_data.F11;
    else if (data_flag == e_def_grad_F_12) postprocessing_vector = postprocessing_data.F12;
    else if (data_flag == e_def_grad_F_21) postprocessing_vector = postprocessing_data.F21;
    else if (data_flag == e_def_grad_F_22) postprocessing_vector = postprocessing_data.F22;
    else if (data_flag == e_def_grad_F_13) postprocessing_vector = postprocessing_data.F13;
    else if (data_flag == e_def_grad_F_23) postprocessing_vector = postprocessing_data.F23;
    else if (data_flag == e_def_grad_F_31) postprocessing_vector = postprocessing_data.F31;
    else if (data_flag == e_def_grad_F_32) postprocessing_vector = postprocessing_data.F32;
    else if (data_flag == e_def_grad_F_33) postprocessing_vector = postprocessing_data.F33;
    else if (data_flag == e_sec_piola_kirchhoff_S_11) postprocessing_vector = postprocessing_data.S11;
    else if (data_flag == e_sec_piola_kirchhoff_S_12) postprocessing_vector = postprocessing_data.S12;
    else if (data_flag == e_sec_piola_kirchhoff_S_22) postprocessing_vector = postprocessing_data.S22;
    else if (data_flag == e_sec_piola_kirchhoff_S_13) postprocessing_vector = postprocessing_data.S13;
    else if (data_flag == e_sec_piola_kirchhoff_S_23) postprocessing_vector = postprocessing_data.S23;
    else if (data_flag == e_sec_piola_kirchhoff_S_33) postprocessing_vector = postprocessing_data.S33;
    else if (data_flag == e_cauchy_s_11) postprocessing_vector = postprocessing_data.cauchy11;
    else if (data_flag == e_cauchy_s_12) postprocessing_vector = postprocessing_data.cauchy12;
    else if (data_flag == e_cauchy_s_22) postprocessing_vector = postprocessing_data.cauchy22;
    else if (data_flag == e_cauchy_s_13) postprocessing_vector = postprocessing_data.cauchy13;
    else if (data_flag == e_cauchy_s_23) postprocessing_vector = postprocessing_data.cauchy23;
    else if (data_flag == e_cauchy_s_33) postprocessing_vector = postprocessing_data.cauchy33;
    else if (data_flag == e_strain_energy) postprocessing_vector = postprocessing_data.strain_energy;
    else if (data_flag == e_von_mises_s) postprocessing_vector = postprocessing_data.vm_stress;
    else std::cerr << "Incorrect postprocessing data request." << std::endl;
    return postprocessing_vector;
  }

  template<int dim>
  Vector<double> EddElasticityNonLin<dim>::GetShapePostprocessingData(unsigned int &data_flag) {
    Vector<double> postprocessing_vector;
    if (data_flag == e_von_mises_s) postprocessing_vector = shape_postprocessing_data.shape_vm_stress;
    else throw std::runtime_error( "Incorrect postprocessing data request.");
    return postprocessing_vector;
  }

  template<int dim>
  hp::FECollection<dim> EddElasticityNonLin<dim>::GetBaseFE() {
    return _fe_collection;
  }

  template<int dim>
  void EddElasticityNonLin<dim>::_OutputResults(const unsigned int cycle) {

    // pushing data to output vector
    Vector<float> mat_id(this->_tria_base.n_active_cells());
    unsigned int counter = 0;
    for (const auto &cell : this->_dof_handler_base.active_cell_iterators()) {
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

    std::vector<std::string> rhs_names(dim, "rhs");
    std::vector<DataComponentInterpretation::DataComponentInterpretation>
        vec_data_component_interpretation(dim, DataComponentInterpretation::component_is_part_of_vector);
    bvp_output.template PushDataName<LA::MPI::Vector>(this->_system_rhs, rhs_names,
                                                      vec_data_component_interpretation,
                                                      &this->_dof_handler_base);

    std::vector<std::string> sol_names(dim, "sol");
    bvp_output.template PushDataName<LA::MPI::Vector>(this->_solution, sol_names,
                                                      vec_data_component_interpretation,
                                                      &this->_dof_handler_base);


    bvp_output.WriteDataOutput(cycle);
  }

  template<>
  void EddElasticityNonLin<2>::_IntegrateBaseCellShapeSmoothingRhs(std::vector<unsigned int> &enum_indices,
                                                                typename hp::DoFHandler<2>::active_cell_iterator &cell,
                                                                Point<2> &segment_p1, Point<2> &segment_p2,
                                                                std::vector<std::vector<Point<2>>> &subtriangulation,
                                                                Point<2> &v1, Point<2> &v2, Point<2> &v3,
                                                                Point<2> &anchor,
                                                                double &shape_cell_measure,
                                                                std::map<unsigned int,double> &base_cell_rhs_densities){

    // dim=2 --> ignore subtriangulation, v1, v2, v3 input
    (void) subtriangulation, (void) v1, (void) v2, (void) v3;

    for(auto &enum_index : enum_indices) {
      base_cell_rhs_densities[enum_index] = 0.0;
    }

    unsigned int dofs_per_cell, dof_index;
    Point<2> q_point, unit_q_point;
    std::vector<Point<2> > q_points, unit_q_points;

    Tensor<2, 2> F;
    std::map<unsigned int,std::vector<double>> rhs_densities;
    std::vector<unsigned int> local_dof_indices;

    double frac, d_ext, N_anchor, N_i;
    double segment_jacobian, segment_gauss_weight;

    const unsigned int n_q_points = 2;
    const double frac_1 = 0.2113249;
    const double frac_2 = 0.7886751;

    FESystem<2> _fe_smoothing(FE_Q<2>(this->data.poly_degree), 1);

    // Get the stress and strain vectors from the BVP, use enum
    std::map<unsigned int, Vector<double>> loc_postprocessing_data;

    for (unsigned int i = e_def_grad_F_11; i <= e_def_grad_F_22; ++i) {
      loc_postprocessing_data[i] = GetPostprocessingData(i);
    }

    q_points.clear();
    unit_q_points.clear();
    rhs_densities.clear();

    // determine location of quadrature points within base cell
    for (unsigned int q = 0; q < n_q_points; ++q) {
      frac = frac_1;
      if (q == 1)
        frac = frac_2;

      q_point = (1 - frac) * segment_p1;
      q_point += frac * segment_p2;

      if (!cell->point_inside(q_point))
        std::cout << "Integration point not within cell domain.." << std::endl;;

      for (unsigned int d = 0; d < 2; ++d) {
        d_ext = 2 * std::abs((cell->center()[d] - cell->vertex(0)[d]));
        unit_q_point[d] = (q_point[d] - cell->vertex(0)[d]) / d_ext;
      }

      q_points.push_back(q_point);
      unit_q_points.push_back(unit_q_point);
    }

    // determine density at each quadrature point
    dofs_per_cell = cell->get_fe().dofs_per_cell;
    local_dof_indices.resize(dofs_per_cell);
    cell->get_dof_indices(local_dof_indices);

    for (unsigned int q = 0; q < n_q_points; ++q) {
      unit_q_point = unit_q_points[q];

      F = 0;

      for (unsigned int i = 0; i < dofs_per_cell; ++i) {

        dof_index = local_dof_indices[i];

        {
          N_i = _fe_smoothing.shape_value(i, unit_q_point);

          F[0][0] += N_i * loc_postprocessing_data[e_def_grad_F_11][dof_index];
          F[0][1] += N_i * loc_postprocessing_data[e_def_grad_F_12][dof_index];
          F[1][0] += N_i * loc_postprocessing_data[e_def_grad_F_21][dof_index];
          F[1][1] += N_i * loc_postprocessing_data[e_def_grad_F_22][dof_index];

        }
      } // end of loop over dofs per cell

      double vm_stress = _nl_mat->GetVonMisesStress(F);

      for(auto &enum_index : enum_indices) {
        if(enum_index == e_von_mises_s){
          rhs_densities[enum_index].push_back(vm_stress);
        } else {
          std::string err_msg = (std::string)__FILE__ + ":" + std::to_string(__LINE__) +  " Wrong enum.";
          throw std::runtime_error(err_msg);
        }

      }


    }
    segment_jacobian = segment_p1.distance(segment_p2);
    segment_gauss_weight = .5;

    // integrate quadrature point contributions
    for (unsigned int q = 0; q < n_q_points; ++q) {
      q_point = q_points[q];
      N_anchor = 1 - (anchor.distance(q_point) / shape_cell_measure);
      for(auto &enum_index : enum_indices) {
        base_cell_rhs_densities[enum_index] += N_anchor * rhs_densities[enum_index][q] * segment_gauss_weight * segment_jacobian;
      }
    }
  } // end of function _IntegrateBaseCellShapeSmoothingRhs<2>


  template<>
  void EddElasticityNonLin<3>::_IntegrateBaseCellShapeSmoothingRhs(std::vector<unsigned int> &enum_indices,
                                                                typename hp::DoFHandler<3>::active_cell_iterator &cell,
                                                                Point<3> &segment_p1, Point<3> &segment_p2,
                                                                std::vector<std::vector<Point<3>>> &subtriangulation,
                                                                Point<3> &v1, Point<3> &v2, Point<3> &v3,
                                                                Point<3> &anchor,
                                                                double &shape_cell_measure,
                                                                std::map<unsigned int,double> &base_cell_rhs_densities){
    (void) enum_indices, (void) cell, (void) segment_p1, (void) segment_p2, (void) subtriangulation, (void) v1, (void) v2, (void) v3, (void) anchor, (void) shape_cell_measure, (void) base_cell_rhs_densities;
    std::string err_msg = (std::string)__FILE__ + ":" + std::to_string(__LINE__) +  " Not implemented.";
    throw std::runtime_error(err_msg);

  } // end of function _IntegrateBaseCellShapeSmoothingRhs<3>

  template<>
  void EddElasticityNonLin<2>::_AssembleShapeSmoothingRhs(std::vector<unsigned int> &enum_indices){

    const unsigned int n_shape_dofs = this->_shape_smoothing_dof_handler.n_dofs();

    _enum_shape_smoothing_rhs.clear();

    // rhs values at the corresponding cell
    std::map<unsigned int, double> shape_cell_rhs_values;
    std::map<unsigned int, double> base_cell_rhs_values;

    std::map<unsigned int, Vector<double>>  local_rhs_values;
    for(auto &enum_index : enum_indices) {
      _enum_shape_smoothing_rhs[enum_index].reinit(n_shape_dofs);
      shape_cell_rhs_values[enum_index] = 0.0;
      base_cell_rhs_values[enum_index] = 0.0;
      local_rhs_values[enum_index].reinit(n_shape_dofs);
    }


    const QGauss<2> void_quadrature(this->data.poly_degree + 1);
    const QGauss<2> cut_cell_quadrature(this->data.cut_cell_quadrature);
    const QGauss<1> shape_quadrature(1 + 1);

    hp::QCollection<2> q_collection_boundary;
    q_collection_boundary.push_back(void_quadrature);
    q_collection_boundary.push_back(cut_cell_quadrature);

    FESystem<2> fe_void(FE_Nothing<2>(), 1);

    FESystem<2> fe_solid(FE_Q<2>(this->data.poly_degree), 1);

    FESystem<1, 2>  fe_shape_scalar(FE_Q<1, 2>(1), 1); // this is different compared to response handler. this is scalar valued function.

    hp::FECollection<2> fe_collection;

    fe_collection.push_back(fe_void);
    fe_collection.push_back(fe_solid);

    // FEValues for boundary
    hp::FEValues<2> fe_values_hp_boundary(fe_collection, q_collection_boundary,
                                          update_values | update_quadrature_points | update_JxW_values |
                                          update_gradients);

    FEValues<1, 2> fe_values_shape(fe_shape_scalar, shape_quadrature,
                                   update_values | update_quadrature_points | update_JxW_values |
                                   update_normal_vectors);

    unsigned int dof_index, id;
    double shape_cell_measure;
    Point<2> vertex;
    Point<2> v1, v2, segment_p1, segment_p2;
    Point<2> dummy_v1, dummy_v2, dummy_v3;

    std::vector<typename hp::DoFHandler<2>::active_cell_iterator> adjacent_cells;
    std::vector<typename DoFHandler<1, 2>::active_cell_iterator> adjacent_cells_shape;

    std::vector<std::vector<Point<2>>> dummy_subtriangulation;

    typename hp::DoFHandler<2>::active_cell_iterator base_cell = this->_smoothing_dof_handler.begin_active();

    // integrate rhs alongside shape boundary
    const unsigned int n_vertices = this->_tria_shape.n_vertices();

    for (unsigned int v = 0; v < n_vertices; ++v) {
      dof_index = 0;
      adjacent_cells_shape = GridTools::find_cells_adjacent_to_vertex(this->_shape_smoothing_dof_handler, v);

      if (adjacent_cells_shape.empty())
        std::cout << "Could not establish adjacent_cells for shape vertex.." << std::endl;

      bool flag = true;

      for (const auto &adj_cell : adjacent_cells_shape) {

        for(auto &enum_index : enum_indices) {
          shape_cell_rhs_values[enum_index] = 0.0;
        }

        id = adj_cell->material_id();

        if (flag) {
          if (adj_cell->vertex_index(0) == v) {
            vertex = adj_cell->vertex(0);
            dof_index = adj_cell->vertex_dof_index(0, 0);
          } else if (adj_cell->vertex_index(1) == v) {
            vertex = adj_cell->vertex(1);
            dof_index = adj_cell->vertex_dof_index(1, 0);
          } else
            std::cout << "Could not establish dof_index.." << std::endl;
        }
        flag = false;

        v1 = adj_cell->vertex(0);
        v2 = adj_cell->vertex(1);

        shape_cell_measure = adj_cell->measure();

        for (unsigned int base_c = 0; base_c < this->boundary_cell_assignment[id].size(); ++base_c) {

          base_cell = this->boundary_cell_assignment[id][base_c];

          if (!base_cell->is_locally_owned())
            continue;

          fe_values_hp_boundary.reinit(base_cell);

          if (EddTools::BaseCellIsCutByShapeCell(base_cell, v1, v2)) {

            // determine segment_p1 and segment_p2
            EddTools::DetermineCellIntersectionSegment(base_cell, v1, v2, segment_p1, segment_p2);

            // integrate cell contribution from segment_p1 to segment_p2
            for(auto &enum_index : enum_indices) {
              base_cell_rhs_values[enum_index] = 0.0;
            }

            _IntegrateBaseCellShapeSmoothingRhs(enum_indices,base_cell, segment_p1, segment_p2,
                                                dummy_subtriangulation, dummy_v1, dummy_v2,
                                                dummy_v3,
                                                vertex, shape_cell_measure,
                                                base_cell_rhs_values);

            for(auto &enum_index : enum_indices) {
              shape_cell_rhs_values[enum_index] += base_cell_rhs_values[enum_index];
            }

          } // if BaseCellIsCutByShapeCell
        } // end of loop over boundary_cell_assignment

        for(auto &enum_index : enum_indices) {
          local_rhs_values[enum_index][dof_index] += shape_cell_rhs_values[enum_index];
        }

      } // end of loop over adjacent_cells_shape

    } // end of loop over n_vertices

    // Sum up local to processor contributions

    for(auto &enum_index : enum_indices) {
      Vector<double>  current_rhs_values(n_shape_dofs);

      for (unsigned int v = 0; v < n_vertices; ++v) {
        MPI_Allreduce(&local_rhs_values[enum_index][v], &current_rhs_values[v],
                      1, MPI_DOUBLE, MPI_SUM, mpi_communicator);
      }

      _enum_shape_smoothing_rhs[enum_index] = current_rhs_values;
    }


  } // end of function AssembleShapeSmoothingRhs<2>

  template<>
  void EddElasticityNonLin<3>::_AssembleShapeSmoothingRhs(std::vector<unsigned int> &enum_indices){
    (void) enum_indices;
    std::string err_msg = (std::string)__FILE__ + ":" + std::to_string(__LINE__) ;
    throw std::runtime_error(" Not implemented.");

  } // end of function AssembleShapeSmoothingRhs<3>

  template<int dim>
  void EddElasticityNonLin<dim>::_PostprocessShape(){
    TimerOutput::Scope t(this->compute_timer, "EddElasticityLin<dim>::_PostprocessShape");

    this->SetupShapeSmoothingSystem();

    this->AssembleShapeSmoothingMatrix();

    SparseDirectUMFPACK A_direct;
    A_direct.initialize(this->_shape_smoothing_matrix);

    std::vector<unsigned int> enum_indices;
    enum_indices.push_back(e_von_mises_s);

    _AssembleShapeSmoothingRhs(enum_indices);

    for(auto &enum_index : enum_indices) {
      this->SolveShapeSmoothingSystem(A_direct, this->_shape_smoothing_solution, _enum_shape_smoothing_rhs[enum_index]);
      _UpdateShapePostprocessingData(enum_index);
    }

    this->_smooth_shape_output.WriteDataOutput(opt_iteration);
  } // end of function PostprocessShape


} // end of StructuralOptimization namespace

template
class StructuralOptimization::EddElasticityNonLin<2>;

template
class StructuralOptimization::EddElasticityNonLin<3>;
