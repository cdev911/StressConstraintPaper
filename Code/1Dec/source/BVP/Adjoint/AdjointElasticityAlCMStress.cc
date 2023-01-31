// C++ headers

// Project headers
#include <AdjointElasticityAlCMStress.h>

namespace StructuralOptimization {
  
  template<int dim>
  AdjointElasticityAlCMStress<dim>::AdjointElasticityAlCMStress(Parameter &par_,
                                                          EddBVP_<dim> &primary_bvp_)
      :AdjointElasticityLin_<dim>(par_, primary_bvp_),
       mpi_communicator(par_.mpi_communicator),
       n_mpi_processes(par_.n_mpi_processes),
       this_mpi_process(par_.this_mpi_process),
       pcout(par_.pcout),
       compute_timer(par_.compute_timer),
       data(par_.data)
    {
      
    }


  template<int dim>
  AdjointElasticityAlCMStress<dim>::~AdjointElasticityAlCMStress() {

  }



  template<>
  void AdjointElasticityAlCMStress<2>::_CompliantMechanismIntegrateCellRhs(typename hp::DoFHandler<2>::active_cell_iterator &cell,
                                                     Point<2> &segment_p1, Point<2> &segment_p2,
                                                     std::vector<std::vector<Point<2>>> &subtriangulation,
                                                     unsigned int comp,
                                                     double magnitude,
                                                     Vector<double> &rhs) {
    (void)subtriangulation;

    unsigned int dofs_per_cell = cell->get_fe().dofs_per_cell;

    rhs.reinit(dofs_per_cell);

    Point<2> tmp_unit_q_point, tmp_q_point;
    std::vector<Point<2> > unit_q_points;

    double N_i, frac, d_ext;
    double segment_jacobian, segment_gauss_weight;
    unsigned int component_index;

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
        component_index = this->_fe_solid.system_to_component_index(i).first;
        if (component_index == comp) {
          N_i = this->_fe_solid.shape_value(i, tmp_unit_q_point);
          rhs(i) += N_i * magnitude * segment_gauss_weight * segment_jacobian;
        }
      }
    }
  }

  template<>
  void AdjointElasticityAlCMStress<3>::_CompliantMechanismIntegrateCellRhs(typename hp::DoFHandler<3>::active_cell_iterator &cell,
                                                     Point<3> &segment_p1, Point<3> &segment_p2,
                                                     std::vector<std::vector<Point<3>>> &subtriangulation,
                                                     unsigned int comp,
                                                     double magnitude,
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
    std::vector<double> vec_neumann_magnitude;
    double tmp_value = 0.0;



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

        tmp_value *= magnitude;
        vec_neumann_magnitude.push_back(tmp_value);

        unit_q_points.push_back(unit_q_point);
      }


      // loop over quadrature points of current tria and integrate rhs contribution
      for (unsigned int q = 0; q < n_q_points; ++q) {
        unit_q_point = unit_q_points[q];

        for (unsigned int i = 0; i < dofs_per_cell; ++i) {
          component_index = _fe_solid.system_to_component_index(i).first;
          if (component_index == comp) {
            N_i = _fe_solid.shape_value(i, unit_q_point);
            rhs(i) += N_i * magnitude * gauss_weight * unit_tria_area * tmp_area;
          }
        }
      }
    }
  }

  template<>
  void AdjointElasticityAlCMStress<2>::_AssembleCompliantMechanismAdjointRhs() {

    Vector<double> cell_rhs;
    std::vector<unsigned int> local_dof_indices;
    Point<2> v1, v2, segment_p1, segment_p2;
    std::vector<std::vector<Point<2>>> dummy_subtriangulation;

    typename hp::DoFHandler<2>::active_cell_iterator base_cell = this->primary_bvp._dof_handler_base.begin_active();

    // loop over output port
    unsigned int out_port_id = 0;
    unsigned int out_port_comp = 0;
    double out_port_force = 0.0;

    for (unsigned int id = 0; id < this->data.comp_mech_out_bnd_id.size(); ++id) {
      out_port_id = this->data.comp_mech_out_bnd_id[id];
      out_port_comp = this->data.comp_mech_out_comp[id];
      out_port_force = this->data.comp_mech_out_dummy_force[id];

      for (const auto &shape_cell : this->primary_bvp._dof_handler_shape.active_cell_iterators()) {
        if (shape_cell->material_id() == out_port_id) {
          v1 = shape_cell->vertex(0);
          v2 = shape_cell->vertex(1);

          for (unsigned int c = 0; c < this->primary_bvp.boundary_cell_assignment[out_port_id].size(); ++c) {
            base_cell = this->primary_bvp.boundary_cell_assignment[out_port_id][c];

            if (!base_cell->is_locally_owned())
              continue;

            if (EddTools::BaseCellIsCutByShapeCell(base_cell, v1, v2)) {
              // determine segment_p1 and segment_p2
              EddTools::DetermineCellIntersectionSegment(base_cell, v1, v2, segment_p1, segment_p2);

              // integrate cell contribution from segment_p1 to segment_p2..
              _CompliantMechanismIntegrateCellRhs(base_cell, segment_p1, segment_p2, dummy_subtriangulation,
                                                  out_port_comp, out_port_force, cell_rhs);

              // add cell contribution to system rhs
              local_dof_indices.resize(base_cell->get_fe().dofs_per_cell);
              base_cell->get_dof_indices(local_dof_indices);
              this->primary_bvp._constraints.distribute_local_to_global(cell_rhs, local_dof_indices, this->_adjoint_rhs);
            }
          }
        }
      }
    }

    this->_adjoint_rhs.compress(VectorOperation::add);

  }

  template<>
  void AdjointElasticityAlCMStress<3>::_AssembleCompliantMechanismAdjointRhs() {

    Vector<double> cell_rhs;
    std::vector<unsigned int> local_dof_indices;
    std::vector<Point<3> > tmp_intersection_vertices;
    std::vector<std::vector<Point<3>>> subtriangulation;
    Point<3> v1, v2, v3;
    Point<3> dummy_p1, dummy_p2;

    unsigned int neumann_id = 0;

    typename hp::DoFHandler<3>::active_cell_iterator base_cell = this->primary_bvp._dof_handler_base.begin_active();


    // loop over  boundary
    std::vector<int> out_bnd_id = this->data.comp_mech_out_bnd_id,
                     out_comp_id = this->data.comp_mech_out_comp;
    std::vector<double> out_dummy_force =  this->data.comp_mech_out_dummy_force;
    for (unsigned int id = 0; id < out_bnd_id.size(); ++id) {
      neumann_id = out_bnd_id[id];

      for (const auto &shape_cell : this->primary_bvp._dof_handler_shape.active_cell_iterators()) {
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

            for (unsigned int c = 0; c < this->primary_bvp.boundary_cell_assignment[neumann_id].size(); ++c) {
              base_cell = this->primary_bvp.boundary_cell_assignment[neumann_id][c];

              if (!base_cell->is_locally_owned())
                continue;

              if (EddTools::BaseCellIsCutByShapeTria(base_cell, v1, v2, v3, tmp_intersection_vertices))
                if (tmp_intersection_vertices.size() > 2) {
                  EddTools::TriangulateIntersectionVertices(tmp_intersection_vertices, subtriangulation);
                  _CompliantMechanismIntegrateCellRhs(base_cell, dummy_p1, dummy_p2, subtriangulation, out_comp_id[id],
                                                      out_dummy_force[id], cell_rhs);

                  // add cell contribution to system rhs
                  local_dof_indices.resize(base_cell->get_fe().dofs_per_cell);
                  base_cell->get_dof_indices(local_dof_indices);
                  this->primary_bvp._constraints.distribute_local_to_global(cell_rhs, local_dof_indices,
                                                                this->_adjoint_rhs);
                }
            }
          }
        }
      }
    }

    this->_adjoint_rhs.compress(VectorOperation::add);


  }


  template <int dim>
  void AdjointElasticityAlCMStress<dim>::_AssembleLocalStressAdjointRhs(){

    std::vector<int> unique_dirichlet_id = data.dbc_id;
    sort(unique_dirichlet_id.begin(), unique_dirichlet_id.end());
    unique_dirichlet_id.erase(std::unique(unique_dirichlet_id.begin(), unique_dirichlet_id.end()),
                              unique_dirichlet_id.end());

    typename hp::DoFHandler<dim>::active_cell_iterator base_cell = this->primary_bvp._dof_handler_base.begin_active();

    FESystem<dim> fe_smoothing(FE_Q<dim>(data.poly_degree), 1);
    FESystem<dim> fe_base(FE_Q<dim>(data.poly_degree), dim);

    // Get data from bvp
    // in these map, the key is enum.
    std::map<unsigned int, Vector<double>> primary_shape_data;
    if(dim == 2) {
      for (unsigned int i = e_sym_grad_u_11; i <= e_sym_grad_u_22; ++i) {
        primary_shape_data[i] = this->primary_bvp.GetShapePostprocessingData(i);
      }
    } else if(dim == 3){
      for (unsigned int i = e_sym_grad_u_11; i <= e_sym_grad_u_33; ++i) {
        primary_shape_data[i] = this->primary_bvp.GetShapePostprocessingData(i);
      }
    }
    {
      unsigned int enum_index = e_von_mises_s;
      primary_shape_data[enum_index] = this->primary_bvp.GetShapePostprocessingData(enum_index);
    }

    const FEValuesExtractors::Vector u_fe(0);
    Tensor<4, dim> elasticity_tensor = this->l_mat.GetElasticityTensor();

    const unsigned int n_vertices = this->primary_bvp._dof_handler_shape_scalar.n_dofs();
    for (unsigned int v = 0; v < n_vertices; ++v) {
      unsigned int dof_index = 0;
      Point<dim> vertex;

      std::vector<typename DoFHandler<dim - 1, dim>::active_cell_iterator> adjacent_cells_shape =
          GridTools::find_cells_adjacent_to_vertex(this->primary_bvp._shape_smoothing_dof_handler, v);

      if (adjacent_cells_shape.empty())
        std::cout << "Could not establish adjacent_cells for shape vertex.." << std::endl;

      bool flag = true;

      for (const auto &adj_cell : adjacent_cells_shape) {

        if (!flag)
          continue;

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


        unsigned int enum_index = e_von_mises_s;
        const double vm_stress = primary_shape_data[enum_index][dof_index];

        SymmetricTensor<2, dim> shape_sym_grad_U;
        shape_sym_grad_U[0][0] = primary_shape_data[e_sym_grad_u_11][dof_index];
        shape_sym_grad_U[0][1] = primary_shape_data[e_sym_grad_u_12][dof_index];
        shape_sym_grad_U[1][1] = primary_shape_data[e_sym_grad_u_22][dof_index];

        if(dim == 3){
          shape_sym_grad_U[0][2] = primary_shape_data[e_sym_grad_u_13][dof_index];
          shape_sym_grad_U[1][2] = primary_shape_data[e_sym_grad_u_23][dof_index];
          shape_sym_grad_U[2][2] = primary_shape_data[e_sym_grad_u_33][dof_index];
        }


        double slack_contribution = _slack_mu[dof_index] / _al_penalty_r;
        double stress_constraint = (vm_stress/this->data.vm_stress_allow - 1.0);
        double macaulay_brackets = std::max( slack_contribution + stress_constraint ,0.0);

        if(macaulay_brackets == 0 )
          continue;

        base_cell = GridTools::find_active_cell_around_point(this->primary_bvp._dof_handler_base, vertex);

        unsigned int dofs_per_cell = base_cell->get_fe().dofs_per_cell;
        std::vector<unsigned int> local_dof_indices(dofs_per_cell);
        base_cell->get_dof_indices(local_dof_indices);

        SymmetricTensor<2, dim> stress = this->l_mat.GetCauchyStress(shape_sym_grad_U);
        Vector<double> cell_rhs(dofs_per_cell);

        double outer_contribution = _al_penalty_r * macaulay_brackets * 0.5 / vm_stress / data.vm_stress_allow;
        if(std::isnan(outer_contribution) || std::isinf(outer_contribution))
          continue;

        for(unsigned int i = 0; i < dofs_per_cell; ++i){
          const unsigned int component_i =
              fe_base.system_to_component_index(i).first;
          Tensor<1, dim> Grad_N_i = fe_base.shape_grad(i, vertex);
          Tensor<2, dim> tensor_Grad_N_i;
          tensor_Grad_N_i[component_i] = Grad_N_i;
          SymmetricTensor<2, dim> sym_Grad_N_i = symmetrize(tensor_Grad_N_i);
          cell_rhs(i) += (
                             (-1.0*stress*StandardTensors<dim>::I)
                             * contract3(StandardTensors<dim>::I, elasticity_tensor, sym_Grad_N_i )
                         ) * outer_contribution;
          cell_rhs(i) += ( 3.0* contract3(stress, elasticity_tensor, sym_Grad_N_i ) ) * outer_contribution;
        } // end of loop over i dof base_dofs_per_cell

        cell_rhs *= -1.0;
        this->primary_bvp._constraints.distribute_local_to_global(cell_rhs, local_dof_indices, this->_adjoint_rhs);

      } // end of loop over adjacent cells

    } // end of loop over vertices

    this->_adjoint_rhs.compress(VectorOperation::add);

  } // end of function.

  template <int dim>
  void AdjointElasticityAlCMStress<dim>::_AssembleGlobalStressAdjointRhs(){

    QGauss<dim> quadrature_formula_inside(this->_fe_solid.degree + 1), quadrature_formula_boundary(data.cut_cell_quadrature);
    QGauss<dim> quadrature_formula_void(1);

    hp::QCollection<dim> q_collection_inside, q_collection_boundary;

    q_collection_inside.push_back(quadrature_formula_void); // void cells
    q_collection_inside.push_back(quadrature_formula_inside); // solid cells

    q_collection_boundary.push_back(quadrature_formula_void); // void cells
    q_collection_boundary.push_back(quadrature_formula_boundary); // boundary cells

    // FEValues for inside
    hp::FEValues<dim> fe_values_hp_inside(this->_fe_collection, q_collection_inside,
                                          update_values | update_gradients | update_quadrature_points |
                                          update_JxW_values);

    hp::FEValues<dim> fe_values_hp_boundary(this->_fe_collection, q_collection_boundary,
                                            update_values | update_gradients | update_quadrature_points |
                                            update_JxW_values );

    const FEValuesExtractors::Vector u_fe(0);

    Vector<double> local_solution(this->primary_bvp._solution);

    unsigned int dofs_per_cell = this->_fe_solid.dofs_per_cell;
    std::vector<types::global_dof_index> local_dof_indices(dofs_per_cell);
    Vector<double> cell_rhs(dofs_per_cell);

    Tensor<4, dim> C_elasticity_tensor = this->l_mat.GetElasticityTensor();

    // ElasticityNonLin data
    std::unique_ptr<NonLinElasticMaterial<dim>> nl_mat;
    if (data.material_law == "NeoHooke")
      nl_mat = std::make_unique<MaterialNeoHookeCompressible<dim>>(data);
    else if (data.material_law == "StVenant")
      nl_mat = std::make_unique<MaterialStVenant<dim>>(data);
    else {
      nl_mat = std::make_unique<MaterialStVenant<dim>>(data);
//      throw std::runtime_error("Wrong model for nonlinear material.");
    }

    double outer_contribution = ( -1.0 / data.vm_p_norm_par
                                  * std::pow(_integral_p_norm_vm / _volume, (1.0 / data.vm_p_norm_par) - 1.0)
                                  / _volume)*_outer_contribution_machauly_bracket;

    for (const auto &cell : this->primary_bvp._dof_handler_base.active_cell_iterators()) {
      // if cell belong to some other domain, do nothing
      if (!cell->is_locally_owned())
        continue;

      if (cell->material_id() == e_outside_cell)
        continue;

      cell_rhs = 0.0;

      if(cell->material_id() == e_inside_cell) {

        fe_values_hp_inside.reinit(cell);
        const FEValues<dim> &fe_values_inside = fe_values_hp_inside.get_present_fe_values();
        const unsigned int n_q_points = fe_values_inside.n_quadrature_points;
        std::vector<SymmetricTensor<2, dim> > sol_sym_grad_U(n_q_points);
        std::vector<Tensor<2, dim> > sol_grad_U(n_q_points);
        fe_values_inside[u_fe].get_function_symmetric_gradients(local_solution, sol_sym_grad_U);
        fe_values_inside[u_fe].get_function_gradients(local_solution, sol_grad_U);

        for (unsigned int q = 0; q < n_q_points; ++q) {

          if (data.bvp_type == "elasticityLin") {

            SymmetricTensor<2, dim> sym_grad_U = sol_sym_grad_U[q];
            SymmetricTensor<2, dim> stress = this->l_mat.GetCauchyStress(sym_grad_U);
            double vm_stress = this->l_mat.GetVonMisesStress(sym_grad_U);
            double norm_stress = vm_stress / this->data.vm_stress_allow;

            double q_gauss_contribution = (data.vm_p_norm_par * std::pow(norm_stress, data.vm_p_norm_par - 1.0)
                                           / data.vm_stress_allow
                                           * (0.5 / vm_stress) * fe_values_inside.JxW(q));

            // In some cases the vm_stress turn out to be zero this will result in nan error so this check.
            if (std::isnan(q_gauss_contribution))
              continue;

            for (unsigned int i = 0; i < dofs_per_cell; ++i) {
              SymmetricTensor<2, dim> sym_Grad_N_i = fe_values_inside[u_fe].symmetric_gradient(i, q);
              cell_rhs(i) += -1.0 * (stress * StandardTensors<dim>::I)
                                 * contract3(StandardTensors<dim>::I, C_elasticity_tensor, sym_Grad_N_i) * q_gauss_contribution;
              cell_rhs(i) += 3.0 * contract3(stress, C_elasticity_tensor, sym_Grad_N_i) * q_gauss_contribution;

            } // end of loop over i

          } else if (data.bvp_type == "elasticityNonLin") {

            Tensor<2, dim> grad_U = sol_grad_U[q];
            Tensor<2, dim> F = Physics::Elasticity::Kinematics::F(grad_U);
            double J = determinant(F);
            SymmetricTensor<2, dim> cauchy_stress = nl_mat->GetCauchyStress(F);
            SymmetricTensor<2, dim> S = nl_mat->GetSecondPiolaStress(F);
            SymmetricTensor<4, dim> L_elasticity_tensor = nl_mat->GetLagrangianElasticityTensor(F);
            double vm_stress = nl_mat->GetVonMisesStress(F);
            double norm_stress = vm_stress / this->data.vm_stress_allow;

            double q_gauss_contribution = (data.vm_p_norm_par * std::pow(norm_stress, data.vm_p_norm_par - 1.0)
                                           / data.vm_stress_allow
                                           * (0.5 / vm_stress) * fe_values_inside.JxW(q));

            // In some cases the vm_stress turn out to be zero this will result in nan error so this check.
            if (std::isnan(q_gauss_contribution))
              continue;

            for (unsigned int i = 0; i < dofs_per_cell; ++i) {

              Tensor<2, dim> Grad_N_i = fe_values_inside[u_fe].gradient(i, q);

              SymmetricTensor<2, dim> der_E = symmetrize(transpose(F) *  Grad_N_i);

              SymmetricTensor<2, dim> der_cauchy_stress =
                  symmetrize(-1. / J * (double_contract<0,0,1,1>(transpose(invert(F)),Grad_N_i)) * contract<1,0>(F * S, transpose(F))
                             + 1. / J * contract<1,0>(Grad_N_i * S, transpose(F))
                             + 1. / J * contract<1,0>(F * (L_elasticity_tensor * der_E), transpose(F))
                             + 1. / J * contract<1,0>(F * S, transpose(Grad_N_i)));

              cell_rhs(i) += -1.0 * (der_cauchy_stress * StandardTensors<dim>::I)
                                 * (cauchy_stress * StandardTensors<dim>::I) * q_gauss_contribution;
              cell_rhs(i) += 3.0 * der_cauchy_stress * cauchy_stress * q_gauss_contribution;

            } // end of loop over i

          }

        } // end of loop over quadrature
      } // end of if cell->material_id() == e_inside_cell

      if(cell->material_id() == e_boundary_cell) {

        fe_values_hp_boundary.reinit(cell);
        const FEValues<dim> &fe_values_boundary = fe_values_hp_boundary.get_present_fe_values();
        const unsigned int n_q_points = fe_values_boundary.n_quadrature_points;
        std::vector<SymmetricTensor<2, dim> > sol_sym_grad_U(n_q_points);
        fe_values_boundary[u_fe].get_function_symmetric_gradients(local_solution, sol_sym_grad_U);
        std::vector<Tensor<2, dim> > sol_grad_U(n_q_points);
        fe_values_boundary[u_fe].get_function_gradients(local_solution, sol_grad_U);

        for (unsigned int q = 0; q < n_q_points; ++q) {

          if (data.bvp_type == "elasticityLin") {

            Point<dim> q_point = fe_values_boundary.quadrature_point(q);

            if (!GeometryAlgorithms::PointInShape(q_point, this->primary_bvp._tria_shape,
                                                  this->primary_bvp.min_face_length_base))
              continue;

            SymmetricTensor<2, dim> sym_grad_U = sol_sym_grad_U[q];
            SymmetricTensor<2, dim> stress = this->l_mat.GetCauchyStress(sym_grad_U);
            double vm_stress = this->l_mat.GetVonMisesStress(sym_grad_U);
            double norm_stress = vm_stress / this->data.vm_stress_allow;

            double q_gauss_contribution = data.vm_p_norm_par * std::pow(norm_stress, data.vm_p_norm_par - 1.0)
                                           / data.vm_stress_allow
                                           * (0.5 / vm_stress) * fe_values_boundary.JxW(q);

            // In some cases the vm_stress turn out to be zero this will result in nan error so this check.
            if (std::isnan(q_gauss_contribution))
              continue;

            for (unsigned int i = 0; i < dofs_per_cell; ++i) {
              SymmetricTensor<2, dim> sym_Grad_N_i = fe_values_boundary[u_fe].symmetric_gradient(i, q);

              cell_rhs(i) += 1.0 * (stress * StandardTensors<dim>::I)
                                 * contract3(StandardTensors<dim>::I, C_elasticity_tensor, sym_Grad_N_i) * q_gauss_contribution;

              cell_rhs(i) += 3.0 * contract3(stress, C_elasticity_tensor, sym_Grad_N_i) * q_gauss_contribution;

            } // end of loop over i

          } else if (data.bvp_type == "elasticityNonLin") {
            Tensor<2, dim> grad_U = sol_grad_U[q];
            Tensor<2, dim> F = Physics::Elasticity::Kinematics::F(grad_U);
            double J = determinant(F);
            SymmetricTensor<2, dim> cauchy_stress = nl_mat->GetCauchyStress(F);
            SymmetricTensor<2, dim> S = nl_mat->GetSecondPiolaStress(F);
            SymmetricTensor<4, dim> L_elasticity_tensor = nl_mat->GetLagrangianElasticityTensor(F);
            double vm_stress = nl_mat->GetVonMisesStress(F);
            double norm_stress = vm_stress / this->data.vm_stress_allow;

            double q_gauss_contribution = data.vm_p_norm_par * std::pow(norm_stress, data.vm_p_norm_par - 1.0)
                                           / data.vm_stress_allow
                                           * (0.5 / vm_stress) * fe_values_boundary.JxW(q);

            // In some cases the vm_stress turn out to be zero this will result in nan error so this check.
            if (std::isnan(q_gauss_contribution))
              continue;

            for (unsigned int i = 0; i < dofs_per_cell; ++i) {

              Tensor<2, dim> Grad_N_i = fe_values_boundary[u_fe].gradient(i, q);

              SymmetricTensor<2, dim> der_E = symmetrize(transpose(F) * Grad_N_i);

              SymmetricTensor<2, dim> der_cauchy_stress =
                  symmetrize(-1. / J * (double_contract<0,0,1,1>(transpose(invert(F)),Grad_N_i)) * contract<1,0>(F * S, transpose(F))
                  + 1. / J * contract<1,0>(Grad_N_i * S, transpose(F))
                  + 1. / J * contract<1,0>(F * (L_elasticity_tensor * der_E), transpose(F))
                  + 1. / J * contract<1,0>(F * S, transpose(Grad_N_i)));

              cell_rhs(i) += -1.0 * (der_cauchy_stress * StandardTensors<dim>::I)
                              * (cauchy_stress * StandardTensors<dim>::I) * q_gauss_contribution;
              cell_rhs(i) += 3.0 * der_cauchy_stress * cauchy_stress * q_gauss_contribution;
            }
          }

        } // end of loop over quadrature

      }  // end of if cell->material_id() == e_boundary_cell

      local_dof_indices.resize(cell->get_fe().dofs_per_cell);
      cell->get_dof_indices(local_dof_indices);

      cell_rhs *= outer_contribution;

      this->primary_bvp._constraints.distribute_local_to_global(cell_rhs,
                                                                local_dof_indices,
                                                                this->_adjoint_rhs);

    } // end of loop over cells

    this->_adjoint_rhs.compress(VectorOperation::add);

  } // end of function

  template <int dim>
  void AdjointElasticityAlCMStress<dim>::_AssembleAdjointRhs(){

    TimerOutput::Scope t(this->compute_timer,
                         "AdjointElasticityAlCMStress<dim>::_AssembleAdjointRhs");

    this->_adjoint_rhs = 0.0;
    this->_adjoint_rhs_cm = 0.0;

    _AssembleCompliantMechanismAdjointRhs();

    this->_adjoint_rhs_cm = this->_adjoint_rhs;

    if(this->data.stress_constraint_type == "local" && _are_values_set_from_response) {
      _AssembleLocalStressAdjointRhs();
      _are_values_set_from_response = false;
    }
    else if(this->data.stress_constraint_type == "global" && _are_values_set_from_response) {
      _AssembleGlobalStressAdjointRhs();
      _are_values_set_from_response = false;
    }

    std::vector<std::string> cm_rhs_names(dim, "adj_cm_rhs");
    std::vector<DataComponentInterpretation::DataComponentInterpretation>
        vec_data_component_interpretation(dim,
                                          DataComponentInterpretation::component_is_part_of_vector);

    this->_adjoint_base_output.template PushDataName<LA::MPI::Vector>(this->_adjoint_rhs_cm,
                                                                cm_rhs_names,
                                                                vec_data_component_interpretation,
                                                                &this->primary_bvp._dof_handler_base);

//    DataOutput<dim, BaseTriaType<dim>, hp::DoFHandler<dim>> dataout_adjoint(this->data, mpi_communicator, compute_timer, "adjoint-rhs", this->primary_bvp._tria_base);
//
//    std::vector<std::string> rhs_names(dim, "rhs_u");
//    std::vector<DataComponentInterpretation::DataComponentInterpretation>
//        component_interpretation(dim,
//                                          DataComponentInterpretation::component_is_part_of_vector);
//
//    dataout_adjoint.template PushDataName<LA::MPI::Vector>(this->_adjoint_rhs,
//                                                  rhs_names,
//                                                           component_interpretation,
//                                                  &this->primary_bvp._dof_handler_base);
//    dataout_adjoint.WriteDataOutput();


  }
} // end of StructuralOptimization namespace


template
class StructuralOptimization::AdjointElasticityAlCMStress<2>;

template
class StructuralOptimization::AdjointElasticityAlCMStress<3>;
