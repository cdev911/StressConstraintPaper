// C++ headers

// Project headers
#include <AdjointElasticityCompliantMechanism.h>

namespace StructuralOptimization {
  
  template<int dim>
  AdjointElasticityCompliantMechanism<dim>::AdjointElasticityCompliantMechanism(Parameter &par_,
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
  AdjointElasticityCompliantMechanism<dim>::~AdjointElasticityCompliantMechanism() {

  }



  template<>
  void AdjointElasticityCompliantMechanism<2>::_IntegrateCellRhs(typename hp::DoFHandler<2>::active_cell_iterator &cell,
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
  void AdjointElasticityCompliantMechanism<3>::_IntegrateCellRhs(typename hp::DoFHandler<3>::active_cell_iterator &cell,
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
  void AdjointElasticityCompliantMechanism<2>::_AssembleAdjointRhs() {
    TimerOutput::Scope t(this->compute_timer,
                         "AdjointElasticityCompliantMechanism<dim>::_AssembleAdjointRhs");

    this->_adjoint_rhs = 0.0;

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
              _IntegrateCellRhs(base_cell, segment_p1, segment_p2, dummy_subtriangulation, out_port_comp, out_port_force, cell_rhs);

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
  void AdjointElasticityCompliantMechanism<3>::_AssembleAdjointRhs() {
    TimerOutput::Scope t(this->compute_timer,
                         "AdjointElasticityCompliantMechanism<dim>::_AssembleAdjointRhs");
    this->_adjoint_rhs = 0.0;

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
                  _IntegrateCellRhs(base_cell, dummy_p1, dummy_p2, subtriangulation, out_comp_id[id], out_dummy_force[id], cell_rhs);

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

} // end of StructuralOptimization namespace


template
class StructuralOptimization::AdjointElasticityCompliantMechanism<2>;

template
class StructuralOptimization::AdjointElasticityCompliantMechanism<3>;
