// C++ headers

// Deal.II headers

// Project headers
#include <HmgElectroElasticityLin.h>

namespace StructuralOptimization {

  template<int dim>
  HmgElectroElasticityLin<dim>::HmgElectroElasticityLin(Parameter &par_, Mesh<dim> &mesh_)
      : ElectroElasticityLin<dim>(par_, mesh_) {
  }

  template<int dim>
  HmgElectroElasticityLin<dim>::~HmgElectroElasticityLin() {
    this->_dof_handler.clear();
    this->_smoothing_dof_handler.clear();
  }

  template<int dim>
  void HmgElectroElasticityLin<dim>::_SetupConstraints() {
    TimerOutput::Scope t(this->compute_timer, "HmgElectroElasticityLin<dim>::_SetupConstraints");

    _SetupUnitTest();

    this->_constraints.clear();
    this->_constraints.reinit(this->_locally_relevant_dofs);
    DoFTools::make_hanging_node_constraints(this->_dof_handler, this->_constraints);
    PROJ_MPI_BARRIER

    // Build periodic pairs
    std::vector<std::vector<GridTools::PeriodicFacePair< typename DoFHandler<dim>::cell_iterator>>> periodic_face_pairs(this->data.periodic_id.size());
    for (unsigned int pair = 0; pair < this->data.periodic_id.size(); ++ pair) {
      GridTools::collect_periodic_faces(this->_dof_handler,
                                             this->data.periodic_id[pair].first,
                                             this->data.periodic_id[pair].second,
                                             this->data.periodic_comp[pair],
                                             periodic_face_pairs[pair]);

    }

    std::vector<std::vector<std::pair<unsigned int, unsigned int>>> periodic_dof_pairs(this->data.periodic_id.size());
    typename DoFHandler<dim>::cell_iterator first_cell, second_cell;
    typename DoFHandler<dim>::face_iterator first_face, second_face;
    unsigned int first_face_idx, second_face_idx;
    unsigned int first_vertex_index;
    Point<dim> first_vertex, second_vertex;;

    for (unsigned int d = 0; d < this->data.periodic_id.size(); ++ d) {

      // vertex touched should be reset for every periodic face, since we impose special conditions on the edges and corners
      std::vector<bool> vertex_touched(this->_tria_domain_parallel.n_vertices());

      unsigned int direction = this->data.periodic_comp[d];
      for (const auto& pair : periodic_face_pairs[d]) {

        bool reverse = false;
        if( pair.cell[1]->center()[0] - pair.cell[0]->center()[0] < -1e10 || pair.cell[1]->center()[1] - pair.cell[0]->center()[1] < -1e10 || pair.cell[1]->center()[2] - pair.cell[0]->center()[2] < -1e10 )
          reverse = true;
        first_cell = reverse ? pair.cell[1] : pair.cell[0];
        second_cell = reverse ? pair.cell[0] : pair.cell[1];
        first_face_idx = reverse ? pair.face_idx[1] : pair.face_idx[0];
        second_face_idx = reverse ?  pair.face_idx[0] : pair.face_idx[1];
        first_face = first_cell->face(first_face_idx);
        second_face = second_cell->face(second_face_idx);

        for (unsigned int v = 0; v < GeometryInfo<dim>::vertices_per_face; ++v) {
          first_vertex_index = first_face->vertex_index(v);
          first_vertex = first_face->vertex(v);
          if(vertex_touched[first_vertex_index])
            continue;
          vertex_touched[first_vertex_index] = true;

          // Find a matching vertex on the other side
          bool matching = true;
          unsigned int v2 = 0;
          for (; v2 < GeometryInfo<dim>::vertices_per_face; ++v2) {
            matching = true;
            second_vertex = second_face->vertex(v2);
            // Check the position
            for (unsigned int face_plane_dir = 0; face_plane_dir < dim; ++face_plane_dir) {
              if (face_plane_dir == direction)
                continue;
              if ( std::abs(first_vertex(face_plane_dir) - second_vertex(face_plane_dir)) > 1e-5)
                matching = false;
            }
            // If found a good vertex, break the loop over face indices
            if (matching)
              break;
          }
          if (!matching)
            std::cout << "Did not find a matching vertex pair for periodicity BC." << std::endl;

          Tensor<1, dim> inhomogeneous_disp = _unit_strain * (second_vertex - first_vertex);
          double inhomogeneous_pot = - _unit_electric_field * (second_vertex - first_vertex);

          for (unsigned int comp = 0; comp < dim+1; ++comp) {
            unsigned int first_vertex_dof_index = first_face->vertex_dof_index(v, comp);
            unsigned int second_vertex_dof_index = second_face->vertex_dof_index(v2, comp);
            periodic_dof_pairs[d].push_back(std::make_pair(first_vertex_dof_index, second_vertex_dof_index));
            if (this->_constraints.is_constrained(second_vertex_dof_index))
              continue;
            this->_constraints.add_line(second_vertex_dof_index);
            this->_constraints.add_entry(second_vertex_dof_index, first_vertex_dof_index, 1);
            this->_constraints.set_inhomogeneity(second_vertex_dof_index,
                                                 comp < dim
                                                 ? inhomogeneous_disp[comp]
                                                 : inhomogeneous_pot );
          }
        }
      }
    }


    // Fix one node
    for (auto& cell : this->_dof_handler.active_cell_iterators()) {
      unsigned int v = 0;
      for (unsigned int comp = 0; comp < dim + 1; ++comp) {
        unsigned int dof_index = cell->vertex_dof_index(v, comp);
        this->_constraints.add_line(dof_index);
      }
      break;
    }



    // Fix one node
   /* for (auto& cell : this->_dof_handler.active_cell_iterators()) {
      for (unsigned int v = 0; v < GeometryInfo<dim>::vertices_per_cell; ++v) {
        if(std::abs(cell->vertex(v)[0]) < 1e-10 && std::abs(cell->vertex(v)[1]) < 1e-10) {
          if (dim == 3) {
            if (std::abs(cell->vertex(v)[2]) < 1e-10) {
              for (unsigned int comp = 0; comp < dim + 1; ++comp) {
                unsigned int dof_index = cell->vertex_dof_index(v, comp);
                this->_constraints.add_line(dof_index);
              }
            }
          }
          else {
            for (unsigned int comp = 0; comp < dim + 1; ++comp) {
              unsigned int dof_index = cell->vertex_dof_index(v, 0);
              this->_constraints.add_line(dof_index);
            }
          }
        }
      }
    }*/

    PROJ_MPI_BARRIER
    this->_constraints.close();
  }

  template<int dim>
  void HmgElectroElasticityLin<dim>::_SetupUnitTest() {

    if(dim == 2 && _unit_test_counter > 4)
      throw std::runtime_error("Unit test counter exceeds the number of unit tests for dim = 2");

    _unit_strain = 0;
    _unit_electric_field = 0;

    if (_unit_test_counter == 0)
      _unit_strain[0][0] = 0.01;

    if (_unit_test_counter == 1)
      _unit_strain[1][1] = 0.01;

    if (_unit_test_counter == 2)
      _unit_strain[0][1] = 0.01;

    if (_unit_test_counter == 3)
      _unit_electric_field[0] = 0.01;

    if (_unit_test_counter == 4)
      _unit_electric_field[1] = 0.01;

    // -------- dim == 3 only --------
    if (_unit_test_counter == 5)
      _unit_strain[2][2] = 0.01;

    if (_unit_test_counter == 6)
      _unit_strain[0][2] = 0.01;

    if (_unit_test_counter == 7)
      _unit_strain[1][2] = 0.01;

    if (_unit_test_counter == 8)
      _unit_electric_field[2] = 0.01;
  }

  template<int dim>
  void HmgElectroElasticityLin<dim>::_ComputeMacroscopicQuantities() {
    SymmetricTensor<2, dim> local_macro_stress;
    Tensor<1, dim> local_macro_el_disp;

    SymmetricTensor<2, dim> stress_at_q;
    Tensor<1, dim> el_disp_at_q;

    QGauss<dim> quadrature_formula(this->_fe.degree + 1);
    FEValues<dim> fe_values(this->_fe, quadrature_formula,
                            update_values | update_gradients | update_quadrature_points | update_JxW_values);

    const FEValuesExtractors::Vector u_fe(0);
    const FEValuesExtractors::Scalar phi_fe(dim);

    const unsigned int n_q_points = quadrature_formula.size();

    for (auto &cell : this->_dof_handler.active_cell_iterators()) {
      if (!cell->is_locally_owned())
        continue;
      auto *local_quadrature_points_history = reinterpret_cast< typename ElectroElasticityLin<dim>::QPointHistory *>(cell->user_pointer());

      fe_values.reinit(cell);

      for (unsigned int q = 0; q < n_q_points; ++q) {
        stress_at_q = local_quadrature_points_history[q].cauchy_stress;
        stress_at_q *= fe_values.JxW(q);
        local_macro_stress += stress_at_q;

        el_disp_at_q = local_quadrature_points_history[q].electric_displacement;
        el_disp_at_q *= fe_values.JxW(q);
        local_macro_el_disp += el_disp_at_q;
      }

    }

    SymmetricTensor<2, dim> reduced_macro_stress = Utilities::MPI::sum(local_macro_stress, this->mpi_communicator);
    Tensor<1, dim> reduced_macro_el_disp = Utilities::MPI::sum(local_macro_el_disp, this->mpi_communicator);

    // Compute the average
    rve_borders.resize(dim);

    for (unsigned int d = 0; d < dim; ++d) {

      for (unsigned int b_id = 0; b_id < this->data.boundary_ids.size(); ++b_id) {
        if(this->data.periodic_id[d].second == this->data.boundary_ids[b_id])
          rve_borders[d].second = this->data.boundary_coord[b_id];
        if(this->data.periodic_id[d].first == this->data.boundary_ids[b_id])
          rve_borders[d].first = this->data.boundary_coord[b_id];
      }

      if (rve_borders[d].second == rve_borders[d].first)
        throw std::runtime_error("Could not define the RVE volume.");

      if(rve_borders[d].first > rve_borders[d].second) {
        double temp = rve_borders[d].first;
        temp = rve_borders[d].second;
        rve_borders[d].second = rve_borders[d].first;
        rve_borders[d].first = temp;
      }

      if (dim == 3 || this->data.periodic_comp[d] != 2) {
        reduced_macro_stress /= rve_borders[d].second - rve_borders[d].first;
        reduced_macro_el_disp /= rve_borders[d].second - rve_borders[d].first;
      }
    }

    macroscopic_cauchy_stresses.push_back(reduced_macro_stress);
    macroscopic_el_displacements.push_back(reduced_macro_el_disp);
  }

  template<int dim>
  void HmgElectroElasticityLin<dim>::_ComputeEffectiveProperties() {

    // Stress-charge properties

    if(_unit_test_counter == 0) { // xx strain
      for(unsigned int i = 0; i < dim; ++i) {
        stress_charge.effective_piezo_tensor[i][0][0] = macroscopic_el_displacements[_unit_test_counter][i] / _unit_strain[0][0];
        for (unsigned int j = 0; j < dim; ++j)
          stress_charge.effective_elasticity_tensor[i][j][0][0] =
              macroscopic_cauchy_stresses[_unit_test_counter][i][j] / _unit_strain[0][0];
      }
    } else if(_unit_test_counter == 1) { // yy strain
      for(unsigned int i = 0; i < dim; ++i) {
        stress_charge.effective_piezo_tensor[i][1][1] = macroscopic_el_displacements[_unit_test_counter][i] / _unit_strain[1][1];
        for (unsigned int j = 0; j < dim; ++j)
          stress_charge.effective_elasticity_tensor[i][j][1][1] =
              macroscopic_cauchy_stresses[_unit_test_counter][i][j] / _unit_strain[1][1];
      }
    } else if(_unit_test_counter == 2) { // xy = yx strain
      for(unsigned int i = 0; i < dim; ++i) {
        stress_charge.effective_piezo_tensor[i][0][1] = macroscopic_el_displacements[_unit_test_counter][i] / (2.0 * _unit_strain[0][1]);
        stress_charge.effective_piezo_tensor[i][1][0] = stress_charge.effective_piezo_tensor[i][0][1];
        for (unsigned int j = 0; j < dim; ++j) // SymmetricTensor has minor symmetry
          stress_charge.effective_elasticity_tensor[i][j][0][1] =
              macroscopic_cauchy_stresses[_unit_test_counter][i][j] / (2.0 * _unit_strain[0][1]);
      }
    } else if(_unit_test_counter == 3) { // x electric field
      for(unsigned int i = 0; i < dim; ++i) {
        stress_charge.effective_permittivity_tensor[i][0] = macroscopic_el_displacements[_unit_test_counter][i] / _unit_electric_field[0];
        for (unsigned int j = 0; j < dim; ++j)
          stress_charge.effective_piezo_tensor_transposed[0][i][j] =
              -macroscopic_cauchy_stresses[_unit_test_counter][i][j] / _unit_electric_field[0];
      }
    } else if(_unit_test_counter == 4) { // y electric field
      for(unsigned int i = 0; i < dim; ++i) {
        stress_charge.effective_permittivity_tensor[i][1] = macroscopic_el_displacements[_unit_test_counter][i] / _unit_electric_field[1];
        for (unsigned int j = 0; j < dim; ++j)
          stress_charge.effective_piezo_tensor_transposed[1][i][j] =
              -macroscopic_cauchy_stresses[_unit_test_counter][i][j] / _unit_electric_field[1];
      }
    } else if(_unit_test_counter == 5) { // zz strain
      for(unsigned int i = 0; i < dim; ++i) {
        stress_charge.effective_piezo_tensor[i][2][2] = macroscopic_el_displacements[_unit_test_counter][i] / _unit_strain[2][2];
        for (unsigned int j = 0; j < dim; ++j)
          stress_charge.effective_elasticity_tensor[i][j][2][2] =
              macroscopic_cauchy_stresses[_unit_test_counter][i][j] / _unit_strain[2][2];
      }
    } else if(_unit_test_counter == 6) { // xz = zx strain
      for(unsigned int i = 0; i < dim; ++i) {
        stress_charge.effective_piezo_tensor[i][0][2] = macroscopic_el_displacements[_unit_test_counter][i] / (2.0 * _unit_strain[0][2]);
        stress_charge.effective_piezo_tensor[i][2][0] = stress_charge.effective_piezo_tensor[i][0][2];
        for (unsigned int j = 0; j < dim; ++j) // SymmetricTensor has minor symmetry
          stress_charge.effective_elasticity_tensor[i][j][0][2] =
              macroscopic_cauchy_stresses[_unit_test_counter][i][j] / (2.0 * _unit_strain[0][2]);
      }
    } else if(_unit_test_counter == 7) { // yz = zy strain
      for(unsigned int i = 0; i < dim; ++i) {
        stress_charge.effective_piezo_tensor[i][1][2] = macroscopic_el_displacements[_unit_test_counter][i] / (2.0 * _unit_strain[1][2]);
        stress_charge.effective_piezo_tensor[i][2][1] = stress_charge.effective_piezo_tensor[i][1][2];
        for (unsigned int j = 0; j < dim; ++j) // SymmetricTensor has minor symmetry
          stress_charge.effective_elasticity_tensor[i][j][1][2] =
              macroscopic_cauchy_stresses[_unit_test_counter][i][j] / (2.0 * _unit_strain[1][2]);
      }
    } else if(_unit_test_counter == 8) { // z electric field
      for(unsigned int i = 0; i < dim; ++i) {
        stress_charge.effective_permittivity_tensor[i][2] = macroscopic_el_displacements[_unit_test_counter][i] / _unit_electric_field[2];
        for (unsigned int j = 0; j < dim; ++j)
          stress_charge.effective_piezo_tensor_transposed[2][i][j] =
              -macroscopic_cauchy_stresses[_unit_test_counter][i][j] / _unit_electric_field[2];
      }
    }

    // Strain-charge properties
    // S = C^-1
    strain_charge.effective_elasticity_tensor = invert(stress_charge.effective_elasticity_tensor);

    // d = e : S
    Tensor<4, dim> temp_elasticity = strain_charge.effective_elasticity_tensor;
    strain_charge.effective_piezo_tensor = double_contract<1, 0, 2, 1>(stress_charge.effective_piezo_tensor, temp_elasticity);
    strain_charge.effective_piezo_tensor_transposed = double_contract<1, 0, 2, 1>(stress_charge.effective_piezo_tensor_transposed, temp_elasticity);

    // eps_t = eps_s + d : e^T
    strain_charge.effective_permittivity_tensor = stress_charge.effective_permittivity_tensor
        + double_contract<1, 1, 2, 2>(strain_charge.effective_piezo_tensor, stress_charge.effective_piezo_tensor);

    // Strain-voltage properties
    // beta_t = eps_t^-1
    strain_voltage.effective_permittivity_tensor = invert(strain_charge.effective_permittivity_tensor);

    // g = beta_t * d
    strain_voltage.effective_piezo_tensor = strain_voltage.effective_permittivity_tensor * strain_charge.effective_piezo_tensor;
    strain_voltage.effective_piezo_tensor_transposed = strain_voltage.effective_permittivity_tensor * strain_charge.effective_piezo_tensor_transposed;

    // SD = S - d^T * g
    // No physical meaning

  }

  template<int dim>
  void HmgElectroElasticityLin<dim>::_PrintEffectivePropertiesVoigt() {
    std::cout << std::setprecision(3) << std::scientific << std::setfill(' ');

    int width = 12;

    unsigned int d1 = this->_mat.GetD1();
    unsigned int d2 = this->_mat.GetD2();
    unsigned int d3 = this->_mat.GetD3();

    std::cout << "C: " << std::endl;

    std::cout << std::setw(width) << stress_charge.effective_elasticity_tensor[d1][d1][d1][d1] << " | ";
    std::cout << std::setw(width) << stress_charge.effective_elasticity_tensor[d1][d1][d2][d2] << " | ";
    std::cout << std::setw(width) << stress_charge.effective_elasticity_tensor[d1][d1][d3][d3] << " | ";
    std::cout << std::setw(width) << stress_charge.effective_elasticity_tensor[d1][d1][d2][d3] << " | ";
    std::cout << std::setw(width) << stress_charge.effective_elasticity_tensor[d1][d1][d1][d3] << " | ";
    std::cout << std::setw(width) << stress_charge.effective_elasticity_tensor[d1][d1][d1][d2] << std::endl;

    std::cout << std::setw(width) << stress_charge.effective_elasticity_tensor[d2][d2][d1][d1] << " | ";
    std::cout << std::setw(width) << stress_charge.effective_elasticity_tensor[d2][d2][d2][d2] << " | ";
    std::cout << std::setw(width) << stress_charge.effective_elasticity_tensor[d2][d2][d3][d3] << " | ";
    std::cout << std::setw(width) << stress_charge.effective_elasticity_tensor[d2][d2][d2][d3] << " | ";
    std::cout << std::setw(width) << stress_charge.effective_elasticity_tensor[d2][d2][d1][d3] << " | ";
    std::cout << std::setw(width) << stress_charge.effective_elasticity_tensor[d2][d2][d1][d2] << std::endl;

    std::cout << std::setw(width) << stress_charge.effective_elasticity_tensor[d3][d3][d1][d1] << " | ";
    std::cout << std::setw(width) << stress_charge.effective_elasticity_tensor[d3][d3][d2][d2] << " | ";
    std::cout << std::setw(width) << stress_charge.effective_elasticity_tensor[d3][d3][d3][d3] << " | ";
    std::cout << std::setw(width) << stress_charge.effective_elasticity_tensor[d3][d3][d2][d3] << " | ";
    std::cout << std::setw(width) << stress_charge.effective_elasticity_tensor[d3][d3][d1][d3] << " | ";
    std::cout << std::setw(width) << stress_charge.effective_elasticity_tensor[d3][d3][d1][d2] << std::endl;

    std::cout << std::setw(width) << stress_charge.effective_elasticity_tensor[d2][d3][d1][d1] << " | ";
    std::cout << std::setw(width) << stress_charge.effective_elasticity_tensor[d2][d3][d2][d2] << " | ";
    std::cout << std::setw(width) << stress_charge.effective_elasticity_tensor[d2][d3][d3][d3] << " | ";
    std::cout << std::setw(width) << stress_charge.effective_elasticity_tensor[d2][d3][d2][d3] << " | ";
    std::cout << std::setw(width) << stress_charge.effective_elasticity_tensor[d2][d3][d1][d3] << " | ";
    std::cout << std::setw(width) << stress_charge.effective_elasticity_tensor[d2][d3][d1][d2] << std::endl;

    std::cout << std::setw(width) << stress_charge.effective_elasticity_tensor[d1][d3][d1][d1] << " | ";
    std::cout << std::setw(width) << stress_charge.effective_elasticity_tensor[d1][d3][d2][d2] << " | ";
    std::cout << std::setw(width) << stress_charge.effective_elasticity_tensor[d1][d3][d3][d3] << " | ";
    std::cout << std::setw(width) << stress_charge.effective_elasticity_tensor[d1][d3][d2][d3] << " | ";
    std::cout << std::setw(width) << stress_charge.effective_elasticity_tensor[d1][d3][d1][d3] << " | ";
    std::cout << std::setw(width) << stress_charge.effective_elasticity_tensor[d1][d3][d1][d2] << std::endl;

    std::cout << std::setw(width) << stress_charge.effective_elasticity_tensor[d1][d2][d1][d1] << " | ";
    std::cout << std::setw(width) << stress_charge.effective_elasticity_tensor[d1][d2][d2][d2] << " | ";
    std::cout << std::setw(width) << stress_charge.effective_elasticity_tensor[d1][d2][d3][d3] << " | ";
    std::cout << std::setw(width) << stress_charge.effective_elasticity_tensor[d1][d2][d2][d3] << " | ";
    std::cout << std::setw(width) << stress_charge.effective_elasticity_tensor[d1][d2][d1][d3] << " | ";
    std::cout << std::setw(width) << stress_charge.effective_elasticity_tensor[d1][d2][d1][d2] << std::endl;

    std::cout << std::endl;

    std::cout << "e: " << std::endl;

    std::cout << std::setw(width) << stress_charge.effective_piezo_tensor[d1][d1][d1] << " | ";
    std::cout << std::setw(width) << stress_charge.effective_piezo_tensor[d1][d2][d2] << " | ";
    std::cout << std::setw(width) << stress_charge.effective_piezo_tensor[d1][d3][d3] << " | ";
    std::cout << std::setw(width) << stress_charge.effective_piezo_tensor[d1][d2][d3] << " | ";
    std::cout << std::setw(width) << stress_charge.effective_piezo_tensor[d1][d1][d3] << " | ";
    std::cout << std::setw(width) << stress_charge.effective_piezo_tensor[d1][d1][d2] << std::endl;

    std::cout << std::setw(width) << stress_charge.effective_piezo_tensor[d2][d1][d1] << " | ";
    std::cout << std::setw(width) << stress_charge.effective_piezo_tensor[d2][d2][d2] << " | ";
    std::cout << std::setw(width) << stress_charge.effective_piezo_tensor[d2][d3][d3] << " | ";
    std::cout << std::setw(width) << stress_charge.effective_piezo_tensor[d2][d2][d3] << " | ";
    std::cout << std::setw(width) << stress_charge.effective_piezo_tensor[d2][d1][d3] << " | ";
    std::cout << std::setw(width) << stress_charge.effective_piezo_tensor[d2][d1][d2] << std::endl;

    std::cout << std::setw(width) << stress_charge.effective_piezo_tensor[d3][d1][d1] << " | ";
    std::cout << std::setw(width) << stress_charge.effective_piezo_tensor[d3][d2][d2] << " | ";
    std::cout << std::setw(width) << stress_charge.effective_piezo_tensor[d3][d3][d3] << " | ";
    std::cout << std::setw(width) << stress_charge.effective_piezo_tensor[d3][d2][d3] << " | ";
    std::cout << std::setw(width) << stress_charge.effective_piezo_tensor[d3][d1][d3] << " | ";
    std::cout << std::setw(width) << stress_charge.effective_piezo_tensor[d3][d1][d2] << std::endl;

    std::cout << std::endl;

    std::cout << "d: " << std::endl;

    std::cout << std::setw(width) << strain_charge.effective_piezo_tensor[d1][d1][d1] << " | ";
    std::cout << std::setw(width) << strain_charge.effective_piezo_tensor[d1][d2][d2] << " | ";
    std::cout << std::setw(width) << strain_charge.effective_piezo_tensor[d1][d3][d3] << " | ";
    std::cout << std::setw(width) << strain_charge.effective_piezo_tensor[d1][d2][d3] * 2.0 << " | ";
    std::cout << std::setw(width) << strain_charge.effective_piezo_tensor[d1][d1][d3] * 2.0 << " | ";
    std::cout << std::setw(width) << strain_charge.effective_piezo_tensor[d1][d1][d2] * 2.0 << std::endl;

    std::cout << std::setw(width) << strain_charge.effective_piezo_tensor[d2][d1][d1] << " | ";
    std::cout << std::setw(width) << strain_charge.effective_piezo_tensor[d2][d2][d2] << " | ";
    std::cout << std::setw(width) << strain_charge.effective_piezo_tensor[d2][d3][d3] << " | ";
    std::cout << std::setw(width) << strain_charge.effective_piezo_tensor[d2][d2][d3] * 2.0 << " | ";
    std::cout << std::setw(width) << strain_charge.effective_piezo_tensor[d2][d1][d3] * 2.0 << " | ";
    std::cout << std::setw(width) << strain_charge.effective_piezo_tensor[d2][d1][d2] * 2.0 << std::endl;

    std::cout << std::setw(width) << strain_charge.effective_piezo_tensor[d3][d1][d1] << " | ";
    std::cout << std::setw(width) << strain_charge.effective_piezo_tensor[d3][d2][d2] << " | ";
    std::cout << std::setw(width) << strain_charge.effective_piezo_tensor[d3][d3][d3] << " | ";
    std::cout << std::setw(width) << strain_charge.effective_piezo_tensor[d3][d2][d3] * 2.0 << " | ";
    std::cout << std::setw(width) << strain_charge.effective_piezo_tensor[d3][d1][d3] * 2.0 << " | ";
    std::cout << std::setw(width) << strain_charge.effective_piezo_tensor[d3][d1][d2] * 2.0 << std::endl;

    std::cout << std::endl;

    std::cout << "g: " << std::endl;

    std::cout << std::setw(width) << strain_voltage.effective_piezo_tensor[d1][d1][d1] << " | ";
    std::cout << std::setw(width) << strain_voltage.effective_piezo_tensor[d1][d2][d2] << " | ";
    std::cout << std::setw(width) << strain_voltage.effective_piezo_tensor[d1][d3][d3] << " | ";
    std::cout << std::setw(width) << strain_voltage.effective_piezo_tensor[d1][d2][d3] * 2.0 << " | ";
    std::cout << std::setw(width) << strain_voltage.effective_piezo_tensor[d1][d1][d3] * 2.0 << " | ";
    std::cout << std::setw(width) << strain_voltage.effective_piezo_tensor[d1][d1][d2] * 2.0 << std::endl;

    std::cout << std::setw(width) << strain_voltage.effective_piezo_tensor[d2][d1][d1] << " | ";
    std::cout << std::setw(width) << strain_voltage.effective_piezo_tensor[d2][d2][d2] << " | ";
    std::cout << std::setw(width) << strain_voltage.effective_piezo_tensor[d2][d3][d3] << " | ";
    std::cout << std::setw(width) << strain_voltage.effective_piezo_tensor[d2][d2][d3] * 2.0 << " | ";
    std::cout << std::setw(width) << strain_voltage.effective_piezo_tensor[d2][d1][d3] * 2.0 << " | ";
    std::cout << std::setw(width) << strain_voltage.effective_piezo_tensor[d2][d1][d2] * 2.0 << std::endl;

    std::cout << std::setw(width) << strain_voltage.effective_piezo_tensor[d3][d1][d1] << " | ";
    std::cout << std::setw(width) << strain_voltage.effective_piezo_tensor[d3][d2][d2] << " | ";
    std::cout << std::setw(width) << strain_voltage.effective_piezo_tensor[d3][d3][d3] << " | ";
    std::cout << std::setw(width) << strain_voltage.effective_piezo_tensor[d3][d2][d3] * 2.0 << " | ";
    std::cout << std::setw(width) << strain_voltage.effective_piezo_tensor[d3][d1][d3] * 2.0 << " | ";
    std::cout << std::setw(width) << strain_voltage.effective_piezo_tensor[d3][d1][d2] * 2.0 << std::endl;

    std::cout << std::endl;

    std::cout << "eps_s: " << std::endl;

    std::cout << std::setw(width) << stress_charge.effective_permittivity_tensor[d1][d1] << " | ";
    std::cout << std::setw(width) << stress_charge.effective_permittivity_tensor[d1][d2] << " | ";
    std::cout << std::setw(width) << stress_charge.effective_permittivity_tensor[d1][d3] << std::endl;

    std::cout << std::setw(width) << stress_charge.effective_permittivity_tensor[d2][d1] << " | ";
    std::cout << std::setw(width) << stress_charge.effective_permittivity_tensor[d2][d2] << " | ";
    std::cout << std::setw(width) << stress_charge.effective_permittivity_tensor[d2][d3] << std::endl;

    std::cout << std::setw(width) << stress_charge.effective_permittivity_tensor[d3][d1] << " | ";
    std::cout << std::setw(width) << stress_charge.effective_permittivity_tensor[d3][d2] << " | ";
    std::cout << std::setw(width) << stress_charge.effective_permittivity_tensor[d3][d3] << std::endl;

    std::cout << std::endl;

    std::cout << "eps_t: " << std::endl;

    std::cout << std::setw(width) << strain_charge.effective_permittivity_tensor[d1][d1] << " | ";
    std::cout << std::setw(width) << strain_charge.effective_permittivity_tensor[d1][d2] << " | ";
    std::cout << std::setw(width) << strain_charge.effective_permittivity_tensor[d1][d3] << std::endl;

    std::cout << std::setw(width) << strain_charge.effective_permittivity_tensor[d2][d1] << " | ";
    std::cout << std::setw(width) << strain_charge.effective_permittivity_tensor[d2][d2] << " | ";
    std::cout << std::setw(width) << strain_charge.effective_permittivity_tensor[d2][d3] << std::endl;

    std::cout << std::setw(width) << strain_charge.effective_permittivity_tensor[d3][d1] << " | ";
    std::cout << std::setw(width) << strain_charge.effective_permittivity_tensor[d3][d2] << " | ";
    std::cout << std::setw(width) << strain_charge.effective_permittivity_tensor[d3][d3] << std::endl;

    std::cout << "eh" << std::endl;

    std::cout << stress_charge.effective_piezo_tensor[d3][d3][d3]
                 + stress_charge.effective_piezo_tensor[d3][d1][d1]
                 + stress_charge.effective_piezo_tensor[d3][d2][d2] << std::endl;

    std::cout << "dh" << std::endl;

    std::cout << strain_charge.effective_piezo_tensor[d3][d3][d3]
    + strain_charge.effective_piezo_tensor[d3][d1][d1]
    + strain_charge.effective_piezo_tensor[d3][d2][d2] << std::endl;

    std::cout << "gh" << std::endl;

    std::cout << strain_voltage.effective_piezo_tensor[d3][d3][d3]
                 + strain_voltage.effective_piezo_tensor[d3][d1][d1]
                 + strain_voltage.effective_piezo_tensor[d3][d2][d2] << std::endl;

    std::cout << std::defaultfloat;
  }

  template<int dim>
  void HmgElectroElasticityLin<dim>::_WriteDataToFile() {

    unsigned int d1 = this->_mat.GetD1();
    unsigned int d2 = this->_mat.GetD2();
    unsigned int d3 = this->_mat.GetD3();

    std::string logging_filename = this->data.destination_path + this->data.analysis_name + ".csv";
    std::ofstream convergence_log(logging_filename, std::ios_base::out);
    // C
    convergence_log << "C" << std::endl;

    convergence_log << stress_charge.effective_elasticity_tensor[d1][d1][d1][d1] << " , ";
    convergence_log << stress_charge.effective_elasticity_tensor[d1][d1][d2][d2] << " , ";
    convergence_log << stress_charge.effective_elasticity_tensor[d1][d1][d3][d3] << " , ";
    convergence_log << stress_charge.effective_elasticity_tensor[d1][d1][d2][d3] << " , ";
    convergence_log << stress_charge.effective_elasticity_tensor[d1][d1][d1][d3] << " , ";
    convergence_log << stress_charge.effective_elasticity_tensor[d1][d1][d1][d2] << std::endl;

    convergence_log << stress_charge.effective_elasticity_tensor[d2][d2][d1][d1] << " , ";
    convergence_log << stress_charge.effective_elasticity_tensor[d2][d2][d2][d2] << " , ";
    convergence_log << stress_charge.effective_elasticity_tensor[d2][d2][d3][d3] << " , ";
    convergence_log << stress_charge.effective_elasticity_tensor[d2][d2][d2][d3] << " , ";
    convergence_log << stress_charge.effective_elasticity_tensor[d2][d2][d1][d3] << " , ";
    convergence_log << stress_charge.effective_elasticity_tensor[d2][d2][d1][d2] << std::endl;

    convergence_log << stress_charge.effective_elasticity_tensor[d3][d3][d1][d1] << " , ";
    convergence_log << stress_charge.effective_elasticity_tensor[d3][d3][d2][d2] << " , ";
    convergence_log << stress_charge.effective_elasticity_tensor[d3][d3][d3][d3] << " , ";
    convergence_log << stress_charge.effective_elasticity_tensor[d3][d3][d2][d3] << " , ";
    convergence_log << stress_charge.effective_elasticity_tensor[d3][d3][d1][d3] << " , ";
    convergence_log << stress_charge.effective_elasticity_tensor[d3][d3][d1][d2] << std::endl;

    convergence_log << stress_charge.effective_elasticity_tensor[d2][d3][d1][d1] << " , ";
    convergence_log << stress_charge.effective_elasticity_tensor[d2][d3][d2][d2] << " , ";
    convergence_log << stress_charge.effective_elasticity_tensor[d2][d3][d3][d3] << " , ";
    convergence_log << stress_charge.effective_elasticity_tensor[d2][d3][d2][d3] << " , ";
    convergence_log << stress_charge.effective_elasticity_tensor[d2][d3][d1][d3] << " , ";
    convergence_log << stress_charge.effective_elasticity_tensor[d2][d3][d1][d2] << std::endl;

    convergence_log << stress_charge.effective_elasticity_tensor[d1][d3][d1][d1] << " , ";
    convergence_log << stress_charge.effective_elasticity_tensor[d1][d3][d2][d2] << " , ";
    convergence_log << stress_charge.effective_elasticity_tensor[d1][d3][d3][d3] << " , ";
    convergence_log << stress_charge.effective_elasticity_tensor[d1][d3][d2][d3] << " , ";
    convergence_log << stress_charge.effective_elasticity_tensor[d1][d3][d1][d3] << " , ";
    convergence_log << stress_charge.effective_elasticity_tensor[d1][d3][d1][d2] << std::endl;

    convergence_log << stress_charge.effective_elasticity_tensor[d1][d2][d1][d1] << " , ";
    convergence_log << stress_charge.effective_elasticity_tensor[d1][d2][d2][d2] << " , ";
    convergence_log << stress_charge.effective_elasticity_tensor[d1][d2][d3][d3] << " , ";
    convergence_log << stress_charge.effective_elasticity_tensor[d1][d2][d2][d3] << " , ";
    convergence_log << stress_charge.effective_elasticity_tensor[d1][d2][d1][d3] << " , ";
    convergence_log << stress_charge.effective_elasticity_tensor[d1][d2][d1][d2] << std::endl;

    convergence_log << "e" << std::endl;

    convergence_log << stress_charge.effective_piezo_tensor[d1][d1][d1] << " , ";
    convergence_log << stress_charge.effective_piezo_tensor[d1][d2][d2] << " , ";
    convergence_log << stress_charge.effective_piezo_tensor[d1][d3][d3] << " , ";
    convergence_log << stress_charge.effective_piezo_tensor[d1][d2][d3] << " , ";
    convergence_log << stress_charge.effective_piezo_tensor[d1][d1][d3] << " , ";
    convergence_log << stress_charge.effective_piezo_tensor[d1][d1][d2] << std::endl;

    convergence_log << stress_charge.effective_piezo_tensor[d2][d1][d1] << " , ";
    convergence_log << stress_charge.effective_piezo_tensor[d2][d2][d2] << " , ";
    convergence_log << stress_charge.effective_piezo_tensor[d2][d3][d3] << " , ";
    convergence_log << stress_charge.effective_piezo_tensor[d2][d2][d3] << " , ";
    convergence_log << stress_charge.effective_piezo_tensor[d2][d1][d3] << " , ";
    convergence_log << stress_charge.effective_piezo_tensor[d2][d1][d2] << std::endl;

    convergence_log << stress_charge.effective_piezo_tensor[d3][d1][d1] << " , ";
    convergence_log << stress_charge.effective_piezo_tensor[d3][d2][d2] << " , ";
    convergence_log << stress_charge.effective_piezo_tensor[d3][d3][d3] << " , ";
    convergence_log << stress_charge.effective_piezo_tensor[d3][d2][d3] << " , ";
    convergence_log << stress_charge.effective_piezo_tensor[d3][d1][d3] << " , ";
    convergence_log << stress_charge.effective_piezo_tensor[d3][d1][d2] << std::endl;

    convergence_log << "d" << std::endl;

    convergence_log << strain_charge.effective_piezo_tensor[d1][d1][d1] << " , ";
    convergence_log << strain_charge.effective_piezo_tensor[d1][d2][d2] << " , ";
    convergence_log << strain_charge.effective_piezo_tensor[d1][d3][d3] << " , ";
    convergence_log << strain_charge.effective_piezo_tensor[d1][d2][d3] * 2.0 << " , ";
    convergence_log << strain_charge.effective_piezo_tensor[d1][d1][d3] * 2.0 << " , ";
    convergence_log << strain_charge.effective_piezo_tensor[d1][d1][d2] * 2.0 << std::endl;

    convergence_log << strain_charge.effective_piezo_tensor[d2][d1][d1] << " , ";
    convergence_log << strain_charge.effective_piezo_tensor[d2][d2][d2] << " , ";
    convergence_log << strain_charge.effective_piezo_tensor[d2][d3][d3] << " , ";
    convergence_log << strain_charge.effective_piezo_tensor[d2][d2][d3] * 2.0 << " , ";
    convergence_log << strain_charge.effective_piezo_tensor[d2][d1][d3] * 2.0 << " , ";
    convergence_log << strain_charge.effective_piezo_tensor[d2][d1][d2] * 2.0 << std::endl;

    convergence_log << strain_charge.effective_piezo_tensor[d3][d1][d1] << " , ";
    convergence_log << strain_charge.effective_piezo_tensor[d3][d2][d2] << " , ";
    convergence_log << strain_charge.effective_piezo_tensor[d3][d3][d3] << " , ";
    convergence_log << strain_charge.effective_piezo_tensor[d3][d2][d3] * 2.0 << " , ";
    convergence_log << strain_charge.effective_piezo_tensor[d3][d1][d3] * 2.0 << " , ";
    convergence_log << strain_charge.effective_piezo_tensor[d3][d1][d2] * 2.0 << std::endl;

    convergence_log << "g" << std::endl;

    convergence_log << strain_voltage.effective_piezo_tensor[d1][d1][d1] << " , ";
    convergence_log << strain_voltage.effective_piezo_tensor[d1][d2][d2] << " , ";
    convergence_log << strain_voltage.effective_piezo_tensor[d1][d3][d3] << " , ";
    convergence_log << strain_voltage.effective_piezo_tensor[d1][d2][d3] * 2.0 << " , ";
    convergence_log << strain_voltage.effective_piezo_tensor[d1][d1][d3] * 2.0 << " , ";
    convergence_log << strain_voltage.effective_piezo_tensor[d1][d1][d2] * 2.0 << std::endl;

    convergence_log << strain_voltage.effective_piezo_tensor[d2][d1][d1] << " , ";
    convergence_log << strain_voltage.effective_piezo_tensor[d2][d2][d2] << " , ";
    convergence_log << strain_voltage.effective_piezo_tensor[d2][d3][d3] << " , ";
    convergence_log << strain_voltage.effective_piezo_tensor[d2][d2][d3] * 2.0 << " , ";
    convergence_log << strain_voltage.effective_piezo_tensor[d2][d1][d3] * 2.0 << " , ";
    convergence_log << strain_voltage.effective_piezo_tensor[d2][d1][d2] * 2.0 << std::endl;

    convergence_log << strain_voltage.effective_piezo_tensor[d3][d1][d1] << " , ";
    convergence_log << strain_voltage.effective_piezo_tensor[d3][d2][d2] << " , ";
    convergence_log << strain_voltage.effective_piezo_tensor[d3][d3][d3] << " , ";
    convergence_log << strain_voltage.effective_piezo_tensor[d3][d2][d3] * 2.0 << " , ";
    convergence_log << strain_voltage.effective_piezo_tensor[d3][d1][d3] * 2.0 << " , ";
    convergence_log << strain_voltage.effective_piezo_tensor[d3][d1][d2] * 2.0 << std::endl;

    convergence_log << "eps_s" << std::endl;

    convergence_log << stress_charge.effective_permittivity_tensor[d1][d1] << " , ";
    convergence_log << stress_charge.effective_permittivity_tensor[d1][d2] << " , ";
    convergence_log << stress_charge.effective_permittivity_tensor[d1][d3] << std::endl;

    convergence_log << stress_charge.effective_permittivity_tensor[d2][d1] << " , ";
    convergence_log << stress_charge.effective_permittivity_tensor[d2][d2] << " , ";
    convergence_log << stress_charge.effective_permittivity_tensor[d2][d3] << std::endl;

    convergence_log << stress_charge.effective_permittivity_tensor[d3][d1] << " , ";
    convergence_log << stress_charge.effective_permittivity_tensor[d3][d2] << " , ";
    convergence_log << stress_charge.effective_permittivity_tensor[d3][d3] << std::endl;

    convergence_log << "eps_t" << std::endl;

    convergence_log << strain_charge.effective_permittivity_tensor[d1][d1] << " , ";
    convergence_log << strain_charge.effective_permittivity_tensor[d1][d2] << " , ";
    convergence_log << strain_charge.effective_permittivity_tensor[d1][d3] << std::endl;

    convergence_log << strain_charge.effective_permittivity_tensor[d2][d1] << " , ";
    convergence_log << strain_charge.effective_permittivity_tensor[d2][d2] << " , ";
    convergence_log << strain_charge.effective_permittivity_tensor[d2][d3] << std::endl;

    convergence_log << strain_charge.effective_permittivity_tensor[d3][d1] << " , ";
    convergence_log << strain_charge.effective_permittivity_tensor[d3][d2] << " , ";
    convergence_log << strain_charge.effective_permittivity_tensor[d3][d3] << std::endl;

    convergence_log << "eh" << std::endl;

    convergence_log << stress_charge.effective_piezo_tensor[d3][d3][d3]
                 + stress_charge.effective_piezo_tensor[d3][d1][d1]
                 + stress_charge.effective_piezo_tensor[d3][d2][d2] << std::endl;

    convergence_log << "dh" << std::endl;

    convergence_log << strain_charge.effective_piezo_tensor[d3][d3][d3]
                 + strain_charge.effective_piezo_tensor[d3][d1][d1]
                 + strain_charge.effective_piezo_tensor[d3][d2][d2] << std::endl;

    convergence_log << "gh" << std::endl;

    convergence_log << strain_voltage.effective_piezo_tensor[d3][d3][d3]
                 + strain_voltage.effective_piezo_tensor[d3][d1][d1]
                 + strain_voltage.effective_piezo_tensor[d3][d2][d2] << std::endl;

    convergence_log.close();
  }

  template<int dim>
  void HmgElectroElasticityLin<dim>::Run(const unsigned int mode) {

    (void) mode;

    for(_unit_test_counter = 0; _unit_test_counter < ((dim == 2) ? 5 : 9); ++_unit_test_counter) {
      this->_SetupSystem();
      this->_AssembleSystem();
      this->_SolveSystem();
      this->_Postprocess();
      _ComputeMacroscopicQuantities();
      _ComputeEffectiveProperties();
      this->_OutputResults(_unit_test_counter);
      if(this->this_mpi_process == 0)
        std::cout << "Solved unit case: " << _unit_test_counter << std::endl;
    }

    if(this->this_mpi_process == 0) {
      _PrintEffectivePropertiesVoigt();
      _WriteDataToFile();
    }

    if (this->data.verbose)
      this->pcout << "Solved: HmgElectroElasticityLin<dim> " << std::endl;

  } // end of run

} // end of StructuralOptimization namespace

template
class StructuralOptimization::HmgElectroElasticityLin<2>;

template
class StructuralOptimization::HmgElectroElasticityLin<3>;