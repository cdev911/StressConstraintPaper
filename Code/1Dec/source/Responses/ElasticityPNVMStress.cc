// C++ headers

// Deal.II headers

// Project headers
#include <ElasticityPNVMStress.h>

namespace StructuralOptimization {
  
  template<int dim>
  ElasticityPNVMStress<dim>::ElasticityPNVMStress(Parameter &par_, Mesh<dim> &mesh_, EddBVP_<dim> &bvp_)
      :
      Response_<dim>(par_, mesh_, bvp_),
      mpi_communicator(par_.mpi_communicator),
      n_mpi_processes(par_.n_mpi_processes),
      this_mpi_process(par_.this_mpi_process),
      pcout(par_.pcout),
      compute_timer(par_.compute_timer),
      _mat(par_.data),
      adjoint_pnvm(par_, bvp_),
      _fe_solid(FE_Q<dim>(par_.data.poly_degree), dim),
      _fe_void(FE_Nothing<dim>(), dim)
  {
    _fe_collection.push_back(_fe_void);
    _fe_collection.push_back(_fe_solid);

    if (par_.data.material_law == "NeoHooke")
      _nl_mat = std::make_unique<MaterialNeoHookeCompressible<dim>>(par_.data);
    else if (par_.data.material_law == "StVenant")
      _nl_mat = std::make_unique<MaterialStVenant<dim>>(par_.data);
  }


  template<int dim>
  ElasticityPNVMStress<dim>::~ElasticityPNVMStress() = default;

  template<int dim>
  void ElasticityPNVMStress<dim>::_ComputeHelpVariables(){

    const FEValuesExtractors::Vector u_fe(0);

    QGauss<dim> quadrature_formula_inside(this->_data.poly_degree+ 1), quadrature_formula_boundary(this->_data.cut_cell_quadrature);
    QGauss<dim> quadrature_formula_void(1);
    hp::QCollection<dim> q_collection_inside, q_collection_boundary;
    q_collection_inside.push_back(quadrature_formula_void); // void cells
    q_collection_inside.push_back(quadrature_formula_inside); // solid cells

    q_collection_boundary.push_back(quadrature_formula_void); // void cells
    q_collection_boundary.push_back(quadrature_formula_boundary); // solid cells

    hp::FEValues<dim> fe_values_hp_inside(_fe_collection, q_collection_inside,
                                          update_gradients | update_quadrature_points | update_JxW_values);

    hp::FEValues<dim> fe_values_hp_boundary(_fe_collection, q_collection_boundary,
                                            update_gradients | update_quadrature_points | update_JxW_values);

    double local_integral_p_norm_vm = 0.0,
        local_max_norm_vm_stress = 0.0,
        local_volume = 0.0;
    for(auto &cell : this->_bvp._dof_handler_base.active_cell_iterators()) {
      if (!cell->is_locally_owned())
        continue;

      if (cell->material_id() == e_inside_cell) {

        fe_values_hp_inside.reinit(cell);
        const FEValues<dim> &fe_values_inside = fe_values_hp_inside.get_present_fe_values();
        const unsigned int n_q_points = fe_values_inside.n_quadrature_points;
        std::vector<SymmetricTensor<2, dim>> solution_sym_grads_u(n_q_points);
        std::vector<Tensor<2, dim>> solution_grads_u(n_q_points);
        fe_values_inside[u_fe].get_function_symmetric_gradients(this->_bvp._solution, solution_sym_grads_u);
        fe_values_inside[u_fe].get_function_gradients(this->_bvp._solution, solution_grads_u);
        for (unsigned int q = 0; q < n_q_points; ++q) {

          double vm_stress = 0.0;
          if(this->_data.bvp_type == "elasticityLin")
            vm_stress = _mat.GetVonMisesStress(solution_sym_grads_u[q]);
          else if(this->_data.bvp_type == "elasticityNonLin")
            vm_stress = _nl_mat->GetVonMisesStress(Physics::Elasticity::Kinematics::F(solution_grads_u[q]));
          else
            throw std::runtime_error("PNVM Stress response not supported for current BVP.");


          // In some cases the vm_stress turn out to be zero this will result in nan error so this check.
          if(vm_stress == 0)
            continue;

          local_volume += fe_values_inside.JxW(q);

          double norm_stress = vm_stress / this->_data.vm_stress_allow;
          local_max_norm_vm_stress = std::max(local_max_norm_vm_stress , norm_stress);
          local_integral_p_norm_vm += (std::pow(norm_stress , this->_data.vm_p_norm_par) * fe_values_inside.JxW(q));
        } // end of loop over q points
      }

      if (cell->material_id() == e_boundary_cell) {

        fe_values_hp_boundary.reinit(cell);
        const FEValues<dim> &fe_values_boundary = fe_values_hp_boundary.get_present_fe_values();
        const unsigned int n_q_points = fe_values_boundary.n_quadrature_points;
        std::vector<SymmetricTensor<2, dim>> solution_sym_grads_u(n_q_points);
        std::vector<Tensor<2, dim>> solution_grads_u(n_q_points);
        fe_values_boundary[u_fe].get_function_symmetric_gradients(this->_bvp._solution, solution_sym_grads_u);
        fe_values_boundary[u_fe].get_function_gradients(this->_bvp._solution, solution_grads_u);
        for (unsigned int q = 0; q < n_q_points; ++q) {
          Point<dim> q_point = fe_values_boundary.quadrature_point(q);

          if (!GeometryAlgorithms::PointInShape(q_point, this->_bvp._tria_shape, this->_bvp.min_face_length_base))
            continue;

          double vm_stress = 0.0;
          if(this->_data.bvp_type == "elasticityLin")
            vm_stress = _mat.GetVonMisesStress(solution_sym_grads_u[q]);
          else if(this->_data.bvp_type == "elasticityNonLin")
            vm_stress = _nl_mat->GetVonMisesStress(Physics::Elasticity::Kinematics::F(solution_grads_u[q]));
          else
            throw std::runtime_error("PNVM Stress response not supported for current BVP.");

          // In some cases the vm_stress turn out to be zero this will result in nan error so this check.
          if(vm_stress == 0)
            continue;

          local_volume += fe_values_boundary.JxW(q);
          double norm_stress = vm_stress / this->_data.vm_stress_allow;
          local_max_norm_vm_stress = std::max(local_max_norm_vm_stress , norm_stress);
          local_integral_p_norm_vm += (std::pow(norm_stress, this->_data.vm_p_norm_par) * fe_values_boundary.JxW(q));
        } // end of loop over q points
      }
    } // end of loop over cells
    _integral_p_norm_vm = Utilities::MPI::sum(local_integral_p_norm_vm, mpi_communicator);
    _max_norm_vm_stress = Utilities::MPI::max(local_max_norm_vm_stress, mpi_communicator);
    _volume = Utilities::MPI::sum(local_volume, mpi_communicator);

  } // end of function.

  template<int dim>
  void ElasticityPNVMStress<dim>::RunAdjointBVP() {

    _ComputeHelpVariables();
    adjoint_pnvm.SetHelpVariables(_integral_p_norm_vm, _volume);

    adjoint_pnvm.Run();

    PROJ_MPI_BARRIER
  }

  template<int dim>
  void ElasticityPNVMStress<dim>::GetAdjointOutputData(DataOutput<dim, BaseTriaType<dim>, hp::DoFHandler<dim>> &output) {
    adjoint_pnvm.GetOutputData(output, "adj_pnvm");
    PROJ_MPI_BARRIER
  }

  template<int dim>
  double ElasticityPNVMStress<dim>::GetFunction() {

    double result = ((std::pow(_integral_p_norm_vm / _volume, 1.0 / this->_data.vm_p_norm_par)) - 1.0);

    if(true || this->_data.verbose)
      pcout << "Inf Norm = " << _max_norm_vm_stress
            << " | P-integral vm stress = " << _integral_p_norm_vm
            << " | volume: " << _volume
            << " | Function: " << result << std::endl;

    return result;
  }

  template<>
  void ElasticityPNVMStress<2>::IntegrateBaseCellShapeGradient(typename hp::DoFHandler<2>::active_cell_iterator &cell,
                                                               Point<2> &segment_p1, Point<2> &segment_p2,
                                                               std::vector<std::vector<Point<2>>> &subtriangulation,
                                                               Point<2> &v1, Point<2> &v2, Point<2> &v3,
                                                               Point<2> &anchor,
                                                               double &shape_cell_measure,
                                                               double &base_cell_gradient_density)
  {
    // dim=2 --> ignore subtriangulation, v1, v2, v3 input
    (void) subtriangulation, (void) v1, (void) v2, (void) v3;

    base_cell_gradient_density = 0.0;

    unsigned int dofs_per_cell, dof_index;
    Point<2> q_point, unit_q_point;
    std::vector<Point<2> > q_points, unit_q_points;

    double tmp_sens_density=0.0;
    std::vector<double> sens_density;

    std::vector<unsigned int> local_dof_indices;

    double frac, d_ext, N_anchor, N_i;
    double segment_jacobian, segment_gauss_weight;

    const unsigned int n_q_points = 2;
    const double frac_1 = 0.2113249;
    const double frac_2 = 0.7886751;

    FESystem<2> fe_smoothing(FE_Q<2>(this->_data.poly_degree), 1);

    // Get data from bvp
    // in these map, the key is enum.
    std::map<unsigned int, Vector<double>> primary_bvp_data;
    std::map<unsigned int, Vector<double>> adjoint_bvp_data;

    for (unsigned int i = e_sym_grad_u_11; i <= e_sym_grad_u_22; ++i) {
      primary_bvp_data[i] = this->_bvp.GetPostprocessingData(i);
      adjoint_bvp_data[i] = adjoint_pnvm.GetPostprocessingData(i);
    }

    if (this->_data.bvp_type == "elasticityNonLin") {
      for (unsigned int i = e_grad_u_11; i <= e_grad_u_22; ++i) {
        adjoint_bvp_data[i] = adjoint_pnvm.GetPostprocessingData(i);
      }
      for (unsigned int i = e_def_grad_F_11; i <= e_def_grad_F_22; ++i) {
        primary_bvp_data[i] = _bvp.GetPostprocessingData(i);
      }
      for (unsigned int i = e_sec_piola_kirchhoff_S_11; i <= e_sec_piola_kirchhoff_S_22; ++i) {
        primary_bvp_data[i] = _bvp.GetPostprocessingData(i);
      }
    } else if (this->_data.bvp_type != "elasticityLin") {
      throw std::runtime_error("Compliance response does not support chosen BVP type!");
    }

    unsigned int index_von_mises_s = e_von_mises_s;
    primary_bvp_data[index_von_mises_s] = this->_bvp.GetPostprocessingData(index_von_mises_s);

    q_points.clear();
    unit_q_points.clear();
    sens_density.clear();

    // determine location of quadrature points within base cell
    for (unsigned int q = 0; q < n_q_points; ++q) {
      frac = frac_1;
      if (q == 1)
        frac = frac_2;

      q_point = (1 - frac) * segment_p1;
      q_point += frac * segment_p2;

      if (!cell->point_inside(q_point))
        std::cout << "integration point not within cell domain.." << std::endl;

      for (unsigned int d = 0; d < 2; ++d) {
        d_ext = 2 * std::abs((cell->center()[d] - cell->vertex(0)[d]));
        unit_q_point[d] = (q_point[d] - cell->vertex(0)[d]) / d_ext;
      }

      q_points.push_back(q_point);
      unit_q_points.push_back(unit_q_point);
    }

    // determine cmp density at each quadrature point
    dofs_per_cell = cell->get_fe().dofs_per_cell;
    local_dof_indices.resize(dofs_per_cell);
    cell->get_dof_indices(local_dof_indices);

    SymmetricTensor<2, 2> adj_sym_grad_U, primary_sym_grad_U;
    Tensor<2, 2> adj_grad_U;
    SymmetricTensor<4, 2> elasticity_tensor = _mat.GetElasticityTensor();

    Tensor<1, 2> segment_normal;
    segment_normal[0] = segment_p2[1] - segment_p1[1];
    segment_normal[1] = segment_p1[0] - segment_p2[0];
    segment_normal /= segment_normal.norm();

    double outer_contribution = (1.0 / this->_data.vm_p_norm_par
                                 * std::pow(_integral_p_norm_vm / _volume, (1.0 / this->_data.vm_p_norm_par) - 1.0));
    for (unsigned int q = 0; q < n_q_points; ++q) {
      unit_q_point = unit_q_points[q];

      tmp_sens_density = 0.0;

      if (this->_data.bvp_type == "elasticityLin") {

        adj_sym_grad_U = 0.0;
        primary_sym_grad_U = 0.0;

        for (unsigned int i = 0; i < dofs_per_cell; ++i) {

          dof_index = local_dof_indices[i];
          N_i = fe_smoothing.shape_value(i, unit_q_point);

          adj_sym_grad_U[0][0] += N_i * adjoint_bvp_data[e_sym_grad_u_11][dof_index];
          adj_sym_grad_U[0][1] += N_i * adjoint_bvp_data[e_sym_grad_u_12][dof_index];
          adj_sym_grad_U[1][1] += N_i * adjoint_bvp_data[e_sym_grad_u_22][dof_index];

          primary_sym_grad_U[0][0] += N_i * primary_bvp_data[e_sym_grad_u_11][dof_index];
          primary_sym_grad_U[0][1] += N_i * primary_bvp_data[e_sym_grad_u_12][dof_index];
          primary_sym_grad_U[1][1] += N_i * primary_bvp_data[e_sym_grad_u_22][dof_index];
        }
        double vm_stress = _mat.GetVonMisesStress(primary_sym_grad_U);

        tmp_sens_density = contract3(adj_sym_grad_U, elasticity_tensor, primary_sym_grad_U)
                           + outer_contribution * (-1.0 * _integral_p_norm_vm / std::pow(_volume, 2))
                           + outer_contribution / _volume *
                              std::pow(vm_stress / this->_data.vm_stress_allow, this->_data.vm_p_norm_par);

      } else if (this->_data.bvp_type == "elasticityNonLin") {

        adj_grad_U = 0.0;
        Tensor<2,2> F;
        SymmetricTensor<2,2> S;

        for (unsigned int i = 0; i < dofs_per_cell; ++i) {

          dof_index = local_dof_indices[i];
          N_i = fe_smoothing.shape_value(i, unit_q_point);

          adj_grad_U[0][0] += N_i * adjoint_bvp_data[e_grad_u_11][dof_index];
          adj_grad_U[0][1] += N_i * adjoint_bvp_data[e_grad_u_12][dof_index];
          adj_grad_U[1][0] += N_i * adjoint_bvp_data[e_grad_u_21][dof_index];
          adj_grad_U[1][1] += N_i * adjoint_bvp_data[e_grad_u_22][dof_index];

          S[0][0] += N_i * primary_bvp_data[e_sec_piola_kirchhoff_S_11][dof_index];
          S[0][1] += N_i * primary_bvp_data[e_sec_piola_kirchhoff_S_12][dof_index];
          S[1][1] += N_i * primary_bvp_data[e_sec_piola_kirchhoff_S_22][dof_index];

          F[0][0] += N_i * primary_bvp_data[e_def_grad_F_11][dof_index];
          F[0][1] += N_i * primary_bvp_data[e_def_grad_F_12][dof_index];
          F[1][1] += N_i * primary_bvp_data[e_def_grad_F_22][dof_index];
          F[1][0] += N_i * primary_bvp_data[e_def_grad_F_21][dof_index];

        }
        double vm_stress = _nl_mat->GetVonMisesStress(F);

        tmp_sens_density = S * symmetrize(transpose(F) * adj_grad_U)
                           + outer_contribution * (-1.0 * _integral_p_norm_vm / std::pow(_volume, 2))
                           + outer_contribution / _volume *
                              std::pow(vm_stress / this->_data.vm_stress_allow, this->_data.vm_p_norm_par);

      }

      //tmp_sens_density *= -1.0;
      sens_density.push_back(tmp_sens_density);
    }

    segment_jacobian = segment_p1.distance(segment_p2);
    segment_gauss_weight = .5;

    // integrate quadrature point contributions
    for (unsigned int q = 0; q < n_q_points; ++q) {
      q_point = q_points[q];
      N_anchor = 1 - (anchor.distance(q_point) / shape_cell_measure);
      base_cell_gradient_density +=
          N_anchor * sens_density[q] * segment_gauss_weight * segment_jacobian;
    }

  } // end of function

  template<>
  void ElasticityPNVMStress<3>::IntegrateBaseCellShapeGradient(typename hp::DoFHandler<3>::active_cell_iterator &cell,
                                                               Point<3> &segment_p1, Point<3> &segment_p2,
                                                               std::vector<std::vector<Point<3>>> &subtriangulation,
                                                               Point<3> &v1, Point<3> &v2, Point<3> &v3,
                                                               Point<3> &anchor,
                                                               double &shape_cell_measure,
                                                               double &base_cell_gradient_density)
  {
    // dim=3 --> ignore segment_p1, segment_p2 and cell_ext input
    (void) segment_p1, (void) segment_p2, (void) shape_cell_measure;

    base_cell_gradient_density = 0;

    Tensor<1, 3> edge_a, edge_b, edge_c;
    Point<3> q_point, unit_q_point;
    Tensor<1, 3> b0, b1, b2;
    double len_a, len_b, len_c;
    double s, tmp_area, d_ext;
    double d00, d01, d11, d20, d21, denom;
    double u, v, w, N_anchor, N_i;
    unsigned int anchor_bary;
    unsigned int dof_index;
    std::vector<Point<3>> tmp_tria;
    std::vector<Point<3>> q_points, unit_q_points;

    double tmp_sens_density;
    std::vector<double> sens_density;

    unsigned int dofs_per_cell;
    std::vector<unsigned int> local_dof_indices;
    unsigned int n_q_points = 3;
    double unit_tria_area = 0.5;
    double gauss_weight = 1.0 / 3.0;
    const double tol = 1.e-8;

    FESystem<3> fe_smoothing(FE_Q<3>(this->_data.poly_degree), 1);

    MaterialLinElastic<3> mat(this->_data);
    SymmetricTensor<2, 3> adj_sym_grad_U, primary_sym_grad_U;
    double vm_stress = 0.0;
    SymmetricTensor<4, 3> elasticity_tensor = mat.GetElasticityTensor();

    // Get data from bvp
    // in these map, the key is enum.
    std::map<unsigned int, Vector<double>> primary_bvp_data;
    std::map<unsigned int, Vector<double>> adjoint_bvp_data;

    for (unsigned int i = e_sym_grad_u_11; i <= e_sym_grad_u_33; ++i) {
      primary_bvp_data[i] = this->_bvp.GetPostprocessingData(i);
      adjoint_bvp_data[i] = adjoint_pnvm.GetPostprocessingData(i);
    }

    unsigned int index_von_mises_s = e_von_mises_s;
    primary_bvp_data[index_von_mises_s] = this->_bvp.GetPostprocessingData(index_von_mises_s);

    b0 = v2 - v1;
    b1 = v3 - v1;

    anchor_bary = 0;
    if (anchor.distance(v1) < tol)
      anchor_bary = 1;
    else if (anchor.distance(v2) < tol)
      anchor_bary = 2;
    else if (anchor.distance(v3) < tol)
      anchor_bary = 3;

    if (anchor_bary == 0)
      std::cout << "could not establish anchor bary coord.." << std::endl;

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

      // determine quadrature point locations
      q_points.clear();
      unit_q_points.clear();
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

        q_points.push_back(q_point);
        unit_q_points.push_back(unit_q_point);
      }

      // determine cmp density at each quadrature point
      dofs_per_cell = cell->get_fe().dofs_per_cell;
      local_dof_indices.clear();
      local_dof_indices.resize(dofs_per_cell);
      cell->get_dof_indices(local_dof_indices);
      sens_density.clear();

      double outer_contribution = (1.0/this->_data.vm_p_norm_par
                                   * std::pow( _integral_p_norm_vm / _volume , (1.0/this->_data.vm_p_norm_par) - 1.0 ));
      for (unsigned int q = 0; q < n_q_points; ++q) {
        unit_q_point = unit_q_points[q];

        adj_sym_grad_U = 0.0;
        primary_sym_grad_U = 0.0;
        vm_stress = 0.0;

        for (unsigned int i = 0; i < dofs_per_cell; ++i) {

          dof_index = local_dof_indices[i];
          N_i = fe_smoothing.shape_value(i, unit_q_point);

          adj_sym_grad_U[0][0] += N_i * adjoint_bvp_data[e_sym_grad_u_11][dof_index];
          adj_sym_grad_U[0][1] += N_i * adjoint_bvp_data[e_sym_grad_u_12][dof_index];
          adj_sym_grad_U[1][1] += N_i * adjoint_bvp_data[e_sym_grad_u_22][dof_index];
          adj_sym_grad_U[0][2] += N_i * adjoint_bvp_data[e_sym_grad_u_13][dof_index];
          adj_sym_grad_U[1][2] += N_i * adjoint_bvp_data[e_sym_grad_u_23][dof_index];
          adj_sym_grad_U[2][2] += N_i * adjoint_bvp_data[e_sym_grad_u_33][dof_index];


          primary_sym_grad_U[0][0] += N_i * primary_bvp_data[e_sym_grad_u_11][dof_index];
          primary_sym_grad_U[0][1] += N_i * primary_bvp_data[e_sym_grad_u_12][dof_index];
          primary_sym_grad_U[1][1] += N_i * primary_bvp_data[e_sym_grad_u_22][dof_index];
          primary_sym_grad_U[0][2] += N_i * primary_bvp_data[e_sym_grad_u_13][dof_index];
          primary_sym_grad_U[1][2] += N_i * primary_bvp_data[e_sym_grad_u_23][dof_index];
          primary_sym_grad_U[2][2] += N_i * primary_bvp_data[e_sym_grad_u_33][dof_index];

          double temp = N_i * primary_bvp_data[e_von_mises_s][dof_index];
          vm_stress += (temp > 0.0 ? temp : 0.0); // some times because of linear shape function we end up with a negative value. Hence this check.

        }

        double vm_stress = _mat.GetVonMisesStress(primary_sym_grad_U);
        tmp_sens_density = contract3(adj_sym_grad_U, elasticity_tensor, primary_sym_grad_U)
                           + (outer_contribution *
                              std::pow(vm_stress / this->_data.vm_stress_allow, this->_data.vm_p_norm_par));

        sens_density.push_back(tmp_sens_density);
      }

      // loop over quadrature points
      for (unsigned int q = 0; q < n_q_points; ++q) {
        q_point = q_points[q];
        b2 = q_point - v1;

        // barycentric coordinates (u,v,w) of q_point with respect to triangle (v1, v2, v3)
        d00 = b0 * b0;
        d01 = b0 * b1;
        d11 = b1 * b1;
        d20 = b2 * b0;
        d21 = b2 * b1;
        denom = d00 * d11 - d01 * d01;
        v = (d11 * d20 - d01 * d21) / denom;
        w = (d00 * d21 - d01 * d20) / denom;
        u = 1.0 - v - w;

        N_anchor = 0;
        if (anchor_bary == 1)
          N_anchor = u;
        else if (anchor_bary == 2)
          N_anchor = v;
        else if (anchor_bary == 3)
          N_anchor = w;

        base_cell_gradient_density +=
            N_anchor * sens_density[q] * gauss_weight * unit_tria_area * 2.0 * tmp_area;
      }
    }
  }
  
  template<int dim>
  void ElasticityPNVMStress<dim>::ParseCommonData() {

  }
  
}

template
class StructuralOptimization::ElasticityPNVMStress<2>;

template
class StructuralOptimization::ElasticityPNVMStress<3>;
