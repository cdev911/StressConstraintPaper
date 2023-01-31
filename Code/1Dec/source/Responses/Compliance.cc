// C++ headers

// Deal.II headers

// Project headers
#include <Compliance.h>
#include <SIMP/Responses/SIMP_Compliance.h>

namespace StructuralOptimization {

  template<int dim>
  Compliance<dim>::Compliance(Parameter &par_, Mesh<dim> &mesh_, EddBVP_<dim> &bvp_)
      :
      Response_<dim>(par_, mesh_, bvp_),
      mpi_communicator(par_.mpi_communicator),
      n_mpi_processes(par_.n_mpi_processes),
      this_mpi_process(par_.this_mpi_process),
      pcout(par_.pcout),
      compute_timer(par_.compute_timer) {

    if (par_.data.material_law == "NeoHooke")
      _nl_mat = std::make_unique<MaterialNeoHookeCompressible<dim>>(par_.data);
    else if (par_.data.material_law == "StVenant")
      _nl_mat = std::make_unique<MaterialStVenant<dim>>(par_.data);

    _l_mat = std::make_unique<MaterialLinElastic<dim>>(par_.data);

  }


  template<int dim>
  Compliance<dim>::~Compliance() = default;


  template<int dim>
  double Compliance<dim>::GetFunction() {

#ifdef STOP_USE_TRILINOS
    Vector<double> global_solution(this->_bvp._solution);
    Vector<double> global_external_force(this->_bvp._external_force);
    _function_value = global_solution * global_external_force;
#else
    _function_value = this->_bvp._solution * this->_bvp._external_force;
#endif

    return _function_value;
  }


  template<>
  void Compliance<2>::IntegrateBaseCellShapeGradient(typename hp::DoFHandler<2>::active_cell_iterator &cell,
                                                     Point<2> &segment_p1, Point<2> &segment_p2,
                                                     std::vector<std::vector<Point<2>>> &subtriangulation,
                                                     Point<2> &v1, Point<2> &v2, Point<2> &v3,
                                                     Point<2> &anchor,
                                                     double &shape_cell_measure,
                                                     double &base_cell_gradient_density) {

    // dim=2 --> ignore subtriangulation, v1, v2, v3 input
    (void) subtriangulation, (void) v1, (void) v2, (void) v3;

    base_cell_gradient_density = 0;

    unsigned int dofs_per_cell, dof_index;
    Point<2> q_point, unit_q_point;
    std::vector<Point<2> > q_points, unit_q_points;

    double tmp_cmp_density;
    std::vector<double> cmp_density;
    std::vector<unsigned int> local_dof_indices;

    double frac, d_ext, N_anchor, N_i;
    double segment_jacobian, segment_gauss_weight;

    const unsigned int n_q_points = 2;
    const double frac_1 = 0.2113249;
    const double frac_2 = 0.7886751;

    FESystem<2> _fe_smoothing(FE_Q<2>(this->_data.poly_degree), 1);

    // Get the stress and strain vectors from the BVP, use enum
    std::map<unsigned int, Vector<double>> postprocessing_data;

    for (unsigned int i = e_sym_grad_u_11; i <= e_sym_grad_u_22; ++i) {
      postprocessing_data[i] = _bvp.GetPostprocessingData(i);
    }
    if (this->_data.bvp_type == "elasticityLin") {
      for (unsigned int i = e_cauchy_s_11; i <= e_cauchy_s_22; ++i) {
        postprocessing_data[i] = _bvp.GetPostprocessingData(i);
      }
    } else if (this->_data.bvp_type == "elasticityNonLin") {
      for (unsigned int i = e_def_grad_F_11; i <= e_def_grad_F_22; ++i) {
        postprocessing_data[i] = _bvp.GetPostprocessingData(i);
      }
      for (unsigned int i = e_sec_piola_kirchhoff_S_11; i <= e_sec_piola_kirchhoff_S_22; ++i) {
        postprocessing_data[i] = _bvp.GetPostprocessingData(i);
      }
    } else {
      throw std::runtime_error("Compliance response does not support chosen BVP type!");
    }

    q_points.clear();
    unit_q_points.clear();
    cmp_density.clear();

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

    // determine cmp density at each quadrature point
    dofs_per_cell = cell->get_fe().dofs_per_cell;
    local_dof_indices.resize(dofs_per_cell);
    cell->get_dof_indices(local_dof_indices);

    for (unsigned int q = 0; q < n_q_points; ++q) {
      unit_q_point = unit_q_points[q];

      if (this->_data.bvp_type == "elasticityLin") {

        SymmetricTensor<2,2> cauchy, sym_grad_U;

        for (unsigned int i = 0; i < dofs_per_cell; ++i) {

          dof_index = local_dof_indices[i];

          N_i = _fe_smoothing.shape_value(i, unit_q_point);

          cauchy[0][0] += N_i * postprocessing_data[e_cauchy_s_11][dof_index];
          cauchy[0][1] += N_i * postprocessing_data[e_cauchy_s_12][dof_index];
          cauchy[1][1] += N_i * postprocessing_data[e_cauchy_s_22][dof_index];

          sym_grad_U[0][0] += N_i * postprocessing_data[e_sym_grad_u_11][dof_index];
          sym_grad_U[0][1] += N_i * postprocessing_data[e_sym_grad_u_12][dof_index];
          sym_grad_U[1][1] += N_i * postprocessing_data[e_sym_grad_u_22][dof_index];
        }
        tmp_cmp_density = cauchy * sym_grad_U;

        tmp_cmp_density *= -1.0;

      } else if (this->_data.bvp_type == "elasticityNonLin") {

        SymmetricTensor<2,2> S;
        Tensor<2,2> grad_U;
        Tensor<2,2> F;

        for (unsigned int i = 0; i < dofs_per_cell; ++i) {

          dof_index = local_dof_indices[i];

          N_i = _fe_smoothing.shape_value(i, unit_q_point);
          S[0][0] += N_i * postprocessing_data[e_sec_piola_kirchhoff_S_11][dof_index];
          S[0][1] += N_i * postprocessing_data[e_sec_piola_kirchhoff_S_12][dof_index];
          S[1][1] += N_i * postprocessing_data[e_sec_piola_kirchhoff_S_22][dof_index];

          F[0][0] += N_i * postprocessing_data[e_def_grad_F_11][dof_index];
          F[0][1] += N_i * postprocessing_data[e_def_grad_F_12][dof_index];
          F[1][1] += N_i * postprocessing_data[e_def_grad_F_22][dof_index];
          F[1][0] += N_i * postprocessing_data[e_def_grad_F_21][dof_index];
        }

        grad_U = F - StandardTensors<2>::I;

        tmp_cmp_density = S * symmetrize(transpose(F) * grad_U);

        tmp_cmp_density *= -1.0;

      }
      cmp_density.push_back(tmp_cmp_density);

    }

    segment_jacobian = segment_p1.distance(segment_p2);
    segment_gauss_weight = .5;

    // integrate quadrature point contributions
    for (unsigned int q = 0; q < n_q_points; ++q) {
      q_point = q_points[q];
      N_anchor = 1 - (anchor.distance(q_point) / shape_cell_measure);
      base_cell_gradient_density += N_anchor * cmp_density[q] * segment_gauss_weight * segment_jacobian;
    }
  }

  template<>
  void Compliance<3>::IntegrateBaseCellShapeGradient(typename hp::DoFHandler<3>::active_cell_iterator &cell,
                                                     Point<3> &segment_p1, Point<3> &segment_p2,
                                                     std::vector<std::vector<Point<3>>> &subtriangulation,
                                                     Point<3> &v1, Point<3> &v2, Point<3> &v3,
                                                     Point<3> &anchor,
                                                     double &shape_cell_measure,
                                                     double &base_cell_gradient_density) {
    (void) segment_p1, (void) segment_p2, (void) shape_cell_measure;

    base_cell_gradient_density = 0;

    Tensor<1, 3> edge_a, edge_b, edge_c;
    Point<3> q_point, unit_q_point;
    Tensor<1, 3> b0, b1, b2;
    double len_a, len_b, len_c;
    double s, tmp_area, tmp_cmp_density, d_ext;
    double d00, d01, d11, d20, d21, denom;
    double u, v, w, N_anchor, N_i;
    unsigned int anchor_bary;
    unsigned int dof_index;
    std::vector<Point<3>> tmp_tria;
    std::vector<Point<3>> q_points, unit_q_points;
    std::vector<double> cmp_density;

    unsigned int dofs_per_cell;
    std::vector<unsigned int> local_dof_indices;
    unsigned int n_q_points = 3;
    double unit_tria_area = 0.5;
    double gauss_weight = 1.0 / 3.0;
    const double tol = 1.e-8;

    FESystem<3> _fe_smoothing(FE_Q<3>(this->_data.poly_degree), 1);

    // Get the stress and strain vectors from the BVP, use enum
    std::map<unsigned int, Vector<double>> postprocessing_data;

    for (unsigned int i = e_sym_grad_u_11; i <= e_sym_grad_u_33; ++i) {
      postprocessing_data[i] = _bvp.GetPostprocessingData(i);
    }

    if (this->_data.bvp_type == "elasticityLin") {
      for (unsigned int i = e_cauchy_s_11; i <= e_cauchy_s_33; ++i) {
        postprocessing_data[i] = _bvp.GetPostprocessingData(i);
      }
    } else if (this->_data.bvp_type == "elasticityNonLin") {
      for (unsigned int i = e_def_grad_F_11; i <= e_def_grad_F_33; ++i) {
        postprocessing_data[i] = _bvp.GetPostprocessingData(i);
      }
      for (unsigned int i = e_sec_piola_kirchhoff_S_11; i <= e_sec_piola_kirchhoff_S_33; ++i) {
        postprocessing_data[i] = _bvp.GetPostprocessingData(i);
      }
    } else {
      throw std::runtime_error("Compliance response does not support chosen BVP type!");
    }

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
      cmp_density.clear();
      for (unsigned int q = 0; q < n_q_points; ++q) {
        unit_q_point = unit_q_points[q];

        if (this->_data.bvp_type == "elasticityLin") {

          SymmetricTensor<2,3> cauchy, sym_grad_U;

          for (unsigned int i = 0; i < dofs_per_cell; ++i) {

            dof_index = local_dof_indices[i];

            N_i = _fe_smoothing.shape_value(i, unit_q_point);

            cauchy[0][0] += N_i * postprocessing_data[e_cauchy_s_11][dof_index];
            cauchy[0][1] += N_i * postprocessing_data[e_cauchy_s_12][dof_index];
            cauchy[1][1] += N_i * postprocessing_data[e_cauchy_s_22][dof_index];

            cauchy[0][2] += N_i * postprocessing_data[e_cauchy_s_13][dof_index];
            cauchy[1][2] += N_i * postprocessing_data[e_cauchy_s_23][dof_index];
            cauchy[2][2] += N_i * postprocessing_data[e_cauchy_s_33][dof_index];

            sym_grad_U[0][0] += N_i * postprocessing_data[e_sym_grad_u_11][dof_index];
            sym_grad_U[0][1] += N_i * postprocessing_data[e_sym_grad_u_12][dof_index];
            sym_grad_U[1][1] += N_i * postprocessing_data[e_sym_grad_u_22][dof_index];

            sym_grad_U[0][2] += N_i * postprocessing_data[e_sym_grad_u_13][dof_index];
            sym_grad_U[1][2] += N_i * postprocessing_data[e_sym_grad_u_23][dof_index];
            sym_grad_U[2][2] += N_i * postprocessing_data[e_sym_grad_u_33][dof_index];
          }
          tmp_cmp_density = cauchy * sym_grad_U;

          tmp_cmp_density *= -1.0;

        } else if (this->_data.bvp_type == "elasticityNonLin") {

          SymmetricTensor<2,3> S;
          Tensor<2,3> F;
          Tensor<2,3> grad_U;

          for (unsigned int i = 0; i < dofs_per_cell; ++i) {

            dof_index = local_dof_indices[i];

            N_i = _fe_smoothing.shape_value(i, unit_q_point);

            S[0][0] += N_i * postprocessing_data[e_sec_piola_kirchhoff_S_11][dof_index];
            S[0][1] += N_i * postprocessing_data[e_sec_piola_kirchhoff_S_12][dof_index];
            S[1][1] += N_i * postprocessing_data[e_sec_piola_kirchhoff_S_22][dof_index];

            S[0][2] += N_i * postprocessing_data[e_sec_piola_kirchhoff_S_13][dof_index];
            S[1][2] += N_i * postprocessing_data[e_sec_piola_kirchhoff_S_23][dof_index];
            S[2][2] += N_i * postprocessing_data[e_sec_piola_kirchhoff_S_33][dof_index];

            F[0][0] += N_i * postprocessing_data[e_def_grad_F_11][dof_index];
            F[0][1] += N_i * postprocessing_data[e_def_grad_F_12][dof_index];
            F[1][1] += N_i * postprocessing_data[e_def_grad_F_22][dof_index];
            F[1][0] += N_i * postprocessing_data[e_def_grad_F_21][dof_index];

            F[0][2] += N_i * postprocessing_data[e_def_grad_F_13][dof_index];
            F[1][2] += N_i * postprocessing_data[e_def_grad_F_23][dof_index];
            F[2][0] += N_i * postprocessing_data[e_def_grad_F_31][dof_index];
            F[2][1] += N_i * postprocessing_data[e_def_grad_F_32][dof_index];
            F[2][2] += N_i * postprocessing_data[e_def_grad_F_33][dof_index];
          }

          grad_U = F - StandardTensors<3>::I;

          tmp_cmp_density = S * symmetrize(transpose(F) * grad_U);

          tmp_cmp_density *= -1.0;

        }

        cmp_density.push_back(tmp_cmp_density);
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
            N_anchor * cmp_density[q] * gauss_weight * unit_tria_area * 2.0 * tmp_area;
      }
    }
  }

  template<int dim>
  void Compliance<dim>::ComputeCellDensityGradient(const typename hp::DoFHandler<dim>::active_cell_iterator &cell,
                                                   double &base_cell_gradient_density) {

    const FEValuesExtractors::Vector u_fe(0);
    QGauss<dim> quadrature_formula(this->_data.poly_degree + 1);
    const unsigned int n_q_points = quadrature_formula.size();
    FEValues<dim> fe_values(cell->get_fe(), quadrature_formula,
                            update_values | update_gradients | update_quadrature_points | update_JxW_values);
    fe_values.reinit(cell);
    std::vector<Tensor<2, dim>> sol_grads_u(n_q_points);

    fe_values[u_fe].get_function_gradients(this->_bvp._solution, sol_grads_u);

    double cell_density = this->_bvp.GetPseudoDensity(cell->id());
    double physical_density = GetPhysicalDensity(cell_density, this->_data.initial_penalty);
    double physical_density_der = GetPhysicalDensityDer(cell_density, this->_data.initial_penalty);

    base_cell_gradient_density = 0.;

    for (unsigned int q = 0; q < n_q_points; ++q) {

      if(this->_data.bvp_type == "elasticityLin") {
        SymmetricTensor<4, dim> elasticity_tensor = _l_mat->GetElasticityTensor();
        base_cell_gradient_density -= symmetrize(sol_grads_u[q]) * physical_density_der * elasticity_tensor * symmetrize(sol_grads_u[q]) * fe_values.JxW(q);

      } else if(this->_data.bvp_type == "elasticityNonLin") {
        double heaviside_gamma = 1.0;
        if(this->_data.energy_interpolation)
          heaviside_gamma = SmoothedHeavisideProjection(physical_density, this->_data.heaviside_beta, this->_data.heaviside_threshold, this->_data.heaviside_type);

        Tensor<2, dim> F_def_grad = Physics::Elasticity::Kinematics::F(heaviside_gamma * sol_grads_u[q]);
        SymmetricTensor<4, dim> C_elasticity_tensor = _l_mat->GetElasticityTensor();
        SymmetricTensor<4, dim> L_elasticity_tensor = _nl_mat->GetLagrangianElasticityTensor(F_def_grad);
        SymmetricTensor<2, dim> green_langrange_strain = _nl_mat->GetGreenLagrangeStrain(F_def_grad);
        SymmetricTensor<2, dim> e_strain_operator = symmetrize(transpose(F_def_grad) * heaviside_gamma * sol_grads_u[q]);

        if(this->_data.energy_interpolation)
          base_cell_gradient_density -= symmetrize( (1. - heaviside_gamma) * sol_grads_u[q]) * physical_density_der * C_elasticity_tensor * symmetrize((1. - heaviside_gamma) * sol_grads_u[q]) * fe_values.JxW(q);

        base_cell_gradient_density -= green_langrange_strain * physical_density_der * L_elasticity_tensor *
                                 e_strain_operator * fe_values.JxW(q);

      } else {
        throw std::runtime_error ("SIMP Compliance not implemented for current BVP type");
      }
    }




    // Get local solution
    const unsigned int dofs_per_cell = cell->get_fe().dofs_per_cell;
    Vector<double> cell_solution(dofs_per_cell);
    cell->get_dof_values(this->_bvp._solution, cell_solution);
    // Get local stiffness matrix
    FullMatrix<double> cell_stiffness_matrix = this->_bvp.GetCellStiffnessMatrix(cell->id());
    // Get penalty factor
    double penalty = this->_bvp.penalty;

    // Get the design variable
    double pseudo_density = this->_bvp.GetPseudoDensity(cell->id());
    // Compute the sensitivity
    cell_stiffness_matrix *= penalty * pow(pseudo_density, penalty-1.0);
    Vector<double> tmp(dofs_per_cell);

    if(!cell_stiffness_matrix.empty())
      cell_stiffness_matrix.vmult(tmp, cell_solution);

    base_cell_gradient_density = - (cell_solution * tmp);
  }

  template<int dim>
  void Compliance<dim>::ParseCommonData() {

  }

} // End of StructuralOptimization namespace


template
class StructuralOptimization::Compliance<2>;

template
class StructuralOptimization::Compliance<3>;
