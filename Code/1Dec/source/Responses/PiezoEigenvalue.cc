// C++ headers

// Deal.II headers

// Project headers
#include <PiezoEigenvalue.h>

namespace StructuralOptimization {

  template<int dim>
  PiezoEigenvalue<dim>::PiezoEigenvalue(Parameter &par_, Mesh<dim> &mesh_, EddBVP_<dim> &bvp_)
      :
      Response_<dim>(par_, mesh_, bvp_),
      mpi_communicator(par_.mpi_communicator),
      n_mpi_processes(par_.n_mpi_processes),
      this_mpi_process(par_.this_mpi_process),
      pcout(par_.pcout),
      compute_timer(par_.compute_timer) {

  }

  template<int dim>
  PiezoEigenvalue<dim>::~PiezoEigenvalue() = default;

  template<int dim>
  double PiezoEigenvalue<dim>::GetFunction() {

    double r_eigval = this->_bvp._piezo_resonance_eigenvalues[0];
    double a_eigval = this->_bvp._piezo_antiresonance_eigenvalues[0];

    double target_r_eigval = (0.5*(r_eigval+a_eigval) - this->_data.target_eigenvalue) * (0.5*(r_eigval+a_eigval) - this->_data.target_eigenvalue);

    double mean_freq = std::sqrt(0.5 * (r_eigval + a_eigval)) / 6.28;

    if(this->_data.eigenvalue_response_type == "target")
      return target_r_eigval;

    return mean_freq;
  }

  template<>
  void PiezoEigenvalue<2>::IntegrateBaseCellShapeGradient(typename hp::DoFHandler<2>::active_cell_iterator &cell,
                                                          Point<2> &segment_p1, Point<2> &segment_p2,
                                                          std::vector<std::vector<Point<2>>> &subtriangulation,
                                                          Point<2> &v1, Point<2> &v2, Point<2> &v3,
                                                          Point<2> &anchor,
                                                          double &shape_cell_measure,
                                                          double &base_cell_gradient_density) {

    // dim=2 --> ignore subtriangulation, v1, v2, v3 input
    (void) subtriangulation, (void) v1, (void) v2, (void) v3;

    base_cell_gradient_density = 0;

    unsigned int dofs_per_cell, dof_index_i;
    Point<2> q_point, unit_q_point;
    std::vector<Point<2> > q_points, unit_q_points;

    double r_tmp_eigval_density, a_tmp_eigval_density;
    std::vector<double> eigval_density;
    std::vector<unsigned int> local_dof_indices;

    double frac, d_ext, N_anchor, N_i;
    double segment_jacobian, segment_gauss_weight;

    const unsigned int n_q_points = 2;
    const double frac_1 = 0.2113249;
    const double frac_2 = 0.7886751;

    FESystem<2> _fe_scalar(FE_Q<2>(this->_data.poly_degree), 1);

    // Get the postprocessing data
    std::map<unsigned int, Vector<double>> r_postprocessing_data, a_postprocessing_data;

    unsigned int i_offset;

    for (unsigned int i = e_sym_grad_eigvec_11; i <= e_sym_grad_eigvec_22; ++i) {
      r_postprocessing_data[i] = _bvp.GetPostprocessingData(i);
      i_offset = i + e_post_offset;
      a_postprocessing_data[i] = _bvp.GetPostprocessingData(i_offset);
    }
    for (unsigned int i = e_eigvec_1; i <= e_eigvec_2; ++i) {
      r_postprocessing_data[i] = _bvp.GetPostprocessingData(i);
      i_offset = i + e_post_offset;
      a_postprocessing_data[i] = _bvp.GetPostprocessingData(i_offset);
    }
    for (unsigned int i = e_grad_eigpotential_1; i <= e_grad_eigpotential_2; ++i) {
      r_postprocessing_data[i] = _bvp.GetPostprocessingData(i);
      i_offset = i + e_post_offset;
      a_postprocessing_data[i] = _bvp.GetPostprocessingData(i_offset);
    }
    {
      unsigned int i = e_eigpotential;
      r_postprocessing_data[i] = _bvp.GetPostprocessingData(i);
      i_offset = i + e_post_offset;
      a_postprocessing_data[i] = _bvp.GetPostprocessingData(i_offset);
    }


    q_points.clear();
    unit_q_points.clear();
    eigval_density.clear();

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

    MaterialLinElastic<2> mat_elast(this->_data);
    MaterialPiezo<2> mat_piezo(this->_data);

    unsigned int mat_type = _MaterialType(cell);

    // Data from BVP
    SymmetricTensor<2, 2> r_eigvec_grad, a_eigvec_grad;
    Tensor<1, 2> r_eigvec, a_eigvec;
    Tensor<1, 2> r_eigpot_grad, a_eigpot_grad;
    double r_eigpot, a_eigpot;
    Tensor<1, 2> segment_normal;
    SymmetricTensor<4, 2> elasticity_tensor_elast = mat_elast.GetElasticityTensorSym();
    SymmetricTensor<4, 2> elasticity_tensor_piezo = mat_piezo.GetElasticityTensor();
    Tensor<3, 2> piezo_tensor = mat_piezo.GetPiezoTensor();
    if (mat_type == 2) piezo_tensor *= -1;
    SymmetricTensor<2, 2> permittivity_tensor = mat_piezo.GetPermitivityTensorStressCharge();
    double density_elast = mat_elast.GetDensity();
    double density_piezo = mat_piezo.GetDensity();

    // Setup segment normal - orientation doesn't matter in this specific case
    // since we multiply with the normal twice and end up with a scalar value
    segment_normal[0] = segment_p2[1] - segment_p1[1];
    segment_normal[1] = segment_p1[0] - segment_p2[0];
    segment_normal /= segment_normal.norm();

    for (unsigned int q = 0; q < n_q_points; ++q) {
      unit_q_point = unit_q_points[q];

      r_eigvec_grad = 0.;
      a_eigvec_grad = 0.;
      r_eigvec = 0.;
      a_eigvec = 0.;
      r_eigpot_grad = 0.;
      a_eigpot_grad = 0.;
      r_eigpot = 0.;
      a_eigpot = 0.;

      for (unsigned int i = 0; i < dofs_per_cell; ++i) {

        N_i = _fe_scalar.shape_value(i, unit_q_point);

        dof_index_i = local_dof_indices[i];

        r_eigvec_grad[0][0] += N_i * r_postprocessing_data[e_sym_grad_eigvec_11][dof_index_i];
        r_eigvec_grad[0][1] += N_i * r_postprocessing_data[e_sym_grad_eigvec_12][dof_index_i];
        r_eigvec_grad[1][1] += N_i * r_postprocessing_data[e_sym_grad_eigvec_22][dof_index_i];

        a_eigvec_grad[0][0] += N_i * a_postprocessing_data[e_sym_grad_eigvec_11][dof_index_i];
        a_eigvec_grad[0][1] += N_i * a_postprocessing_data[e_sym_grad_eigvec_12][dof_index_i];
        a_eigvec_grad[1][1] += N_i * a_postprocessing_data[e_sym_grad_eigvec_22][dof_index_i];

        r_eigvec[0] += N_i * r_postprocessing_data[e_eigvec_1][dof_index_i];
        r_eigvec[1] += N_i * r_postprocessing_data[e_eigvec_2][dof_index_i];

        a_eigvec[0] += N_i * a_postprocessing_data[e_eigvec_1][dof_index_i];
        a_eigvec[1] += N_i * a_postprocessing_data[e_eigvec_2][dof_index_i];

        if(mat_type == 1 || mat_type == 2)  {
          r_eigpot_grad[0] += N_i * r_postprocessing_data[e_grad_eigpotential_1][dof_index_i];
          r_eigpot_grad[1] += N_i * r_postprocessing_data[e_grad_eigpotential_2][dof_index_i];

          a_eigpot_grad[0] += N_i * a_postprocessing_data[e_grad_eigpotential_1][dof_index_i];
          a_eigpot_grad[1] += N_i * a_postprocessing_data[e_grad_eigpotential_2][dof_index_i];

          r_eigpot += N_i * r_postprocessing_data[e_eigpotential][dof_index_i];

          a_eigpot += N_i * a_postprocessing_data[e_eigpotential][dof_index_i];
        }
      }

      // sensitivity for elastic material
      if(mat_type == 0) {
        r_tmp_eigval_density =
            -2 * (r_eigvec_grad * segment_normal) * (r_eigvec_grad * elasticity_tensor_elast) * segment_normal
            + r_eigvec_grad * elasticity_tensor_elast * r_eigvec_grad -
            _r_eigenvalue * density_elast * r_eigvec * r_eigvec;

        a_tmp_eigval_density =
            -2 * (a_eigvec_grad * segment_normal) * (a_eigvec_grad * elasticity_tensor_elast) * segment_normal
            + a_eigvec_grad * elasticity_tensor_elast * a_eigvec_grad -
            _a_eigenvalue * density_elast * a_eigvec * a_eigvec;
      }
        // sensitivity for piezoelectric material
      else if(mat_type != 0) {
        r_tmp_eigval_density =
            -2 * (
                (r_eigvec_grad * segment_normal) * (r_eigvec_grad * elasticity_tensor_piezo) * segment_normal
                + (r_eigvec_grad * segment_normal) * symmetrize(r_eigpot_grad * piezo_tensor) * segment_normal
                + (r_eigpot_grad * segment_normal) * symmetrize(segment_normal * piezo_tensor) * r_eigvec_grad
                - (r_eigpot_grad * segment_normal) * r_eigpot_grad * permittivity_tensor * segment_normal
            ) + (
                r_eigvec_grad * elasticity_tensor_piezo * r_eigvec_grad
                + 2 * symmetrize(r_eigpot_grad * piezo_tensor) * r_eigvec_grad
                - r_eigpot_grad * permittivity_tensor * r_eigpot_grad
                - _r_eigenvalue * density_piezo * r_eigvec * r_eigvec
            );

        a_tmp_eigval_density =
            -2 * (
                (a_eigvec_grad * segment_normal) * (a_eigvec_grad * elasticity_tensor_piezo) * segment_normal
                + (a_eigvec_grad * segment_normal) * symmetrize(a_eigpot_grad * piezo_tensor) * segment_normal
                + (a_eigpot_grad * segment_normal) * symmetrize(segment_normal * piezo_tensor) * a_eigvec_grad
                - (a_eigpot_grad * segment_normal) * a_eigpot_grad * permittivity_tensor * segment_normal
            ) + (
                a_eigvec_grad * elasticity_tensor_piezo * a_eigvec_grad
                + 2 * symmetrize(a_eigpot_grad * piezo_tensor) * a_eigvec_grad
                - a_eigpot_grad * permittivity_tensor * a_eigpot_grad
                - _a_eigenvalue * density_piezo * a_eigvec * a_eigvec
            );
      }
      eigval_density.push_back(_SensitivityDensity(a_tmp_eigval_density, r_tmp_eigval_density));
    }

    segment_jacobian = segment_p1.distance(segment_p2);
    segment_gauss_weight = .5;

    // integrate quadrature point contributions
    for (unsigned int q = 0; q < n_q_points; ++q) {
      q_point = q_points[q];
      N_anchor = 1 - (anchor.distance(q_point) / shape_cell_measure);
      base_cell_gradient_density += N_anchor * eigval_density[q] * segment_gauss_weight * segment_jacobian;
    }

  }

  template<>
  void PiezoEigenvalue<3>::IntegrateBaseCellShapeGradient(typename hp::DoFHandler<3>::active_cell_iterator &cell,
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
    double s, tmp_area, r_tmp_eigval_density, a_tmp_eigval_density, d_ext;
    double d00, d01, d11, d20, d21, denom;
    double u, v, w, N_anchor, N_i;
    unsigned int anchor_bary;
    unsigned int dof_index_i;
    std::vector<Point<3>> tmp_tria;
    std::vector<Point<3>> q_points, unit_q_points;
    std::vector<double> eigval_density;

    unsigned int dofs_per_cell;
    std::vector<unsigned int> local_dof_indices;
    unsigned int n_q_points = 3;
    double unit_tria_area = 0.5;
    double gauss_weight = 1.0 / 3.0;
    const double tol = 1.e-8;

    FESystem<3> _fe_scalar(FE_Q<3>(this->_data.poly_degree), 1);

    // Get the postprocessing data
    std::map<unsigned int, Vector<double>> r_postprocessing_data, a_postprocessing_data;

    unsigned int i_offset;

    for (unsigned int i = e_sym_grad_eigvec_11; i <= e_sym_grad_eigvec_33; ++i) {
      r_postprocessing_data[i] = _bvp.GetPostprocessingData(i);
      i_offset = i + e_post_offset;
      a_postprocessing_data[i] = _bvp.GetPostprocessingData(i_offset);
    }
    for (unsigned int i = e_eigvec_1; i <= e_eigvec_3; ++i) {
      r_postprocessing_data[i] = _bvp.GetPostprocessingData(i);
      i_offset = i + e_post_offset;
      a_postprocessing_data[i] = _bvp.GetPostprocessingData(i_offset);
    }
    for (unsigned int i = e_grad_eigpotential_1; i <= e_grad_eigpotential_3; ++i) {
      r_postprocessing_data[i] = _bvp.GetPostprocessingData(i);
      i_offset = i + e_post_offset;
      a_postprocessing_data[i] = _bvp.GetPostprocessingData(i_offset);
    }
    {
      unsigned int i = e_eigpotential;
      r_postprocessing_data[i] = _bvp.GetPostprocessingData(i);
      i_offset = i + e_post_offset;
      a_postprocessing_data[i] = _bvp.GetPostprocessingData(i_offset);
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

    MaterialLinElastic<3> mat_elast(this->_data);
    MaterialPiezo<3> mat_piezo(this->_data);

    unsigned int mat_type = _MaterialType(cell);

    // Data from BVP
    SymmetricTensor<2, 3> r_eigvec_grad, a_eigvec_grad;
    Tensor<1, 3> r_eigvec, a_eigvec;
    Tensor<1, 3> r_eigpot_grad, a_eigpot_grad;
    double r_eigpot, a_eigpot;
    SymmetricTensor<4, 3> elasticity_tensor_elast = mat_elast.GetElasticityTensorSym();
    SymmetricTensor<4, 3> elasticity_tensor_piezo = mat_piezo.GetElasticityTensor();
    Tensor<3, 3> piezo_tensor = mat_piezo.GetPiezoTensor();
    if (mat_type == 2) piezo_tensor *= -1;
    SymmetricTensor<2, 3> permittivity_tensor = mat_piezo.GetPermitivityTensorStressCharge();
    double density_elast = mat_elast.GetDensity();
    double density_piezo = mat_piezo.GetDensity();

    Tensor<1, 3> tria_normal;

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

      // Setup segment normal - orientation doesn't matter in this specific case
      // since we multiply with the normal twice and end up with a scalar value
      tria_normal = cross_product_3d(edge_a, edge_b);
      tria_normal /= tria_normal.norm();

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

      // determine eigval density at each quadrature point
      dofs_per_cell = cell->get_fe().dofs_per_cell;
      local_dof_indices.clear();
      local_dof_indices.resize(dofs_per_cell);
      cell->get_dof_indices(local_dof_indices);
      eigval_density.clear();
      for (unsigned int q = 0; q < n_q_points; ++q) {
        unit_q_point = unit_q_points[q];

        r_eigvec_grad = 0.;
        a_eigvec_grad = 0.;
        r_eigvec = 0.;
        a_eigvec = 0.;
        r_eigpot_grad = 0.;
        a_eigpot_grad = 0.;
        r_eigpot = 0.;
        a_eigpot = 0.;

        for (unsigned int i = 0; i < dofs_per_cell; ++i) {

          N_i = _fe_scalar.shape_value(i, unit_q_point);

          dof_index_i = local_dof_indices[i];

          r_eigvec_grad[0][0] += N_i * r_postprocessing_data[e_sym_grad_eigvec_11][dof_index_i];
          r_eigvec_grad[0][1] += N_i * r_postprocessing_data[e_sym_grad_eigvec_12][dof_index_i];
          r_eigvec_grad[1][1] += N_i * r_postprocessing_data[e_sym_grad_eigvec_22][dof_index_i];
          r_eigvec_grad[0][2] += N_i * r_postprocessing_data[e_sym_grad_eigvec_13][dof_index_i];
          r_eigvec_grad[1][2] += N_i * r_postprocessing_data[e_sym_grad_eigvec_23][dof_index_i];
          r_eigvec_grad[2][2] += N_i * r_postprocessing_data[e_sym_grad_eigvec_33][dof_index_i];

          a_eigvec_grad[0][0] += N_i * a_postprocessing_data[e_sym_grad_eigvec_11][dof_index_i];
          a_eigvec_grad[0][1] += N_i * a_postprocessing_data[e_sym_grad_eigvec_12][dof_index_i];
          a_eigvec_grad[1][1] += N_i * a_postprocessing_data[e_sym_grad_eigvec_22][dof_index_i];
          a_eigvec_grad[0][2] += N_i * a_postprocessing_data[e_sym_grad_eigvec_13][dof_index_i];
          a_eigvec_grad[1][2] += N_i * a_postprocessing_data[e_sym_grad_eigvec_23][dof_index_i];
          a_eigvec_grad[2][2] += N_i * a_postprocessing_data[e_sym_grad_eigvec_33][dof_index_i];

          r_eigvec[0] += N_i * r_postprocessing_data[e_eigvec_1][dof_index_i];
          r_eigvec[1] += N_i * r_postprocessing_data[e_eigvec_2][dof_index_i];
          r_eigvec[2] += N_i * r_postprocessing_data[e_eigvec_3][dof_index_i];

          a_eigvec[0] += N_i * a_postprocessing_data[e_eigvec_1][dof_index_i];
          a_eigvec[1] += N_i * a_postprocessing_data[e_eigvec_2][dof_index_i];
          a_eigvec[2] += N_i * a_postprocessing_data[e_eigvec_3][dof_index_i];

          if(mat_type == 1 || mat_type == 2)  {
            r_eigpot_grad[0] += N_i * r_postprocessing_data[e_grad_eigpotential_1][dof_index_i];
            r_eigpot_grad[1] += N_i * r_postprocessing_data[e_grad_eigpotential_2][dof_index_i];
            r_eigpot_grad[2] += N_i * r_postprocessing_data[e_grad_eigpotential_3][dof_index_i];

            a_eigpot_grad[0] += N_i * a_postprocessing_data[e_grad_eigpotential_1][dof_index_i];
            a_eigpot_grad[1] += N_i * a_postprocessing_data[e_grad_eigpotential_2][dof_index_i];
            a_eigpot_grad[2] += N_i * a_postprocessing_data[e_grad_eigpotential_3][dof_index_i];

            r_eigpot += N_i * r_postprocessing_data[e_eigpotential][dof_index_i];

            a_eigpot += N_i * a_postprocessing_data[e_eigpotential][dof_index_i];
          }
        }

        r_tmp_eigval_density = 0.0;
        a_tmp_eigval_density = 0.0;

        // sensitivity for elastic material
        if(mat_type == 0) {
          r_tmp_eigval_density =
              -2 * (r_eigvec_grad * tria_normal) * (r_eigvec_grad * elasticity_tensor_elast) * tria_normal
              + r_eigvec_grad * elasticity_tensor_elast * r_eigvec_grad -
              _r_eigenvalue * density_elast * r_eigvec * r_eigvec;

          a_tmp_eigval_density =
              -2 * (a_eigvec_grad * tria_normal) * (a_eigvec_grad * elasticity_tensor_elast) * tria_normal
              + a_eigvec_grad * elasticity_tensor_elast * a_eigvec_grad -
              _a_eigenvalue * density_elast * a_eigvec * a_eigvec;

        }
          // sensitivity for piezoelectric material
        else if(mat_type == 1 || mat_type == 2) {
          r_tmp_eigval_density =
              -2 * (
                  (r_eigvec_grad * tria_normal) * (r_eigvec_grad * elasticity_tensor_piezo) * tria_normal
                  + (r_eigvec_grad * tria_normal) * symmetrize(r_eigpot_grad * piezo_tensor) * tria_normal
                  + (r_eigpot_grad * tria_normal) * symmetrize(tria_normal * piezo_tensor) * r_eigvec_grad
                  - (r_eigpot_grad * tria_normal) * r_eigpot_grad * permittivity_tensor * tria_normal
              ) + (
                  r_eigvec_grad * elasticity_tensor_piezo * r_eigvec_grad
                  + 2 * symmetrize(r_eigpot_grad * piezo_tensor) * r_eigvec_grad
                  - r_eigpot_grad * permittivity_tensor * r_eigpot_grad
                  - _r_eigenvalue * density_piezo * r_eigvec * r_eigvec
              );

          a_tmp_eigval_density =
              -2 * (
                  (a_eigvec_grad * tria_normal) * (a_eigvec_grad * elasticity_tensor_piezo) * tria_normal
                  + (a_eigvec_grad * tria_normal) * symmetrize(a_eigpot_grad * piezo_tensor) * tria_normal
                  + (a_eigpot_grad * tria_normal) * symmetrize(tria_normal * piezo_tensor) * a_eigvec_grad
                  - (a_eigpot_grad * tria_normal) * a_eigpot_grad * permittivity_tensor * tria_normal
              ) + (
                  a_eigvec_grad * elasticity_tensor_piezo * a_eigvec_grad
                  + 2 * symmetrize(a_eigpot_grad * piezo_tensor) * a_eigvec_grad
                  - a_eigpot_grad * permittivity_tensor * a_eigpot_grad
                  - _a_eigenvalue * density_piezo * a_eigvec * a_eigvec
              );
        }
        eigval_density.push_back(_SensitivityDensity(a_tmp_eigval_density, r_tmp_eigval_density));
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
            N_anchor * eigval_density[q] * gauss_weight * unit_tria_area * 2.0 * tmp_area;
      }
    }
  }

  template<int dim>
  void PiezoEigenvalue<dim>::ParseCommonData() {
    _r_eigenvalue = this->_bvp._piezo_resonance_eigenvalues[0];
    _a_eigenvalue = this->_bvp._piezo_antiresonance_eigenvalues[0];
    Vector<double> r_temp(this->_bvp._piezo_resonance_eigenvectors[0]);
    Vector<double> a_temp(this->_bvp._piezo_antiresonance_eigenvectors[0]);
    _r_eigenvector.reinit(r_temp);
    _r_eigenvector = r_temp;
    _a_eigenvector.reinit(a_temp);
    _a_eigenvector = a_temp;
  }

  template<int dim>
  unsigned int PiezoEigenvalue<dim>::_MaterialType(typename hp::DoFHandler<dim>::active_cell_iterator &cell) {

    unsigned int comp = 0;
    if (this->_data.patch_normal == "y")
      comp = 1;
    else if (this->_data.patch_normal == "z")
      comp = 2;

    if (cell->center()[comp] < this->_data.patch_one_pos + 0.5 * this->_data.patch_thickness &&
        cell->center()[comp] > this->_data.patch_one_pos - 0.5 * this->_data.patch_thickness)
      return 1; // piezo layer one
    else if (cell->center()[comp] < this->_data.patch_two_pos + 0.5 * this->_data.patch_thickness &&
             cell->center()[comp] > this->_data.patch_two_pos - 0.5 * this->_data.patch_thickness)
      return 2; // piezo layer two
    else
      return 0; // elastic
  }

  template<int dim>
  double PiezoEigenvalue<dim>::_SensitivityDensity(double a_tmp_eigval_density, double r_tmp_eigval_density) {

    double target_eigval_density = 2 * (0.5*(_r_eigenvalue+_a_eigenvalue) - this->_data.target_eigenvalue)
                                   * (0.5*(a_tmp_eigval_density+r_tmp_eigval_density));

    double mean_freq_density = 0.5 * (a_tmp_eigval_density+r_tmp_eigval_density) * 0.5 / std::sqrt(0.5*(_r_eigenvalue+_a_eigenvalue)) / 6.28;

    if (this->_data.eigenvalue_response_type == "target")
      return target_eigval_density;
    else
      return mean_freq_density;
  }

} // End of StructuralOptimization namespace


template
class StructuralOptimization::PiezoEigenvalue<2>;

template
class StructuralOptimization::PiezoEigenvalue<3>;