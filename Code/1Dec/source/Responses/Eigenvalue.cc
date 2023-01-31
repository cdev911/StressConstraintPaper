// C++ headers

// Deal.II headers

// Project headers
#include <Eigenvalue.h>

namespace StructuralOptimization {

  template<int dim>
  Eigenvalue<dim>::Eigenvalue(Parameter &par_, Mesh<dim> &mesh_, EddBVP_<dim> &bvp_)
      :
      Response_<dim>(par_, mesh_, bvp_),
      mpi_communicator(par_.mpi_communicator),
      n_mpi_processes(par_.n_mpi_processes),
      this_mpi_process(par_.this_mpi_process),
      pcout(par_.pcout),
      compute_timer(par_.compute_timer) {

  }


  template<int dim>
  Eigenvalue<dim>::~Eigenvalue() = default;


  template<int dim>
  double Eigenvalue<dim>::GetFunction() {

    double eigval_obj = 0.0;

    if (this->_data.eigenvalue_response_type == "plain")
      eigval_obj = this->_bvp._eigenvalues[0];
    else if (this->_data.eigenvalue_response_type == "target")
      eigval_obj = (this->_bvp._eigenvalues[0] - this->_data.target_eigenvalue)
                   * (this->_bvp._eigenvalues[0] - this->_data.target_eigenvalue);
    else
      std::cerr << "Wrong eigenvalue response type." << std::endl;

    return eigval_obj;
  }

  template<>
  void Eigenvalue<2>::IntegrateBaseCellShapeGradient(typename hp::DoFHandler<2>::active_cell_iterator &cell,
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

    double tmp_eigval_density;
    std::vector<double> eigval_density;
    std::vector<unsigned int> local_dof_indices;

    double frac, d_ext, N_anchor, N_i;
    double segment_jacobian, segment_gauss_weight;

    const unsigned int n_q_points = 2;
    const double frac_1 = 0.2113249;
    const double frac_2 = 0.7886751;

    FESystem<2> _fe_smoothing(FE_Q<2>(this->_data.poly_degree), 1);

    // Get the stress and strain vectors from the BVP, use enum
    std::map<unsigned int, Vector<double>> postprocessing_data;
    for (unsigned int i = e_sym_grad_u_11; i <= e_sym_grad_u_22; ++i)
      postprocessing_data[i] = _bvp.GetPostprocessingData(i);
    for (unsigned int i = e_eigvec_1; i <= e_eigvec_2; ++i)
      postprocessing_data[i] = _bvp.GetPostprocessingData(i);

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

    MaterialLinElastic<2> mat(this->_data);

    // Data from BVP
    SymmetricTensor<2, 2> phi_grad;
    Tensor<1, 2> phi;
    Tensor<1, 2> segment_normal;
    SymmetricTensor<4, 2> elasticity_tensor = mat.GetElasticityTensorSym();
    double density = mat.GetDensity();

    // Setup segment normal - orientation doesn't matter in this specific case
    // since we multiply with the normal twice and end up with a scalar value
    segment_normal[0] = segment_p2[1] - segment_p1[1];
    segment_normal[1] = segment_p1[0] - segment_p2[0];
    segment_normal /= segment_normal.norm();

    for (unsigned int q = 0; q < n_q_points; ++q) {
      unit_q_point = unit_q_points[q];

      phi = 0;
      phi_grad = 0;

      for (unsigned int i = 0; i < dofs_per_cell; ++i) {

        dof_index_i = local_dof_indices[i];
        N_i = _fe_smoothing.shape_value(i, unit_q_point);

        {
          phi_grad[0][0] += N_i * postprocessing_data[e_sym_grad_u_11][dof_index_i];
          phi_grad[0][1] += N_i * postprocessing_data[e_sym_grad_u_12][dof_index_i];
          phi_grad[1][1] += N_i * postprocessing_data[e_sym_grad_u_22][dof_index_i];
          phi[0] += N_i * postprocessing_data[e_eigvec_1][dof_index_i];
          phi[1] += N_i * postprocessing_data[e_eigvec_2][dof_index_i];
        }
      }

      // Plain eigenvalue sensitivity
      tmp_eigval_density = -2 * (phi_grad * segment_normal) * (phi_grad * elasticity_tensor) * segment_normal
                           + phi_grad * elasticity_tensor * phi_grad - _eigenvalue * density * phi * phi;

      // If the eigenvalue response type is a target eigenvalue, add its contribution
      if (this->_data.eigenvalue_response_type == "target")
        tmp_eigval_density *= 2 * (_eigenvalue - this->_data.target_eigenvalue);

      eigval_density.push_back(tmp_eigval_density);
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
  void Eigenvalue<3>::IntegrateBaseCellShapeGradient(typename hp::DoFHandler<3>::active_cell_iterator &cell,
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
    double s, tmp_area, tmp_eigval_density, d_ext;
    double d00, d01, d11, d20, d21, denom;
    double u, v, w, N_anchor, N_i;
    unsigned int anchor_bary;
    unsigned int dof_index;
    std::vector<Point<3>> tmp_tria;
    std::vector<Point<3>> q_points, unit_q_points;
    std::vector<double> eigval_density;

    unsigned int dofs_per_cell;
    std::vector<unsigned int> local_dof_indices;
    unsigned int n_q_points = 3;
    double unit_tria_area = 0.5;
    double gauss_weight = 1.0 / 3.0;
    const double tol = 1.e-8;

    FESystem<3> _fe_smoothing(FE_Q<3>(this->_data.poly_degree), 1);

    // Get the stress and strain vectors from the BVP, use enum
    std::map<unsigned int, Vector<double>> postprocessing_data;
    for (unsigned int i = e_sym_grad_u_11; i <= e_sym_grad_u_33; ++i)
      postprocessing_data[i] = _bvp.GetPostprocessingData(i);
    for (unsigned int i = e_eigvec_1; i <= e_eigvec_3; ++i)
      postprocessing_data[i] = _bvp.GetPostprocessingData(i);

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

    MaterialLinElastic<3> mat(this->_data);
    // Data from BVP
    SymmetricTensor<2, 3> phi_grad;
    Tensor<1, 3> phi;
    Tensor<1, 3> tria_normal;
    SymmetricTensor<4, 3> elasticity_tensor = mat.GetElasticityTensorSym();
    double density = mat.GetDensity();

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

        phi = 0;
        phi_grad = 0;

        for (unsigned int i = 0; i < dofs_per_cell; ++i) {
          dof_index = local_dof_indices[i];
          N_i = _fe_smoothing.shape_value(i, unit_q_point);
          {
            phi_grad[0][0] += N_i * postprocessing_data[e_sym_grad_u_11][dof_index];
            phi_grad[0][1] += N_i * postprocessing_data[e_sym_grad_u_12][dof_index];
            phi_grad[1][1] += N_i * postprocessing_data[e_sym_grad_u_22][dof_index];
            phi_grad[0][2] += N_i * postprocessing_data[e_sym_grad_u_13][dof_index];
            phi_grad[1][2] += N_i * postprocessing_data[e_sym_grad_u_23][dof_index];
            phi_grad[2][2] += N_i * postprocessing_data[e_sym_grad_u_33][dof_index];
            phi[0] += N_i * postprocessing_data[e_eigvec_1][dof_index];
            phi[1] += N_i * postprocessing_data[e_eigvec_2][dof_index];
            phi[1] += N_i * postprocessing_data[e_eigvec_3][dof_index];
          }
        }

        // Plain eigenvalue sensitivity
        tmp_eigval_density = -2 * (phi_grad * tria_normal) * (phi_grad * elasticity_tensor) * tria_normal
                             + phi_grad * elasticity_tensor * phi_grad - _eigenvalue * density * phi * phi;

        // If the eigenvalue response type is a target eigenvalue, add its contribution
        if (this->_data.eigenvalue_response_type == "target")
          tmp_eigval_density *= 2 * (_eigenvalue - this->_data.target_eigenvalue);

        eigval_density.push_back(tmp_eigval_density);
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
  void Eigenvalue<dim>::ParseCommonData() {
    _eigenvalue = this->_bvp._eigenvalues[0];
    Vector<double> temp(this->_bvp._eigenvectors[0]);
    _eigenvector.reinit(temp);
    _eigenvector = temp;
  }


} // End of StructuralOptimization namespace


template
class StructuralOptimization::Eigenvalue<2>;

template
class StructuralOptimization::Eigenvalue<3>;