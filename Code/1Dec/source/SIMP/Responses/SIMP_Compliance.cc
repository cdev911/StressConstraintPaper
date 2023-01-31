

#include <SIMP_Compliance.h>
#include <deal.II/lac/trilinos_sparse_matrix.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/numerics/vector_tools.h>
#include <deal.II/numerics/matrix_tools.h>

namespace StructuralOptimization {

  template<int dim>
  SIMP_Compliance<dim>::SIMP_Compliance(Parameter &par_, BVP_<dim> &bvp_)
      : SIMP_Responses_<dim>(par_, bvp_),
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
  SIMP_Compliance<dim>::~SIMP_Compliance() = default;

  template<int dim>
  double SIMP_Compliance<dim>::GetFunction() {

#ifdef STOP_USE_TRILINOS
    Vector<double> global_solution(this->_bvp._solution);
    Vector<double> global_external_force(this->_bvp._external_force);
    _function_value = global_solution * global_external_force;
#else
    _function_value = this->_bvp._solution * this->_bvp._external_force;
#endif

    return _function_value;
  }


  template<int dim>
  void SIMP_Compliance<dim>::ComputeCellDensityGradient(const typename DoFHandler<dim>::active_cell_iterator &cell,
                                                        double &cell_gradient_density) {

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

    cell_gradient_density = 0.;

    for (unsigned int q = 0; q < n_q_points; ++q) {

      if(this->_data.bvp_type == "elasticityLin") {
        SymmetricTensor<4, dim> elasticity_tensor = _l_mat->GetElasticityTensor();
        cell_gradient_density -= symmetrize(sol_grads_u[q]) * physical_density_der * elasticity_tensor * symmetrize(sol_grads_u[q]) * fe_values.JxW(q);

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
          cell_gradient_density -= symmetrize( (1. - heaviside_gamma) * sol_grads_u[q]) * physical_density_der * C_elasticity_tensor * symmetrize((1. - heaviside_gamma) * sol_grads_u[q]) * fe_values.JxW(q);


        cell_gradient_density -= green_langrange_strain * physical_density_der * L_elasticity_tensor *
                e_strain_operator * fe_values.JxW(q);

      } else {
        throw std::runtime_error ("SIMP Compliance not implemented for current BVP type");
      }
    }
  }
  
  template<int dim>
  void SIMP_Compliance<dim>::ComputeCellFractionGradient(const typename DoFHandler<dim>::active_cell_iterator &cell,
                                                        double &cell_gradient_fraction) {

    // Get local solution
    const unsigned int dofs_per_cell = cell->get_fe().dofs_per_cell;
    Vector<double> cell_solution(dofs_per_cell);

    std::vector<unsigned int> local_dof_indices;
    local_dof_indices.resize(cell->get_fe().dofs_per_cell);
    cell->get_dof_indices(local_dof_indices);

    cell->get_dof_values(this->_bvp._solution, cell_solution);

    // Get local stiffness sensitivity matrix
    FullMatrix<double> cell_SIMP_sens = this->_bvp.GetCellSIMPFracSensMatrix(cell->id());

    // Compute the sensitivity
    Vector<double> tmp(dofs_per_cell);
    cell_SIMP_sens.vmult(tmp, cell_solution);

    cell_gradient_fraction = -(cell_solution * tmp);
  }

}

template
class StructuralOptimization::SIMP_Compliance<2>;

template
class StructuralOptimization::SIMP_Compliance<3>;
