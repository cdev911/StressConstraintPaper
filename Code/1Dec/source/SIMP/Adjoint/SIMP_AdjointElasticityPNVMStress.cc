// C++ headers

// Project headers
#include <SIMP_AdjointElasticityPNVMStress.h>


namespace StructuralOptimization {

  template<int dim>
  SIMP_AdjointElasticityPNVMStress<dim>::SIMP_AdjointElasticityPNVMStress(Parameter &par_,
                                                                                          BVP_<dim> &primary_bvp_)
      :SIMP_AdjointElasticityLin_<dim>(par_, primary_bvp_),
       mpi_communicator(par_.mpi_communicator),
       n_mpi_processes(par_.n_mpi_processes),
       this_mpi_process(par_.this_mpi_process),
       pcout(par_.pcout),
       compute_timer(par_.compute_timer),
       data(par_.data)
       {

       }

  template<int dim>
  SIMP_AdjointElasticityPNVMStress<dim>::~SIMP_AdjointElasticityPNVMStress() {}


  template<int dim>
  void SIMP_AdjointElasticityPNVMStress<dim>::_AssembleAdjointRhs()  {
    TimerOutput::Scope t(this->compute_timer,
                         "SIMP_AdjointElasticityPNVMStress<dim>::_AssembleAdjointRhs");

    this->_adjoint_rhs = 0.0;

    const QGauss<dim> quadrature_formula( this->data.poly_degree+1);
    FEValues<dim> fe_values(this->_fe, quadrature_formula,
                            update_values | update_gradients | update_quadrature_points | update_JxW_values);

    const FEValuesExtractors::Vector u_fe(0);

    const unsigned int dofs_per_cell = this->_fe.dofs_per_cell;
    const unsigned int n_q_points = quadrature_formula.size();

    Vector<double> cell_rhs(dofs_per_cell);
    std::vector<types::global_dof_index> local_dof_indices(dofs_per_cell);

    SymmetricTensor<4, dim> elasticity_tensor, elasticity_tensor_density_sens;
    elasticity_tensor = this->l_mat.GetElasticityTensor();

    //actual run to assemble rhs vector
    for (const auto &cell : this->primary_bvp._dof_handler.active_cell_iterators()) {
      // if cell belong to some other domain, do nothing
      if (!cell->is_locally_owned())
        continue;

      double cell_density = this->primary_bvp.GetPseudoDensity(cell->id());

      fe_values.reinit(cell);
      elasticity_tensor_density_sens = this->l_mat.GetSIMPSens(cell_density);

      //Vector to store the gradients of the solution at
      //n_q_points quadrature points
      std::vector<SymmetricTensor<2, dim> > solution_sym_grads_u(fe_values.n_quadrature_points);
      fe_values[u_fe].get_function_symmetric_gradients(this->primary_bvp._solution, solution_sym_grads_u);

//      double cell_volume = cell->measure();
      cell_rhs = 0;
      for (unsigned int q = 0; q < n_q_points; ++q) {
        SymmetricTensor<2, dim> sym_grad_U = solution_sym_grads_u[q];
        SymmetricTensor<2, dim> stress = this->l_mat.GetCauchyStress(sym_grad_U);
        double vm_stress = this->l_mat.GetVonMisesStress(sym_grad_U);
        if(true){
          double stress_measure_q = std::pow(cell_density, data.vm_penalty) * vm_stress / data.vm_stress_allow;
          double c_p_1 = data.vm_p_norm_par * std::pow(stress_measure_q, data.vm_p_norm_par-1);
          double common_factor = std::pow(cell_density, data.vm_penalty) / data.vm_stress_allow * 0.5 / vm_stress;

          for (unsigned int i = 0; i < dofs_per_cell; ++i) {
            SymmetricTensor<2, dim> Grad_N_i = fe_values[u_fe].symmetric_gradient(i, q);

            cell_rhs(i) += c_p_1 * common_factor
                * (-1.0*stress*StandardTensors<dim>::I)
                * contract3(Grad_N_i, elasticity_tensor, StandardTensors<dim>::I) * fe_values.JxW(q);

            cell_rhs(i) += c_p_1 * common_factor * 3.0 * Grad_N_i * elasticity_tensor * stress * fe_values.JxW(q);
          } // end of loop over i
        } else {
          double current_vm_stress = std::pow(cell_density, this->data.vm_penalty) * vm_stress;
          double norm_stress = current_vm_stress / this->data.vm_stress_allow;
          const double q_contribution = data.vm_p_norm_par * ( std::pow(norm_stress , data.vm_p_norm_par - 1.0)
                                      * std::pow(cell_density, data.vm_penalty) / data.vm_stress_allow * 0.5 / vm_stress)
                                      * fe_values.JxW(q);
          for (unsigned int i = 0; i < dofs_per_cell; ++i) {
            SymmetricTensor<2, dim> Grad_N_i = fe_values[u_fe].symmetric_gradient(i, q);
            cell_rhs(i)+= (
                              (-1.0*stress*StandardTensors<dim>::I)*
                              (
                                  contract3(Grad_N_i, elasticity_tensor, StandardTensors<dim>::I)
                              )
                              * q_contribution
                          ) ;

            cell_rhs(i) += (3.0 * contract3(Grad_N_i, elasticity_tensor, stress))*q_contribution;

          } // end of loop over i
        }
      } // end of loop over q points

      cell->get_dof_indices(local_dof_indices);

      // we need to change this in order to allow for inhomogeneous dirichlet bc
      this->primary_bvp._constraints.distribute_local_to_global(cell_rhs,
                                                    local_dof_indices,
                                                    this->_adjoint_rhs);
    }

    this->_adjoint_rhs.compress(VectorOperation::add);

    if(true){}
    else{
      this->_adjoint_rhs *= _normalization_factor*(-1.0 / data.vm_p_norm_par * std::pow(_integral_p_norm_vm / _volume, (1.0 / data.vm_p_norm_par) - 1.0) / _volume);
    }
  }

} // end of StructuralOptimization namespace


template
class StructuralOptimization::SIMP_AdjointElasticityPNVMStress<2>;

template
class StructuralOptimization::SIMP_AdjointElasticityPNVMStress<3>;
