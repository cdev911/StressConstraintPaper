

#include <SIMP_PNVMStress.h>
#include <deal.II/lac/trilinos_sparse_matrix.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/numerics/vector_tools.h>
#include <deal.II/numerics/matrix_tools.h>

namespace StructuralOptimization {

  template<int dim>
  SIMP_PNVMStress<dim>::SIMP_PNVMStress(Parameter &par_, BVP_<dim> &bvp_)
      : SIMP_Responses_<dim>(par_, bvp_),
        mpi_communicator(par_.mpi_communicator),
        n_mpi_processes(par_.n_mpi_processes),
        this_mpi_process(par_.this_mpi_process),
        pcout(par_.pcout),
        compute_timer(par_.compute_timer),
        _mat(par_.data),
        _adjoint_pnvm(par_, bvp_) {}

  template<int dim>
  SIMP_PNVMStress<dim>::~SIMP_PNVMStress() = default;

  template<int dim>
  void SIMP_PNVMStress<dim>::_ComputeHelpVariablesGab(){

    FESystem<dim> fe(FE_Q<dim>(this->_data.poly_degree), dim);
    const FEValuesExtractors::Vector u_fe(0);
    QGauss<dim> quadrature_formula(this->_data.poly_degree+1);
    const unsigned int n_q_points = quadrature_formula.size();
    FEValues<dim> fe_values(fe, quadrature_formula,
                            update_values | update_gradients | update_quadrature_points | update_JxW_values );

    double local_sum_pvm = 0.0;
    double local_max_stress = 0.0;
    unsigned int local_sum_nq = 0;
    double local_vol = 0.0;
    for (auto &cell : this->_bvp._dof_handler.active_cell_iterators()){
      if (!cell->is_locally_owned())
        continue;

      double cell_density = this->_bvp.GetPseudoDensity(cell->id());
      fe_values.reinit(cell);
      std::vector<SymmetricTensor<2, dim>> solution_sym_grads_u(n_q_points);
      fe_values[u_fe].get_function_symmetric_gradients(this->_bvp._solution, solution_sym_grads_u);
      for (unsigned int q = 0; q < n_q_points; ++q) {
        double current_vm_stress = _mat.GetVonMisesStress(solution_sym_grads_u[q]);
        double stress_measure = std::pow(cell_density, this->_data.vm_penalty) * current_vm_stress / this->_data.vm_stress_allow;
        local_max_stress = (local_max_stress > stress_measure) ? local_max_stress : stress_measure;
        local_sum_pvm += std::pow(stress_measure, this->_data.vm_p_norm_par) * fe_values.JxW(q);
        local_vol += cell_density * fe_values.JxW(q);
        ++local_sum_nq;
      } // end of loop over quadrature points
    } // loop over cells

    _sum_pvm = Utilities::MPI::sum(local_sum_pvm, mpi_communicator);
    _max_stress = Utilities::MPI::max(local_max_stress, mpi_communicator);
    _n_gauss_points = Utilities::MPI::sum(local_sum_nq, mpi_communicator);
    _volume = Utilities::MPI::sum(local_vol, mpi_communicator);

  }

    template<int dim>
  void SIMP_PNVMStress<dim>::_ComputeHelpVariablesCdev(){

    FESystem<dim> fe(FE_Q<dim>(this->_data.poly_degree), dim);
    const FEValuesExtractors::Vector u_fe(0);
    QGauss<dim> quadrature_formula(this->_data.poly_degree+1);
    const unsigned int n_q_points = quadrature_formula.size();
    FEValues<dim> fe_values(fe, quadrature_formula,
                            update_values | update_gradients | update_quadrature_points | update_JxW_values );

    double local_integral_p_norm_vm = 0.0;
    double local_max_norm_vm_stress = 0.0;
    double local_volume = 0;
    for (auto &cell : this->_bvp._dof_handler.active_cell_iterators()){
      if (!cell->is_locally_owned())
        continue;

      double cell_density = this->_bvp.GetPseudoDensity(cell->id());
      fe_values.reinit(cell);
      std::vector<SymmetricTensor<2, dim>> solution_sym_grads_u(n_q_points);
      fe_values[u_fe].get_function_symmetric_gradients(this->_bvp._solution, solution_sym_grads_u);
      local_volume += (cell_density*cell->measure());
      for (unsigned int q = 0; q < n_q_points; ++q) {
        double current_vm_stress = std::pow(cell_density, this->_data.vm_penalty) * _mat.GetVonMisesStress(solution_sym_grads_u[q]);
        double norm_stress = current_vm_stress / this->_data.vm_stress_allow;
        local_max_norm_vm_stress = (local_max_norm_vm_stress > norm_stress) ? local_max_norm_vm_stress : norm_stress;
        local_integral_p_norm_vm += std::pow(norm_stress, this->_data.vm_p_norm_par)*fe_values.JxW(q);
      } // end of loop over quadrature points
    } // loop over cells

    _integral_p_norm_vm = Utilities::MPI::sum(local_integral_p_norm_vm, mpi_communicator);
    _max_norm_vm_stress = Utilities::MPI::max(local_max_norm_vm_stress, mpi_communicator);
    _volume = Utilities::MPI::sum(local_volume, mpi_communicator);

  }

  template<int dim>
  double SIMP_PNVMStress<dim>::_FunctionPMeanGab() {

    double normalization_factor;
    normalization_factor = _max_stress/_sum_pvm;

    double result = /*normalization_factor**/(std::pow(_sum_pvm/_volume, 1.0 / this->_data.vm_p_norm_par));// - 1.0;

    if(this->_data.verbose)
      pcout << "Max vm stress= " << _max_stress
            << " | Sum P-Norm vm stress= " << _sum_pvm
            << " | _n_gauss_points: " << _n_gauss_points
            << " | normalization_factor: " << normalization_factor
            << " | Function: " << result << std::endl;

    return result;
  }

    template<int dim>
  double SIMP_PNVMStress<dim>::_FunctionPMeanCdev() {

    double p_norm_mean = (std::pow(_integral_p_norm_vm / _volume, 1.0 / this->_data.vm_p_norm_par));

    if(_first_evaluation) {
      _normalization_factor = 1.0;
      _first_evaluation = false;
    }
    else
      _normalization_factor = (_previous_max_stress/_previous_function);

    _previous_function = p_norm_mean;
    _previous_max_stress = _max_norm_vm_stress;

    double result = p_norm_mean - 1.0;

    if(true || this->_data.verbose)
      pcout << "Inf Norm = " << _max_norm_vm_stress
            << " | P-Norm mean vm stress = " << p_norm_mean
            << " | Volume = " << _volume
            << " | Normalization = " << _normalization_factor
            << " | Function: " << result << std::endl;

    return result;

  }

    template<int dim>
  double SIMP_PNVMStress<dim>::GetFunction() {

  double result;
    if(true)
      result = _FunctionPMeanGab();
    else
      result = _FunctionPMeanCdev();

    return result;
  }


  template<int dim>
  void SIMP_PNVMStress<dim>::RunAdjointBVP() {

    if(true) {
      _ComputeHelpVariablesGab();
      _adjoint_pnvm.SetHelpVariables(_sum_pvm, _n_gauss_points, 1.0);
    }
    else {
      _ComputeHelpVariablesCdev();
      _adjoint_pnvm.SetHelpVariables(_integral_p_norm_vm, _volume, _normalization_factor);
    }
    
    _adjoint_pnvm.Run();
    PROJ_MPI_BARRIER
  }

  template<int dim>
  void SIMP_PNVMStress<dim>::GetAdjointOutputData(DataOutput<dim, DomainParallelTriaType<dim>, DoFHandler<dim>> &output){
    _adjoint_pnvm.GetOutputData(output, "adj_pnvm");

    unsigned int index_von_mises_s = e_von_mises_s;
    Vector<double> vm_stress = this->_bvp.GetPostprocessingData(index_von_mises_s);

    std::vector<std::string> vec_names(1, "adj_pnvm_vmStress");
    std::vector<DataComponentInterpretation::DataComponentInterpretation>
        vec_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);
    output.template PushDataName<Vector<double>>(vm_stress, vec_names,
                                                 vec_data_component_interpretation,
                                                 &this->_bvp._smoothing_dof_handler);

    PROJ_MPI_BARRIER
  }


  template<int dim>
  void
  SIMP_PNVMStress<dim>::ComputeCellDensityGradient(const typename DoFHandler<dim>::active_cell_iterator &cell,
                                                                double &cell_gradient_density) {

    double cell_density = this->_bvp.GetPseudoDensity(cell->id());
    SymmetricTensor<4, dim> elasticity_tensor_density_sens = _mat.GetSIMPSens(cell_density);

    const FEValuesExtractors::Vector u_fe(0);
    QGauss<dim> quadrature_formula( this->_data.poly_degree+1);
    const unsigned int n_q_points = quadrature_formula.size();
    FEValues<dim> fe_values(cell->get_fe(), quadrature_formula,
                            update_values | update_gradients | update_quadrature_points | update_JxW_values);
    fe_values.reinit(cell);
    std::vector<SymmetricTensor<2, dim>> sol_sym_grads_u(n_q_points);
    std::vector<SymmetricTensor<2, dim>> adj_sol_sym_grads_u(n_q_points);

    fe_values[u_fe].get_function_symmetric_gradients(this->_bvp._solution, sol_sym_grads_u);
    fe_values[u_fe].get_function_symmetric_gradients(_adjoint_pnvm._adjoint_solution, adj_sol_sym_grads_u);

    cell_gradient_density = 0.0;

    if(true){
      for (unsigned int q = 0; q < n_q_points; ++q) {
        double vm_stress = _mat.GetVonMisesStress(sol_sym_grads_u[q]);
        double stress_measure_q =
            std::pow(cell_density, this->_data.vm_penalty) * vm_stress / this->_data.vm_stress_allow;
        double c_p_1 = this->_data.vm_p_norm_par * std::pow(stress_measure_q, this->_data.vm_p_norm_par - 1);

        double vol_der_part = -1.0 / (_volume * _volume) * _sum_pvm * 1.0 * fe_values.JxW(q);

        double stress_der_part = c_p_1 / _volume * this->_data.vm_penalty * std::pow(cell_density, this->_data.vm_penalty - 1) /
                                this->_data.vm_stress_allow * vm_stress * fe_values.JxW(q);

        stress_der_part -= 1.0/_volume * contract3(adj_sol_sym_grads_u[q], elasticity_tensor_density_sens, sol_sym_grads_u[q]) * fe_values.JxW(q);

        cell_gradient_density += vol_der_part;
        cell_gradient_density += stress_der_part;
      }

      double common_factor = std::pow(_sum_pvm/_volume, (1.0/this->_data.vm_p_norm_par) - 1.0) / this->_data.vm_p_norm_par;
      cell_gradient_density *= common_factor;

    } else {
      double outer_contribution = _normalization_factor *
          std::pow(_integral_p_norm_vm / _volume, (1.0 / this->_data.vm_p_norm_par) - 1.0) / this->_data.vm_p_norm_par / _volume;
      for (unsigned int q = 0; q < n_q_points; ++q) {
        double vm_stress = _mat.GetVonMisesStress(sol_sym_grads_u[q]);
        double current_vm_stress = std::pow(cell_density, this->_data.vm_penalty) * vm_stress;
        double norm_stress = current_vm_stress / this->_data.vm_stress_allow;
        double JxW = fe_values.JxW(q);
        cell_gradient_density += (-1.0 * _integral_p_norm_vm / std::pow(_volume,2) * JxW * outer_contribution); // derivative of volume
        cell_gradient_density += (1.0 / _volume
            * this->_data.vm_p_norm_par * std::pow(norm_stress,this->_data.vm_p_norm_par - 1.0)
            * this->_data.vm_penalty * std::pow(cell_density, this->_data.vm_penalty - 1.0) * vm_stress / this->_data.vm_stress_allow
            * JxW
            * outer_contribution
        );

      } // end of loop over quadrature points

      for (unsigned int q = 0; q < n_q_points; ++q)
        cell_gradient_density += contract3(adj_sol_sym_grads_u[q], elasticity_tensor_density_sens, sol_sym_grads_u[q])*fe_values.JxW(q);

    }

  }

}

template
class StructuralOptimization::SIMP_PNVMStress<2>;

template
class StructuralOptimization::SIMP_PNVMStress<3>;
