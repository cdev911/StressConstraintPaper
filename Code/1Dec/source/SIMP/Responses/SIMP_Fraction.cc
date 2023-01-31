
#include <SIMP_Fraction.h>

namespace StructuralOptimization {

  template<int dim>
  SIMP_Fraction<dim>::SIMP_Fraction(Parameter &par_, BVP_<dim> &bvp_, bool is_converse)
      : SIMP_Responses_<dim>(par_, bvp_),
        mpi_communicator(par_.mpi_communicator),
        n_mpi_processes(par_.n_mpi_processes),
        this_mpi_process(par_.this_mpi_process),
        pcout(par_.pcout),
        converse_response(is_converse){}

  template<int dim>
  SIMP_Fraction<dim>::~SIMP_Fraction() = default;


  template<int dim>
  double SIMP_Fraction<dim>::GetFunction() {

    FESystem<dim> fe(FE_Q<dim>(this->_data.poly_degree), dim);

    this->_bvp._dof_handler.distribute_dofs(fe);

    unsigned int cell_idx = 0;
    double vol_per_proc = 0.0; //cdev
    for (const auto &cell : this->_bvp._dof_handler.active_cell_iterators()) {

      if (cell->subdomain_id() != this->this_mpi_process) {
        ++cell_idx;
        continue;
      }

      if (!first_call)
        if(converse_response)
          vol_per_proc += cell->measure() *
              this->_bvp.pseudo_densities[cell->id()] *
              (1.0-this->_bvp.pseudo_fractions[cell->id()]);
        else
          vol_per_proc += cell->measure() * this->_bvp.pseudo_densities[cell->id()] * this->_bvp.pseudo_fractions[cell->id()];
      else
        vol_per_proc += cell->measure();

      ++cell_idx;
    }

    _function_value = Utilities::MPI::sum(vol_per_proc, mpi_communicator);

    first_call = false;

    return _function_value;
  }

  template<int dim>
  void SIMP_Fraction<dim>::ComputeCellDensityGradient(const typename DoFHandler<dim>::active_cell_iterator &cell,
                                                    double &cell_gradient_density) {
    if(converse_response)
      cell_gradient_density = (1.0-this->_bvp.GetPseudoFraction(cell->id())) * cell->measure();
    else
      cell_gradient_density = this->_bvp.GetPseudoFraction(cell->id()) * cell->measure();
  }
  
  template<int dim>
  void SIMP_Fraction<dim>::ComputeCellFractionGradient(const typename DoFHandler<dim>::active_cell_iterator &cell,
                                                    double &cell_gradient_fraction) {
    if(converse_response)
      cell_gradient_fraction = -this->_bvp.GetPseudoDensity(cell->id()) * cell->measure();
    else
      cell_gradient_fraction = this->_bvp.GetPseudoDensity(cell->id()) * cell->measure();
  }

}

template
class StructuralOptimization::SIMP_Fraction<2>;

template
class StructuralOptimization::SIMP_Fraction<3>;
