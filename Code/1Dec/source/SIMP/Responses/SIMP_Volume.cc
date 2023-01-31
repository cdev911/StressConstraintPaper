
#include <SIMP_Volume.h>

namespace StructuralOptimization {

  template<int dim>
  SIMP_Volume<dim>::SIMP_Volume(Parameter &par_, BVP_<dim> &bvp_)
      : SIMP_Responses_<dim>(par_, bvp_),
        mpi_communicator(par_.mpi_communicator),
        n_mpi_processes(par_.n_mpi_processes),
        this_mpi_process(par_.this_mpi_process),
        pcout(par_.pcout) {}

  template<int dim>
  SIMP_Volume<dim>::~SIMP_Volume() = default;


  template<int dim>
  double SIMP_Volume<dim>::GetFunction() {

    FESystem<dim> fe(FE_Q<dim>(this->_data.poly_degree), dim);

    this->_bvp._dof_handler.distribute_dofs(fe);

    double vol_per_proc = 0.0; //cdev
    for (const auto &cell : this->_bvp._dof_handler.active_cell_iterators()) {

      if (!cell->is_locally_owned())
        continue;

      if (!first_call)
        vol_per_proc += cell->measure() * this->_bvp.pseudo_densities[cell->id()];
      else
        vol_per_proc += cell->measure();

    }

    _function_value = Utilities::MPI::sum(vol_per_proc, mpi_communicator);

    first_call = false;

    return _function_value;
  }

  template<int dim>
  void SIMP_Volume<dim>::ComputeCellDensityGradient(const typename DoFHandler<dim>::active_cell_iterator &cell,
                                                    double &cell_gradient_density) {
    cell_gradient_density = cell->measure();
  }
  
  template<int dim>
  void SIMP_Volume<dim>::ComputeCellFractionGradient(const typename DoFHandler<dim>::active_cell_iterator &cell,
                                                    double &cell_gradient_fraction) {
    (void) cell;
    cell_gradient_fraction = 0.0;
  }

}

template
class StructuralOptimization::SIMP_Volume<2>;

template
class StructuralOptimization::SIMP_Volume<3>;
