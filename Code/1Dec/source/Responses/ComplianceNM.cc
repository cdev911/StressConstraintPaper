// C++ headers

// Deal.II headers

// Project headers
#include <ComplianceNM.h>

namespace StructuralOptimization {

  template<int dim>
  ComplianceNM<dim>::ComplianceNM(Parameter &par_, Mesh<dim> &mesh_, EddBVP_<dim> &bvp_)
      :
      Compliance<dim>(par_, mesh_, bvp_) {
  }

  template<int dim>
  ComplianceNM<dim>::~ComplianceNM() = default;

  template<int dim>
  double ComplianceNM<dim>::GetFunction() {

    _mpilocal_strain_energy = 0.0;
    _strain_energy = 0.0;

    unsigned int temp = e_strain_energy;
    Vector<double> base_strain_energy = this->_bvp.GetPostprocessingData(temp);

    unsigned int val_counter = 0.0;

    for (const auto &value : base_strain_energy) {
      if (value < 0.0)
        continue;
      _mpilocal_strain_energy += value;
      ++val_counter;
    }

    _mpilocal_strain_energy /= val_counter;

    MPI_Allreduce(&_mpilocal_strain_energy,
                  &_strain_energy,
                  1, MPI_DOUBLE, MPI_SUM, this->mpi_communicator);

    _strain_energy /= this->n_mpi_processes;

    this->_function_value = 2 * _strain_energy;

    return this->_function_value;
  }


} // End of StructuralOptimization namespace


template
class StructuralOptimization::ComplianceNM<2>;

template
class StructuralOptimization::ComplianceNM<3>;
