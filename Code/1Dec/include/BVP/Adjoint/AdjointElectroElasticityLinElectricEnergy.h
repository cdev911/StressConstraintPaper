#pragma once

// C++ headers
#include <iostream>

// Project headers
#include <Parameter.h>
#include <Mesh.h>
#include <Material.h>
#include <EddBVP_.h>
#include <EddElectroElasticityLin.h>
#include <AdjointElectroElasticityLin_.h>

namespace StructuralOptimization {
  /**
   * Class to solve adjoint problem for Max displacement response.
   * \f$ \nabla \mathbf{u} : \mathbf{C} : \nabla \mathbf{u} \f$
   * @tparam dim
   */
  template<int dim>
  class AdjointElectroElasticityLinElectricEnergy : public AdjointElectroElasticityLin_<dim> {
  public:
    /// Constructor
    AdjointElectroElasticityLinElectricEnergy(Parameter &par_, EddBVP_<dim> &primary_bvp_);

    /// Destructor
    ~AdjointElectroElasticityLinElectricEnergy();

    /**
     * Fucntion to assemble the #_adjoint_rhs.
     * where \f$ \mathbf{l} \f$ is a vector with entries = 1 where we want to maximize the displacement.
     * and 0 everywhere else.
     */
    virtual void _AssembleAdjointRhs() override;

  private:

    MPI_Comm &mpi_communicator;
    const unsigned int &n_mpi_processes;
    const unsigned int &this_mpi_process;
    ConditionalOStream &pcout;
    TimerOutput &compute_timer;

    Data &data;


  }; // end of AdjointElectroElasticityLinElectricEnergy class definition
} // end of StructuralOptimization namespace
