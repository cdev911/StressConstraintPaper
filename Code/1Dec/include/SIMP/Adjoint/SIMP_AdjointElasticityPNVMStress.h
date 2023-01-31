#pragma once

// C++ headers
#include <iostream>

// Project headers
#include <Parameter.h>
#include <Mesh.h>
#include <Material.h>
#include <BVP_.h>
#include <ElasticityLin.h>
#include <SIMP_AdjointElasticityLin_.h>

namespace StructuralOptimization {
  /**
   * Class to solve adjoint problem for Max displacement response.
   * \f$ \mathbf{u} \cdot \mathbf{l} \f$
   * @tparam dim
   */
  template<int dim>
  class   SIMP_AdjointElasticityPNVMStress: public SIMP_AdjointElasticityLin_<dim> {
  public:
    /// Constructor
    SIMP_AdjointElasticityPNVMStress(Parameter &par_, BVP_<dim> &primary_bvp_);

    /// Destructor
    ~SIMP_AdjointElasticityPNVMStress();

    /**
     * Fucntion to assemble the #_adjoint_rhs.
     * where \f$ \mathbf{l} \f$ is a vector with entries = 1 where we want to maximize the displacement.
     * and 0 everywhere else.
     */
    virtual void _AssembleAdjointRhs() override;

    inline void SetHelpVariables(const double &sum_pvm, const double &volume, const double &normalization_factor){
      _volume = volume;
      _integral_p_norm_vm = sum_pvm;
      _normalization_factor = normalization_factor;
    }

  private:

    MPI_Comm &mpi_communicator;
    const unsigned int &n_mpi_processes;
    const unsigned int &this_mpi_process;
    ConditionalOStream &pcout;
    TimerOutput &compute_timer;

    Data &data;
    double _integral_p_norm_vm=0.0;
    double _volume=0.0;

    double _normalization_factor = 1.0;
  }; // end of class definition
} // end of StructuralOptimization namespace
