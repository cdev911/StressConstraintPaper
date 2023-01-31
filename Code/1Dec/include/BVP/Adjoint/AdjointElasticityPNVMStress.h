#pragma once

// C++ headers
#include <iostream>

// Project headers
#include <Parameter.h>
#include <Mesh.h>
#include <Material.h>
#include <EddBVP_.h>
#include <EddElasticityLin.h>
#include <AdjointElasticityLin_.h>

namespace StructuralOptimization {
  /**
   * Class to solve adjoint problem for Max displacement response.
   * \f$  \f$
   * @tparam dim
   */
  template<int dim>
  class AdjointElasticityPNVMStress : public AdjointElasticityLin_<dim> {
  public:
    /// Constructor
    AdjointElasticityPNVMStress(Parameter &par_, EddBVP_<dim> &primary_bvp_);

    /// Destructor
    ~AdjointElasticityPNVMStress();

    /**
     * Fucntion to assemble the #_adjoint_rhs.
     * \f$ \f$ 
     */
    virtual void _AssembleAdjointRhs() override;

    inline void SetHelpVariables(const double &stress_sum, const double &volume){
      _integral_p_norm_vm = stress_sum;
      _volume = volume;
    }

    inline void SetStressCenterRegion(const Point<dim> &stress_center, const double &radius){
      _stress_center = stress_center;
      _stress_radius_region = radius;
    }

  private:

    MPI_Comm &mpi_communicator;
    const unsigned int &n_mpi_processes;
    const unsigned int &this_mpi_process;
    ConditionalOStream &pcout;
    TimerOutput &compute_timer;

    Data &data;

    double _integral_p_norm_vm = 0.0;
    double _normalization_parameter = 0.0;
    double _volume = 0.0;

    Point<dim> _stress_center;
    double _stress_radius_region;

  }; // end of AdjointElasticityPNVMStress class definition
} // end of StructuralOptimization namespace
