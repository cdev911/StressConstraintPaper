#pragma once

// C++ headers

// Deal.II headers

// Project headers
#include <Compliance.h>

namespace StructuralOptimization {

  /**
   * Compliance response adapted for NormalModes BVP. Physically, compliance of the NormalModes does
   * not have any meaning.
   * This class was implemented in order to perform some checks during implementation of the eigenvalue optimization.
   *
   * @see Compliance
   *
   * @tparam dim
   */
  template<int dim>
  class ComplianceNM : public Compliance<dim> {
  public:
    ComplianceNM(Parameter &, Mesh<dim> &, EddBVP_<dim> &);

    ~ComplianceNM();

    /**
     * The compliance for the normal modes BVP is computed as half of the "strain energy". Whereby the "strain energy"
     * is computed using symmetric gradient of the mass-orthonormalized first eigenvector and the corresponding Cauchy stress.
     *
     * @return
     */
    double GetFunction() override;

  protected:

    double _mpilocal_strain_energy = 0.0;
    double _strain_energy = 0.0;
  };

} // End of StructuralOptimization namespace
