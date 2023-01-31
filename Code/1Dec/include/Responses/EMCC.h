#pragma once

// C++ headers

// Deal.II headers

// Project headers
#include <PiezoEigenvalue.h>

namespace StructuralOptimization {

  /**
   * The shape electromechanical coupling coefficient sensitivity is currently implemented for only for the lowest eigenvalue.
   *
   * The material derivative of the EMCC is given by:
   *
   * @tparam dim
   */
  template<int dim>
  class EMCC : public PiezoEigenvalue<dim> {
  public:
    /// Constructor
    EMCC(Parameter &, Mesh<dim> &, EddBVP_<dim> &);

    /// Destructor
    ~EMCC();

    /**
     * @return Returns the EMCC.
     */
    double GetFunction() override;

  protected:

    double _SensitivityDensity(double a_tmp_eigval_density, double r_tmp_eigval_density) override;

  };


  /**
   * Inverse of the electromechanical coupling coefficient. See EMCC.
   *
   * @tparam dim
   */
  template<int dim>
  class ShapeEMCCInverse : public PiezoEigenvalue<dim> {
  public:
    /// Constructor
    ShapeEMCCInverse(Parameter &, Mesh<dim> &, EddBVP_<dim> &);

    /// Destructor
    ~ShapeEMCCInverse();

    /**
     * @return Returns the EMCC.
     */
    double GetFunction() override;

  protected:

    double _SensitivityDensity(double a_tmp_eigval_density, double r_tmp_eigval_density) override;

  };

} // End of StructuralOptimization namespace
