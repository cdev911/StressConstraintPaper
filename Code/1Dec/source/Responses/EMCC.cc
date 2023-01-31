// C++ headers

// Deal.II headers

// Project headers
#include <EMCC.h>

namespace StructuralOptimization {

  template<int dim>
  EMCC<dim>::EMCC(Parameter &par_, Mesh<dim> &mesh_, EddBVP_<dim> &bvp_)
      :
      PiezoEigenvalue<dim>(par_, mesh_, bvp_) { }

  template<int dim>
  EMCC<dim>::~EMCC() = default;

  template<int dim>
  double EMCC<dim>::GetFunction() {

    double r_eigval = this->_bvp._piezo_resonance_eigenvalues[0];
    double a_eigval = this->_bvp._piezo_antiresonance_eigenvalues[0];

    double emcc = (a_eigval - r_eigval) / r_eigval;

    return emcc;
  }

  template<int dim>
  double EMCC<dim>::_SensitivityDensity(double a_tmp_eigval_density, double r_tmp_eigval_density) {

    double emcc_grad_density = a_tmp_eigval_density/this->_r_eigenvalue
                                       - (r_tmp_eigval_density * this->_a_eigenvalue / (this->_r_eigenvalue * this->_r_eigenvalue));

    return emcc_grad_density;
  }


  template<int dim>
  ShapeEMCCInverse<dim>::ShapeEMCCInverse(Parameter &par_, Mesh<dim> &mesh_, EddBVP_<dim> &bvp_)
      :
      PiezoEigenvalue<dim>(par_, mesh_, bvp_) { }

  template<int dim>
  ShapeEMCCInverse<dim>::~ShapeEMCCInverse() = default;

  template<int dim>
  double ShapeEMCCInverse<dim>::GetFunction() {

    double r_eigval = this->_bvp._piezo_resonance_eigenvalues[0];
    double a_eigval = this->_bvp._piezo_antiresonance_eigenvalues[0];

    double emcc = (a_eigval - r_eigval) / r_eigval;

    return 1.0 / emcc;
  }

  template<int dim>
  double ShapeEMCCInverse<dim>::_SensitivityDensity(double a_tmp_eigval_density, double r_tmp_eigval_density) {

    double emcc_grad_density = a_tmp_eigval_density/this->_r_eigenvalue
                               - (r_tmp_eigval_density * this->_a_eigenvalue / (this->_r_eigenvalue * this->_r_eigenvalue));

    double emcc = (this->_a_eigenvalue - this->_r_eigenvalue) / this->_r_eigenvalue;

    double emcc_grad_inv_density = - emcc_grad_density / (emcc * emcc);

    return emcc_grad_inv_density;
  }



} // End of StructuralOptimization namespace


template
class StructuralOptimization::EMCC<2>;

template
class StructuralOptimization::EMCC<3>;

template
class StructuralOptimization::ShapeEMCCInverse<2>;

template
class StructuralOptimization::ShapeEMCCInverse<3>;