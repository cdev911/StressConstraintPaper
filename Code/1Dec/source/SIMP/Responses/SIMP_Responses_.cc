#include <SIMP_Responses_.h>

namespace StructuralOptimization {

  template<int dim>
  SIMP_Responses_<dim>::SIMP_Responses_(Parameter &par_, BVP_<dim> &bvp_)
      : _data(par_.data),
        _bvp(bvp_) {
    //COUT_DEBUG << "SIMP_Responses_ constructor" << std::endl;

  }
}

template
class StructuralOptimization::SIMP_Responses_<2>;

template
class StructuralOptimization::SIMP_Responses_<3>;
