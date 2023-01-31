// C++ headers

// Deal.II headers

// Project headers
#include <Material.h>

namespace StructuralOptimization {
  /* **************************************************************************** */
  // Non linear material
  /* **************************************************************************** */
  template<int dim>
  NonLinElasticMaterial<dim>::NonLinElasticMaterial(Data &data_)
      :_mu(data_.mat_elastic_isotropic.mu), _lambda(data_.mat_elastic_isotropic.lambda),
       _density(data_.mat_elastic_isotropic.density), _penalty(data_.initial_penalty) {}


  template<int dim>
  double NonLinElasticMaterial<dim>::GetDeterminantDefoGrad(const Tensor<2, dim> &F) const {
    double det_F = determinant(F);
    return det_F;
  }

  template<int dim>
  SymmetricTensor<2, dim> NonLinElasticMaterial<dim>::GetRightCauchyGreenStrain(const Tensor<2, dim> &F) const {
    return Physics::Elasticity::Kinematics::C(F);
  }

  template<int dim>
  SymmetricTensor<2, dim> NonLinElasticMaterial<dim>::GetGreenLagrangeStrain(const Tensor<2, dim> &F) const {
    return Physics::Elasticity::Kinematics::E(F);
  }

  template<int dim>
  SymmetricTensor<2, dim> NonLinElasticMaterial<dim>::GetLeftCauchyGreenStrain(const Tensor<2, dim> &F) const {
    return Physics::Elasticity::Kinematics::b(F);
  }

  template<int dim>
  SymmetricTensor<2, dim> NonLinElasticMaterial<dim>::GetEulerAlmansiStrain(const Tensor<2, dim> &F) const {
    return Physics::Elasticity::Kinematics::e(F);
  }

  template<int dim>
  double NonLinElasticMaterial<dim>::GetVonMisesStress(const Tensor<2, dim> &F) const {
    SymmetricTensor<2,dim> stress = GetCauchyStress(F);
    double vm_stress = std::sqrt( std::pow(first_invariant(stress),2) - 3 * second_invariant(stress) );
    return vm_stress;
  }

  template<int dim>
  double NonLinElasticMaterial<dim>::GetComplianceSens(const Tensor<2, dim> &F) const {
    SymmetricTensor<2,dim> stress = GetSecondPiolaStress(F);
    SymmetricTensor<2,dim> strain = GetGreenLagrangeStrain(F);
    double sens = 0.5 * stress * strain;
    return sens;

  }


  // Compressible NeoHooke material

  template<int dim>
  MaterialNeoHookeCompressible<dim>::MaterialNeoHookeCompressible(Data &data_)
      : NonLinElasticMaterial<dim>(data_) {}

  template<int dim>
  double MaterialNeoHookeCompressible<dim>::GetStrainEnergyDensity(const Tensor<2, dim> &F) const {
    double W = 0;

    SymmetricTensor<2, dim> right_cauchy_green = this->GetRightCauchyGreenStrain(F);
    double firstInvariant = trace(right_cauchy_green);
    double J = determinant(right_cauchy_green);

    W = this->_mu * 0.5 * (firstInvariant - 3)
        - this->_mu * std::log(J)
        + this->_lambda * 0.5 * std::pow(std::log(J), 2);
    return W;
  }

  template<int dim>
  SymmetricTensor<4, dim> MaterialNeoHookeCompressible<dim>::GetLagrangianElasticityTensor(
      const Tensor<2, dim> &F, double pseudo_density, double penalty) const {
    SymmetricTensor<4, dim> spatial_elasticity = GetSpatialElasticityTensor(F);
    SymmetricTensor<4, dim> lagrangian_elasticity = Physics::Transformations::Piola::pull_back(spatial_elasticity, F);

    if(pseudo_density < 0.0 || penalty < 0.0)
      return lagrangian_elasticity;

    lagrangian_elasticity = GetPhysicalDensity(pseudo_density, penalty) * lagrangian_elasticity;
    return lagrangian_elasticity;
  }

  template<int dim>
  SymmetricTensor<4, dim> MaterialNeoHookeCompressible<dim>::GetSpatialElasticityTensor(
      const Tensor<2, dim> &F, double pseudo_density, double penalty) const {
    SymmetricTensor<4, dim> spatial_elasticity;
    double J = this->GetDeterminantDefoGrad(F);
    spatial_elasticity = ((this->_lambda / J) * StandardTensors<dim>::IxI())
                         + 2 * ((this->_mu - this->_lambda * std::log(J)) / J) * StandardTensors<dim>::II();

    if(pseudo_density < 0.0 || penalty < 0.0)
      return spatial_elasticity;

    spatial_elasticity = GetPhysicalDensity(pseudo_density, penalty) * spatial_elasticity;
    return spatial_elasticity;
  }

  template<int dim>
  Tensor<2, dim> MaterialNeoHookeCompressible<dim>::GetPiolaStress(const Tensor<2, dim> &F, double pseudo_density, double penalty) const {
    Tensor<2, dim> piola_stress;
    SymmetricTensor<2, dim> sec_piola_stress;
    if (pseudo_density > 0.0 && penalty > 0.0)
      sec_piola_stress = GetSecondPiolaStress(F, pseudo_density, penalty);
    else
      sec_piola_stress = GetSecondPiolaStress(F);
    piola_stress = F * sec_piola_stress;
    return piola_stress;
  }

  template<int dim>
  SymmetricTensor<2, dim> MaterialNeoHookeCompressible<dim>::GetSecondPiolaStress(const Tensor<2, dim> &F, double pseudo_density, double penalty) const {
    SymmetricTensor<2, dim> sec_piola_stress;
    double J = this->GetDeterminantDefoGrad(F);
    SymmetricTensor<2, dim> right_cauchy_green = this->GetRightCauchyGreenStrain(F);
    sec_piola_stress = this->_mu * (StandardTensors<dim>::I - invert(right_cauchy_green))
                       + this->_lambda * std::log(J) * invert(right_cauchy_green);
    if (pseudo_density > 0.0 && penalty > 0.0)
      sec_piola_stress *= GetPhysicalDensity(pseudo_density, penalty);
    return sec_piola_stress;
  }

  template<int dim>
  SymmetricTensor<2, dim> MaterialNeoHookeCompressible<dim>::GetCauchyStress(const Tensor<2, dim> &F, double pseudo_density, double penalty) const {
    SymmetricTensor<2, dim> cauchy_stress;
    SymmetricTensor<2, dim> sec_piola_stress;
    if (pseudo_density > 0.0 && penalty > 0.0)
      sec_piola_stress = GetSecondPiolaStress(F, pseudo_density, penalty);
    else
      sec_piola_stress = GetSecondPiolaStress(F);
    cauchy_stress = Physics::Transformations::Piola::push_forward(sec_piola_stress, F);
    return cauchy_stress;
  }

  template<int dim>
  SymmetricTensor<2, dim> MaterialNeoHookeCompressible<dim>::GetKirchoffStress(const Tensor<2, dim> &F, double pseudo_density, double penalty) const {
    SymmetricTensor<2, dim> kirchoff_stress;
    double J = this->GetDeterminantDefoGrad(F);
    SymmetricTensor<2, dim> cauchy_stress;
    if (pseudo_density > 0.0 && penalty > 0.0)
      cauchy_stress = GetCauchyStress(F, pseudo_density, penalty);
    else
      cauchy_stress = GetCauchyStress(F);
    kirchoff_stress = J * cauchy_stress;
    return kirchoff_stress;
  }

  template<int dim>
  MaterialStVenant<dim>::MaterialStVenant(Data &data_)
      : NonLinElasticMaterial<dim>(data_) {}

  template<int dim>
  double MaterialStVenant<dim>::GetStrainEnergyDensity(const Tensor<2, dim> &F) const {
    double W = 0;

    SymmetricTensor<2, dim> green_lagrange_strain = this->GetGreenLagrangeStrain(F);
    W = 0.5 * this->_lambda * std::pow(scalar_product(green_lagrange_strain, unit_symmetric_tensor<dim>()), 2)
        + this->_mu * scalar_product(green_lagrange_strain, green_lagrange_strain);
    return W;
  }

  template<int dim>
  SymmetricTensor<4, dim> MaterialStVenant<dim>::GetLagrangianElasticityTensor(
      const Tensor<2, dim> &F, double pseudo_density, double penalty) const {
    (void) F;
    SymmetricTensor<4, dim> lagrangian_elasticity = this->_lambda * Physics::Elasticity::StandardTensors<dim>::IxI
                                                         + 2 * this->_mu * Physics::Elasticity::StandardTensors<dim>::S;

    if(pseudo_density < 0.0 || penalty < 0.0)
      return lagrangian_elasticity;

    lagrangian_elasticity = GetPhysicalDensity(pseudo_density, penalty) * lagrangian_elasticity;
    return lagrangian_elasticity;
  }

  template<int dim>
  SymmetricTensor<4, dim> MaterialStVenant<dim>::GetSpatialElasticityTensor(
      const Tensor<2, dim> &F, double pseudo_density, double penalty) const {
    (void) F;
    SymmetricTensor<4, dim> spatial_elasticity = this->_lambda * Physics::Elasticity::StandardTensors<dim>::IxI
                                                        + 2 * this->_mu * Physics::Elasticity::StandardTensors<dim>::S;
    if(pseudo_density < 0.0 || penalty < 0.0)
      return spatial_elasticity;

    spatial_elasticity = GetPhysicalDensity(pseudo_density, penalty) * spatial_elasticity;
    return spatial_elasticity;
  }

  template<int dim>
  Tensor<2, dim> MaterialStVenant<dim>::GetPiolaStress(const Tensor<2, dim> &F, double pseudo_density, double penalty) const {
    Tensor<2, dim> piola_stress;
    SymmetricTensor<2, dim> sec_piola_stress;
    if (pseudo_density > 0.0 && penalty > 0.0)
      sec_piola_stress = GetSecondPiolaStress(F, pseudo_density, penalty);
    else
      sec_piola_stress = GetSecondPiolaStress(F);
    piola_stress = F * sec_piola_stress;
    return piola_stress;
  }

  template<int dim>
  SymmetricTensor<2, dim> MaterialStVenant<dim>::GetSecondPiolaStress(const Tensor<2, dim> &F, double pseudo_density, double penalty) const {
    SymmetricTensor<2, dim> sec_piola_stress;
    SymmetricTensor<2, dim> E = this->GetGreenLagrangeStrain(F);
    sec_piola_stress = this->_lambda * scalar_product(E, unit_symmetric_tensor<dim>()) * unit_symmetric_tensor<dim>()
                       + 2 * this->_mu * E;
    if (pseudo_density > 0.0 && penalty > 0.0)
      sec_piola_stress *= GetPhysicalDensity(pseudo_density, penalty);
    return sec_piola_stress;
  }

  template<int dim>
  SymmetricTensor<2, dim> MaterialStVenant<dim>::GetCauchyStress(const Tensor<2, dim> &F, double pseudo_density, double penalty) const {
    SymmetricTensor<2, dim> cauchy_stress;
    SymmetricTensor<2, dim> sec_piola_stress;
    if (pseudo_density > 0.0 && penalty > 0.0)
      sec_piola_stress = GetSecondPiolaStress(F, pseudo_density, penalty);
    else
      sec_piola_stress = GetSecondPiolaStress(F);
    cauchy_stress = Physics::Transformations::Piola::push_forward(sec_piola_stress, F);
    return cauchy_stress;
  }

  template<int dim>
  SymmetricTensor<2, dim> MaterialStVenant<dim>::GetKirchoffStress(const Tensor<2, dim> &F, double pseudo_density, double penalty) const {
    SymmetricTensor<2, dim> kirchoff_stress;
    double J = this->GetDeterminantDefoGrad(F);
    SymmetricTensor<2, dim> cauchy_stress;
    if (pseudo_density > 0.0 && penalty > 0.0)
      cauchy_stress = GetCauchyStress(F, pseudo_density, penalty);
    else
      cauchy_stress = GetCauchyStress(F);
    kirchoff_stress = J * cauchy_stress;
    return kirchoff_stress;
  }
} // end of namespace StructuralOptimization


template
class StructuralOptimization::NonLinElasticMaterial<2>;

template
class StructuralOptimization::NonLinElasticMaterial<3>;

template
class StructuralOptimization::MaterialNeoHookeCompressible<2>;

template
class StructuralOptimization::MaterialNeoHookeCompressible<3>;

template
class StructuralOptimization::MaterialStVenant<2>;

template
class StructuralOptimization::MaterialStVenant<3>;
