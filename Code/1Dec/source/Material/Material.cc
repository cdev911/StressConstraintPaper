// C++ headers

// Deal.II headers

// Project headers
#include <Material.h>

namespace StructuralOptimization {

  template<int dim>
  MaterialLinElastic<dim>::MaterialLinElastic(Data &data_)
      :_lambda(data_.mat_elastic_isotropic.lambda), _mu(data_.mat_elastic_isotropic.mu),
       _density(data_.mat_elastic_isotropic.density), _penalty(data_.initial_penalty) {

    if(data_.material_law == "orthotropic"){
      _elasticity_tensor = GetOrthoElasticityTensorBulkShear<dim>(data_.mat_elastic_orthotropic.Es,
                                                                    data_.mat_elastic_orthotropic.Nus,
                                                                    data_.mat_elastic_orthotropic.Mus,
                                                                    data_.mat_elastic_orthotropic.fiber_dir );
    } else
      _elasticity_tensor = _lambda * StandardTensors<dim>::IxI() + 2 * _mu * StandardTensors<dim>::II();

//    _PrintElasticityTensor();
//    throw std::runtime_error("cdev error");

  }

  template<int dim>
  SymmetricTensor<4, dim> MaterialLinElastic<dim>::GetElasticityTensorSym() {
    return  _elasticity_tensor;
  }

  template<int dim>
  SymmetricTensor<2, dim> MaterialLinElastic<dim>::GetCauchyStress(SymmetricTensor<2, dim> &e, double pseudo_density, double penalty) {
    return GetPhysicalDensity(pseudo_density,penalty) * _elasticity_tensor * e;
  }

  template<>
  void MaterialLinElastic<2>::_PrintElasticityTensor() {
    std::cout << __FILE__ << ":" << __LINE__ << " MaterialLinElastic<2>::_PrintElasticityTensor" << std::endl;
    std::cout << _elasticity_tensor << std::endl;
  }

  template<>
  void MaterialLinElastic<3>::_PrintElasticityTensor() {
    SymmetricTensor<4, 3> elasticity_invert = invert(_elasticity_tensor);

    std::cout << "Young Modulus: " << 1.0 / elasticity_invert[0][0][0][0] << std::endl;
    std::cout << "Poisson's ratio: " << -elasticity_invert[0][0][1][1] / elasticity_invert[0][0][0][0] << std::endl;
  }

  template<int dim>
  double MaterialLinElastic<dim>::GetVonMisesStress(SymmetricTensor<2, dim> &e){
    SymmetricTensor<2, dim> stress = GetCauchyStress(e);
    //double vm_stress = std::sqrt( std::pow(first_invariant(stress),2) - 3 * second_invariant(stress) );
    double vm_stress = std::sqrt( 1.5 * stress * stress - 0.5 * std::pow(trace(stress), 2) );
    if(vm_stress < 0.0)
      throw std::runtime_error("von Mises stress should be always positive. Check in MaterialLinElastic<dim>::GetVonMisesStress");
    return vm_stress;
  }

  template<int dim>
  double MaterialLinElastic<dim>::GetComplianceSens(SymmetricTensor<2, dim> &e){
    SymmetricTensor<2, dim> S = GetCauchyStress(e);

    double result=0;
    double a,b;
    double tr_e, tr_S, S_e;

    if(dim==2){
      a = (2*_mu + _lambda) / (_lambda + _mu);
      b = (_mu - _lambda) / (4*_mu);

      tr_e = e[0][0] + e[1][1];
      tr_S = S[0][0] + S[1][1];
      S_e = S[0][0]*e[0][0] + S[0][1]*e[0][1] + S[1][0]*e[1][0] + S[1][1]*e[1][1];

      result = a*(S_e - b*tr_e*tr_S);
    }

    return result;

  }


  template<int dim>
  TwoMaterialLinElastic<dim>::TwoMaterialLinElastic(Data &data_)
      :_lambda_1(data_.two_mat_elastic_isotropic.lambda_1), _mu_1(data_.two_mat_elastic_isotropic.mu_1),
       _density_1(data_.two_mat_elastic_isotropic.density_1),
       _lambda_2(data_.two_mat_elastic_isotropic.lambda_2), _mu_2(data_.two_mat_elastic_isotropic.mu_2),
       _density_2(data_.two_mat_elastic_isotropic.density_2),
       penalty_1(data_.initial_penalty),
       penalty_2(data_.initial_fraction_penalty){
         if(data_.material_law == "orthotropic"){
           _elasticity_tensor_1 = GetOrthoElasticityTensorBulkShear<dim>(data_.two_mat_elastic_orthotropic.mat_1.Es,
                                                                    data_.two_mat_elastic_orthotropic.mat_1.Nus,
                                                                    data_.two_mat_elastic_orthotropic.mat_1.Mus,
                                                                    data_.two_mat_elastic_orthotropic.mat_1.fiber_dir );
           _elasticity_tensor_2 = GetOrthoElasticityTensorBulkShear<dim>(data_.two_mat_elastic_orthotropic.mat_2.Es,
                                                                    data_.two_mat_elastic_orthotropic.mat_2.Nus,
                                                                    data_.two_mat_elastic_orthotropic.mat_2.Mus,
                                                                    data_.two_mat_elastic_orthotropic.mat_2.fiber_dir );
         }else {
           _elasticity_tensor_1 = _lambda_1 * StandardTensors<dim>::IxI() + 2 * _mu_1 * StandardTensors<dim>::II();
           _elasticity_tensor_2 = _lambda_2 * StandardTensors<dim>::IxI() + 2 * _mu_2 * StandardTensors<dim>::II();
         }
//        _PrintElasticityTensor(_elasticity_tensor_1);
//        _PrintElasticityTensor(_elasticity_tensor_2);
//
//        throw std::runtime_error("cdev error");
  }

  template<int dim>
  void TwoMaterialLinElastic<dim>::_PrintElasticityTensor(SymmetricTensor<4, dim> elasticity_tensor){
    std::cout << __FILE__ << ":" << __LINE__ << " TwoMaterialLinElastic<dim>::_PrintElasticityTensor" << std::endl;
    std::cout << elasticity_tensor << std::endl;
  }

  template<int dim>
  SymmetricTensor<4, dim> TwoMaterialLinElastic<dim>::GetElasticityTensor(const double pseudo_density, std::string penal_type) {
    SymmetricTensor<4, dim> interpolated_elasticity_tensor;
    if(penal_type=="power")
      interpolated_elasticity_tensor = std::pow(pseudo_density, penalty_1) * _elasticity_tensor_1
                                       + std::pow(1.0-pseudo_density, penalty_1) * _elasticity_tensor_2;
    else if(penal_type=="hyperbolic")
      interpolated_elasticity_tensor = std::tanh(pseudo_density* penalty_1) * _elasticity_tensor_1
                                       + std::tanh((1.0-pseudo_density)* penalty_1) * _elasticity_tensor_2;
    else if(penal_type=="inverse_hyperbolic")
      interpolated_elasticity_tensor = (std::atanh(pseudo_density* std::tanh(penalty_1))/penalty_1) * _elasticity_tensor_1
                                       + (std::atanh((1.0-pseudo_density)* std::tanh(penalty_1))/penalty_1) * _elasticity_tensor_2;
    else if(penal_type=="sine_hyperbolic")
      interpolated_elasticity_tensor = (std::sinh(pseudo_density* std::asinh(penalty_1))/penalty_1) * _elasticity_tensor_1
                                       + (std::sinh(1.0 - pseudo_density* std::sinh(1.0 - penalty_1))/penalty_1) * _elasticity_tensor_2;
    return interpolated_elasticity_tensor;
  }

  template<int dim>
  SymmetricTensor<4, dim> TwoMaterialLinElastic<dim>::GetElasticityTensor(const double pseudo_density, const double pseudo_fraction, std::string penal_type) {
    SymmetricTensor<4, dim> interpolated_elasticity_tensor;
    if(penal_type=="power")
      interpolated_elasticity_tensor = std::pow(pseudo_density, penalty_1) *
                                       ( std::pow(pseudo_fraction, penalty_2) * _elasticity_tensor_1
                                         + std::pow(1.0-pseudo_fraction, penalty_2) * _elasticity_tensor_2 );
    else if(penal_type=="hyperbolic")
      interpolated_elasticity_tensor = std::tanh(pseudo_density* penalty_1) *
                                       ( std::pow(pseudo_fraction, penalty_2) * _elasticity_tensor_1
                                         + std::pow(1.0-pseudo_fraction, penalty_2) * _elasticity_tensor_2 );
    else if(penal_type=="inverse_hyperbolic")
      interpolated_elasticity_tensor = (std::atanh(pseudo_density* std::tanh(penalty_1))/penalty_1) *
                                       ( std::pow(pseudo_fraction, penalty_2) * _elasticity_tensor_1
                                         + std::pow(1.0-pseudo_fraction, penalty_2) * _elasticity_tensor_2 );
    else if(penal_type=="sine_hyperbolic")
      interpolated_elasticity_tensor = (std::sinh(pseudo_density* std::asinh(penalty_1))/penalty_1)  *
                                       ( std::pow(pseudo_fraction, penalty_2) * _elasticity_tensor_1
                                         + std::pow(1.0-pseudo_fraction, penalty_2) * _elasticity_tensor_2 );
    else
      throw std::runtime_error("wrong penal_type  in SymmetricTensor<4, dim> GetElasticityTensor");
    return interpolated_elasticity_tensor;
  }

  template<int dim>
  SymmetricTensor<4, dim> TwoMaterialLinElastic<dim>::GetSIMPSens(const double pseudo_density, std::string penal_type) {
    SymmetricTensor<4, dim> eleasticity_tensor_sensitivity;
    if(penal_type=="power")
      eleasticity_tensor_sensitivity = penalty_1*std::pow(pseudo_density, penalty_1-1.0) * _elasticity_tensor_1
                                       - penalty_1 * std::pow(1.0-pseudo_density, penalty_1-1.0) * _elasticity_tensor_2;
    else if(penal_type=="hyperbolic")
      eleasticity_tensor_sensitivity = penalty_1*(1.0 - std::pow(std::tanh(penalty_1*pseudo_density), 2)) * _elasticity_tensor_1
                                       - penalty_1 * (1.0 - std::pow(std::tanh(penalty_1*(1.0-pseudo_density)), 2)) * _elasticity_tensor_2;
    else if(penal_type=="inverse_hyperbolic")
      eleasticity_tensor_sensitivity = (1/penalty_1)*(std::tanh(penalty_1)/(1 - std::pow(std::tanh(penalty_1) * pseudo_density,2))) * _elasticity_tensor_1
                                       - (1/penalty_1)*(std::tanh(penalty_1)/(1 - std::pow(std::tanh(penalty_1) * (1.0 - pseudo_density),2))) * _elasticity_tensor_2;
    else if(penal_type=="sine_hyperbolic")
      eleasticity_tensor_sensitivity = (std::asinh(penalty_1)*(std::cosh(pseudo_density* std::asinh(penalty_1))/penalty_1)  * _elasticity_tensor_1)
                                       - (std::asinh(penalty_1)*(std::cosh((1.0 - pseudo_density)* std::asinh(penalty_1))/penalty_1)   * _elasticity_tensor_2);
    return eleasticity_tensor_sensitivity;
  }

  template<int dim>
  SymmetricTensor<4, dim> TwoMaterialLinElastic<dim>::GetSIMPDensitySens(const double pseudo_density, const double pseudo_fraction, std::string penal_type) {
    SymmetricTensor<4, dim> eleasticity_tensor_sensitivity_density;
    if(penal_type=="power")
      eleasticity_tensor_sensitivity_density = penalty_1 * std::pow(pseudo_density, penalty_1-1.0) *
                                               ( std::pow(pseudo_fraction, penalty_2) * _elasticity_tensor_1
                                                 + std::pow(1-pseudo_fraction, penalty_2) * _elasticity_tensor_2 );
    else if(penal_type=="hyperbolic")
      eleasticity_tensor_sensitivity_density = penalty_1 * (1.0 - std::pow(std::tanh(penalty_1*pseudo_density), 2)) *
                                               ( std::pow(pseudo_fraction, penalty_2) * _elasticity_tensor_1
                                                 + std::pow(1-pseudo_fraction, penalty_2) * _elasticity_tensor_2 );
    else if(penal_type=="inverse_hyperbolic")
      eleasticity_tensor_sensitivity_density = (1/penalty_1)*(std::tanh(penalty_1)/(1 - std::pow(std::tanh(penalty_1) * pseudo_density,2)))*
                                               ( std::pow(pseudo_fraction, penalty_2) * _elasticity_tensor_1
                                                 + std::pow(1-pseudo_fraction, penalty_2) * _elasticity_tensor_2 );
    else if(penal_type=="sine_hyperbolic")
      eleasticity_tensor_sensitivity_density = std::asinh(penalty_1)*(std::cosh(pseudo_density* std::asinh(penalty_1))/penalty_1) *
                                               ( std::pow(pseudo_fraction, penalty_2) * _elasticity_tensor_1
                                                 + std::pow(1-pseudo_fraction, penalty_2) * _elasticity_tensor_2 );
    return eleasticity_tensor_sensitivity_density;
  }

  template<int dim>
  SymmetricTensor<4, dim> TwoMaterialLinElastic<dim>::GetSIMPFractionSens(const double pseudo_density, const double pseudo_fraction, std::string penal_type) {
    SymmetricTensor<4, dim> eleasticity_tensor_sensitivity_fraction;
    if(penal_type=="power")
      eleasticity_tensor_sensitivity_fraction = std::pow(pseudo_density, penalty_1) *
                                                ( penalty_2 * std::pow(pseudo_fraction, penalty_2-1.0) * _elasticity_tensor_1
                                                  - std::pow(1.0-pseudo_fraction, penalty_2-1.0) * _elasticity_tensor_2 );
    else if(penal_type=="hyperbolic")
      eleasticity_tensor_sensitivity_fraction = std::tanh(pseudo_density* penalty_1) *
                                                penalty_2 * ( std::pow(pseudo_fraction, penalty_2-1.0) * _elasticity_tensor_1
                                                              - std::pow(1.0-pseudo_fraction, penalty_2-1.0) * _elasticity_tensor_2 );
    else if(penal_type=="inverse_hyperbolic")
      eleasticity_tensor_sensitivity_fraction = (std::atanh(pseudo_density* std::tanh(penalty_1))/penalty_1) *
                                                penalty_2 * ( std::pow(pseudo_fraction, penalty_2-1.0) * _elasticity_tensor_1
                                                              - std::pow(1.0-pseudo_fraction, penalty_2-1.0) * _elasticity_tensor_2 );
    else if(penal_type=="sine_hyperbolic")
      eleasticity_tensor_sensitivity_fraction = (std::sinh(pseudo_density* std::asinh(penalty_1))/penalty_1)  *
                                                penalty_2 * ( std::pow(pseudo_fraction, penalty_2-1.0) * _elasticity_tensor_1
                                                              - std::pow(1.0-pseudo_fraction, penalty_2-1.0) * _elasticity_tensor_2 );
    return eleasticity_tensor_sensitivity_fraction;
  }

  template<int dim>
  MaterialPiezo<dim>::MaterialPiezo(Data &data_)
      :format(data_.mat_piezoelectric.format),
      preferred_dir(data_.mat_piezoelectric.preferred_dir),
      elast_11(data_.mat_piezoelectric.elast_11),
       elast_33(data_.mat_piezoelectric.elast_33),
       elast_12(data_.mat_piezoelectric.elast_12),
       elast_13(data_.mat_piezoelectric.elast_13),
       elast_44(data_.mat_piezoelectric.elast_44),
       elast_66(data_.mat_piezoelectric.elast_66),
       perm_11(data_.mat_piezoelectric.perm_11),
       perm_33(data_.mat_piezoelectric.perm_33),
       piezo_15(data_.mat_piezoelectric.piezo_15),
       piezo_31(data_.mat_piezoelectric.piezo_31),
       piezo_33(data_.mat_piezoelectric.piezo_33),
       _density(data_.mat_piezoelectric.density) {

    d1 = 0, d2 = 1, d3 = 2;
    if(preferred_dir == "x") {
      d3 = 0;
      d1 = 1;
      d2 = 2;
    } else if (preferred_dir == "y") {
      d3 = 1;
      d1 = 0;
      d2 = 2;
    }

    if (format == "strain-charge") {

      if (dim == 2) {

        //  Elasticity Tensor
        _strain_charge.elasticity_tensor = 0;

        _strain_charge.elasticity_tensor[d1][d1][d1][d1] = elast_11;
        _strain_charge.elasticity_tensor[d2][d2][d2][d2] = elast_33;

        _strain_charge.elasticity_tensor[d1][d1][d2][d2] = elast_13;
        _strain_charge.elasticity_tensor[d2][d2][d1][d1] = elast_13;

        _strain_charge.elasticity_tensor[d2][d1][d2][d1] = 0.25 * elast_44;
        _strain_charge.elasticity_tensor[d2][d1][d1][d2] = 0.25 * elast_44;
        _strain_charge.elasticity_tensor[d1][d2][d2][d1] = 0.25 * elast_44;
        _strain_charge.elasticity_tensor[d1][d2][d1][d2] = 0.25 * elast_44;

        // _permittivity_tensor
        _strain_charge.permittivity_tensor = 0;
        _strain_charge.permittivity_tensor[d1][d1] = perm_11;
        _strain_charge.permittivity_tensor[d2][d2] = perm_33;

        // piezoelectric tensor
        _strain_charge.piezo_tensor = 0;
        _strain_charge.piezo_tensor[d1][d2][d1] = piezo_15;
        _strain_charge.piezo_tensor[d1][d1][d2] = piezo_15;
        _strain_charge.piezo_tensor[d2][d2][d2] = piezo_33;
        _strain_charge.piezo_tensor[d2][d1][d1] = piezo_31;

      } // end of dim = 2 case

      if (dim == 3) {
        //  Elasticity Tensor
        _strain_charge.elasticity_tensor = 0;

        _strain_charge.elasticity_tensor[d1][d1][d1][d1] = elast_11;
        _strain_charge.elasticity_tensor[d2][d2][d2][d2] = elast_11;

        _strain_charge.elasticity_tensor[d3][d3][d3][d3] = elast_33;

        _strain_charge.elasticity_tensor[d1][d1][d2][d2] = elast_12;
        _strain_charge.elasticity_tensor[d2][d2][d1][d1] = elast_12;

        _strain_charge.elasticity_tensor[d1][d1][d3][d3] = elast_13;
        _strain_charge.elasticity_tensor[d3][d3][d1][d1] = elast_13;
        _strain_charge.elasticity_tensor[d2][d2][d3][d3] = elast_13;
        _strain_charge.elasticity_tensor[d3][d3][d2][d2] = elast_13;

        _strain_charge.elasticity_tensor[d1][d2][d1][d2] = 0.25 * elast_66;
        _strain_charge.elasticity_tensor[d1][d2][d2][d1] = 0.25 * elast_66;
        _strain_charge.elasticity_tensor[d2][d1][d1][d2] = 0.25 * elast_66;
        _strain_charge.elasticity_tensor[d2][d1][d2][d1] = 0.25 * elast_66;

        _strain_charge.elasticity_tensor[d2][d3][d2][d3] = 0.25 * elast_44;
        _strain_charge.elasticity_tensor[d2][d3][d3][d2] = 0.25 * elast_44;
        _strain_charge.elasticity_tensor[d3][d2][d2][d3] = 0.25 * elast_44;
        _strain_charge.elasticity_tensor[d3][d2][d3][d2] = 0.25 * elast_44;
        _strain_charge.elasticity_tensor[d3][d1][d3][d1] = 0.25 * elast_44;
        _strain_charge.elasticity_tensor[d3][d1][d1][d3] = 0.25 * elast_44;
        _strain_charge.elasticity_tensor[d1][d3][d3][d1] = 0.25 * elast_44;
        _strain_charge.elasticity_tensor[d1][d3][d1][d3] = 0.25 * elast_44;

        // _strain_charge.permittivity_tensor
        _strain_charge.permittivity_tensor = 0;
        _strain_charge.permittivity_tensor[d1][d1] = perm_11;
        _strain_charge.permittivity_tensor[d2][d2] = perm_11;
        _strain_charge.permittivity_tensor[d3][d3] = perm_33;

        // piezoelectric tensor
        _strain_charge.piezo_tensor = 0;
        _strain_charge.piezo_tensor[d1][d3][d1] = 0.5 * piezo_15;
        _strain_charge.piezo_tensor[d1][d1][d3] = 0.5 * piezo_15;

        _strain_charge.piezo_tensor[d2][d2][d3] = 0.5 * piezo_15;
        _strain_charge.piezo_tensor[d2][d3][d2] = 0.5 * piezo_15;

        _strain_charge.piezo_tensor[d3][d3][d3] = piezo_33;

        _strain_charge.piezo_tensor[d3][d1][d1] = piezo_31;
        _strain_charge.piezo_tensor[d3][d2][d2] = piezo_31;

      } // end of dim = 3 case

      // C = S^-1
      _stress_charge.elasticity_tensor = invert(_strain_charge.elasticity_tensor);

      // e = d : C
      Tensor<4, dim> temp_elasticity = _stress_charge.elasticity_tensor;
      _stress_charge.piezo_tensor = double_contract<1, 0, 2, 1>(_strain_charge.piezo_tensor, temp_elasticity);

      // eps_s = eps_t - e : d^T
      Tensor<2, dim> temp_permittivity = _strain_charge.permittivity_tensor
                                         - double_contract<1, 1, 2, 2>(_stress_charge.piezo_tensor,
                                                                       _strain_charge.piezo_tensor);

      _stress_charge.permittivity_tensor = symmetrize(temp_permittivity);

    }

    else if (format == "stress-charge") {
      if (dim == 2) {

        //  Elasticity Tensor
        _stress_charge.elasticity_tensor = 0;

        _stress_charge.elasticity_tensor[d1][d1][d1][d1] = elast_11;
        _stress_charge.elasticity_tensor[d2][d2][d2][d2] = elast_33;

        _stress_charge.elasticity_tensor[d1][d1][d2][d2] = elast_13;
        _stress_charge.elasticity_tensor[d2][d2][d1][d1] = elast_13;

        _stress_charge.elasticity_tensor[d2][d1][d2][d1] = elast_44;
        _stress_charge.elasticity_tensor[d2][d1][d1][d2] = elast_44;
        _stress_charge.elasticity_tensor[d1][d2][d2][d1] = elast_44;
        _stress_charge.elasticity_tensor[d1][d2][d1][d2] = elast_44;

        // _permittivity_tensor
        _stress_charge.permittivity_tensor = 0;
        _stress_charge.permittivity_tensor[d1][d1] = perm_11;
        _stress_charge.permittivity_tensor[d2][d2] = perm_33;

        // piezoelctric tensor
        _stress_charge.piezo_tensor = 0;
        _stress_charge.piezo_tensor[d1][d2][d1] = piezo_15;
        _stress_charge.piezo_tensor[d1][d1][d2] = piezo_15;
        _stress_charge.piezo_tensor[d2][d2][d2] = piezo_33;
        _stress_charge.piezo_tensor[d2][d1][d1] = piezo_31;

      } // end of dim = 2 case

      if (dim == 3) {

        //  Elasticity Tensor
        _stress_charge.elasticity_tensor = 0;

        _stress_charge.elasticity_tensor[d1][d1][d1][d1] = elast_11;
        _stress_charge.elasticity_tensor[d2][d2][d2][d2] = elast_11;

        _stress_charge.elasticity_tensor[d3][d3][d3][d3] = elast_33;

        _stress_charge.elasticity_tensor[d1][d1][d2][d2] = elast_12;
        _stress_charge.elasticity_tensor[d2][d2][d1][d1] = elast_12;

        _stress_charge.elasticity_tensor[d1][d1][d3][d3] = elast_13;
        _stress_charge.elasticity_tensor[d3][d3][d1][d1] = elast_13;
        _stress_charge.elasticity_tensor[d2][d2][d3][d3] = elast_13;
        _stress_charge.elasticity_tensor[d3][d3][d2][d2] = elast_13;

        _stress_charge.elasticity_tensor[d1][d2][d1][d2] = elast_66;
        _stress_charge.elasticity_tensor[d1][d2][d2][d1] = elast_66;
        _stress_charge.elasticity_tensor[d2][d1][d1][d2] = elast_66;
        _stress_charge.elasticity_tensor[d2][d1][d2][d1] = elast_66;

        _stress_charge.elasticity_tensor[d2][d3][d2][d3] = elast_44;
        _stress_charge.elasticity_tensor[d2][d3][d3][d2] = elast_44;
        _stress_charge.elasticity_tensor[d3][d2][d2][d3] = elast_44;
        _stress_charge.elasticity_tensor[d3][d2][d3][d2] = elast_44;
        _stress_charge.elasticity_tensor[d3][d1][d3][d1] = elast_44;
        _stress_charge.elasticity_tensor[d3][d1][d1][d3] = elast_44;
        _stress_charge.elasticity_tensor[d1][d3][d3][d1] = elast_44;
        _stress_charge.elasticity_tensor[d1][d3][d1][d3] = elast_44;

        // _stress_charge.permittivity_tensor
        _stress_charge.permittivity_tensor = 0;
        _stress_charge.permittivity_tensor[d1][d1] = perm_11;
        _stress_charge.permittivity_tensor[d2][d2] = perm_11;
        _stress_charge.permittivity_tensor[d3][d3] = perm_33;

        // piezoelctric tensor
        _stress_charge.piezo_tensor = 0;
        _stress_charge.piezo_tensor[d1][d3][d1] = piezo_15;
        _stress_charge.piezo_tensor[d1][d1][d3] = piezo_15;

        _stress_charge.piezo_tensor[d2][d2][d3] = piezo_15;
        _stress_charge.piezo_tensor[d2][d3][d2] = piezo_15;

        _stress_charge.piezo_tensor[d3][d3][d3] = piezo_33;

        _stress_charge.piezo_tensor[d3][d1][d1] = piezo_31;
        _stress_charge.piezo_tensor[d3][d2][d2] = piezo_31;

      } // end of dim = 3 case

      // S = C^-1
      _strain_charge.elasticity_tensor = invert(_stress_charge.elasticity_tensor);

      // d = e : S
      Tensor<4, dim> temp_elasticity = _strain_charge.elasticity_tensor;
      _strain_charge.piezo_tensor = double_contract<1, 0, 2, 1>(_stress_charge.piezo_tensor, temp_elasticity);

      // eps_t = eps_s + d : e^T
      Tensor<2, dim> temp_permittivity = _stress_charge.permittivity_tensor
                                         + double_contract<1, 1, 2, 2>(_strain_charge.piezo_tensor,
                                                                       _stress_charge.piezo_tensor);

      _strain_charge.permittivity_tensor = symmetrize(temp_permittivity);
    }

    // Strain-voltage properties
    // beta_t = eps_t^-1
    _strain_voltage.permittivity_tensor = invert(_strain_charge.permittivity_tensor);
    Tensor<2, dim> temp_permittivity = _strain_voltage.permittivity_tensor;
    // g = beta_t * d
    _strain_voltage.piezo_tensor = temp_permittivity * _strain_charge.piezo_tensor;

    // SD = S - d^T * g
    // No physical meaning

    //_PrintElasticityTensors();
    //_PrintPiezoTensors();
    //_PrintPermittivityTensors();

    _elasticity_tensor_norm = _stress_charge.elasticity_tensor.norm();
    _piezo_tensor_norm = _stress_charge.piezo_tensor.norm();
    _permitivity_tensor_norm = _stress_charge.permittivity_tensor.norm();

  } // end of MaterialPiezo constructor

  template<int dim>
  SymmetricTensor<2, dim> MaterialPiezo<dim>::GetCauchyStress(SymmetricTensor<2, dim> &sym_grad_u, Tensor<1,dim> &grad_phi) {
    SymmetricTensor<2, dim> stress;
    double_contract(stress, _stress_charge.elasticity_tensor, sym_grad_u) ;
    stress += symmetrize(_stress_charge.piezo_tensor * grad_phi);
    return stress;
  }

  template<int dim>
  double MaterialPiezo<dim>::GetVonMisesStress(SymmetricTensor<2, dim> &sym_grad_u, Tensor<1,dim> &grad_phi){
    SymmetricTensor<2, dim> stress = GetCauchyStress(sym_grad_u, grad_phi);
    double vm_stress = std::sqrt( std::pow(first_invariant(stress),2) - 3 * second_invariant(stress) );
    return vm_stress;
  }

  template<>
  void MaterialPiezo<2>::_PrintElasticityTensors() {
    // TODO: Implement this
    std::cout << "Not implemented" << std::endl;
  }

  template<>
  void MaterialPiezo<3>::_PrintElasticityTensors() {
    std::cout << "c_11: " << _stress_charge.elasticity_tensor[d1][d1][d1][d1] << std::endl;
    std::cout << "c_33: " << _stress_charge.elasticity_tensor[d3][d3][d3][d3] << std::endl;
    std::cout << "c_12: " << _stress_charge.elasticity_tensor[d1][d1][d2][d2] << std::endl;
    std::cout << "c_13: " << _stress_charge.elasticity_tensor[d1][d1][d3][d3] << std::endl;
    std::cout << "c_66: " << _stress_charge.elasticity_tensor[d1][d2][d1][d2] << std::endl;
    std::cout << "c_44: " << _stress_charge.elasticity_tensor[d2][d3][d2][d3] << std::endl;
    std::cout << "s_11: " << _strain_charge.elasticity_tensor[d1][d1][d1][d1] << std::endl;
    std::cout << "s_33: " << _strain_charge.elasticity_tensor[d3][d3][d3][d3] << std::endl;
    std::cout << "s_12: " << _strain_charge.elasticity_tensor[d1][d1][d2][d2] << std::endl;
    std::cout << "s_13: " << _strain_charge.elasticity_tensor[d1][d1][d3][d3] << std::endl;
    std::cout << "s_66: " << _strain_charge.elasticity_tensor[d1][d2][d1][d2] * 4.0 << std::endl;
    std::cout << "s_44: " << _strain_charge.elasticity_tensor[d2][d3][d2][d3] * 4.0 << std::endl;
  }

  template<>
  void MaterialPiezo<2>::_PrintPiezoTensors() {
    // TODO: Implement this
    std::cout << "Not implemented" << std::endl;
  }

  template<>
  void MaterialPiezo<3>::_PrintPiezoTensors() {
    std::cout << "e_31: " << _stress_charge.piezo_tensor[d3][d1][d1] << std::endl;
    std::cout << "e_33: " << _stress_charge.piezo_tensor[d3][d3][d3] << std::endl;
    std::cout << "e_15: " << _stress_charge.piezo_tensor[d1][d1][d3] << std::endl;
    std::cout << "d_31: " << _strain_charge.piezo_tensor[d3][d1][d1] << std::endl;
    std::cout << "d_33: " << _strain_charge.piezo_tensor[d3][d3][d3] << std::endl;
    std::cout << "d_15: " << _strain_charge.piezo_tensor[d1][d1][d3] * 2.0 << std::endl;
    std::cout << "g_31: " << _strain_voltage.piezo_tensor[d3][d1][d1] << std::endl;
    std::cout << "g_33: " << _strain_voltage.piezo_tensor[d3][d3][d3] << std::endl;
    std::cout << "g_15: " << _strain_voltage.piezo_tensor[d1][d1][d3] * 2.0 << std::endl;
  }

  template<>
  void MaterialPiezo<2>::_PrintPermittivityTensors() {
    // TODO: Implement this
    std::cout << "Not implemented" << std::endl;
  }

  template<>
  void MaterialPiezo<3>::_PrintPermittivityTensors() {
    std::cout << "eps_s_11: " << _stress_charge.permittivity_tensor[d1][d1] << std::endl;
    std::cout << "eps_s_33: " << _stress_charge.permittivity_tensor[d3][d3] << std::endl;
    std::cout << "eps_t_11: " << _strain_charge.permittivity_tensor[d1][d1] << std::endl;
    std::cout << "eps_t_33: " << _strain_charge.permittivity_tensor[d3][d3] << std::endl;
  }

  template<int dim>
  MaterialElastoPlastic<dim>::MaterialElastoPlastic(Data &data_)
      :_lambda(data_.mat_elastoplastic.lambda), _mu(data_.mat_elastoplastic.mu),
       _kappa(data_.mat_elastoplastic.lambda + ((2.0/3.0)*data_.mat_elastoplastic.mu)),
       _isotropic_hardening_K(data_.mat_elastoplastic.isotropic_hardening_K),
       _yield_stress(data_.mat_elastoplastic.yield_stress){

  }

  template<int dim>
  SymmetricTensor<2, dim> MaterialElastoPlastic<dim>::GetVolumetricStress(const SymmetricTensor<2, dim> &strain){
    SymmetricTensor<2, dim> vol_stress = _kappa * (strain * unit_symmetric_tensor<dim>())*unit_symmetric_tensor<dim>();
    return vol_stress;
  }

  template<int dim>
  SymmetricTensor<2, dim> MaterialElastoPlastic<dim>::GetDeviatoricStressFromStrain(const SymmetricTensor<2, dim> &strain, const SymmetricTensor<2, dim> &plastic_strain){
    SymmetricTensor<2, dim> dev_strain = strain * StandardTensors<dim>::II_dev();
    SymmetricTensor<2, dim> dev_stress = 2.0*_mu*(dev_strain - plastic_strain);
    return dev_stress;
  }

  template<int dim>
  double MaterialElastoPlastic<dim>::GetResidualStress(const double &hardening_alpha){
    return -1.0*hardening_alpha*_isotropic_hardening_K;
  }

  template<int dim>
  double MaterialElastoPlastic<dim>::GetYieldFunction(const SymmetricTensor<2, dim> &dev_stress_n, const double &residual_stress){
    return dev_stress_n.norm() - std::sqrt(2.0/3.0)*(_yield_stress - residual_stress);
  }

  template<int dim>
  SymmetricTensor<2, dim> MaterialElastoPlastic<dim>::GetDeviatoricStressCorrector(const SymmetricTensor<2, dim> &dev_stress_n, const double &delta_lambda){
    return dev_stress_n - 2.0*_mu*delta_lambda*dev_stress_n/dev_stress_n.norm();
  }

  template<int dim>
  double MaterialElastoPlastic<dim>::GetLagrangeLambda(const double &yield_function){
    return yield_function /(2.0*_mu + (2.0/3.0)*_isotropic_hardening_K);
  }

  template<int dim>
  SymmetricTensor<4, dim> MaterialElastoPlastic<dim>::GetElastoPlasticTangentModulus(const SymmetricTensor<2, dim> &dev_stress_n, const double &delta_lambda){

    (void) delta_lambda;

    SymmetricTensor<4, dim> C_vol = _kappa * StandardTensors<dim>::IxI();

    const double dev_stress_norm = dev_stress_n.norm();
    SymmetricTensor<2, dim> dev_stress_direction = dev_stress_n / dev_stress_norm;

    const double two_mu_sq = std::pow(2.0*_mu,2.0);
    SymmetricTensor<4, dim> C_dev = 2.0*_mu*StandardTensors<dim>::II_dev()
        - (two_mu_sq / (2.0*_mu + (2.0/3.0) * _isotropic_hardening_K) * outer_product(dev_stress_direction,dev_stress_direction));

    return C_vol + C_dev;
  }

  template<int dim>
  SymmetricTensor<4, dim> MaterialElastoPlastic<dim>::GetElastoPlasticTangentModulus(){
//    SymmetricTensor<4, dim> C = _lambda * StandardTensors<dim>::IxI() + 2 * _mu * StandardTensors<dim>::II();
    SymmetricTensor<4, dim> C_vol = _kappa * StandardTensors<dim>::IxI();
    SymmetricTensor<4, dim> C_dev = 2.0*_mu*StandardTensors<dim>::II_dev();
    return C_vol + C_dev;
  }

} // end of namespace StructuralOptimization

template
class StructuralOptimization::MaterialLinElastic<2>;

template
class StructuralOptimization::MaterialLinElastic<3>;

template
class StructuralOptimization::TwoMaterialLinElastic<2>;

template
class StructuralOptimization::TwoMaterialLinElastic<3>;

template
class StructuralOptimization::MaterialPiezo<2>;

template
class StructuralOptimization::MaterialPiezo<3>;

template
class StructuralOptimization::MaterialElastoPlastic<2>;

template
class StructuralOptimization::MaterialElastoPlastic<3>;