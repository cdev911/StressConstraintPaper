#pragma once

// C++ headers

// Deal.II headers
#include <deal.II/physics/elasticity/kinematics.h>
#include <deal.II/physics/elasticity/standard_tensors.h>
#include <deal.II/physics/transformations.h>

// Project headers
#include <Parameter.h>
#include <Utilities.h>

namespace StructuralOptimization {

  template<int dim>
  class MaterialLinElastic {
  public:
    MaterialLinElastic(Data &data_);

    SymmetricTensor<4, dim> GetElasticityTensor(double pseudo_density=-1.0, double penalty=-1.0) {
      if(pseudo_density < 0.0 || penalty < 0.0)
        return _elasticity_tensor;

      SymmetricTensor<4, dim> elasticity_tensor;
      elasticity_tensor = GetPhysicalDensity(pseudo_density,penalty) * _elasticity_tensor;
      return elasticity_tensor;
    }

    SymmetricTensor<4, dim> GetElasticityTensorSym();

    SymmetricTensor<2, dim> GetCauchyStress(SymmetricTensor<2, dim> &e, double pseudo_density=1.0, double penalty=1.0);

    double GetVonMisesStress(SymmetricTensor<2, dim> &);

    inline double GetDensity() { return _density; }

    double GetComplianceSens(SymmetricTensor<2, dim> &e);

    inline SymmetricTensor<4, dim> GetSIMPSens(const double pseudo_density){
      SymmetricTensor<4, dim> elasticity_tensor_sensitivity = GetPhysicalDensityDer(pseudo_density, _penalty) * _elasticity_tensor;
      return elasticity_tensor_sensitivity;
    }

  private:

    void _PrintElasticityTensor();

    const double _lambda, _mu, _density, _penalty;
    SymmetricTensor<4, dim> _elasticity_tensor;
  };

  template<int dim>
  class TwoMaterialLinElastic {
  public:
    TwoMaterialLinElastic(Data &data_);

    SymmetricTensor<4, dim> GetElasticityTensor(const double pseudo_density, std::string penal_type="power");

    SymmetricTensor<4, dim> GetElasticityTensor(const double pseudo_density, const double pseudo_fraction, std::string penal_type="power") ;

    SymmetricTensor<4, dim> GetSIMPSens(const double pseudo_density, std::string penal_type="power");

    SymmetricTensor<4, dim>GetSIMPDensitySens(const double pseudo_density, const double pseudo_fraction, std::string penal_type="power");

    SymmetricTensor<4, dim> GetSIMPFractionSens(const double pseudo_density, const double pseudo_fraction, std::string penal_type="power");

  private:

    void _PrintElasticityTensor(SymmetricTensor<4, dim> elasticity_tensor);

    const double _lambda_1, _mu_1, _density_1;
    const double _lambda_2, _mu_2, _density_2;
    const double penalty_1, penalty_2;
    SymmetricTensor<4, dim> _elasticity_tensor_1;
    SymmetricTensor<4, dim> _elasticity_tensor_2;

  };

  template<int dim>
  class MaterialPiezo {
  public:
    MaterialPiezo(Data &data_);

    inline SymmetricTensor<4, dim> GetElasticityTensor() { return _stress_charge.elasticity_tensor; }

    inline Tensor<3, dim> GetPiezoTensor() { return _stress_charge.piezo_tensor; }

    inline SymmetricTensor<2, dim> GetPermitivityTensorStressCharge() { return _stress_charge.permittivity_tensor; }

    inline SymmetricTensor<2, dim> GetPermitivityTensorStrainCharge() { return _strain_charge.permittivity_tensor; }

    // TODO: Penalize the tensors for topology optimization
    SymmetricTensor<2, dim> GetCauchyStress(SymmetricTensor<2, dim> &sym_grad_u, Tensor<1,dim> &grad_phi);

    double GetVonMisesStress(SymmetricTensor<2, dim> &sym_grad_u, Tensor<1,dim> &grad_phi);

    inline double GetDensity() { return _density; }

    inline double GetElasticityTensorNorm() {return _elasticity_tensor_norm;}

    inline double GetPiezoTensorTensorNorm() {return _piezo_tensor_norm;}

    inline double GetPermitivityTensorNorm() {return _permitivity_tensor_norm;}

    inline unsigned int GetD1() {return d1;}
    inline unsigned int GetD2() {return d2;}
    inline unsigned int GetD3() {return d3;}

  private:

    void _PrintElasticityTensors();
    void _PrintPiezoTensors();
    void _PrintPermittivityTensors();

    std::string format, preferred_dir;

    const double elast_11, elast_33, elast_12, elast_13, elast_44, elast_66;
    const double perm_11, perm_33; // permittivity F/m
    const double piezo_15, piezo_31, piezo_33; // C/m2

    const double _density;

    unsigned int d1,d2,d3;

    double _elasticity_tensor_norm, _piezo_tensor_norm, _permitivity_tensor_norm;

    // Constitutive variables
    struct ConstitutiveLaw {
      SymmetricTensor<4, dim> elasticity_tensor;
      Tensor<3, dim> piezo_tensor;
      SymmetricTensor<2, dim> permittivity_tensor;
    } _strain_charge, _stress_charge, _strain_voltage;

  };

  /**
   * NonLinElasticMaterial is a base class for all nonlinear material class.
   * In this abstract base class, we will have concrete implementation of the strain measure.
   * The derived class will have the implementaion of stress and tangent modulus
   */
  template<int dim>
  class NonLinElasticMaterial {
  public:
    NonLinElasticMaterial(Data &data_);

    /** Compute and return the determinant
    * of the deformation gradient
    * \f$ J =\mathrm{det}\left( \mathbf{F} \right) \f$
    */
    virtual double GetDeterminantDefoGrad(const Tensor<2, dim> &F) const final;

    /** Compute the right CauchyGreen strain tensor as
     * \f$ \mathbf{C} =  \mathbf{F}^T \cdot \mathbf{F} \f$
     */
    virtual SymmetricTensor<2, dim> GetRightCauchyGreenStrain(const Tensor<2, dim> &F) const final;

    /** Compute the Green-Lagrange strain tensor as
     * \f$ \mathbf{E} =  0.5 \left( \mathbf{C} - \mathbf{I} \right) \f$
     */
    virtual SymmetricTensor<2, dim> GetGreenLagrangeStrain(const Tensor<2, dim> &F) const final;

    /** Compute the left CauchyGreen strain tensor as
     * \f$ \mathbf{b} =  \mathbf{F} \cdot \mathbf{F}^T \f$
     */
    virtual SymmetricTensor<2, dim> GetLeftCauchyGreenStrain(const Tensor<2, dim> &F) const final;

    /** Compute the Euler-Almansi strain tensor as
     * \f$ \mathbf{e} =  0.5 \left( \mathbf{I} - \mathbf{b}^{-1}  \right) \f$
     */
    virtual SymmetricTensor<2, dim> GetEulerAlmansiStrain(const Tensor<2, dim> &F) const final;

    /** Compute the Von-Mises Stress
     * \f$ \sigma_{vm}=  \sqrt{I_1^2 - 3 I_2} \f$
     * where \f$ I_1 \f$ and \f$ I_2 \f$ are the first and 2nd invairants of cauchy stress tensor.
     */
    virtual double GetVonMisesStress(const Tensor<2, dim> &F) const final;

    /** Compute the compliance topology sensitivity
     * \f$ D_T=  0.5 \sigma : \epsilon \f$
     */
    virtual double GetComplianceSens(const Tensor<2, dim> &F) const final;

    /** All the computation related to concrete material model are pure virual function in the base class.  */
    virtual double GetStrainEnergyDensity(const Tensor<2, dim> &F) const = 0;

    virtual SymmetricTensor<4, dim> GetLagrangianElasticityTensor(const Tensor<2, dim> &F, double pseudo_density=-1.0, double penalty=-1.0) const = 0;

    virtual SymmetricTensor<4, dim> GetSpatialElasticityTensor(const Tensor<2, dim> &F, double pseudo_density=-1.0, double penalty=-1.0) const = 0;

    virtual Tensor<2, dim> GetPiolaStress(const Tensor<2, dim> &F, double pseudo_density=-1.0, double penalty=-1.0) const = 0;

    virtual SymmetricTensor<2, dim> GetSecondPiolaStress(const Tensor<2, dim> &F, double pseudo_density=-1.0, double penalty=-1.0) const = 0;

    virtual SymmetricTensor<2, dim> GetCauchyStress(const Tensor<2, dim> &F, double pseudo_density=-1.0, double penalty=-1.0) const = 0;

    virtual SymmetricTensor<2, dim> GetKirchoffStress(const Tensor<2, dim> &F, double pseudo_density=-1.0, double penalty=-1.0) const = 0;

    inline SymmetricTensor<4, dim> GetElasticityTensorDensitySens(const Tensor<2, dim> &F, double pseudo_density){
      SymmetricTensor<4, dim> elasticity = GetLagrangianElasticityTensor(F);
      SymmetricTensor<4, dim> elasticity_tensor_sensitivity = GetPhysicalDensityDer(pseudo_density, _penalty) * elasticity;
      return elasticity_tensor_sensitivity;
    }

  protected:
    /// The Lame parameter \f$ \mu \f$
    const double _mu;
    /// The Lame parameter \f$ \lambda \f$
    const double _lambda;
    const double _density, _penalty;
  };


  template<int dim>
  class MaterialNeoHookeCompressible : public NonLinElasticMaterial<dim> {
  public:
    MaterialNeoHookeCompressible(Data &data_);

    /*! Strain energy density
     * \f$ \Psi^{NH}\left( \mathbf{C} \right)
     * = \frac{\mu}{2} \left[ I_C - 3 \right] -
     * \mu {ln}\left( J\right) + \frac{\lambda}{2}
     * {ln}^2 \left( J \right) \f$
     */
    virtual double GetStrainEnergyDensity(const Tensor<2, dim> &F) const override;

    /*! A function to compute and return the Lagrangian elasticity tensor
    * This is obtained by pull back of spatial  elasticity tensor
    * \f$ \mathbf{L} = \mathbf{F}^T \cdot \mathcal{E} \cdot \mathbf{F}   \f$
    */
    virtual SymmetricTensor<4, dim> GetLagrangianElasticityTensor(const Tensor<2, dim> &F, double pseudo_density=-1.0, double penalty=-1.0) const override;

    /*! A function to compute and return the Spatial elasticity tensor
    * \f$ \mathcal{E} = (\lambda / J) \left[ \mathbf{1} \otimes \mathbf{1} \right]
    *                 + 2 (\mu - ln(J)) / J \mathbf{1}^{sym} \f$
    */
    virtual SymmetricTensor<4, dim> GetSpatialElasticityTensor(const Tensor<2, dim> &F, double pseudo_density=-1.0, double penalty=-1.0) const override;

    /*! A function to compute and return the Piola Stress \f$ \mathbf{P}
    * =  \mathbf{F} \cdot \mathbf{S} \f$
    */
    virtual Tensor<2, dim> GetPiolaStress(const Tensor<2, dim> &F, double pseudo_density=-1.0, double penalty=-1.0) const override;

    /*! A function to compute and return the 2nd Piola Stress \f$ \mathbf{S}
    * =  \mu \left[ \mathbf{I} - \mathbf{C}^{-1} \right]
    * + \lambda ln(J) \mathbf{C}^{-1}  \f$
    */
    virtual SymmetricTensor<2, dim> GetSecondPiolaStress(const Tensor<2, dim> &F, double pseudo_density=-1.0, double penalty=-1.0) const override;

    /*! A function to compute and return the Cauchy stress
    * \f$ \mathbf{\sigma} =  \left( 1/J \right) \mathbf{F} \cdot \mathbf{S} \cdot \mathbf{F}^T \f$
    */
    virtual SymmetricTensor<2, dim> GetCauchyStress(const Tensor<2, dim> &F, double pseudo_density=-1.0, double penalty=-1.0) const override;

    /*! A function to compute and return the Kirchhoff stress \f$ \mathbf{\tau}
    * = J \mathbf{\sigma} \f$
    */
    virtual SymmetricTensor<2, dim> GetKirchoffStress(const Tensor<2, dim> &F, double pseudo_density=-1.0, double penalty=-1.0) const override;
  };

  template<int dim>
  class MaterialStVenant : public NonLinElasticMaterial<dim> {
  public:
    MaterialStVenant(Data &data_);

    /*! Strain energy density
     * \f$ \Psi^{SV}\left( \mathbf{E} \right)
     * = \frac{\lambda}{2} \left[ E : \mathbf{I} \right]
     *  + \mu \left[ E : E \right] \f$ 
     */
    virtual double GetStrainEnergyDensity(const Tensor<2, dim> &F) const override;

    /*! A function to compute and return the Lagrangian elasticity tensor
    * \f$ \mathbf{L} =  \lambda \left[ \mathbf{1} \otimes \mathbf{1} \right]
    *                  + 2 (\mu) \mathbf{1}^{sym} \f$
    */
    virtual SymmetricTensor<4, dim> GetLagrangianElasticityTensor(const Tensor<2, dim> &F, double pseudo_density=-1.0, double penalty=-1.0) const override;

    /*! A function to compute and return the Lagrangian elasticity tensor
    * \f$ \mathbf{L} =  \lambda \left[ \mathbf{1} \otimes \mathbf{1} \right]
    *                  + 2 (\mu) \mathbf{1}^{sym} \f$
    */
    virtual SymmetricTensor<4, dim> GetSpatialElasticityTensor(const Tensor<2, dim> &F, double pseudo_density=-1.0, double penalty=-1.0) const override;

    /*! A function to compute and return the Piola Stress \f$ \mathbf{P}
    * =  \mathbf{F} \cdot \mathbf{S} \f$
    */
    virtual Tensor<2, dim> GetPiolaStress(const Tensor<2, dim> &F, double pseudo_density=-1.0, double penalty=-1.0) const override;

    /*! A function to compute and return the 2nd Piola Stress \f$ \mathbf{S}
    * =  2 \mu \mathbf{E}
    * + \lambda \left[ \mathbf{E} : mathbf{1} \right]  \f$
    */
    virtual SymmetricTensor<2, dim> GetSecondPiolaStress(const Tensor<2, dim> &F, double pseudo_density=-1.0, double penalty=-1.0) const override;

    /*! A function to compute and return the Cauchy stress
    * \f$ \mathbf{\sigma} =  \left( 1/J \right) \mathbf{F} \cdot \mathbf{S} \cdot \mathbf{F}^T \f$
    */
    virtual SymmetricTensor<2, dim> GetCauchyStress(const Tensor<2, dim> &F, double pseudo_density=-1.0, double penalty=-1.0) const override;

    /*! A function to compute and return the Kirchhoff stress \f$ \mathbf{\tau}
    * = J \mathbf{\sigma} \f$
    */
    virtual SymmetricTensor<2, dim> GetKirchoffStress(const Tensor<2, dim> &F, double pseudo_density=-1.0, double penalty=-1.0) const override;
  };


  template<int dim>
  class MaterialElastoPlastic {
  public:
    MaterialElastoPlastic(Data &data_);

  private:
    /// Lame and material parameters
    /// The Lame parameter \f$ \lambda \f$
    const double _lambda;
    /// The Lame parameter \f$ \mu \f$
    const double _mu;
    /// The Lame parameter \f$ \kappa \f$
    const double _kappa;

    const double _isotropic_hardening_K;

    const double _yield_stress;
  public:


    //Refer section 3.5.3 in Mat Mod notes

    SymmetricTensor<2, dim> GetVolumetricStress(const SymmetricTensor<2, dim> &strain);

    SymmetricTensor<2, dim> GetDeviatoricStressFromStrain(const SymmetricTensor<2, dim> &strain, const SymmetricTensor<2, dim> &plastic_strain);

    SymmetricTensor<2, dim> GetDeviatoricStressCorrector(const SymmetricTensor<2, dim> &dev_stress_n, const double &delta_lambda);

    double GetResidualStress(const double &hardening_alpha);

    double GetYieldFunction(const SymmetricTensor<2, dim> &dev_stress_n, const double &residual_stress);

    double GetLagrangeLambda(const double &yield_function);

    SymmetricTensor<4, dim> GetElastoPlasticTangentModulus(const SymmetricTensor<2, dim> &dev_stress_n, const double &delta_lambda);

    SymmetricTensor<4, dim> GetElastoPlasticTangentModulus();

  };
    
  } // end of namespace StructuralOptimization
