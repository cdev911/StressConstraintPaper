#pragma once

// C++ headers

// Deal.II headers

// Project headers
#include <ElectroElasticityLin.h>

namespace StructuralOptimization {

  template<int dim>
  class HmgElectroElasticityLin : public ElectroElasticityLin<dim> {
  public:
    HmgElectroElasticityLin(Parameter &, Mesh<dim> &);

    ~HmgElectroElasticityLin();

    virtual void Run(const unsigned int mode = 0) override;
  private:
    void _SetupUnitTest();
    void _SetupConstraints();
    void _ComputeMacroscopicQuantities();
    void _ComputeEffectiveProperties();
    void _PrintEffectivePropertiesVoigt();
    void _WriteDataToFile();

    unsigned int _unit_test_counter = 0;
    SymmetricTensor<2, dim> _unit_strain;
    Tensor<1, dim> _unit_electric_field;

    std::vector<SymmetricTensor<2, dim>> macroscopic_cauchy_stresses;
    std::vector<Tensor<1, dim>> macroscopic_el_displacements;

    struct EffectiveProperties {
      SymmetricTensor<4, dim> effective_elasticity_tensor;
      Tensor<3, dim> effective_piezo_tensor, effective_piezo_tensor_transposed;
      Tensor<2, dim> effective_permittivity_tensor;
    } strain_charge, stress_charge, strain_voltage;

    std::vector<std::pair<double,double>> rve_borders;

  }; // end of HmgElectroElasticityLin class

} // end of StructuralOptimization namespace
