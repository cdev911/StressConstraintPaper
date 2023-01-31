#pragma once

// C++ headers

// Deal.II headers
#include <deal.II/lac/sparse_direct.h>

// Project headers
#include <BVP_.h>
#include <Material.h>

namespace StructuralOptimization {

  template<int dim>
  class ElectroElasticityLin : public BVP_<dim> {
  public:
    ElectroElasticityLin(Parameter &, Mesh<dim> &);

    ~ElectroElasticityLin();

    virtual void Run(const unsigned int mode = 0) override;

  protected:
    void _SetupSystem();

    virtual void _SetupConstraints();

    void _SetupQPointHistory();

    void _UpdateQPointHistory();

    void _AssembleSystem();

    void _AssembleRhs();

    void _SolveSystem();

    void _AssembleSmoothingRhs(unsigned int);

    void _UpdatePostprocessingData(unsigned int);

    void _Postprocess();

    void _OutputResults(const unsigned int cycle);

    FESystem<dim> _fe;

    MaterialPiezo<dim> _mat;

    DataOutput<dim, DomainParallelTriaType<dim>, DoFHandler<dim>> bvp_output;

    // Struct that stores the information about stress, strain and stiffness matrix at a specific quadrature point
    struct QPointHistory {
      SymmetricTensor<2, dim> sym_grad_U;
      SymmetricTensor<2, dim> cauchy_stress;
      Tensor<1, dim> grad_phi;
      Tensor<1, dim> electric_displacement;
      double strain_energy;
      double electric_energy;
    };

    std::vector<QPointHistory> quadrature_point_history;

  }; // end of ElectroElasticityLin class

} // end of StructuralOptimization namespace
