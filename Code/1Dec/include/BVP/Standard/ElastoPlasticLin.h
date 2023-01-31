#pragma once

// C++ headers

// Deal.II headers

// Project headers
#include <BVP_.h>
#include <Material.h>

namespace StructuralOptimization {

  template<int dim>
  class ElastoPlasticLin : public BVP_<dim> {
  public:
    ElastoPlasticLin(Parameter &, Mesh<dim> &);

    ~ElastoPlasticLin();

    virtual void Run(const unsigned int mode = 0) override;

    virtual Vector<double> GetPostprocessingData(unsigned int &data_flag) override;

  private:

    void _SetupSystem();

    void _DirichletBC();

    void _AssembleSystem();

    void _AssembleRhs();

    void _SolveSystem();

    void _OutputResults(const unsigned int cycle);

    FESystem<dim> _fe;

    MaterialElastoPlastic<dim> _mat;

    void _SetupQPointHistory();

    void _UpdateQPointHistory();

    void _AssembleSmoothingRhs(unsigned int);

    void _UpdatePostprocessingData(unsigned int);

    void _Postprocess();

    void _RadialReturn();

    LA::MPI::Vector _solution_delta; // soution in each load step.

    // Struct that stores the information at a specific quadrature point
    struct QPointHistory {
      SymmetricTensor<4, dim> elasticity_tensor;
      SymmetricTensor<2, dim> sym_grad_U;
      SymmetricTensor<2, dim> plastic_strain;
      SymmetricTensor<2, dim> stress;
      double alpha;
      double residual_stress;
      double yield;
      double vm_stress;
    };
    std::vector<QPointHistory> quadrature_point_history;
    //---------------------------------------------------

    DataOutput<dim, DomainParallelTriaType<dim>, DoFHandler<dim>> bvp_output;
    unsigned int cycle = 0;
    /**
    * @brief Struct to hold all the post processing data.
    */
    struct PostprocessingData {
      Vector<double> domain_strain11;
      Vector<double> domain_strain12;
      Vector<double> domain_strain22;
      Vector<double> domain_strain13;
      Vector<double> domain_strain23;
      Vector<double> domain_strain33;
    } postprocessing_data;

    enum {
      e_alpha = 2100,
      e_residual_stress = 2101,
      e_yield = 2102,
    };

  }; // end of ElastoPlasticLin class

} // end of StructuralOptimization namespace
