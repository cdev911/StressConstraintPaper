#pragma once

// C++ headers

// Deal.II headers

// Project headers
#include <BimorphPiezo_.h>
#include <Material.h>

namespace StructuralOptimization {

  template<int dim>
  class BimorphPiezoStatic : public BimorphPiezo_<dim> {
  public:
    BimorphPiezoStatic(Parameter &, Mesh<dim> &);

    ~BimorphPiezoStatic();

    void Run(const unsigned int mode = 0) override;

  private:
    void _SetupSystem() override;

    void _AssembleSystem();

    void _AssembleRhs();

    void _SolveSystem();

    void _OutputResults();

    LA::MPI::Vector _solution;

    DataOutput<dim, DomainTriaType<dim>, hp::DoFHandler<dim>> bvp_output;

  }; // end of BimorphPiezoStatic class

} // end of StructuralOptimization namespace
