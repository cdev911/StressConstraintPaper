#pragma once

// C++ headers

// Deal.II headers
#include <deal.II/lac/petsc_sparse_matrix.h>
#include <deal.II/lac/petsc_vector.h>
#include <deal.II/lac/petsc_precondition.h>
#include <deal.II/lac/petsc_solver.h>
#include <deal.II/lac/slepc_solver.h>


// Project headers
#include <BVP_.h>
#include <Material.h>

namespace StructuralOptimization {

  template<int dim>
  class NormalModes : public BVP_<dim> {
  public:
    NormalModes(Parameter &, Mesh<dim> &);

    ~NormalModes();

    virtual void Run(const unsigned int mode = 0) override;

  private:
    void _SetupSystem();

    void _SetupConstraints();

    void _AssembleStiffnessMass();

    void _Solve();

    void _OutputResults();

    void _CheckSpuriousEigenvalues();

    void _InitializeEigenvectors();

    void _CheckMassOrthonormality();

    //DomainTriaType<dim> &_tria_domain;
    FESystem<dim> _fe;
    DoFHandler<dim> _dof_handler;

    AffineConstraints<double> _constraints;

    PETScWrappers::MPI::SparseMatrix _stiffness_matrix;
    PETScWrappers::MPI::SparseMatrix _mass_matrix;
    std::vector<double> _eigenvalues;
    std::vector<PETScWrappers::MPI::Vector> _eigenvectors;
    const unsigned int _n_modes;

    MaterialLinElastic<dim> _mat;

    DataOutput<dim, DomainTriaType<dim>, DoFHandler<dim>> _bvp_output;

  }; // end of ElasticityLin class

} // end of StructuralOptimization namespace
