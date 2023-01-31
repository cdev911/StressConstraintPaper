#pragma once

// C++ headers
#include <complex>

// Deal.II headers
#include <deal.II/lac/petsc_sparse_matrix.h>
#include <deal.II/lac/petsc_vector.h>
#include <deal.II/lac/petsc_precondition.h>
#include <deal.II/lac/petsc_solver.h>
#include <deal.II/lac/slepc_solver.h>
#include <deal.II/lac/parpack_solver.h>
#include <deal.II/lac/linear_operator.h>
#include <deal.II/lac/precondition.h>
#include <deal.II/lac/sparse_direct.h>
#include <deal.II/lac/petsc_block_sparse_matrix.h>

#include <deal.II/lac/trilinos_parallel_block_vector.h>
#include <deal.II/lac/trilinos_sparse_matrix.h>
#include <deal.II/lac/trilinos_block_sparse_matrix.h>
#include <deal.II/lac/trilinos_precondition.h>
#include <deal.II/lac/trilinos_solver.h>
#include <deal.II/lac/trilinos_linear_operator.h>

#include <deal.II/lac/solver_gmres.h>

#include <deal.II/lac/generic_linear_algebra.h>

#include<deal.II/lac/schur_complement.h>

// Project headers
#include <BimorphPiezo_.h>
#include <Material.h>

namespace StructuralOptimization {

  /**
   * Derives from BimorphPiezo_. Bimorph energy harvester with a substrate sandwiched between two piezoelectric
   * layers simulated in an eigenvalue problem in standard setting.
   *
   * In this class, the eigenvalue problem is evaluated twice, once for the <b>resonance frequencies</b>, that is when
   * the electrodes are short-circuited, i.e. we set the potential on the lower and upper electrode to 0.
   *
   * \f$
   * \varphi_r = 0
   * \f$
   *
   * The second eigenvalue problem solves for the <b>antiresonance frequencies</b>, that is when an open circuit is
   * considered, i.e. the lower electrode is grounded and the upper has the charge set to 0.
   *
   * \f$
   * \bar{\zeta} = 0
   * \f$
   *
   * The piezoelectric layers are poled in opposite directions due
   * to the electrodes being connected in series. The bottom electrode (bottom of the lower piezo layer) is grounded.
   * The inner electrodes (interfaces between the piezo layers and the substrate) are coupled,
   * therefore they exhibit just one potential DoF. The upper electrode is placed at the top of the upper
   * piezo layer.
   *
   * @tparam dim
   */
  template<int dim>
  class BimorphPiezoNormalModes : public BimorphPiezo_<dim> {
  public:
    /// Constructor
    BimorphPiezoNormalModes(Parameter &, Mesh<dim> &);

    /// Destructor
    ~BimorphPiezoNormalModes();

    void Run(const unsigned int mode = 0) override;

  private:
    /**
     * Distribute the DoFs to the DoFHandler objects.
     */
    void _SetupDoFs() override;

    /**
     * Sets up the sparsity pattern and initializes the matrices and vectors.
     */
    void _SetupSystem() override;

    /**
     * This function sets up hanging node constraints and electrode constraints.
     * By imposing the electrode constraints we mean reducing the number of potential degrees of freedom to just
     * one for each electrode, whereas the inner electrodes are coupled together due to series connection.
     * Therefore, there is just one potential DoF for both inner electrodes.
     *
     * Whether the electrodes are short- or open-circuited, the upper electrode can be either constrained like
     * inner electrodes or grounded.
     */
    void _SetupConstraints() override;

    void _AssembleStiffnessMass();

    void _SolveSystem();

    void _OutputResults();

    void _InitializeEigenvectors();

    void _CheckMassOrthonormality();

    enum CircuitType {
      e_short_circuit = 0,
      e_open_circuit = 1
    };
    unsigned int _circuit_type;

    LA::MPI::SparseMatrix _stiffness_matrix;
    LA::MPI::SparseMatrix _mass_matrix;

    unsigned int n_u, n_p;

    std::vector<double> _piezo_resonance_eigenvalues;
    std::vector<std::complex<double>> _resonance_arpack_eigenvalues;
    std::vector<LA::MPI::Vector> _piezo_resonance_eigenvectors;
    std::vector<LA::MPI::Vector> _resonance_arpack_vectors;
    std::vector<double> _piezo_antiresonance_eigenvalues;
    std::vector<std::complex<double>> _antiresonance_arpack_eigenvalues;
    std::vector<LA::MPI::Vector> _piezo_antiresonance_eigenvectors;
    std::vector<LA::MPI::Vector> _antiresonance_arpack_vectors;

    const unsigned int _n_modes;

    std::vector<IndexSet> locally_owned_dofs_per_block;
    IndexSet locally_owned_dofs;

    DataOutput<dim, DomainTriaType<dim>, hp::DoFHandler<dim>> _r_evp_output;
    DataOutput<dim, DomainTriaType<dim>, hp::DoFHandler<dim>> _a_evp_output;

  }; // end of BimorphPiezoNormalModes class

} // end of StructuralOptimization namespace
