#pragma once

// C++ headers

// Deal.II headers
#include <deal.II/lac/petsc_precondition.h>
#include <deal.II/lac/petsc_solver.h>
#include <deal.II/lac/slepc_solver.h>
#include <deal.II/lac/parpack_solver.h>

// Project headers
#include <EddBimorphPiezo_.h>
#include <Material.h>


namespace StructuralOptimization {

  /**
   * Derives from EddBimorphPiezo_. Bimorph energy harvester with a substrate sandwiched between two piezoelectric
   * layers simulated in an eigenvalue problem.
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
   * piezo layer. The Dirichlet boundary conditions (displacement and potential) are imposed weakly via
   * penalty method, the constraints on the electrodes however are imposed directly on the base nodes.
   *
   * @tparam dim
   */
  template<int dim>
  class EddBimorphPiezoNormalModes : public EddBimorphPiezo_<dim> {

  public:
    /// Constructor
    EddBimorphPiezoNormalModes(Parameter &, Mesh<dim> &);

    /// Destructor
    ~EddBimorphPiezoNormalModes();

    /// Solves the eigenvalue problems (for resonance and antiresonance frequencies).
    void Run() override;

    /**
     * Given an enumerator index corresponding to the requested scalar quantity,
     * this function returns a a Vector<double> of size corresponding to the number of nodes,
     * for which this quantity is available.
     *
     * Available data: \f$ \nabla \phi_r^0 ; \nabla \phi_a^0 \f$
     */
    Vector<double> GetPostprocessingData(unsigned int &) override;

    Vector<double> GetShapePostprocessingData(unsigned int &data_flag) override{
      (void)data_flag;
      std::string err = (std::string)__FILE__ + ":" + std::to_string(__LINE__) + " Not implemented";
      throw std::runtime_error(err);
    }

    void GetAllOutputData(DataOutput<dim, BaseTriaType<dim>, hp::DoFHandler<dim>> &output) override;

  private:

    /**
     * This function sets up all the constraints imposed directly on the base nodes (as opposed to weakly imposed
     * Dirichlet boundary via penalty method). That is, hanging node constraints and electrode constraints.
     * By imposing the electrode constraints we mean reducing the number of potential degrees of freedom to just
     * one for each electrode, whereas the inner electrodes are coupled together due to series connection.
     * Therefore, there is just one potential DoF for both inner electrodes.
     *
     * Whether the electrodes are short- or open-circuited, the upper electrode can be either constrained like
     * inner electrodes or grounded in the _DirichletPenaltyMatrix() function.
     *
     * Side note: We also create another constraints object to build the electrode constraints,
     * since there might be some conflicts with the hanging node constraints. We resolve these conflicts
     * by prioritizing the electrode constraints using the flag "right_object_wins" in the merge function.
     */
    void _SetupConstraints() override;

    /**
     * Sets up the sparsity pattern and initializes the matrices and vectors.
     */
    void _SetupSystem();

    void _SetupQPointHistory();

    void _UpdateQPointHistory();

    void _AssembleStiffnessMass();

    void _DirichletPenaltyMatrix();

    void _SolveSystem();

    void _OutputResults();

    void _Postprocess();

    void _AssembleSmoothingRhs(unsigned int);

    void _UpdatePostprocessingData(unsigned int);

    MPI_Comm &mpi_communicator;
    const unsigned int &n_mpi_processes;
    const unsigned int &this_mpi_process;
    ConditionalOStream &pcout;
    TimerOutput &compute_timer;

    enum CircuitType {
      e_short_circuit = 0,
      e_open_circuit = 1
    };
    unsigned int _circuit_type;

    DataOutput<dim, BaseTriaType<dim>, hp::DoFHandler<dim>> r_evp_output;
    DataOutput<dim, BaseTriaType<dim>, hp::DoFHandler<dim>> a_evp_output;

    /// Struct that stores the information about stress, strain and stiffness matrix at a specific quadrature point
    struct QPointHistory {
      SymmetricTensor<2, dim> sym_grad_eigvec;
      SymmetricTensor<2, dim> pseudo_stress;
      Tensor<1, dim> eigvec;
      Tensor<1, dim> grad_eigpotential;
      double eigpotential;
      double strain_energy;
    };
    /// Vector of quadrature point history for all quadrature points of the base
    std::vector<QPointHistory> quadrature_point_history;

    struct PostprocessingData {
      Vector<double> sym_grad_eigvec_11;
      Vector<double> sym_grad_eigvec_12;
      Vector<double> sym_grad_eigvec_22;
      Vector<double> sym_grad_eigvec_13;
      Vector<double> sym_grad_eigvec_23;
      Vector<double> sym_grad_eigvec_33;
      Vector<double> pseudo_stress_11;
      Vector<double> pseudo_stress_12;
      Vector<double> pseudo_stress_22;
      Vector<double> pseudo_stress_13;
      Vector<double> pseudo_stress_23;
      Vector<double> pseudo_stress_33;
      Vector<double> eigvec_1;
      Vector<double> eigvec_2;
      Vector<double> eigvec_3;
      Vector<double> grad_eigpotential_1;
      Vector<double> grad_eigpotential_2;
      Vector<double> grad_eigpotential_3;
      Vector<double> eigpotential;
      Vector<double> strain_energy;
    } r_postprocessing_data, a_postprocessing_data;


  }; // end of EddBimorphPiezoStatic class

} // end of StructuralOptimization namespace