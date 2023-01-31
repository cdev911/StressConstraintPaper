#pragma once

// C++ headers

// Deal.II headers

// Project headers
#include <EddBimorphPiezo_.h>

namespace StructuralOptimization {

  /**
   * Derives from EddBimorphPiezo_. Bimorph energy harvester with a substrate sandwiched between two piezoelectric
   * layers simulated in a linear static case. The piezoelectric layers are poled in opposite directions due
   * to electrodes being connected in series. The bottom electrode (bottom of the lower piezo layer) is grounded.
   * The inner electrodes (interfaces between the piezo layers and the substrate) are coupled,
   * therefore they exhibit just one potential DoF. The upper electrode is placed at the top of the upper
   * piezo layer. The Dirichlet boundary conditions (displacement and potential) are imposed weakly via
   * penalty method, the constraints on the electrodes however are imposed directly on the base nodes.
   *
   * @tparam dim
   */
  template<int dim>
  class EddBimorphPiezoStatic : public EddBimorphPiezo_<dim> {

  public:
    /// Constructor
    EddBimorphPiezoStatic(Parameter &, Mesh<dim> &);

    /// Destructor
    ~EddBimorphPiezoStatic();

    /// Solves the BVP.
    void Run() override;

    /**
     * Given an enumerator index corresponding to the requested scalar quantity,
     * this function returns a a Vector<double> of size corresponding to the number of nodes,
     * for which this quantity is available.
     */
    Vector<double> GetPostprocessingData(unsigned int &) override;

    Vector<double> GetShapePostprocessingData(unsigned int &data_flag) override{
      (void)data_flag;
      std::string err = (std::string)__FILE__ + ":" + std::to_string(__LINE__) + " Not implemented";
      throw std::runtime_error(err);
    }

  private:

    /**
     * This function sets up all the constraints imposed directly on the base nodes (as opposed to weakly imposed
     * Dirichlet boundary via penalty method). That is, hanging node constraints and electrode constraints.
     * By imposing the electrode constraints we mean reducing the number of potential degrees of freedom to just
     * one for each electrode, whereas the inner electrodes are coupled together due to series connection.
     * Therefore, there is just one potential DoF for both inner electrodes.
     *
     * Side note: We also create another constraints object to build the electrode constraints,
     * since there might be some conflicts with the hanging node constraints. We resolve these conflicts
     * by prioritizing the electrode constraints using the flag "right_object_wins" in the merge function.
     */
    void _SetupConstraints() override;

    /**
     * Setup sparsity pattern and initialize the system matrices and vectors.
     */
    void _SetupSystem() override;

    /**
     * @brief Sets up #quadrature_point_history object to log the quadrature point data.
     */
    void _SetupQPointHistory() override;

    /**
     * @brief Function to compute the quadrature point data specified in #QPointHistory.
     */
    void _UpdateQPointHistory();

    /**
     * @brief Assemble the stiffness matrix.
     * \f$ K_{i,j} = \int_{V^e} \nabla \mathbf{N}_i : \mathbf{C} : \nabla \mathbf{N}_j dV \f$
     */
    void _AssembleSystem();

    void _DirichletPenaltyMatrix();

    void _AssembleRhs();

    void _IntegrateCellRhs(typename hp::DoFHandler<dim>::active_cell_iterator &cell,
                           Point<dim> &segment_p1, Point<dim> &segment_p2,
                           std::vector<std::vector<Point<dim>>> &subtriangulation,
                           unsigned int &id,
                           Vector<double> &cell_rhs);

    void _SolveSystem();

    void _OutputResults(const unsigned int cycle);

    void _Postprocess();

    void _AssembleSmoothingRhs(unsigned int);

    void _UpdatePostprocessingData(unsigned int);

    MPI_Comm &mpi_communicator;
    const unsigned int &n_mpi_processes;
    const unsigned int &this_mpi_process;
    ConditionalOStream &pcout;
    TimerOutput &compute_timer;

    DataOutput<dim, BaseTriaType<dim>, hp::DoFHandler<dim>> bvp_output;

    /// Struct that stores the information about stress, strain and stiffness matrix at a specific quadrature point
    struct QPointHistory {
      SymmetricTensor<2, dim> sym_grad_U;
      Tensor<1, dim> grad_phi;
    };
    /// Vector of quadrature point history for all quadrature points of the base
    std::vector<QPointHistory> quadrature_point_history;

    struct PostprocessingData {
      Vector<double> base_sym_grad_U_11;
      Vector<double> base_sym_grad_U_12;
      Vector<double> base_sym_grad_U_22;
      Vector<double> base_grad_phi_1;
      Vector<double> base_grad_phi_2;
      Vector<double> base_sym_grad_U_13;
      Vector<double> base_sym_grad_U_23;
      Vector<double> base_sym_grad_U_33;
      Vector<double> base_grad_phi_3;
    } postprocessing_data;


  }; // end of EddBimorphPiezoStatic class

} // end of StructuralOptimization namespace
