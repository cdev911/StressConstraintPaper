#pragma once

// C++ headers

// Deal.II headers

// Project headers
#include <EddBVP_.h>
#include <Material.h>

namespace StructuralOptimization {

  /**
   * Abstract base class. Defines a common interface for all problems related to bimorph piezoelectric harvesters
   * with substrate layer. Derives from EddBVP_.
   *
   * The piezoelectric layers are poled in opposite directions due
   * to electrodes being connected in series. The bottom electrode (bottom of the lower piezo layer) is grounded.
   * The inner electrodes (interfaces between the piezo layers and the substrate) are coupled,
   * therefore they exhibit just one potential DoF. The upper electrode is placed at the top of the upper
   * piezo layer. The Dirichlet boundary conditions (displacement and potential) are imposed weakly via
   * penalty method, the constraints on the electrodes however are imposed directly on the base nodes.
   *
   * @tparam dim
   */
  template<int dim>
  class EddBimorphPiezo_ : public EddBVP_<dim> {

  public:
    /// Constructor
    EddBimorphPiezo_(Parameter &, Mesh<dim> &);

    /// Destructor
    virtual ~EddBimorphPiezo_() = default;

    virtual hp::FECollection<dim> GetBaseFE() override;

  protected:

    /**
     * Complete setup. This function calls all setup functions in this class.
     */
    void _Setup();

    /**
     * Based on the coordinate in the thickness direction of the cell center
     * we return 1 for piezo layer one, 2 for piezo layer two and 0 for the substrate.
     */
    unsigned int _CellIsPiezo(const double &position_thickness);

    bool _CellIsProofMass(const double &position_length);

    bool _PointIsProofMass(Point<dim> point);

    /**
     * Here we assign the active_fe_index based on whether a base cell is void (0), purely elastic (1) or
     * piezoelectric (2). We additionally distiguish between two piezo layers by assigning different
     * material IDs to them.
     */
    void _SetupActiveFEIndices();

    /**
     * Distribute the DoFs to the DoFHandler objects.
     */
    void _SetupDoFs();

    /**
     * This function finds the potential DoFs that belong to the electrodes and assigns them to the corresponding
     * vectors of indices #_inner_electrodes, #_upper_electrode and #_lower_electrode
     */
    void _SetupElectrodes();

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
    virtual void _SetupConstraints();

    /**
     * Setup sparsity pattern and initialize the system matrices and vectors.
     */
    virtual void _SetupSystem() = 0;

    /**
     * @brief Sets up #quadrature_point_history object to log the quadrature point data.
     */
    virtual void _SetupQPointHistory() = 0;


    MPI_Comm &mpi_communicator;
    const unsigned int &n_mpi_processes;
    const unsigned int &this_mpi_process;
    ConditionalOStream &pcout;
    TimerOutput &compute_timer;

    FESystem<dim> _fe_void;
    FESystem<dim> _fe_solid_elast;
    FESystem<dim> _fe_solid_piezo;
    FESystem<dim - 1, dim> _fe_shape;

    hp::FECollection<dim> _fe_collection;

    MaterialLinElastic<dim> _mat_elast;
    MaterialPiezo<dim> _mat_piezo;

    std::vector<unsigned int> _upper_electrode;
    std::vector<unsigned int> _lower_electrode;
    std::vector<unsigned int> _inner_electrodes;

  }; // end of EddBimorphPiezo_ class

} // end of StructuralOptimization namespace