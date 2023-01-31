#pragma once

// C++ headers

// Deal.II headers
#include <deal.II/hp/dof_handler.h>
#include <deal.II/hp/fe_collection.h>
#include <deal.II/hp/fe_values.h>

#include <deal.II/fe/fe_nothing.h>

// Project headers
#include <BVP_.h>
#include <Material.h>

namespace StructuralOptimization {

  /**
   * Abstract base class. Defines a common interface for all problems related to bimorph piezoelectric harvesters
   * with substrate layer in the standard setting. Derives from BVP_.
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
  class BimorphPiezo_ : public BVP_<dim> {
  public:
    /// Constructor
    BimorphPiezo_(Parameter &, Mesh<dim> &);

    /// Destructor
    ~BimorphPiezo_();

  protected:
    /**
     * Complete setup. This function calls all setup functions in this class.
     */
    void _Setup();

    /**
     * Here we assign the active_fe_index based on whether a base cell is purely elastic (0) or
     * piezoelectric (1). We additionally distiguish between two piezo layers by assigning different
     * material IDs to them.
     */
    void _SetupActiveFEIndices();

    /**
     * Distribute the DoFs to the DoFHandler objects.
     */
    virtual void _SetupDoFs();

    /**
     * This function finds the potential DoFs that belong to the electrodes and assigns them to the corresponding
     * vectors of indices #_inner_electrodes, #_upper_electrode and #_lower_electrode
     */
    void _SetupElectrodes();

    /**
     * This function sets up the hanging node constraints and electrode constraints and grounds one of the electrodes.
     * By imposing the electrode constraints we mean reducing the number of potential degrees of freedom to just
     * one for each electrode, whereas the inner electrodes are coupled together due to series connection.
     * Therefore, there is just one potential DoF for both inner electrodes.
     */
    virtual void _SetupConstraints();

    /**
     * Setup sparsity pattern and initialize the system matrices and vectors.
     */
    virtual void _SetupSystem() = 0;

    //DomainTriaType<dim> &_tria_domain;

    FESystem<dim> _fe_elast;
    FESystem<dim> _fe_piezo;

    hp::FECollection<dim> _fe_collection;

    hp::DoFHandler<dim> _dof_handler;

    AffineConstraints<double> _constraints;

    MaterialLinElastic<dim> _mat_elast;
    MaterialPiezo<dim> _mat_piezo;

    std::vector<unsigned int> _upper_electrode;
    std::vector<unsigned int> _lower_electrode;
    std::vector<unsigned int> _inner_electrodes;
  };

} // end of StructuralOptimization namespace