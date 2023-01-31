#pragma once

// C++ headers

// Deal.II headers

// Project headers
#include <Response_.h>
#include <AdjointElasticityCompliantMechanism.h>


namespace StructuralOptimization {
  /**
   * Class to compute the max displacement response.
   * The response is defined as.
   * \f$ \mathbf{u} \cdot \mathbf{l} \f$
   * where \f$ \mathbf{l} \f$ is a vector with entries = 1 where we want to maximize the displacement.
   * and 0 everywhere else.
   * @tparam dim
   */
  template<int dim>
  class CompliantMechanismMaxU : public Response_<dim> {
  public:
    /// Constructor
    CompliantMechanismMaxU(Parameter &, Mesh<dim> &, EddBVP_<dim> &);

    /// Destructor
    ~CompliantMechanismMaxU();

    /// Function to get the response value, i.e. \f$ \mathbf{u} \cdot \mathbf{l} \f$
    double GetFunction() override;

    /// Function to run the appropriate adjoint problem.
    void RunAdjointBVP() override;

    /**
    * Function to get output data of adjoint problem.
    * @param output
    */
    virtual void GetAdjointOutputData(DataOutput<dim, BaseTriaType<dim>, hp::DoFHandler<dim>> &output);


    /**
     * Function to compute the shape gradient on a given cell.
     * We perform a surface integral over the segment formed by #segment_p1 and #segment_p2 in 2D.
     * Or over the surface formed by triangulation #subtriangulation in 3D.
     * In this case the sensitivity expression is:
     * \f$ \int_{\partial \mathcal{B}}
     * \nabla \mathbf{u}^a : \mathbf{\mathcal{C}} : \nabla \mathbf{u} dA \f$
     * @param cell
     * @param segment_p1
     * @param segment_p2
     * @param subtriangulation
     * @param v1
     * @param v2
     * @param v3
     * @param anchor
     * @param shape_cell_measure
     * @param base_cell_gradient_density
     */
    void IntegrateBaseCellShapeGradient(typename hp::DoFHandler<dim>::active_cell_iterator &cell,
                                   Point<dim> &segment_p1, Point<dim> &segment_p2,
                                   std::vector<std::vector<Point<dim>>> &subtriangulation,
                                   Point<dim> &v1, Point<dim> &v2, Point<dim> &v3,
                                   Point<dim> &anchor,
                                   double &shape_cell_measure,
                                   double &base_cell_gradient_density) override;

    /**
   * Computation of the density sensitivity for a given base cell.
   *
   * @param cell - base cell for which the gradient has to be integrated
   * @param base_cell_gradient_density - value to be computed
   */
    void ComputeCellDensityGradient(const typename hp::DoFHandler<dim>::active_cell_iterator &cell,
                                    double &base_cell_gradient_density);

    void ParseCommonData() override;

  protected:

    MPI_Comm &mpi_communicator;
    const unsigned int &n_mpi_processes;
    const unsigned int &this_mpi_process;
    ConditionalOStream &pcout;
    TimerOutput &compute_timer;

    AdjointElasticityCompliantMechanism<dim> adjoint_comp_mech;

  };

} // End of StructuralOptimization namespace
