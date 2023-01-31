#pragma once

// C++ headers

// Deal.II headers

// Project headers
#include <Response_.h>

namespace StructuralOptimization {

  /**
   * The shape eigenvalue sensitivity is currently implemented for only for the lowest eigenvalue.
   * The user has a choice to either to work with an ordinary eigenvalue sensitivity or a target eigenvalue
   * sensitivity (via "Eigenvalue response type" parameter), which basically means a minimization of a difference
   * between the current eigenvalue and a target, user-specified eigenvalue.
   *
   * The material derivative of the eigenvalue is given by:
   *
   * \f{eqnarray*}{
   * \dot{\lambda} &=& - 2 \int_{\Gamma} \left[\nabla{\mathbf{\phi}} \mathbf{n}\right] \left[\mathbf{E} : \nabla{\mathbf{\phi}} \right] \cdot \mathbf{n} \left[\mathbf{\theta}  \cdot \mathbf{n} \right] \: dA\\
   * &+& \int_{\Gamma} \nabla{\mathbf{\phi}} : \mathbf{E} : \nabla{\mathbf{\phi}} \left[\mathbf{\theta}  \cdot \mathbf{n} \right] \: dA\\
   * &-& \int_{\Gamma} \lambda \rho \: \mathbf{\phi} \cdot \mathbf{\phi} \left[\mathbf{\theta}  \cdot \mathbf{n} \right] \: dA
   * \f}
   *
   *
   * @tparam dim
   */
  template<int dim>
  class Eigenvalue : public Response_<dim> {
  public:
    /// Constructor
    Eigenvalue(Parameter &, Mesh<dim> &, EddBVP_<dim> &);

    /// Destructor
    ~Eigenvalue();

    /**
     * @return Returns either the first eigenvalue or the difference between the first eigenvalue and a target eigenvalue.
     */
    double GetFunction() override;

    /**
     * Empty for this response.
     */
    void RunAdjointBVP() override {/* problem is self adjoint; */  }

    /**
     * Integration of the sensitivity density for a given base cell over the intersected shape geometry.
     *
     * @param cell - base cell for which the gradient has to be integrated
     * @param segment_p1 - (2D) first point of the integration segment
     * @param segment_p2 - (2D) second point of the integration segment
     * @param subtriangulation - (3D) a collection of subtriangles that define the intersection of the
     * considered adjacent shape cell and the base cell
     * @param v1 - (3D) first vertex of the adjacent shape cell tria ("half" of the adjacent shape cell).
     * Does not consider intersection
     * @param v2 - (3D) second vertex, see above.
     * @param v3 - (3D) third vertex, see above.
     * @param anchor - the node for which sensitivity is computed, equivalent to:
     *  2D: one of the segment points
     *  3D: one of the adjacent shape cell tria vertices
     * @param shape_cell_measure - (2D) length of the shape cell (line), used for computation of the N_anchor shape function
     * @param[out] base_cell_gradient_density - value to be computed. Scalar sensitivity contribution of:
     *  2D: segment line
     *  3D: subtriangulation
     *
     *  @see ResponseHandler._ComputeShapeGradients()
     */
    void IntegrateBaseCellShapeGradient(typename hp::DoFHandler<dim>::active_cell_iterator &cell,
                                   Point<dim> &segment_p1, Point<dim> &segment_p2,
                                   std::vector<std::vector<Point<dim>>> &subtriangulation,
                                   Point<dim> &v1, Point<dim> &v2, Point<dim> &v3,
                                   Point<dim> &anchor, double &shape_cell_measure,
                                   double &base_cell_gradient_density) override;

    /// Parses the eigenvalue and the first eigenvector
    void ParseCommonData();

  protected:

    MPI_Comm &mpi_communicator;
    const unsigned int &n_mpi_processes;
    const unsigned int &this_mpi_process;
    ConditionalOStream &pcout;
    TimerOutput &compute_timer;

    // Common data
    double _eigenvalue;
    Vector<double> _eigenvector;
  };

} // End of StructuralOptimization namespace
