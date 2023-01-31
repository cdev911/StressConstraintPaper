#pragma once

// C++ headers

// Deal.II headers

// Project headers
#include <Response_.h>
#include <AdjointElasticityAlCMStress.h>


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
  class ALCompliantMechanismMaxUStress : public Response_<dim> {
  public:
    /// Constructor
    ALCompliantMechanismMaxUStress(Parameter &, Mesh<dim> &, EddBVP_<dim> &);

    /// Destructor
    ~ALCompliantMechanismMaxUStress();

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

    void LocalStressIntegrateBaseCellShapeGradient(typename hp::DoFHandler<dim>::active_cell_iterator &cell,
                                        Point<dim> &segment_p1, Point<dim> &segment_p2,
                                        std::vector<std::vector<Point<dim>>> &subtriangulation,
                                        Point<dim> &v1, Point<dim> &v2, Point<dim> &v3,
                                        Point<dim> &anchor,
                                        double &shape_cell_measure,
                                        double &base_cell_gradient_density) ;

    void GlobalPNormStressIntegrateBaseCellShapeGradient(typename hp::DoFHandler<dim>::active_cell_iterator &cell,
                                                   Point<dim> &segment_p1, Point<dim> &segment_p2,
                                                   std::vector<std::vector<Point<dim>>> &subtriangulation,
                                                   Point<dim> &v1, Point<dim> &v2, Point<dim> &v3,
                                                   Point<dim> &anchor,
                                                   double &shape_cell_measure,
                                                   double &base_cell_gradient_density) ;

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

    double _ComputeLocalStressSummation();

    double _ComputePnormStressSummation();

    std::map<unsigned int, double> _GetOutputSpringForces();

    MPI_Comm &mpi_communicator;
    const unsigned int &n_mpi_processes;
    const unsigned int &this_mpi_process;
    ConditionalOStream &pcout;
    TimerOutput &compute_timer;

    AdjointElasticityAlCMStress<dim> _adjoint_al_cm_stress;
    MaterialLinElastic<dim> _mat;
    std::unique_ptr<NonLinElasticMaterial<dim>> _nl_mat;

    bool _first_evaluation = true;

    double _al_penalty_r = 0.0, _max_al_penalty_r = 0.0;
    std::map<unsigned int, double> _slack_mu;
    unsigned n_vertices_previous = 0;

    double _integral_p_norm_vm = 0.0;
    double _volume = 0.0;
    double _outer_contribution_machauly_bracket = 0.0;
    double _pnorm_slack_mu = 0.0;

    double _max_vm_stress = 0.0;

    DataOutput<dim - 1, ShapeTriaType<dim>, DoFHandler<dim - 1, dim>> _shape_debug_output;
    unsigned int _cycle = 0;

    std::ofstream _logging;

  };

} // End of StructuralOptimization namespace
