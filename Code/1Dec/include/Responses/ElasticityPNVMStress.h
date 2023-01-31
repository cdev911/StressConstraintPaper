#pragma once

// C++ headers

// Deal.II headers

// Project headers
#include <Response_.h>
#include <AdjointElasticityPNVMStress.h>


namespace StructuralOptimization {
  /**
   * Class to compute the max displacement response.
   * The response is defined as.
   * \f$ f_p = \frac{1}{p} ln \left( \sum_{e=1}^{n_e}{\int_{V_e} exp \left( p \frac{ \sigma_{vm}  }{\overline \sigma_{vm}} \right) }  \right)  \f$
   * @tparam dim
   */
  template<int dim>
  class ElasticityPNVMStress : public Response_<dim> {
  public:
    /// Constructor
    ElasticityPNVMStress(Parameter &par_, Mesh<dim> &, EddBVP_<dim> &bvp_);

    /// Destructor
    ~ElasticityPNVMStress();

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
     * \nabla \mathbf{u}^a : \mathbf{\mathcal{C}} : \nabla \mathbf{u} + \sigma_{VM}^2 dA \f$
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

    void ParseCommonData() override;

  protected:

    void _ComputeHelpVariables();

    MPI_Comm &mpi_communicator;
    const unsigned int &n_mpi_processes;
    const unsigned int &this_mpi_process;
    ConditionalOStream &pcout;
    TimerOutput &compute_timer;
    MaterialLinElastic<dim> _mat;
    std::unique_ptr<NonLinElasticMaterial<dim>> _nl_mat;
    AdjointElasticityPNVMStress<dim> adjoint_pnvm;
    FESystem<dim> _fe_solid;
    FESystem<dim> _fe_void;
    hp::FECollection<dim> _fe_collection;

    double _integral_p_norm_vm = 0.0;
    double _sum_p_stress = 0.0;
    double _volume = 0.0;
    double _max_norm_vm_stress = 0.0;
    double _max_vm_stress = 0.0;

    /// Le, C., Norato, J., Bruns, T., Ha, C. and Tortorelli, D., 2010. Stress-based topology optimization for continua. Structural and Multidisciplinary Optimization, 41(4), pp.605-620.
    double _normalization_parameter = 0.0;
    bool _first_evaluation = true;
    double _previous_max_norm_vm_stress = 0.0;
    double _previous_function_value = 0.0;

  };

} // End of StructuralOptimization namespace
