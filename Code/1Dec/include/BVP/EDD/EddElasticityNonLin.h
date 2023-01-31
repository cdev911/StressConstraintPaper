#pragma once

// C++ headers

// Deal.II headers

// Project headers
#include <EddBVP_.h>
#include <Material.h>

namespace StructuralOptimization {

  template<int dim>
  class EddElasticityNonLin : public EddBVP_<dim> {
    /**
     * @brief NonLinear elasticity BVP solver in embedded domain setting. Strong form of NonLinear elasticity BVP
     * \f$ -div(\mathbf{\sigma(\mathbf{u})}) = \mathbf{f} \qquad in \ \Omega \qquad Balance \ Equation\f$
     * \f$ \mathbf{\sigma(\mathbf{u})} = \mathbf{C(\mathbf{u})} : \mathbf{\epsilon} \qquad Constitutive \ relation\f$
     * \f$ \mathbf{\epsilon} = 0.5 \left[ \nabla \mathbf{u} + \nabla \mathbf{u} ^\top \right] \f$
     * \f$ \mathbf{u} = \overline{\mathbf{u}} \qquad on \ \partial \Omega_D \qquad Dirichlet \ BC \f$
     * \f$ \mathbf{\sigma(\mathbf{u})} \cdot \mathbf{n} = \overline{\mathbf{t}} \qquad on \ \partial \Omega_N \qquad \ Neumann BC \f$
     */
  public:
  /// Constructor
    EddElasticityNonLin(Parameter &, Mesh<dim> &);

    /// Destructor
    ~EddElasticityNonLin();

    /// Solves the BVP.
    void Run() override;

    /**
     * Given an enumerator index corresponding to the requested scalar quantity,
     * this function returns a a Vector<double> of size corresponding to the number of nodes,
     * for which this quantity is available. 
     */
    Vector<double> GetPostprocessingData(unsigned int &) override;

    Vector<double> GetShapePostprocessingData(unsigned int &data_flag) override;

    virtual hp::FECollection<dim> GetBaseFE() override;

  private:

    /**
     * @brief Function to setup all the finite element and the linear algebra objects.
     */
    void _SetupSystem();

    /**
     * @brief Sets up #quadrature_point_history object to log the quadrature point data.
     */
    void _SetupQPointHistory();

    /**
     * @brief Function to compute the quadrature point data specified in #QPointHistory.
     */
    void _UpdateQPointHistory();

    /**
     * @brief Assemble the tangent stiffness matrix and the interanal force vector to compute the residual. 
     * \f$ f_i^{int} = \int_{V^e} \nabla \mathbf{N_i} : \mathbf{P} dV  \f$
     * \f$ K_{i,j} = \int_{V^e} \left[ \nabla \mathbf{N_j}^\top \cdot \nabla \mathbf{N_i} \right]^{sym} : \mathbf{S} + \left[ \mathbf{F}^\top \cdot \nabla \mathbf{N_i} \right]^\top : \mathbf{L} : \left[\nabla \mathbf{N_j} ^\top \cdot \mathbf{F} \right] dV  \f$
     */
    void _AssembleSystem();

    /**
    * @brief Function to consider spring stiffness for compliant mechanism.
    * \f$ S_{i,j} = k_s \int_{V^e} \mathbf{N}_i \cdot \mathbf{N}_j dV \f$
    */
    void _SpringStiffnessMatrix();

        /**
     * @brief Function to weakly impose Dirichlet boundary condition. Adds a penalty matrix with entry
     * TODO: cdev write the equation.
     */
    void _DirichletPenaltyMatrix();

    /**
     * @brief Assemble force vector. Performs surface integral over the shape segment cutting the base cells. 
     */
    void _AssembleRhs();

    /**
     * @brief Function to perform surface integral over the segment formed from segment_p1 and segment_p2 in case of 2D.
     * or surface integral over the surface formed by subtriangulation. Finally the results are in cell_rhs.
     * 
     * @param cell 
     * @param segment_p1 
     * @param segment_p2 
     * @param subtriangulation 
     * @param id 
     * @param cell_rhs 
     */
    void _IntegrateCellRhs(typename hp::DoFHandler<dim>::active_cell_iterator &cell,
                           Point<dim> &segment_p1, Point<dim> &segment_p2,
                           std::vector<std::vector<Point<dim>>> &subtriangulation,
                           unsigned int &id,
                           Vector<double> &cell_rhs);

    /*!Compute the total solution including the current, possibly not yet converged solution_delta.
     *This becomes useful for the Newton-Raphson method. This return the local solution of each proc.*/
    Vector<double> _GetTotalSolution(const LA::MPI::Vector &solution_delta) const;

    /*!Compute the L2-norm of the residual vector without considering constraint degrees of freedom. */
    double _GetErrorResidual();

    /**
     * @brief Function to solve the linear system of equation. The solution is updated in newton_update.
     * 
     * @param newton_update 
     */
    void _SolveNewtonUpdate(LA::MPI::Vector &newton_update);

    /**
     * @brief Function to solve the non linear equation using Newton Raphson solution scheme.
     * In each iteration of the scheme the residual and the tangent stiffness matrix is updated and linear system is 
     * solved for the incremental solution. The procedure continues till the residual is smaller than tolerance. 
     */
    void _SolveLoadStepNR();

    /**
     * @brief Function to write the output.
     * 
     * @param cycle 
     */
    void _OutputResults(const unsigned int cycle);

    /**
     * @brief Function to perform post processing. This function loops over the post processing flags
     * and calls the projction functions to compute and finally updates the data.
     */
    void _Postprocess();

    /**
     * @brief Assemble RHS with data corresponding to assembly_flag.
     * @param assembly_flag 
     */
    void _AssembleSmoothingRhs(unsigned int);

    /**
     * @brief Updates data in #postprocessing_data object based on the assembly_flag.
     * @param assembly_flag 
     */
    void _UpdatePostprocessingData(unsigned int);

    void _UpdateShapePostprocessingData(unsigned int assembly_flag);

    void _AssembleShapeSmoothingRhs(std::vector<unsigned int> &enum_indices);

    void _PostprocessShape();

    void _IntegrateBaseCellShapeSmoothingRhs(std::vector<unsigned int> &enum_indices,
                                             typename hp::DoFHandler<dim>::active_cell_iterator &cell,
                                             Point<dim> &segment_p1, Point<dim> &segment_p2,
                                             std::vector<std::vector<Point<dim>>> &subtriangulation,
                                             Point<dim> &v1, Point<dim> &v2, Point<dim> &v3,
                                             Point<dim> &anchor,
                                             double &shape_cell_measure,
                                             std::map<unsigned int,double> &base_cell_rhs_densities);

    std::map<unsigned int, Vector<double>> _enum_shape_smoothing_rhs;

    MPI_Comm &mpi_communicator;
    const unsigned int &n_mpi_processes;
    const unsigned int &this_mpi_process;
    ConditionalOStream &pcout;
    TimerOutput &compute_timer;

    FESystem<dim> _fe_void;
    FESystem<dim> _fe_solid;
    FESystem<dim - 1, dim> _fe_shape;

    hp::FECollection<dim> _fe_collection;

    std::unique_ptr<NonLinElasticMaterial<dim>> _nl_mat;
    std::unique_ptr<MaterialLinElastic<dim>> _l_mat;

    DataOutput<dim, BaseTriaType<dim>, hp::DoFHandler<dim>> bvp_output;

    LA::MPI::Vector _solution_delta; /// soution in each load step.
    LA::MPI::Vector _newton_update; /// solution of each newton raphson step

    // This is declared as a class variable so that we can use it to decide the load fraction for neumann conditions
    int newton_iteration = 0;
    int opt_iteration = 0;
    double curr_load = 1.0;
    double accum_load = 0.0;
    double init_load = 1.0;
    int load_step;

    int terminate_loadstep = 0;

    Errors error_NR;

    /// Struct that stores the information about stress, strain, etc. at a specific quadrature point
    struct QPointHistory {
      SymmetricTensor<2, dim> sym_grad_U;
      Tensor<2, dim> F;
      SymmetricTensor<2, dim> E;
      SymmetricTensor<2, dim> S;
      SymmetricTensor<2, dim> cauchy_s;
      double strain_energy;
    };

    /// Vector of quadrature point history for all quadrature points of the base.
    std::vector<QPointHistory> quadrature_point_history;

    /**
     * @brief Struct to hold all the post processing data.
     */
    struct PostprocessingData {
      Vector<double> sym_grad_U11;
      Vector<double> sym_grad_U12;
      Vector<double> sym_grad_U22;
      Vector<double> sym_grad_U13;
      Vector<double> sym_grad_U23;
      Vector<double> sym_grad_U33;
      Vector<double> E11;
      Vector<double> E12;
      Vector<double> E22;
      Vector<double> E13;
      Vector<double> E23;
      Vector<double> E33;
      Vector<double> F11;
      Vector<double> F12;
      Vector<double> F21;
      Vector<double> F22;
      Vector<double> F13;
      Vector<double> F23;
      Vector<double> F31;
      Vector<double> F32;
      Vector<double> F33;
      Vector<double> S11;
      Vector<double> S12;
      Vector<double> S22;
      Vector<double> S13;
      Vector<double> S23;
      Vector<double> S33;
      Vector<double> cauchy11;
      Vector<double> cauchy12;
      Vector<double> cauchy22;
      Vector<double> cauchy13;
      Vector<double> cauchy23;
      Vector<double> cauchy33;
      Vector<double> strain_energy;
      Vector<double> vm_stress;
      Vector<double> comp_topo;
    } postprocessing_data;

    struct ShapePostprocessingData {
      Vector<double> shape_vm_stress;
    } shape_postprocessing_data;

  }; // end of ElasticityLin class

} // end of StructuralOptimization namespace
