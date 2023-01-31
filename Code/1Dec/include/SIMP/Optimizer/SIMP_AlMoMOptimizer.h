#pragma once

// C++ headers

#include <SIMP_Optimizer_.h>

namespace StructuralOptimization {

  /**
   * @brief Optimizer of constrained minimization problem. 
   * Augmented Lagrangian Methods of Multipliers (Rockafellar, R.T.: The multiplier method of Hestenes and Powell applied to convex programming. Journal of Optimization Theory and applications 12(6), 555–562 (1973).). 
   * This optimizer can solve min / max problem with inequality constraints. In this algorithm the lagrange multipliers and the penalty terms are initialized by the user, using which
   * an unconstrained optimization problem is formed. The unconstrained optimization problem is solved using Armijo backtracking line seach method.
   * To use the optimizer specify the convergence tolerances, penalty parametes and step length parametes.
   * 
   * These are the recommended choices.
   * AL subproblem convergence tolerance       = 5e-3 <br>
   * Constraint violation tolerance            = 1e-5 <br>
   * Design change tolerance                   = 1e-3 <br>
   * Max number of AL subproblem iterations    = 50 <br>
   * Max number of lagrange multiplier updates = 20 <br>
   * Augmented lagrange penalty                = 1.0 <br>
   * Lagrange multiplier initial value         = 1.0 <br>
   * 
   * Armijo line search mu                     = 1e-4 <br>
   * Step length contraction factor            = 0.5 <br>
   * Max number of contraction                 = 10 <br>
   * 
   */
  template<int dim>
  class SIMP_AlMoMOptimizer : public SIMP_Optimizer_<dim> {
  public:

    /**
     * @brief Construct a new SIMP_AlMoMOptimizer object.
     * 
     * @param par_ 
     * @param mesh_ 
     * @param bvp_ 
     */
    SIMP_AlMoMOptimizer(Parameter &par_, Mesh<dim> &mesh_, BVP_<dim> &bvp_);

    ~SIMP_AlMoMOptimizer() = default;

    virtual void Run() override;

    virtual void UpdateAlMoMLagrangeAndPenaltyValue();

    virtual std::map<unsigned int, double> GetRawInitialConstraintValues(){
      std::map<unsigned int, double> result;
      for(auto& [id,val] : _raw_initial_response_values){
        if(std::find(this->_data.constraints_id.begin(),
                     this->_data.constraints_id.end(),
                     id) != this->_data.constraints_id.end() &&
                     std::find(this->_data.simp_responses_to_ignore.begin(),
                     this->_data.simp_responses_to_ignore.end(),
                     id) == this->_data.simp_responses_to_ignore.end())
          result[id] = val;
      }

      return result;
    }

  private:

    /**
     * @brief Function to initialize the Optimizer parameters, here help variables such as
     * SIMP_AlMoMOptimizer::_opt_iteration, SIMP_AlMoMOptimizer::_n_constraints are initialized.
     * Logging variables such as SIMP_AlMoMOptimizer::convergence_history is initialized with header.
     * Optimization penalty variables such as SIMP_AlMoMOptimizer::lambda , SIMP_AlMoMOptimizer::_macauly_theta and SIMP_AlMoMOptimizer::al_penalty_c are initialized from the paramter file.
     * Optimization response variables such as SIMP_AlMoMOptimizer::_initial_response_values are initialized from the BVP solution.
     * Converge check variable SIMP_AlMoMOptimizer::previous_shape_design_major is initialized form the shape tria.
     */
    void _InitializeAlParameters();

    /**
     * @brief Function to update the Al Parametes. This is called after each minor interation. In this function,
     * penalty variables SIMP_AlMoMOptimizer::lambda and SIMP_AlMoMOptimizer::al_penalty_c gets updated. Also the design change is updated in the variable SIMP_AlMoMOptimizer::previous_shape_design_major.
     * Finally the setplength parameter SIMP_AlMoMOptimizer::_current_shape_step_length is updated based the number of contraction in the backtracking.
     */
    void _UpdateAlParameters();

    /**
     * @brief Function to compute the Al response values from the SIMP_AlMoMOptimizer::response_handler. Here the response values
     * are normalized and the variabled SIMP_AlMoMOptimizer::_modified_response_values and SIMP_AlMoMOptimizer::_macauly_theta are updated. Finally the
     * SIMP_AlMoMOptimizer::_al_value is computed.
     *  This function is called in SIMP_AlMoMOptimizer::_BacktrackingArmijoLineSearchShape() and in each minor iteration.
     */
    void _ComputeAlValue();


    /**
     * @brief Function to compute the Al density sensitivity. Here first the sensitivity data is retrieved form the SIMP_AlMoMOptimizer::this->response_handler,
     * then they are normalized wrt to SIMP_AlMoMOptimizer::_initial_response_values and updated in SIMP_AlMoMOptimizer::_modified_density_gradients.
     * Finally the SIMP_AlMoMOptimizer::_al_density_sensitivity is computed. This function is called in each minor iteration.
     */
    void _ComputeAlDensitySensitivity();

    /**
     * @brief Function to set the SIMP_AlMoMOptimizer::_density_descent_direction.
     * It is computed using filtering in SIMP_Optimizer::_regularization.
     */
    void _SmoothingAlSensitivity();

    /**
     * @brief Function to perform Armijo Line seach to determine step length parameter for density update.
     * SIMP_AlMoMOptimizer::_current_step_length is reduced until the Armijo condition is satisfied or till SIMP_AlMoMOptimizer::max_contractions is reached.
     * The density is also updated at the end of the function.
     */
    void _BacktrackingArmijoLineSearchDensity();

    /**
     * @brief Function to check minor(optimization sub problem) convergence. The problem is converged when first order stationary
     * condition (i.e. SIMP_AlMoMOptimizer::_al_shape_sensitivity.l2_norm() * SIMP_AlMoMOptimizer::_current_shape_step_length < tol) is satisfied for 2 consecutive iterations
     * This function also does the convergence history logging.
     */
    void _MinorConvergenceCheck();

    /**
     * @brief Function to check the major convergence. Check is performed based on design change.
     */
    void _MajorConvergenceCheck();


    /**
     * @brief Function to add density-based sensitivity data to output.
     */
    void _AddDensityDataToOutput(DataOutput<dim, DomainParallelTriaType<dim>, DoFHandler<dim>> &output);

    /**
     * @brief Function to add density-based sensitivity data to output.
     */
    void _AddFractionDataToOutput();

    /**
     * @brief Function to print convergence to terminal.
     */
    void _PrintToConsole(const std::string&);

    /**
     * @brief Function to write convergence log.
     */
    void _WriteConvergenceHistory();


    /**
     * Function to compute number of design cells, number of solid cells, number of void cells, and number of grey cells.
     */
    void _ComputeDensityStatistics();


    MPI_Comm &mpi_communicator;
    const unsigned int &this_mpi_process;
    ConditionalOStream &pcout;
    TimerOutput &compute_timer;

    //-------------COMMON DATA----------------------------------
    const double _contraction_factor;

    unsigned int major_convergence = 0; /// major convergence flag
    bool grey_threshold_termination_check = false;

    unsigned int opt_iteration = 0, /// lagrange_update_iter+al_iter. This will be reset for each refinement
    total_iteration = 0,/// this will include also the shape ref iterations.
    major_iteration = 0, /// lagrange update iterations
    minor_iteration = 0, /// augmented lagrange problem iterations
    n_contraction = 0;

    unsigned int _n_constraints = 0;
    std::map<unsigned int, double> lambda; /// lagrange multipliers for constraints, map<response_id, value>
    double al_penalty_c = 0.0; /// penalty for augmented lagrange function

    std::map<unsigned int, double> _initial_response_values;
    std::map<unsigned int, double> _raw_initial_response_values;
    std::map<unsigned int, double> _final_response_values;
    std::map<unsigned int, double> _current_raw_response_values;

    std::map<unsigned int, double> _modified_response_values;
    std::map<unsigned int, double> _macauly_theta; /// part of al algorithm to handle constraints.
    double _al_value = 0.0;

    /// information to print convergence history
    /// the keys are: {"major_iteration", "minor_iteration", this->_data.responses[i],
    ///                "al_value", "step_length", "n_contractions",
    ///               "lambda_"+std::to_string(i), al_penalty_c,
    ///                "macauly_theta_" + std::to_string(i),
    ///                "kkt_l2_norm" , "kkt_infinity_norm"}
    std::map<std::string, std::vector<double>> convergence_history;

    // Convergence flags
    unsigned int minor_convergence = 0;

    //-----------------------------------DENSITY DATA------------------------------------
    // Design change measures

    double optimality_check = 0.0;
    double max_optimality_check = 0.0;

    double als_kkt = 0.0;
    unsigned int n_design_cells = 1, n_solid_cells = 0, n_void_cells = 0, n_grey_cells = 0;

    const double _initial_step_length;
    double _current_step_length;
    double _step_length_multiplier = 0.0;
    int contraction_level;
    int contraction_level_during_convergence;

    /// Density design update vector
    std::map<CellId, double> current_density_design_update;

    std::map<unsigned int, std::map<CellId, double>> _current_raw_density_gradients;
    std::map<unsigned int, std::map<CellId, double>> _modified_density_gradients;

    std::map<CellId, double> _al_density_sensitivity; /// this is al density sensitivity
    std::map<CellId, double> _smooth_al_density_sensitivity; /// this is smooth al density sensitivity
    std::map<CellId, double> _density_descent_direction; /// this is the actual density design update
    //-----------------------------------------------------------------------------------

    //-----------------------------------FRACTION DATA-----------------------------------
    // Design change measures

    std::map<CellId, double> current_fraction_design_update;

    std::map<unsigned int, std::map<CellId, double>> _current_raw_fraction_gradients;
    std::map<unsigned int, std::map<CellId, double>> _modified_fraction_gradients;

    std::map<CellId, double> _al_fraction_sensitivity; /// this is al fraction sensitivity
    std::map<CellId, double> _smooth_al_fraction_sensitivity; /// this is smooth al fraction sensitivity
    std::map<CellId, double> _fraction_descent_direction; /// this is the actual fraction design update

    //-----------------------------------------------------------------------------------
  };

}
