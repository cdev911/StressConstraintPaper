// C++ headers

// Deal.II headers

// Project headers
#include <SIMP_AlMoMOptimizer.h>

namespace StructuralOptimization {
  using namespace dealii;

  template<int dim>
  SIMP_AlMoMOptimizer<dim>::SIMP_AlMoMOptimizer(Parameter &par_, Mesh<dim> &mesh_, BVP_<dim> &bvp_)
      : SIMP_Optimizer_<dim>(par_, mesh_, bvp_),
        mpi_communicator(par_.mpi_communicator),
        this_mpi_process(par_.this_mpi_process),
        pcout(par_.pcout),
        compute_timer(par_.compute_timer),
        _contraction_factor(par_.data.contraction_step_length),
        _initial_step_length(par_.data.initial_density_step_length) {}

  template<int dim>
  void SIMP_AlMoMOptimizer<dim>::_InitializeAlParameters() {

    this->_GetNonDesignId();

    //Initialize density parameters
    _current_step_length = _initial_step_length;
    contraction_level = 0;

    //Initial Pseudo density value to one
    for (const auto &cell : this->_mesh.domain_parallel->active_cell_iterators()) {
      if (!cell->is_locally_owned())
        continue;

      this->_pseudo_densities[cell->id()] = 1.0;
      if(this->_data.with_void)
        this->_pseudo_fraction[cell->id()] = 1.0;
    }
    this->_bvp.SetPseudoDensities(this->_pseudo_densities);
    if(this->_data.with_void)
      this->_bvp.SetPseudoFractions(this->_pseudo_fraction);

    this->_response_handler->RunBVP();
    this->_response_handler->RunAdjointBVP();

    opt_iteration = 0;

    convergence_history.clear();

    _n_constraints = this->_response_handler->GetNResponses() - this->_data.objectives_id.size();

    if (_n_constraints > this->_data.constraints_id.size())
      throw std::runtime_error("Number of constraints specified in constraints_id is less than number of constraints");
    if (_n_constraints > this->_data.almom_lambda.size())
      throw std::runtime_error("Number of augmented lagrange values is less than number of constraints");

    // Initialize the map lambda with key = response_id and value = lambda
    for (unsigned int idx = 0; idx < _n_constraints; ++idx) {
      lambda[this->_data.constraints_id[idx]] = this->_data.almom_lambda[idx];
      _macauly_theta[this->_data.constraints_id[idx]] = 0.0;
    }

    al_penalty_c = this->_data.almom_penalty_c;

    _raw_initial_response_values.clear();
    _initial_response_values.clear();
    _raw_initial_response_values = this->_response_handler->GetValuesMap();
    _initial_response_values = _raw_initial_response_values;

    pcout << "Initial response value : ";
    for (const auto &iter : _initial_response_values)
      pcout << iter.second << "    ";
    pcout << std::endl;

    // modify constraints.
    // the constraints are in the form g(x) = g_0(x)
    // bring it to the form g(x) - g_0(x) = 0
    for (unsigned int i = 0; i < this->_data.constraints_eq_id.size(); ++i)
      _initial_response_values[this->_data.constraints_eq_id[i]] *= this->_data.constraints_eq[i];

    // modify constraints.
    // the constraints are in the form g(x) <= g_0(x) * constraint_ub.
    // Now we just got the value of g_0(x). So we multiply with constraint_ub
    for (unsigned int i = 0; i < this->_data.constraints_ub_id.size(); ++i)
      _initial_response_values[this->_data.constraints_ub_id[i]] *= this->_data.constraints_ub[i];

    // modify constraints.
    // the constraints are in the form g(x) >= g_0(x) * constraint_lb.
    // Now we just got the value of g_0(x). So we multiply with constraint_ub
    for (unsigned int i = 0; i < this->_data.constraints_lb_id.size(); ++i)
      _initial_response_values[this->_data.constraints_lb_id[i]] *= this->_data.constraints_lb[i];

    //TODO: cdev test
    //Initial Pseudo density value
    for (const auto &cell : this->_mesh.domain_parallel->active_cell_iterators()) {
      if (!cell->is_locally_owned())
        continue;

      if(std::find(this->_non_design_cells.begin(), this->_non_design_cells.end(), cell->id()) != this->_non_design_cells.end()){
        this->_pseudo_densities[cell->id()] = 1.0;
        if(this->_data.with_void)
          this->_pseudo_fraction[cell->id()] = 1.0;
      }

      this->_pseudo_densities[cell->id()] = this->_data.initial_density;
      if(this->_data.with_void)
        this->_pseudo_fraction[cell->id()] = this->_data.initial_fraction;
    }
    this->_bvp.SetPseudoDensities(this->_pseudo_densities);
    if(this->_data.with_void)
      this->_bvp.SetPseudoFractions(this->_pseudo_fraction);

  }

  template<int dim>
  void SIMP_AlMoMOptimizer<dim>::_UpdateAlParameters() {

    for (const auto &id : this->_data.constraints_id)
      lambda[id] = _macauly_theta[id];

    al_penalty_c *= 2.0;

    contraction_level = std::ceil(contraction_level / 2);
    if(minor_iteration < 1)
      contraction_level = 0;
    contraction_level_during_convergence = contraction_level;
    _current_step_length =
        _initial_step_length * std::pow(_contraction_factor, contraction_level);
  }


  template<int dim>
  void SIMP_AlMoMOptimizer<dim>::_ComputeAlValue() {

    this->_response_handler->RunBVP();
    this->_response_handler->RunAdjointBVP();
    PROJ_MPI_BARRIER

    // clear data from previous iterations
    _current_raw_response_values.clear();
    _modified_response_values.clear();

    // get response values
    _current_raw_response_values = this->_response_handler->GetValuesMap();

    _modified_response_values = _current_raw_response_values;

    // normalizing wrt to initial response values
    for (auto &[id, mod_value] : _modified_response_values)
      if(_initial_response_values[id] != 0.0)
        mod_value /= std::abs(_initial_response_values[id]);

    for (auto const &id: this->_data.constraints_eq_id)
      _modified_response_values[id] -= (_initial_response_values[id] == 0.0 ? 0.0 : 1.0);

    for (auto const &id: this->_data.constraints_ub_id)
      _modified_response_values[id] -= (_initial_response_values[id] == 0.0 ? 0.0 : 1.0);

    for (auto const &id: this->_data.constraints_lb_id)
      _modified_response_values[id] = (_initial_response_values[id] == 0.0 ? 0.0 : 1.0) - _modified_response_values[id];

    // _macauly_theta is the evaluation of Macaulay bracket operation for inequality constraint
    for (auto &iter : _macauly_theta)
      iter.second = 0.0;

    for (auto const &id: this->_data.constraints_eq_id) {
      double macauly_operation = lambda[id] + al_penalty_c * _modified_response_values[id];
      _macauly_theta[id] = macauly_operation;
    }

    for (auto const &id: this->_data.constraints_ub_id) {
      double macauly_operation = lambda[id] + al_penalty_c * _modified_response_values[id];
      if (macauly_operation > 0)
        _macauly_theta[id] = macauly_operation;
    }

    for (auto const &id: this->_data.constraints_lb_id) {
      double macauly_operation = lambda[id] + al_penalty_c * _modified_response_values[id];
      if (macauly_operation > 0)
        _macauly_theta[id] = macauly_operation;
    }

    _al_value = 0.0;
    // computing the augmented lagrange function value
    unsigned int count = 0;
    for (auto const &id: this->_data.objectives_id) {
      _al_value += _modified_response_values[id] * this->_data.objectives_weights[count];
      ++count;
    }

    for (auto const &id: this->_data.constraints_eq_id) {
      _al_value += lambda[id] * _modified_response_values[id]
                   + al_penalty_c * 0.5 * _modified_response_values[id] * _modified_response_values[id];
    }

    for (auto const &id: this->_data.constraints_ub_id) {
      _al_value += (1.0 / (2.0 * al_penalty_c)) * (_macauly_theta[id] * _macauly_theta[id]
                                                   - lambda[id] * lambda[id]);
    }

    for (auto const &id: this->_data.constraints_lb_id) {
      _al_value += (1.0 / (2.0 * al_penalty_c)) * (_macauly_theta[id] * _macauly_theta[id]
                                                   - lambda[id] * lambda[id]);
    }

  }

  template<int dim>
  void SIMP_AlMoMOptimizer<dim>::_ComputeAlDensitySensitivity() {
    TimerOutput::Scope t(this->compute_timer,
                         "SIMP_AlMoMOptimizer<dim>::_ComputeDensitySensitivity");

    // adjoint problems are required only for computation of sensitivity.
    this->_response_handler->RunBVP();
    this->_response_handler->RunAdjointBVP();
    PROJ_MPI_BARRIER

    // clear gradient data
    _current_raw_density_gradients.clear();
    _modified_density_gradients.clear();

    if(this->_data.with_void) {
      _current_raw_fraction_gradients.clear();
      _modified_fraction_gradients.clear();
    }

    // get gradient data
    _current_raw_density_gradients = this->_response_handler->GetDensityGradientsMap();
    // normalizing wrt to initial response values
    _modified_density_gradients = _current_raw_density_gradients;

    for (auto &[id, density_gradient] : _modified_density_gradients)
      for (auto &[cellid, grad_val] : density_gradient)
        if(_initial_response_values[id] != 0.0)
          grad_val /= std::abs(_initial_response_values[id]);

    for (const auto &id : this->_data.constraints_lb_id)
      for (auto &[cellid, grad_val] : _modified_density_gradients[id])
        grad_val *= -1;

    if (this->_data.with_void) { // TODO: Normalization not implemented.
      _current_raw_fraction_gradients = this->_response_handler->GetFractionGradientsMap();
      _modified_fraction_gradients = _current_raw_fraction_gradients;

      for (auto &[id, fraction_gradient] : _modified_fraction_gradients)
        for (auto &[cellid, grad_val] : fraction_gradient)
          if (_initial_response_values[id] != 0.0) {
            grad_val /= std::abs(_initial_response_values[id]);
          }

      for (const auto &id : this->_data.constraints_lb_id)
        for (auto &[cellid, grad_val] : _modified_fraction_gradients[id])
          grad_val *= -1;
    }


    _al_density_sensitivity.clear();
    // computing the augmented lagrange sensitivity

    unsigned int count = 0;
    for (auto &[id, density_gradient] : _modified_density_gradients) {

      if (std::find(this->_data.objectives_id.begin(), this->_data.objectives_id.end(), (int) id) !=
          this->_data.objectives_id.end()) {
        for (auto &[cellid, grad_val] : density_gradient)
          _al_density_sensitivity[cellid] += grad_val * this->_data.objectives_weights[count];
        ++count;
        continue;
      }
      // even equality constraints works here, because has the equality constraints accounted for.
      std::map<CellId, double> constraint_contribution;
      constraint_contribution = density_gradient; // now in this loop only constraints are considered
      for (auto &[cellid, grad_val] : constraint_contribution) {
        grad_val *= _macauly_theta[id];
        _al_density_sensitivity[cellid] += grad_val;
      }

    }


    if(this->_data.with_void){
      _al_fraction_sensitivity.clear();
      // computing the augmented lagrange sensitivity

      unsigned int count = 0;
      for (auto &[id, fraction_gradient] : _modified_fraction_gradients) {

        if (std::find(this->_data.objectives_id.begin(), this->_data.objectives_id.end(), (int) id) !=
            this->_data.objectives_id.end()) {
          for (auto &[cellid, grad_val] : fraction_gradient)
            _al_fraction_sensitivity[cellid] += grad_val * this->_data.objectives_weights[count];
          ++count;
          continue;
        }
        // even equality constraints works here, because has the equality constraints accounted for.
        std::map<CellId, double> constraint_contribution;
        constraint_contribution = fraction_gradient; // now in this loop only constraints are considered
        for (auto &[cellid, grad_val] : constraint_contribution) {
          grad_val *= _macauly_theta[id];
          _al_fraction_sensitivity[cellid] += grad_val;
        }
      }
    }

    PROJ_MPI_BARRIER

  }

  template<int dim>
  void SIMP_AlMoMOptimizer<dim>::_SmoothingAlSensitivity() {
    TimerOutput::Scope t(this->compute_timer,
                         "SIMP_AlMoMOptimizer<dim>::_SmoothingAlSensitivity");

    _smooth_al_density_sensitivity.clear();

    // cdev: we need sensitivity from all the proc to perform filtering.
    std::vector<std::map<CellId, double>> tmp_vec_sens = Utilities::MPI::all_gather(mpi_communicator,
                                                                                    _al_density_sensitivity);
    std::map<CellId, double> _al_density_sensitivity_all_proc;
    for (const auto &sens_map : tmp_vec_sens)
      for (const auto&[cellid, val] : sens_map)
        if (_al_density_sensitivity_all_proc[cellid] == 0.0)
          _al_density_sensitivity_all_proc[cellid] = val;

    this->_regularization.DensitySensitivityFiltering(this->_bvp._dof_handler,
                                                      _al_density_sensitivity_all_proc,
                                                      _smooth_al_density_sensitivity);

    _density_descent_direction.clear();
    _density_descent_direction = _smooth_al_density_sensitivity;


    if(this->_data.with_void){
      _smooth_al_fraction_sensitivity.clear();

      // cdev: we need sensitivity from all the proc to perform filtering.
      std::vector<std::map<CellId, double>> tmp_vec_sens = Utilities::MPI::all_gather(mpi_communicator,
                                                                                      _al_fraction_sensitivity);
      std::map<CellId, double> _smooth_al_fraction_sensitivity_all_proc;
      for (const auto &sens_map : tmp_vec_sens)
        for (const auto&[cellid, val] : sens_map)
          if (_smooth_al_fraction_sensitivity_all_proc[cellid] == 0.0) {
            _smooth_al_fraction_sensitivity_all_proc[cellid] = val;
          }

      this->_regularization.FractionSensitivityFiltering(this->_bvp._dof_handler,
                                                         this->_pseudo_fraction,
                                                         _smooth_al_fraction_sensitivity_all_proc,
                                                         _smooth_al_fraction_sensitivity);

      _fraction_descent_direction.clear();
      _fraction_descent_direction = _smooth_al_fraction_sensitivity;

    }

    PROJ_MPI_BARRIER

  }

  template<int dim>
  void SIMP_AlMoMOptimizer<dim>::_MinorConvergenceCheck() {

    if(max_optimality_check == 0.0)
      throw std::runtime_error("max_optimality_check is set 0.0, this is result in nan error. Increase the number of contractions or decrease the step length,  ");

    // cdev edit
    if (optimality_check < this->_data.al_convergence_tol * max_optimality_check)
      minor_convergence = 1;
    else
      minor_convergence = 0;

    if(this->_data.problem_type == "sequel" && this->n_grey_cells < (this->_data.grey_threshold*this->n_design_cells))
      grey_threshold_termination_check = true;

    if (minor_iteration == 0) {
      if (major_iteration == 0)
        _PrintToConsole("major_header");
      _PrintToConsole("minor_header");
    }
    _PrintToConsole("minor_data");

    if (minor_convergence == 0) {
      for (auto &[id, mod_value] : _modified_response_values) {

        std::string response_name;

        if (std::count(this->_data.constraints_lb_id.begin(), this->_data.constraints_lb_id.end(), id)) {
          response_name = this->_data.responses[id] + "_LB";
        } else if (std::count(this->_data.constraints_ub_id.begin(), this->_data.constraints_ub_id.end(), id)) {
          response_name = this->_data.responses[id] + "_UB";
        } else if (std::count(this->_data.constraints_eq_id.begin(), this->_data.constraints_eq_id.end(), id)) {
          response_name = this->_data.responses[id] + "_EQ";
        } else
          response_name = this->_data.responses[id] + "_OBJ";

        convergence_history[response_name].push_back(mod_value);

        response_name += "_raw";

        convergence_history[response_name].push_back(_current_raw_response_values[id]);
      }


      for (auto &[id, val] : lambda)
        convergence_history["lambda_" + std::to_string(id)].push_back(val);

      for (auto &[id, val] : _macauly_theta)
        convergence_history["macauly_theta_" + std::to_string(id)].push_back(val);

      convergence_history["iteration"].push_back(opt_iteration);
      convergence_history["al_value"].push_back(_al_value);
      convergence_history["al_penalty_c"].push_back(al_penalty_c);
      convergence_history["kkt_l2_norm"].push_back(als_kkt);

      convergence_history["optimality_check"].push_back(optimality_check / max_optimality_check);
      convergence_history["step_length"].push_back(_current_step_length);
    }

  }

  template<int dim>
  void SIMP_AlMoMOptimizer<dim>::_MajorConvergenceCheck() {

    _PrintToConsole("minor_footer");

    if (major_iteration != 0) {
      ++major_convergence;

      for (auto const &id: this->_data.constraints_eq_id) {
        if (std::abs(_modified_response_values[id]) > this->_data.constraint_violation_tol && _current_raw_response_values[id] != 0.0 )
          major_convergence = 0;
      }

      for (auto const &id: this->_data.constraints_ub_id) {
        if (_modified_response_values[id] > this->_data.constraint_violation_tol && _current_raw_response_values[id] != 0.0)
          major_convergence = 0;
      }

      for (auto const &id: this->_data.constraints_lb_id) {
        if (_modified_response_values[id] > this->_data.constraint_violation_tol && _current_raw_response_values[id] != 0.0)
          major_convergence = 0;
      }

      // constraint check met then we check for grey cells if grey cells not below treshold then we do not treminate the optimization.
      if(major_convergence != 0 && this->n_grey_cells > (this->_data.grey_threshold*this->n_design_cells))
        ++major_convergence;

      if(grey_threshold_termination_check)
        major_convergence = 1;

    }
  }

  template<int dim>
  void SIMP_AlMoMOptimizer<dim>::_BacktrackingArmijoLineSearchDensity() {

    // Sensitivity indicates an ascend direction, so we invert it.
      for (auto &[cellid, grad_val] : _density_descent_direction)
        grad_val *= -1.0;
      if(this->_data.with_void){
        for (auto &[cellid, grad_val] : _fraction_descent_direction)
          grad_val *= -1.0;
      }

      double armijo_factor_mu = this->_data.armijo_factor_mu;
      unsigned int max_contractions = this->_data.max_contractions;
      n_contraction = 0;

      double old_al_value = _al_value;
      double armijo_al_value = 0.0;

      bool stop_w_decrease = false, stop_wo_decrease = false;

      std::map<CellId, double> ref_pseudo_densities = this->_pseudo_densities, ref_pseudo_fractions = this->_pseudo_fraction;

      // L2 normalize the descent direction
      L2NormalizeMap(_density_descent_direction);
      if(this->_data.with_void)
        L2NormalizeMap(_fraction_descent_direction);


      // Test update - estimate max change
      if (_step_length_multiplier == 0.0) {
        double test_val = 0.0;
        for (auto &[cellid, val]: this->_pseudo_densities) {
          test_val = val;
          test_val += _density_descent_direction[cellid];
          if (test_val > 1.0) test_val = 1.0;
          if (test_val < this->_data.min_density) test_val = this->_data.min_density;
          if (std::abs(val - test_val) > _step_length_multiplier)
            _step_length_multiplier = std::abs(val - test_val);
        }
        if(this->_data.with_void){
          for(auto &[cellid, val]: this->_pseudo_fraction){
            test_val = val;
            test_val += _fraction_descent_direction[cellid];
            if(test_val > 1.0) test_val = 1.0;
            if(test_val < 0.0) test_val = 0.0;
            if(std::abs(val - test_val) > _step_length_multiplier)
              _step_length_multiplier = std::abs(val - test_val);
          }
        }
        _step_length_multiplier = Utilities::MPI::max(_step_length_multiplier, mpi_communicator);
      }

      while (true) {

        // Desnity realted
        current_density_design_update.clear();
        current_density_design_update = _density_descent_direction;
        for (auto &[cellid, val] : current_density_design_update) {
          val *= _current_step_length / _step_length_multiplier;
        }

        // Update
        for (auto &[cellid, val]: this->_pseudo_densities) {
          double old_val = val;
          if(std::find(this->_non_design_cells.begin(), this->_non_design_cells.end(), cellid) != this->_non_design_cells.end()){
            val = 1.0;
            current_density_design_update[cellid] = 0.0;
          } else {
            val += current_density_design_update[cellid];
            if (val > 1.0) val = 1.0;
            if (val < this->_data.min_density) val = this->_data.min_density;
            current_density_design_update[cellid] = val - old_val;
          }

        }

        this->_bvp.SetPseudoDensities(this->_pseudo_densities);

        // fraction related
        if(this->_data.with_void){
          current_fraction_design_update.clear();
          current_fraction_design_update = _fraction_descent_direction;
          for(auto &[cellid, val] : current_fraction_design_update) {
            val *= _current_step_length / _step_length_multiplier;
          }

          // update
          for(auto &[cellid, val] : this->_pseudo_fraction){
            double old_val = val;
            val += current_fraction_design_update[cellid];
            if(val > 1.0) val = 1.0;
            if(val < 0.0) val = 0.0;
            current_fraction_design_update[cellid] = val - old_val;
          }

          this->_bvp.SetPseudoFractions(this->_pseudo_fraction);

        }

        this->_bvp.Run();
        this->_response_handler->RunAdjointBVP();
        _ComputeAlValue();

        // Sufficient decrease factor
        double tmp = 0.0;
        for (auto &[cellid, val] : current_density_design_update)
          tmp += _al_density_sensitivity[cellid] * val;
        if(this->_data.with_void)
          for (auto &[cellid, val] : current_fraction_design_update)
            tmp += _al_fraction_sensitivity[cellid] * val;

        armijo_al_value = armijo_factor_mu * tmp;

        // Optimality check
        double check_per_proc = 0;
        for (const auto &[cellid, sens_val] : _al_density_sensitivity)
          check_per_proc += sens_val * current_density_design_update[cellid];
        if(this->_data.with_void)
          for (const auto &[cellid, sens_val] : _al_fraction_sensitivity)
            check_per_proc += sens_val * current_fraction_design_update[cellid];

        optimality_check = Utilities::MPI::sum(check_per_proc, mpi_communicator);

        // Sufficient decrease factor
        armijo_al_value = armijo_factor_mu * optimality_check;
        optimality_check = std::abs(optimality_check);

        // Backtracking stopping criteria
        if (_al_value <= old_al_value + armijo_al_value) { // desired stopping criterion - sufficient decrease
          if(contraction_level > -10)
            --contraction_level;
          _current_step_length =
              _initial_step_length * std::pow(_contraction_factor, contraction_level);
          stop_w_decrease = true;
        }
        // Safeguard stopping criteria - no decrease
        else if (n_contraction >= max_contractions // maximum number of contractions within backtracking (safeguard)
                 || contraction_level >= 15 // step size limit from bottom (safeguard)
                 || optimality_check < this->_data.al_convergence_tol * max_optimality_check
          // Stop when the sufficient decrease condition is not met but the AL subproblem converges
            ) {
          if(contraction_level > -10)
            --contraction_level;
          _current_step_length =
              _initial_step_length * std::pow(_contraction_factor, contraction_level);
          stop_w_decrease = true;
        }

        // Reset the state if there is no decrease
        if(!stop_w_decrease) {
          this->_pseudo_densities = ref_pseudo_densities;
          optimality_check = 0.0;
          _al_value = old_al_value;
        }

        // Rerun the problem for the reset state to obtain the previous solution
        if(stop_wo_decrease) {
          this->_bvp.SetPseudoDensities(this->_pseudo_densities);
          this->_bvp.Run();
          this->_response_handler->RunAdjointBVP();
          _ComputeAlValue();
        }

        // If any stopping criteria met, break the line search
        if(stop_w_decrease || stop_wo_decrease) {

          contraction_level_during_convergence = contraction_level;
          // Update max optimality value if necessary
          if (max_optimality_check < optimality_check)
            max_optimality_check = optimality_check;

          // Write base output
          _AddDensityDataToOutput(*this->_simp_output);
          this->_WriteDomainOutput(total_iteration);
          break;
        }

        // Contract and continue line search
        ++contraction_level;
        ++n_contraction;

        if(n_contraction >= max_contractions)
          contraction_level += max_contractions;

        _current_step_length = _initial_step_length * std::pow(_contraction_factor, contraction_level);
      }


  }

  template<int dim>
  void SIMP_AlMoMOptimizer<dim>::_AddDensityDataToOutput(DataOutput<dim, DomainParallelTriaType<dim>, DoFHandler<dim>> &output) {

    const unsigned int n_cells = this->_mesh.domain_parallel->n_active_cells();
    Vector<double> design_update(n_cells),
        al_sensitivity(n_cells),
        smooth_al_sensitivity(n_cells),
        pseudo_densities(n_cells),
        penalized_densities(n_cells),
        descent_direction(n_cells);
    int i = 0;
    for (auto cell : this->_bvp._dof_handler.active_cell_iterators()) {
      if(!cell->is_locally_owned()) {
        ++i;
        continue;
      }
      design_update[i] = current_density_design_update[cell->id()];
      al_sensitivity[i] = _al_density_sensitivity[cell->id()];
      smooth_al_sensitivity[i] = _smooth_al_density_sensitivity[cell->id()];
      pseudo_densities[i] = this->_pseudo_densities[cell->id()];
      penalized_densities[i] = std::pow(this->_pseudo_densities[cell->id()], this->_data.initial_penalty);
      descent_direction[i] = _density_descent_direction[cell->id()];
      ++i;
    }

    std::map<unsigned int, Vector<double>> raw_density_gradients, mod_density_gradients;
    for (auto &[id, raw_grad] : _current_raw_density_gradients) {
      raw_density_gradients[id].reinit(n_cells);
      mod_density_gradients[id].reinit(n_cells);
    }
    for (auto &[id, raw_grad] : _current_raw_density_gradients) {
      i = 0;
      for (auto cell : this->_bvp._dof_handler.active_cell_iterators()) {
        if (cell->subdomain_id() != this->this_mpi_process) {
          ++i;
          continue;
        }
        raw_density_gradients[id][i] = raw_grad[cell->id()];
        mod_density_gradients[id][i] = _modified_density_gradients[id][cell->id()];
        ++i;
      }
    }


    for (auto &[id, raw_density_grad] : raw_density_gradients) {

      std::string response_name;
      if (std::count(this->_data.constraints_lb_id.begin(), this->_data.constraints_lb_id.end(), id)) {
        response_name = this->_data.responses[id] + "_LB";
      } else if (std::count(this->_data.constraints_ub_id.begin(), this->_data.constraints_ub_id.end(), id)) {
        response_name = this->_data.responses[id] + "_UB";
      } else if (std::count(this->_data.constraints_eq_id.begin(), this->_data.constraints_eq_id.end(), id)) {
        response_name = this->_data.responses[id] + "_EQ";
      } else
        response_name = this->_data.responses[id] + "_OBJ";

      std::vector<std::string> grad_names(1, response_name + "_grad_raw");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          grad_component_interpretation(DataComponentInterpretation::component_is_scalar);
      output.template PushDataName<Vector<double>>(raw_density_grad, grad_names,
                                                                grad_component_interpretation,
                                                                &this->_bvp._dof_handler);
    }

    for (auto &[id, mod_density_grad] : mod_density_gradients) {

      std::string response_name;
      if (std::count(this->_data.constraints_lb_id.begin(), this->_data.constraints_lb_id.end(), id)) {
        response_name = this->_data.responses[id] + "_LB";
      } else if (std::count(this->_data.constraints_ub_id.begin(), this->_data.constraints_ub_id.end(), id)) {
        response_name = this->_data.responses[id] + "_UB";
      } else if (std::count(this->_data.constraints_eq_id.begin(), this->_data.constraints_eq_id.end(), id)) {
        response_name = this->_data.responses[id] + "_EQ";
      } else
        response_name = this->_data.responses[id] + "_OBJ";

      std::vector<std::string> grad_names(1, response_name + "_grad_mod");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          grad_component_interpretation(DataComponentInterpretation::component_is_scalar);
      output.template PushDataName<Vector<double>>(mod_density_grad, grad_names,
                                                                grad_component_interpretation,
                                                                &this->_bvp._dof_handler);
    }

    std::vector<std::string> al_sens_names(1, "al_sensitivity");
    std::vector<DataComponentInterpretation::DataComponentInterpretation>
        al_sens_component_interpretation(DataComponentInterpretation::component_is_scalar);
    output.template PushDataName<Vector<double>>(al_sensitivity, al_sens_names,
                                                              al_sens_component_interpretation,
                                                              &this->_bvp._dof_handler);

    std::vector<std::string> smooth_al_sens_names(1, "smooth_al_sensitivity");
    std::vector<DataComponentInterpretation::DataComponentInterpretation>
        smooth_al_sens_component_interpretation(DataComponentInterpretation::component_is_scalar);
    output.template PushDataName<Vector<double>>(smooth_al_sensitivity, smooth_al_sens_names,
                                                              smooth_al_sens_component_interpretation,
                                                              &this->_bvp._dof_handler);

    std::vector<std::string> design_update_names(1, "design_update");
    std::vector<DataComponentInterpretation::DataComponentInterpretation>
        esign_update_component_interpretation(DataComponentInterpretation::component_is_scalar);
    output.template PushDataName<Vector<double>>(design_update, design_update_names,
                                                              esign_update_component_interpretation,
                                                              &this->_bvp._dof_handler);

    std::vector<std::string> densities_dir_names(1, "pseudo_densities");
    std::vector<DataComponentInterpretation::DataComponentInterpretation>
        densities_dir_component_interpretation(DataComponentInterpretation::component_is_scalar);
    output.template PushDataName<Vector<double>>(pseudo_densities, densities_dir_names,
                                                              densities_dir_component_interpretation,
                                                              &this->_bvp._dof_handler);

    std::vector<std::string> pen_densities_dir_names(1, "penalized_densities");
    std::vector<DataComponentInterpretation::DataComponentInterpretation>
        pen_densities_dir_component_interpretation(DataComponentInterpretation::component_is_scalar);
    output.template PushDataName<Vector<double>>(penalized_densities, pen_densities_dir_names,
                                                              pen_densities_dir_component_interpretation,
                                                              &this->_bvp._dof_handler);

    std::vector<std::string> descent_dir_names(1, "descent_direction");
    std::vector<DataComponentInterpretation::DataComponentInterpretation>
        descent_dir_component_interpretation(DataComponentInterpretation::component_is_scalar);
    output.template PushDataName<Vector<double>>(descent_direction, descent_dir_names,
                                                              descent_dir_component_interpretation,
                                                              &this->_bvp._dof_handler);
  }

  template<int dim>
  void SIMP_AlMoMOptimizer<dim>::_AddFractionDataToOutput() {

    const unsigned int n_cells = this->_mesh.domain_parallel->n_active_cells();
    Vector<double> f_design_update(n_cells),
        f_al_sensitivity(n_cells),
        f_smooth_al_sensitivity(n_cells),
        f_pseudo_densities(n_cells),
        f_penalized_densities(n_cells),
        f_descent_direction(n_cells);
    int i = 0;
    for (auto cell : this->_bvp._dof_handler.active_cell_iterators()) {
      if(!cell->is_locally_owned()) {
        ++i;
        continue;
      }
      f_design_update[i] = current_fraction_design_update[cell->id()];
      f_al_sensitivity[i] = _al_fraction_sensitivity[cell->id()];
      f_smooth_al_sensitivity[i] = _smooth_al_fraction_sensitivity[cell->id()];
      f_pseudo_densities[i] = this->_pseudo_fraction[cell->id()];
      f_penalized_densities[i] = std::pow(this->_pseudo_fraction[cell->id()], this->_data.initial_fraction_penalty);
      f_descent_direction[i] = _density_descent_direction[cell->id()];
      ++i;
    }

    std::map<unsigned int, Vector<double>> raw_fraction_gradients, mod_fraction_gradients;
    for (auto &[id, raw_grad] : _current_raw_fraction_gradients) {
      raw_fraction_gradients[id].reinit(n_cells);
      mod_fraction_gradients[id].reinit(n_cells);
    }
    for (auto &[id, raw_grad] : _current_raw_fraction_gradients) {
      i = 0;
      for (auto cell : this->_bvp._dof_handler.active_cell_iterators()) {
        if (cell->subdomain_id() != this->this_mpi_process) {
          ++i;
          continue;
        }
        raw_fraction_gradients[id][i] = raw_grad[cell->id()];
        mod_fraction_gradients[id][i] = _modified_fraction_gradients[id][cell->id()];
        ++i;
      }
    }


    for (auto &[id, raw_fraction_grad] : raw_fraction_gradients) {

      std::string response_name;
      if (std::count(this->_data.constraints_lb_id.begin(), this->_data.constraints_lb_id.end(), id)) {
        response_name = this->_data.responses[id] + "_LB";
      } else if (std::count(this->_data.constraints_ub_id.begin(), this->_data.constraints_ub_id.end(), id)) {
        response_name = this->_data.responses[id] + "_UB";
      } else if (std::count(this->_data.constraints_eq_id.begin(), this->_data.constraints_eq_id.end(), id)) {
        response_name = this->_data.responses[id] + "_EQ";
      } else
        response_name = this->_data.responses[id] + "_OBJ";

      std::vector<std::string> grad_names(1, response_name + "_frac_grad_raw");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          grad_component_interpretation(DataComponentInterpretation::component_is_scalar);
      this->_simp_output->template PushDataName<Vector<double>>(raw_fraction_grad, grad_names,
                                                                grad_component_interpretation,
                                                                &this->_bvp._dof_handler);
    }

    for (auto &[id, mod_fraction_grad] : mod_fraction_gradients) {

      std::string response_name;
      if (std::count(this->_data.constraints_lb_id.begin(), this->_data.constraints_lb_id.end(), id)) {
        response_name = this->_data.responses[id] + "_LB";
      } else if (std::count(this->_data.constraints_ub_id.begin(), this->_data.constraints_ub_id.end(), id)) {
        response_name = this->_data.responses[id] + "_UB";
      } else if (std::count(this->_data.constraints_eq_id.begin(), this->_data.constraints_eq_id.end(), id)) {
        response_name = this->_data.responses[id] + "_EQ";
      } else
        response_name = this->_data.responses[id] + "_OBJ";

      std::vector<std::string> grad_names(1, response_name + "_frac_grad_mod");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          grad_component_interpretation(DataComponentInterpretation::component_is_scalar);
      this->_simp_output->template PushDataName<Vector<double>>(mod_fraction_grad, grad_names,
                                                                grad_component_interpretation,
                                                                &this->_bvp._dof_handler);
    }

    std::vector<std::string> al_sens_names(1, "frac_al_sensitivity");
    std::vector<DataComponentInterpretation::DataComponentInterpretation>
        al_sens_component_interpretation(DataComponentInterpretation::component_is_scalar);
    this->_simp_output->template PushDataName<Vector<double>>(f_al_sensitivity, al_sens_names,
                                                              al_sens_component_interpretation,
                                                              &this->_bvp._dof_handler);

    std::vector<std::string> smooth_al_sens_names(1, "frac_smooth_al_sensitivity");
    std::vector<DataComponentInterpretation::DataComponentInterpretation>
        smooth_al_sens_component_interpretation(DataComponentInterpretation::component_is_scalar);
    this->_simp_output->template PushDataName<Vector<double>>(f_smooth_al_sensitivity, smooth_al_sens_names,
                                                              smooth_al_sens_component_interpretation,
                                                              &this->_bvp._dof_handler);

    std::vector<std::string> design_update_names(1, "frac_design_update");
    std::vector<DataComponentInterpretation::DataComponentInterpretation>
        esign_update_component_interpretation(DataComponentInterpretation::component_is_scalar);
    this->_simp_output->template PushDataName<Vector<double>>(f_design_update, design_update_names,
                                                              esign_update_component_interpretation,
                                                              &this->_bvp._dof_handler);

    std::vector<std::string> densities_dir_names(1, "pseudo_fraction");
    std::vector<DataComponentInterpretation::DataComponentInterpretation>
        densities_dir_component_interpretation(DataComponentInterpretation::component_is_scalar);
    this->_simp_output->template PushDataName<Vector<double>>(f_pseudo_densities, densities_dir_names,
                                                              densities_dir_component_interpretation,
                                                              &this->_bvp._dof_handler);

    std::vector<std::string> pen_densities_dir_names(1, "penalized_fractions");
    std::vector<DataComponentInterpretation::DataComponentInterpretation>
        pen_densities_dir_component_interpretation(DataComponentInterpretation::component_is_scalar);
    this->_simp_output->template PushDataName<Vector<double>>(f_penalized_densities, pen_densities_dir_names,
                                                              pen_densities_dir_component_interpretation,
                                                              &this->_bvp._dof_handler);

    std::vector<std::string> descent_dir_names(1, "frac_descent_direction");
    std::vector<DataComponentInterpretation::DataComponentInterpretation>
        descent_dir_component_interpretation(DataComponentInterpretation::component_is_scalar);
    this->_simp_output->template PushDataName<Vector<double>>(f_descent_direction, descent_dir_names,
                                                              descent_dir_component_interpretation,
                                                              &this->_bvp._dof_handler);
  }


  template<int dim>
  void SIMP_AlMoMOptimizer<dim>::_PrintToConsole(const std::string& type) {
    PROJ_MPI_BARRIER
    if (this_mpi_process == 0) {
      // Float numbers data format
      std::cout << std::setprecision(3) << std::scientific << std::setfill(' ');

      int short_width = 7;
      int long_width = 12;
      int n_long_entries = 4 + 2 * this->_data.responses.size();
      int n_short_entries = 4;

      int width = 2 * (n_short_entries + n_long_entries) + short_width * n_short_entries
                  + long_width * n_long_entries - 1;

      if (type == "major_header") {
        std::cout << "  ";
        for (int i = 0; i < width; ++i)
          std::cout << "_";
        std::cout << std::endl;

        int major_long_width = width - 1;

        std::cout << " |" << center("Augmented Lagrangian - Method of Multipliers", major_long_width);

        std::cout << " |" << std::endl;
      }

      // Print iteration header
      if (type == "minor_header") {

        std::cout << " |";
        for (int i = 0; i < width; ++i)
          std::cout << "_";
        std::cout << "|" << std::endl;

        std::cout << std::setfill(' ')
                  << " |" << center("TOTAL", short_width)
                  << " |" << center("MAJOR", short_width)
                  << " |" << center("MINOR", short_width)
                  << " |" << center("CONTR_D", short_width);

        for (unsigned int i = 0; i < this->_data.objectives_id.size(); ++i)
          std::cout << std::setfill(' ')
                    << " |" << center("OBJ_" + std::to_string(i), long_width)
                    << " |" << center("OBJ_" + std::to_string(i) + "_RAW", long_width);

        for (unsigned int i = 0; i < this->_data.constraints_id.size(); ++i)
          std::cout << std::setfill(' ')
                    << " |" << center("CON_" + std::to_string(i), long_width)
                    << " |" << center("CON_" + std::to_string(i) + "_RAW", long_width);

        std::cout << std::setfill(' ')
                  << " |" << center("AL_VAL", long_width)
                  << " |" << center("OPT_CON", long_width);
        std::cout << std::setfill(' ')
                  << " |" << center("D_STEP", long_width);
        std::cout << " |" << center("N_GREY", long_width);

        std::cout << " |" << std::endl;

        std::cout << " |";
        for (int i = 0; i < width; ++i)
          std::cout << "_";
        std::cout << "|" << std::endl;
      }

      if (type == "minor_data") {

        std::stringstream major_it_stream;
        if (major_convergence != 0)
          major_it_stream << "*";
        major_it_stream << major_iteration;
        std::cout << " |" << std::setw(short_width) << total_iteration;

        if (minor_iteration == 0)
          std::cout << " |" << std::setw(short_width) << major_it_stream.str();
        else
          std::cout << " |" << std::setw(short_width) << " ";

        std::stringstream it_stream;
        std::stringstream als_kkt_stream_d;
        std::map<unsigned int, std::stringstream> constr_stream, constr_stream_raw;

        if (minor_convergence != 0)
          als_kkt_stream_d << "*";
        if (minor_convergence != 0) {
          it_stream << "*";
        }
        it_stream << minor_iteration;
        als_kkt_stream_d << std::setprecision(3) << std::scientific << optimality_check / max_optimality_check;

        for (unsigned int i = 1; i < this->_data.responses.size(); ++i) {
          if (std::count(this->_data.constraints_eq_id.begin(), this->_data.constraints_eq_id.end(), i)) {
            if (std::abs(_modified_response_values[i]) < -this->_data.constraint_violation_tol || _current_raw_response_values[i] == 0.0) {
              constr_stream[i] << "*";
              constr_stream_raw[i] << "*";
            }
          } else {
            if (_modified_response_values[i] < this->_data.constraint_violation_tol || _current_raw_response_values[i] == 0.0) {
              constr_stream[i] << "*";
              constr_stream_raw[i] << "*";
            }
          }
          constr_stream[i] << std::setprecision(3) << std::scientific << _modified_response_values[i];
          constr_stream_raw[i] << std::setprecision(3) << std::scientific << _current_raw_response_values[i];
        }

        std::cout << " |" << std::setw(short_width) << it_stream.str()
                  << " |" << std::setw(short_width) << n_contraction;

        std::cout << " |" << std::setw(long_width) << _modified_response_values[0];
        std::cout << " |" << std::setw(long_width) << _current_raw_response_values[0];
        for (unsigned int i = 1; i < this->_data.responses.size(); ++i) {
          std::cout << " |" << std::setw(long_width) << constr_stream[i].str();
          std::cout << " |" << std::setw(long_width) << constr_stream_raw[i].str();
        }

        std::cout << " |" << std::setw(long_width) << _al_value
                  << " |" << std::setw(long_width) << als_kkt_stream_d.str();

        std::cout << " |" << std::setw(long_width) << _initial_step_length * std::pow(_contraction_factor,
                                                                                      contraction_level_during_convergence);

        std::cout << " |" << std::setw(long_width - 1) << (100.0 * n_grey_cells) / n_design_cells << "%";
        if(grey_threshold_termination_check)
          std::cout << "*";
        else
          std::cout << " ";

        std::cout << "|" << std::endl;
      }

      if (type == "minor_footer") {

        std::cout << " |";
        for (int i = 0; i < width; ++i)
          std::cout << "_";
        std::cout << "|" << std::endl;

        int major_short_width = short_width * n_short_entries + 2 * (n_short_entries - 1);
        int major_long_width = width - major_short_width - 2 - 1;

        if (minor_iteration < this->_data.max_al_iterations)
          std::cout << " |" << center("AL subproblem converged", major_short_width);
        else
          std::cout << " |" << center("AL iter limit reached", major_short_width);

        std::stringstream des_change_stream;
        des_change_stream << " | ";
        des_change_stream << "Optimality criterion = " << std::setprecision(3) << std::scientific
                          << optimality_check / max_optimality_check;


        std::string des_change_string = des_change_stream.str();

        std::cout << " |" << center(des_change_string, major_long_width);

        std::cout << " |" << std::endl;
      }

      if (type == "major_footer") {

        std::cout << " |";
        for (int i = 0; i < width; ++i)
          std::cout << "_";
        std::cout << "|" << std::endl;

        if(grey_threshold_termination_check)
          std::cout << " |" << center("Grey cell threshold reached", width - 1);
        else if (major_iteration < this->_data.max_lagrange_updates)
          std::cout << " |" << center("Constrained optimization problem converged", width - 1);
        else
          std::cout << " |" << center("Lagrange multiplier updates limit reached", width - 1);

        std::cout << " |" << std::endl;

        std::cout << " |";
        for (int i = 0; i < width; ++i)
          std::cout << "_";
        std::cout << "|" << std::endl;
      }

      if (type == "final_response") {
        pcout << "Final response value : ";
        for (const auto &iter : _final_response_values)
          pcout << iter.second << "    ";
        pcout << std::endl;

        pcout << "Ratio final / initial response values : ";
        for (unsigned int it = 0; it < _final_response_values.size(); ++it)
          pcout << _final_response_values[it] / _raw_initial_response_values[it] << "    ";
        pcout << std::endl;
      }

    }
    PROJ_MPI_BARRIER
    std::cout << std::defaultfloat;
  }

  template<int dim>
  void SIMP_AlMoMOptimizer<dim>::_WriteConvergenceHistory() {
    // sanity check, check if all the values in map have same size.
    unsigned int size = convergence_history["iteration"].size();
    for (const auto &entry: convergence_history) {
      if (entry.second.size() != size) {
        std::cerr << "Size error: " << std::endl;
        for (const auto &iter: convergence_history) {
          std::cerr << iter.first << " : " << std::to_string(iter.second.size()) << std::endl;
        }
        throw std::runtime_error("Error in collecting logging details: look the above size output on the screen");
      }
    }

    PROJ_MPI_BARRIER
    if (this_mpi_process == 0) {
      std::string logging_filename = this->_data.destination_path + this->_data.analysis_name
                                     + "-P" + std::to_string(this_mpi_process)
                                     + "-simp-convergence.csv";
      std::ofstream convergence_log(logging_filename, std::ios_base::out);
      // first write the names
      for (const auto &entry: convergence_history)
        convergence_log << entry.first << " , ";
      convergence_log << std::endl;
      // write the entries.
      for (unsigned int i = 0; i < size; ++i) {
        for (const auto &entry: convergence_history)
          convergence_log << entry.second[i] << " , ";
        convergence_log << std::endl;
      }
      convergence_log.close();
    }
    PROJ_MPI_BARRIER
  }

  template<int dim>
  void SIMP_AlMoMOptimizer<dim>::_ComputeDensityStatistics() {

    double n_design_cells_proc = 0,
        n_solid_cells_proc = 0,
        n_void_cells_proc = 0,
        n_grey_cells_proc = 0;

    for (const auto &[cellid, dens] : this->_pseudo_densities) {
      if (dens > 1e-4) {
        ++n_design_cells_proc;
        if (dens < this->_data.quasi_void_threshold)
          ++n_void_cells_proc;
        else if (dens > this->_data.quasi_solid_threshold)
          ++n_solid_cells_proc;
        else
          ++n_grey_cells_proc;
      }
    }

    n_design_cells = Utilities::MPI::sum(n_design_cells_proc, mpi_communicator);
    n_solid_cells = Utilities::MPI::sum(n_solid_cells_proc, mpi_communicator);
    n_void_cells = Utilities::MPI::sum(n_void_cells_proc, mpi_communicator);
    n_grey_cells = Utilities::MPI::sum(n_grey_cells_proc, mpi_communicator);

    if (this->_data.verbose)
      if (this_mpi_process == 0)
        std::cout << "n_design_cells= " << n_design_cells
                  << " | n_solid_cells= " << n_solid_cells << " (" << ((100.0 * n_solid_cells) / n_design_cells) << "%)"
                  << " | n_void_cells= " << n_void_cells << " (" << ((100.0 * n_void_cells) / n_design_cells) << "%)"
                  << " | n_grey_cells= " << n_grey_cells << " (" << ((100.0 * n_grey_cells) / n_design_cells) << "%)"
                  << std::endl;

    PROJ_MPI_BARRIER

  }

  template<int dim>
  void SIMP_AlMoMOptimizer<dim>::Run() {

    unsigned int n_lagrange_updates = this->_data.max_lagrange_updates,
        n_al_iterations = this->_data.max_al_iterations;

    _InitializeAlParameters();

    minor_convergence = 0, major_convergence = 0;

    //Loop over number of augmented lagrange updates
    for (major_iteration = 0, opt_iteration = 0; major_iteration < n_lagrange_updates
                                                 && total_iteration < this->_data.max_total_iters; ++major_iteration) {
      //Loop over number of augmented lagrange iterations
      for (minor_iteration = 0; minor_iteration < n_al_iterations
                                && total_iteration < this->_data.max_total_iters; ++minor_iteration) {

        // Compute AL value
        _ComputeAlValue();

        // Compute raw sensitivities
        _ComputeAlDensitySensitivity();

        _SmoothingAlSensitivity();

        _BacktrackingArmijoLineSearchDensity();
        _ComputeDensityStatistics();

        // Check for minor convergence
        _MinorConvergenceCheck();
        // Stop the augmented lagrange subproblem if the minor convergence is reached
        if (minor_convergence == 1 || grey_threshold_termination_check ) {
          minor_convergence = 0;
          break;
        }

        ++opt_iteration;
        ++total_iteration;
      } // End of augmented lagrange subproblem

      // Check for major convergence
      _MajorConvergenceCheck();

      // Stop the constrained optimization problem if the major convergence is reached
      if (major_convergence == 1 || grey_threshold_termination_check) {
        major_convergence = 0;
        break;
      }

      // update lagrange mulpitpliers
      _UpdateAlParameters();
    }// end of lagrange_update_iter

    _PrintToConsole("major_footer");
    // refine shape
    _WriteConvergenceHistory();

    // write the final response values.
    _final_response_values = this->_response_handler->GetValuesMap();
    _PrintToConsole("final_response");

  }

  template<int dim>
  void SIMP_AlMoMOptimizer<dim>::UpdateAlMoMLagrangeAndPenaltyValue(){

    if(grey_threshold_termination_check) {
      for (const auto &id : this->_data.constraints_id)
        lambda[id] = _macauly_theta[id];

    }

    for (unsigned int idx = 0; idx < _n_constraints; ++idx) {
      this->_data.almom_lambda[idx] = lambda[this->_data.constraints_id[idx]];
    }
    this->_data.almom_penalty_c = al_penalty_c;

  }

}// End of StructuralOptimization namespace


template
class StructuralOptimization::SIMP_AlMoMOptimizer<2>;

template
class StructuralOptimization::SIMP_AlMoMOptimizer<3>;
