// C++ headers

// Deal.II headers

// Project headers
#include <SIMP_OCM.h>

namespace StructuralOptimization {
  using namespace dealii;

  template<int dim>
  SIMP_OCM<dim>::SIMP_OCM(Parameter &par_, Mesh<dim> &mesh_, BVP_<dim> &bvp_)
      : SIMP_Optimizer_<dim>(par_, mesh_, bvp_),
        mpi_communicator(par_.mpi_communicator),
        this_mpi_process(par_.this_mpi_process),
        pcout(par_.pcout),
        compute_timer(par_.compute_timer)
        {
          if(this->_data.objectives_id.size() > 1)
            throw std::runtime_error(" OCM cannot handle more than one constraint");
          if(std::find(this->_data.responses.begin(), this->_data.responses.end(), "volume") == this->_data.responses.end())
            throw std::runtime_error(" OCM in current implementation can handle only volume constraint.");

        }

  template<int dim>
  double SIMP_OCM<dim>::_ComputeVolumeFromDensity(std::map<CellId, double> &densities){

    double volume=0.0, vol_per_proc=0.0;

    for (auto cell : this->_bvp._dof_handler.active_cell_iterators()) {
      if (!cell->is_locally_owned())
        continue;

      vol_per_proc += cell->measure() * densities[cell->id()];

    }

    volume = Utilities::MPI::sum(vol_per_proc, mpi_communicator);
    return volume;
  }

  template<int dim>
  void SIMP_OCM<dim>::_SmoothingGradients(){
    _smooth_obj_gradients.clear();

    unsigned int obj_id = this->_data.objectives_id[0]; // assuming there is only one objective
    std::vector<std::map<CellId, double>> tmp_vec_sens = Utilities::MPI::all_gather(mpi_communicator,
                                                                                    _current_raw_gradients[obj_id]);
    std::map<CellId, double> _obj_sensitivity_all_proc;
    for (const auto &sens_map : tmp_vec_sens)
      for (const auto&[cellid, val] : sens_map)
        if (_obj_sensitivity_all_proc[cellid] == 0.0)
          _obj_sensitivity_all_proc[cellid] = val;

    this->_regularization.DensitySensitivityFiltering(this->_bvp._dof_handler,
                                                      _obj_sensitivity_all_proc,
                                                      _smooth_obj_gradients);

    this->PushMapdataToOutput(_smooth_obj_gradients, "smooth_OBJ_grad", *this->_simp_output);

  }

  template<int dim>
  void SIMP_OCM<dim>::_OcUpdate(){
    TimerOutput::Scope t(this->compute_timer,
                         "SIMP_OCM<dim>::_OcUpdate");

    this->PushMapdataToOutput(this->_pseudo_densities, "density_before", *this->_simp_output);

    double lagrange_lower = this->_data.lagrange_lower,
           lagrange_upper = this->_data.lagrange_upper,
           step_length = this->_data.initial_density_step_length,
           line_search_tol = this->_data.line_search_tol,
           line_search_damping = this->_data.line_search_damping;

    std::map<CellId, double> design_update;
    std::map<CellId, double> physical_densities;

    double volume_constraint = _initial_raw_response_values[this->_data.constraints_ub_id[0]] * this->_data.constraints_ub[0]; // will work only for upper bound constraints
    while( (lagrange_upper - lagrange_lower)/(lagrange_upper + lagrange_lower) >  line_search_tol
          && lagrange_upper > 1e-40){
      _lagrange = 0.5 * (lagrange_upper + lagrange_lower);
      for(auto &[cellid, dens] : this->_pseudo_densities) {
        design_update[cellid] = std::max(0.0,
                                         std::max(dens - step_length,
                                                  std::min(1.0,
                                                           std::min(dens + step_length,
                                                                    dens * std::pow(std::max(1.0e-10,
                                                                        -_smooth_obj_gradients[cellid] / _lagrange),
                                                                        line_search_damping)
                                                                  )
                                                          )
                                                 )
                                          );
        physical_densities[cellid] = GetPhysicalDensity(dens, this->_data.initial_penalty);
      }

      if( (_ComputeVolumeFromDensity(design_update) - volume_constraint) > 0.0)
        lagrange_lower = _lagrange;
      else
        lagrange_upper = _lagrange;
    }

    this->_pseudo_densities.clear();
    this->_pseudo_densities = design_update;

    // Setting pseudo density of non design cells to one.
    for(auto &non_design_cell : this->_non_design_cells){
      if(this->_pseudo_densities.find(non_design_cell) != this->_pseudo_densities.end() )
        this->_pseudo_densities[non_design_cell] = 1.0;
    }

    this->PushMapdataToOutput(this->_pseudo_densities, "density", *this->_simp_output);
    this->PushMapdataToOutput(physical_densities, "physical_density", *this->_simp_output);

  }

  template<int dim>
  void SIMP_OCM<dim>::_AddDensityDataToOutput(){

    const unsigned int n_cells = this->_mesh.domain_parallel->n_active_cells();

    std::map<unsigned int, Vector<double>> raw_density_gradients;
    for (auto &[id, raw_grad] : _current_raw_gradients)
      raw_density_gradients[id].reinit(n_cells);

    unsigned int i =0;
    for (auto &[id, raw_grad] : _current_raw_gradients) {
      i =0;
      for (auto cell : this->_bvp._dof_handler.active_cell_iterators()) {
        if (!cell->is_locally_owned()) {
          ++i;
          continue;
        }
        raw_density_gradients[id][i] = raw_grad[cell->id()];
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
      this->_simp_output->template PushDataName<Vector<double>>(raw_density_grad, grad_names,
                                                                grad_component_interpretation,
                                                                &this->_bvp._dof_handler);
    }

  }

  template<int dim>
  void SIMP_OCM<dim>::_PrintToConsole(const std::string& type){
    PROJ_MPI_BARRIER
    if (this_mpi_process == 0) {

      std::cout << std::setprecision(3) << std::scientific << std::setfill(' ');

      int long_width = 11;
      int n_long_entries = 6;

      int width = 2 * n_long_entries + long_width * n_long_entries - 1;

      // Print iteration header
      if (type == "header") {

        std::cout << "  ";
        for (int i = 0; i < width; ++i)
          std::cout << "_";
        std::cout << std::endl;

        std::cout << " |" << center("Optimality Criteria Method.", width - 1);

        std::cout << " |" << std::endl;

        std::cout << " |";
        for (int i = 0; i < width; ++i)
          std::cout << "_";
        std::cout << "|" << std::endl;

        std::cout << std::setfill(' ')
                  << " |" << center("TOTAL", long_width)
                  << " |" << center("OBJ", long_width)
                  << " |" << center("VOL", long_width)
                  << " |" << center("CHANGE", long_width)
                  << " |" << center("LAGRANGE", long_width)
                  << " |" << center("%GREY", long_width)
                  << " |" << std::endl;

        std::cout << " |";
        for (int i = 0; i < width; ++i)
          std::cout << "_";
        std::cout << "|" << std::endl;
      }

      if (type == "data") {

        unsigned int obj_idx = this->_data.objectives_id[0] ,
                     con_idx = this->_data.constraints_id[0];
        std::stringstream major_it_stream;
        std::cout << " |" << std::setw(long_width) << opt_iteration;
        std::cout << " |" << std::setw(long_width) << _current_raw_response_values[obj_idx];
        std::cout << " |" << std::setw(long_width) << _current_raw_response_values[con_idx];
        std::cout << " |" << std::setw(long_width) << _change;
        std::cout << " |" << std::setw(long_width) << _lagrange;
        std::cout << " |" << std::setw(long_width-1) << (100.0 * _percent_of_grey) << "%";

        std::cout << " |" << std::endl;
      }

      if (type == "footer") {

        std::cout << " |";
        for (int i = 0; i < width; ++i)
          std::cout << "_";
        std::cout << "|" << std::endl;

        if ( opt_iteration < this->_data.ocm_max_iteration) {
          if(_percent_of_grey < this->_data.grey_threshold_ocm)
            std::cout << " |" << center("Optimization terminated based on gery threshold", width - 1);
          else
            std::cout << " |" << center("Optimization problem converged", width - 1);
        }
        else
          std::cout << " |" << center("Optimization iteration limit reached", width - 1);

        std::cout << " |" << std::endl;

        std::cout << " |";
        for (int i = 0; i < width; ++i)
          std::cout << "_";
        std::cout << "|" << std::endl;

        std::cout << "Final response value : ";
        for (const auto &iter : _current_raw_response_values)
          std::cout << iter.second << "    ";
        std::cout << std::endl;

        std::cout << "Ratio final / initial response values : ";
        for (unsigned int it = 0; it < _current_raw_response_values.size(); ++it)
          std::cout << _current_raw_response_values[it] / _initial_raw_response_values[it] << "    ";
        std::cout << std::endl;
      }


    }
    PROJ_MPI_BARRIER
    std::cout << std::defaultfloat;

  }

  template<int dim>
  void SIMP_OCM<dim>::_ComputeGreyAndChange(){

    double n_design_cells_proc = 0,
        n_solid_cells_proc = 0,
        n_void_cells_proc = 0,
        n_grey_cells_proc = 0;

    double change_per_proc = 0.0;
    for(const auto &[cellid, dens] : this->_pseudo_densities){

      if (dens > 1e-4) {
        ++n_design_cells_proc;
        if (dens < this->_data.quasi_void_threshold)
          ++n_void_cells_proc;
        else if (dens > this->_data.quasi_solid_threshold)
          ++n_solid_cells_proc;
        else
          ++n_grey_cells_proc;
      }

      double diff = std::abs(dens - _old_pseudo_densities[cellid]);
      change_per_proc += diff;
    }
    _change = Utilities::MPI::sum(change_per_proc, mpi_communicator) / this->_mesh.domain_parallel->n_global_active_cells();

    double n_design_cells = Utilities::MPI::sum(n_design_cells_proc, mpi_communicator);
    double n_solid_cells = Utilities::MPI::sum(n_solid_cells_proc, mpi_communicator);
    double n_void_cells = Utilities::MPI::sum(n_void_cells_proc, mpi_communicator);
    double n_grey_cells = Utilities::MPI::sum(n_grey_cells_proc, mpi_communicator);

    if(this->_data.verbose) {
      pcout << " n_design_cells = " << n_design_cells
            << " n_solid_cells = " << n_solid_cells
            << " n_void_cells = " << n_void_cells
            << " n_grey_cells = " << n_grey_cells
            << std::endl;
    }

    _percent_of_grey = n_grey_cells / n_design_cells;

  }

  template<int dim>
  void SIMP_OCM<dim>::Run() {

    this->_GetNonDesignId();

    //Initial Pseudo density value
    for (const auto &cell : this->_mesh.domain_parallel->active_cell_iterators()) {
      if (!cell->is_locally_owned())
        continue;

      if(std::find(this->_non_design_cells.begin(), this->_non_design_cells.end(), cell->id()) != this->_non_design_cells.end())
        this->_pseudo_densities[cell->id()] = 1.0;
      else
        this->_pseudo_densities[cell->id()] = this->_data.initial_density;
    }

    this->_bvp.SetPseudoDensities(this->_pseudo_densities);

    opt_iteration = 0;
    _change = 1.0;
    _PrintToConsole("header");

    while(_change > this->_data.design_change_tol && opt_iteration < this->_data.ocm_max_iteration ){

      _old_pseudo_densities.clear();
      _old_pseudo_densities = this->_pseudo_densities;

      this->_response_handler->RunBVP();
      this->_response_handler->RunAdjointBVP();
      PROJ_MPI_BARRIER

      // response data
      _current_raw_response_values.clear();
      _current_raw_response_values = this->_response_handler->GetValuesMap();
      if(opt_iteration == 0)
        _initial_raw_response_values = _current_raw_response_values;
      // gradient data
      _current_raw_gradients.clear();
      _current_raw_gradients = this->_response_handler->GetDensityGradientsMap();
      _SmoothingGradients();

      _OcUpdate();
      this->_bvp.SetPseudoDensities(this->_pseudo_densities);

      _ComputeGreyAndChange();

      if(_percent_of_grey < this->_data.grey_threshold_ocm)
        break;

      _AddDensityDataToOutput();

      this->_WriteDomainOutput(opt_iteration);

      _PrintToConsole("data");

      ++opt_iteration;

    }

    _PrintToConsole("footer");

  }
  
  }// End of StructuralOptimization namespace


template
class StructuralOptimization::SIMP_OCM<2>;

template
class StructuralOptimization::SIMP_OCM<3>;
