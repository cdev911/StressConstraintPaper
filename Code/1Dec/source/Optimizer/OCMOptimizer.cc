// C++ headers

// Deal.II headers

// Project headers
#include <OCMOptimizer.h>

namespace StructuralOptimization {
  using namespace dealii;

  template<int dim>
  OCMOptimizer<dim>::OCMOptimizer(Parameter &par_, Mesh<dim> &mesh_, EddBVP_<dim> &bvp_)
      : Optimizer_<dim>(par_, mesh_, bvp_),
        mpi_communicator(par_.mpi_communicator),
        this_mpi_process(par_.this_mpi_process),
        pcout(par_.pcout),
        compute_timer(par_.compute_timer)
        { }


  template<int dim>
  void OCMOptimizer<dim>::_AddShapeDataToOutput() {
    for (auto &[id, raw_shape_grad] : this->_current_raw_shape_gradients) {

      std::string response_name;
      if (std::count(this->_data.constraints_lb_id.begin(), this->_data.constraints_lb_id.end(), id)) {
        response_name = this->_data.responses[id] + "_LB";
      }
      else if (std::count(this->_data.constraints_ub_id.begin(), this->_data.constraints_ub_id.end(), id)) {
        response_name = this->_data.responses[id] + "_UB";
      }
      else if (std::count(this->_data.constraints_eq_id.begin(), this->_data.constraints_eq_id.end(), id)) {
        response_name = this->_data.responses[id] + "_EQ";
      }
      else
        response_name = this->_data.responses[id] + "_OBJ";

      std::vector<std::string> grad_names(dim, response_name + "_grad_raw");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          grad_component_interpretation(dim, DataComponentInterpretation::component_is_part_of_vector);
      this->_shape_output->template PushDataName<Vector<double>>(raw_shape_grad, grad_names,
                                                                 grad_component_interpretation,
                                                                 &this->_bvp._dof_handler_shape);
    }

    for (auto &[id, mod_shape_grad] : this->_modified_shape_gradients) {

      std::string response_name;
      if (std::count(this->_data.constraints_lb_id.begin(), this->_data.constraints_lb_id.end(), id)) {
        response_name = this->_data.responses[id] + "_LB";
      }
      else if (std::count(this->_data.constraints_ub_id.begin(), this->_data.constraints_ub_id.end(), id)) {
        response_name = this->_data.responses[id] + "_UB";
      }
      else if (std::count(this->_data.constraints_eq_id.begin(), this->_data.constraints_eq_id.end(), id)) {
        response_name = this->_data.responses[id] + "_EQ";
      }
      else
        response_name = this->_data.responses[id] + "_OBJ";

      std::vector<std::string> grad_names(dim, response_name + "_grad_mod");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          grad_component_interpretation(dim, DataComponentInterpretation::component_is_part_of_vector);
      this->_shape_output->template PushDataName<Vector<double>>(mod_shape_grad, grad_names,
                                                                 grad_component_interpretation,
                                                                 &this->_bvp._dof_handler_shape);
    }

    unsigned int i = 0;
    Vector<double> boundary_ids(this->_mesh.shape.n_active_cells());
    for (auto & cell : this->_mesh.shape.active_cell_iterators()) {
      boundary_ids[i] = cell->material_id();
      ++i;
    }

    std::vector<std::string> boundary_names(1, "boundary_id");
    std::vector<DataComponentInterpretation::DataComponentInterpretation>
        boundary_component_interpretation(DataComponentInterpretation::component_is_scalar);
    this->_shape_output->template PushDataName<Vector<double>>(boundary_ids, boundary_names,
                                                               boundary_component_interpretation,
                                                               &this->_bvp._dof_handler_shape);



    std::vector<std::string> descent_dir_names(dim, "design_update");
    std::vector<DataComponentInterpretation::DataComponentInterpretation>
        descent_dir_component_interpretation(dim, DataComponentInterpretation::component_is_part_of_vector);
    this->_shape_output->template PushDataName<Vector<double>>(_shape_design_update, descent_dir_names,
                                                               descent_dir_component_interpretation,
                                                               &this->_bvp._dof_handler_shape);

    std::vector<std::string> al_sens_names(dim, "al_sens");
    this->_shape_output->template PushDataName<Vector<double>>(_al_shape_sensitivity, al_sens_names,
                                                               descent_dir_component_interpretation,
                                                               &this->_bvp._dof_handler_shape);



    std::vector<std::string> normal_names(dim, "normal");
    Vector<double> vertex_normal = this->response_handler->GetVertexNormals();
    this->_shape_output->template PushDataName<Vector<double>>(vertex_normal, normal_names,
                                                           descent_dir_component_interpretation,
                                                           &this->_bvp._dof_handler_shape);


  }


  template<int dim>
  void OCMOptimizer<dim>::_PrintToConsole(const std::string& type){
    PROJ_MPI_BARRIER
    if (this_mpi_process == 0) {

      std::cout << std::setprecision(3) << std::scientific << std::setfill(' ');

      int long_width = 11;
      int n_long_entries = 5;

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
        std::cout << " |" << std::setw(long_width) << _opt_iteration;
        std::cout << " |" << std::setw(long_width) << _current_response_values[obj_idx];
        std::cout << " |" << std::setw(long_width) << _current_response_values[con_idx];
        std::cout << " |" << std::setw(long_width) << _change;
        std::cout << " |" << std::setw(long_width) << _lagrange;

        std::cout << " |" << std::endl;

        _convergence_history["iteration"].push_back(_opt_iteration);
        _convergence_history["objective"].push_back(_current_response_values[obj_idx]);
        _convergence_history["constraint"].push_back(_current_response_values[con_idx]);
        _convergence_history["change"].push_back(_change);
        _convergence_history["lagrange"].push_back(_lagrange);

      }

      if (type == "footer") {

        std::cout << " |";
        for (int i = 0; i < width; ++i)
          std::cout << "_";
        std::cout << "|" << std::endl;

        if (_opt_iteration < this->_data.ocm_max_iteration)
          std::cout << " |" << center("Optimization problem converged", width - 1);
        else
          std::cout << " |" << center("Optimization iteration limit reached", width - 1);

        std::cout << " |" << std::endl;

        std::cout << " |";
        for (int i = 0; i < width; ++i)
          std::cout << "_";
        std::cout << "|" << std::endl;

        std::cout << "Final response value : ";
        for (const auto &iter : _current_response_values)
          std::cout << iter.second << "    ";
        std::cout << std::endl;

        std::cout << "Ratio final / initial response values : ";
        for (unsigned int it = 0; it < _current_response_values.size(); ++it)
          std::cout << _current_response_values[it] / _initial_response_values[it] << "    ";
        std::cout << std::endl;
      }


    }
    PROJ_MPI_BARRIER
    std::cout << std::defaultfloat;

  }

  template<int dim>
  void OCMOptimizer<dim>::_WriteConvergenceHistory(){
    PROJ_MPI_BARRIER
    if (this_mpi_process == 0) {
      // sanity check, check if all the values in map have same size.
      unsigned int size = _convergence_history["iteration"].size();
      for (const auto &entry: _convergence_history) {
        if (entry.second.size() != size) {
          std::cerr << "Size error: " << std::endl;
          for (const auto &iter: _convergence_history) {
            std::cerr << iter.first << " : " << std::to_string(iter.second.size()) << std::endl;
          }
          throw std::runtime_error("Error in collecting logging details: look the above size output on the screen");
        }
      }

      std::string logging_filename = this->_data.destination_path + this->_data.analysis_name
                                     + "-P" + std::to_string(this_mpi_process)
                                     + "-convergence.csv";
      std::ofstream convergence_log(logging_filename, std::ios_base::out);
      // first write the names
      for (const auto &entry: _convergence_history)
        convergence_log << entry.first << " , ";
      convergence_log << std::endl;
      // write the entries.
      for (unsigned int i = 0; i < size; ++i) {
        for (const auto &entry: _convergence_history)
          convergence_log << entry.second[i] << " , ";
        convergence_log << std::endl;
      }
      convergence_log.close();
    }
    PROJ_MPI_BARRIER
  }

  template<int dim>
  void OCMOptimizer<dim>::SetRawInitialConstraintValues(std::map<unsigned int, double> &raw_initial_response_values) {
    for(auto &[id, val] : raw_initial_response_values){
      _initial_response_values[id] = val;
      _list_of_set_initial_responses.push_back(id);
    }

  }

  template<int dim>
  void OCMOptimizer<dim>::_ComputeDesignUpdate(const double& lagrange, DataOutput<dim - 1, ShapeTriaType<dim>, DoFHandler<dim - 1, dim>> &oc_update_output){
    unsigned int obj_idx = this->_data.objectives_id[0] ,
        con_idx = this->_data.constraints_id[0];

    _al_shape_sensitivity = this->_modified_shape_gradients[con_idx];
    _al_shape_sensitivity *= lagrange;
    _al_shape_sensitivity += this->_modified_shape_gradients[obj_idx];

    _shape_design_update = _al_shape_sensitivity;
    _shape_design_update *= -1.0 / _al_shape_sensitivity.l2_norm();

    std::vector<std::string> descent_dir_names(dim, "al_shape_sensitivity"),
                             obj_names(dim, "obj_sens") ,
                             con_names(dim, "con_sens"),
                             before_names(dim, "design_update_before_traction");
    std::vector<DataComponentInterpretation::DataComponentInterpretation>
        descent_dir_component_interpretation(dim, DataComponentInterpretation::component_is_part_of_vector);
    oc_update_output.template PushDataName<Vector<double>>(_al_shape_sensitivity, descent_dir_names,
                                                           descent_dir_component_interpretation,
                                                           &this->_bvp._dof_handler_shape);
    oc_update_output.template PushDataName<Vector<double>>(this->_modified_shape_gradients[obj_idx], obj_names,
                                                           descent_dir_component_interpretation,
                                                           &this->_bvp._dof_handler_shape);
    oc_update_output.template PushDataName<Vector<double>>(this->_modified_shape_gradients[con_idx], con_names,
                                                           descent_dir_component_interpretation,
                                                           &this->_bvp._dof_handler_shape);
    oc_update_output.template PushDataName<Vector<double>>(_shape_design_update, before_names,
                                                           descent_dir_component_interpretation,
                                                           &this->_bvp._dof_handler_shape);

    if (!this->_data.traction_method) {
      this->_regularization.DirectShapeSensitivityFiltering(this->_bvp._dof_handler_shape, this->_bvp.shape_constraints,
                                                            _shape_design_update, this->response_handler->GetVertexNormals());

      PROJ_MPI_BARRIER
    }
    if (this->_data.traction_method)
      this->_regularization.RunTractionMethod(this->_bvp._dof_handler_shape, this->_bvp.shape_constraints,
                                              _shape_design_update,
                                              this->response_handler->GetVertexNormals());

    std::vector<std::string> names(dim, "design_update_after_traction");
    oc_update_output.template PushDataName<Vector<double>>(_shape_design_update, names,
                                                           descent_dir_component_interpretation,
                                                           &this->_bvp._dof_handler_shape);

  } // end of function


  template<int dim>
  double OCMOptimizer<dim>::_ComputeVolumeFromShape(){

    double local_volume = 0.0;

    // You can have a FE_Q of polynomial degree 1, Since for volume computation we are only using the quadrature rule of the boundary cells.
    FESystem<dim> fe(FE_Q<dim>(1), 1);
    const QGauss<dim> quadrature_formula(this->_data.cut_cell_quadrature);
    FEValues<dim> fe_values(fe, quadrature_formula,
                            update_quadrature_points | update_JxW_values);

    for (const auto &cell : this->_mesh.base_dof_handler.active_cell_iterators()) {
      // if cell belong to some other domain, do nothing
      if (!cell->is_locally_owned())
        continue;

      if (cell->material_id() == e_outside_cell)
        continue;

      if (EddTools::CellIsInside<dim>(cell)){
        // If the cell is inner, append whole cell volume
        if (cell->material_id() != e_boundary_cell) {
            local_volume += cell->measure();
        } else{
          fe_values.reinit(cell);
          for (unsigned int q = 0; q < fe_values.n_quadrature_points; ++q) {
            Point<dim> q_point = fe_values.quadrature_point(q);

            if (GeometryAlgorithms::PointInShape(q_point, this->_bvp._tria_shape,
                                                 this->_bvp.min_face_length_base)) {
              local_volume += cell->measure() * 1. / fe_values.n_quadrature_points;
            } // if point in shape
          } // end of loop over q points
        } // end of else
      } // end of cell inside

      fe_values.reinit(cell);

    } // end of loop over cells

    double volume = Utilities::MPI::sum(local_volume, mpi_communicator);
    return volume;

  }

  template<int dim>
  void OCMOptimizer<dim>::_OcUpdate(){
    TimerOutput::Scope t(this->compute_timer,
                         "OCMOptimizer<dim>::_OcUpdate");

    DataOutput<dim - 1, ShapeTriaType<dim>, DoFHandler<dim - 1, dim>> oc_update_output(this->_data, mpi_communicator, compute_timer, "oc_update_it" + std::to_string(_opt_iteration), this->_mesh.shape);
    oc_update_output.SwitchOffOutput();

    double lagrange_lower = this->_data.lagrange_lower,
        lagrange_upper = this->_data.lagrange_upper,
        line_search_tol = this->_data.line_search_tol;

    this->_mesh.GetShape(this->_bvp._dof_handler_shape, _original_shape);

    double volume_constraint = _initial_response_values[this->_data.constraints_ub_id[0]] * this->_data.constraints_ub[0]; // will work only for upper bound constraints

//    if((_ComputeVolumeFromShape() - volume_constraint) > 0.0)
//      lagrange_lower = std::max(std::sqrt(_lagrange), this->_data.lagrange_lower);
//    else
//      lagrange_upper = std::min(std::pow(_lagrange,2.0), this->_data.lagrange_upper);

    unsigned int loop_counter = 0;
    while( (lagrange_upper - lagrange_lower)/(lagrange_upper + lagrange_lower) >  line_search_tol
           && lagrange_upper > 1e-8){

      _lagrange = 0.5 * (lagrange_upper + lagrange_lower);

      _ComputeDesignUpdate(_lagrange, oc_update_output);

      Vector<double> before_shape;
      this->_mesh.MoveShape(this->_bvp._dof_handler_shape, _shape_design_update, before_shape);
      PROJ_MPI_BARRIER
      this->_mesh.ResetBase(this->_bvp._dof_handler_base);
      this->_mesh.mesh_tracking->RunTracking();

      std::vector<std::string> descent_dir_names(dim, "ocm_design_update");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          descent_dir_component_interpretation(dim, DataComponentInterpretation::component_is_part_of_vector);
      oc_update_output.template PushDataName<Vector<double>>(_shape_design_update, descent_dir_names,
                                                             descent_dir_component_interpretation,
                                                             &this->_bvp._dof_handler_shape);

      oc_update_output.WriteDataOutput(loop_counter);

      if( (_ComputeVolumeFromShape() - volume_constraint) > 0.0)
        lagrange_lower = _lagrange;
      else
        lagrange_upper = _lagrange;

      ++loop_counter;

      Vector<double> dummy_shape;
      this->_mesh.UpdateShape(this->_bvp._dof_handler_shape, before_shape);
    } // end of while loop

    Vector<double> before_shape;
    this->_mesh.MoveShape(this->_bvp._dof_handler_shape, _shape_design_update, before_shape);
    PROJ_MPI_BARRIER
    this->_mesh.ResetBase(this->_bvp._dof_handler_base);
    this->_mesh.mesh_tracking->RunTracking();

    _change = _shape_design_update.l2_norm();

  }

  template<int dim>
  void OCMOptimizer<dim>::Run() {

    _opt_iteration = 0;
    _change = 1.0;
    _PrintToConsole("header");

    while(/* _change > this->_data.design_change_tol && */ _opt_iteration < this->_data.ocm_max_iteration){

      this->_bvp.Run();

      this->response_handler->RunAdjointBVP();
      PROJ_MPI_BARRIER

      std::map<unsigned int, double> response_values = this->response_handler->GetValues();

      if(_opt_iteration == 0) {
        for (auto &[id, val] : response_values) {
          if (std::find(_list_of_set_initial_responses.begin(), _list_of_set_initial_responses.end(), id) ==
              _list_of_set_initial_responses.end())
            _initial_response_values[id] = response_values[id];
        }
      }

      _current_response_values.clear();
      _current_response_values = response_values;

      // gradient data
      this->_current_raw_shape_gradients.clear();
      this->_current_raw_shape_gradients = this->response_handler->GetRawShapeGradients();

      this->_modified_shape_gradients = this->_current_raw_shape_gradients;
      for(auto &[id, shape_gradient] : this->_modified_shape_gradients) {
        if(_initial_response_values[id] != 0.0)
          shape_gradient /= std::abs(_initial_response_values[id]);
        this->_bvp.shape_constraints.distribute(shape_gradient);
      }

      _OcUpdate();

      PROJ_MPI_BARRIER
      _AddShapeDataToOutput();

      this->_WriteBaseOutput(_opt_iteration);

//      DataOutput<dim - 1, ShapeTriaType<dim>, DoFHandler<dim - 1, dim>> debug_output(this->_data, mpi_communicator, compute_timer, "shape-debug-" + std::to_string(_opt_iteration), this->_mesh.shape);
//      debug_output.WriteDataOutput();
//      FILE_LINE
      this->_WriteShapeOutput(_opt_iteration);
//      FILE_LINE

      _PrintToConsole("data");

      if(this->_data.adaptive_shape_refinement) {
        this->_mesh.AdaptiveShapeRefinement(true);
        this->_SetupShape();
      }

      ++_opt_iteration;

    }

    _PrintToConsole("footer");
    this->_mesh.WriteGeoFile(this->_bvp._dof_handler_shape);
    _WriteConvergenceHistory();

  }


}// End of StructuralOptimization namespace


template
class StructuralOptimization::OCMOptimizer<2>;

template
class StructuralOptimization::OCMOptimizer<3>;
