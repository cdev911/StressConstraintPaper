// C++ headers

// Deal.II headers

// Project headers
#include <BubbleResponseComplianceAnalytical.h>

namespace StructuralOptimization {

  template<int dim>
  BubbleResponseComplianceAnalytical<dim>::BubbleResponseComplianceAnalytical(Parameter &par_, Mesh<dim> &mesh_, EddBVP_<dim> &bvp_)
      :
      BubbleResponse_<dim>(par_, mesh_, bvp_),
      mpi_communicator(par_.mpi_communicator),
      this_mpi_process(par_.this_mpi_process),
      pcout(par_.pcout),
      compute_timer(par_.compute_timer),
      _data(par_.data),
      _mesh(mesh_),
      _bvp(bvp_),
      _mat(par_.data) {

  }

  template<int dim>
  void BubbleResponseComplianceAnalytical<dim>::_ComputeSensitivity() {
    TimerOutput::Scope t(this->compute_timer, "BubbleResponseComplianceAnalytical<dim>::_ComputeSensitivity");
    if(dim ==3)
      throw std::runtime_error ("BubbleResponseComplianceAnalytical<dim>::_ComputeSensitivity() works only for 2D, implement for 3D.");

    _sensitivity.reinit(_bvp._locally_owned_smooth_dofs, mpi_communicator);

    unsigned int enum_index = e_compliance_topo;
    _sensitivity = _bvp.GetPostprocessingData(enum_index);


    // To get the min and max sensitivity

    double boundary_zone = ((6.0 * _bvp.min_face_length_base) < (1.5*_data.bubble_patch_radius)) ? (1.5*_data.bubble_patch_radius) : (6.0 * _bvp.min_face_length_base);
    unsigned int dofs_per_cell, dof_index;
    std::vector<unsigned int> local_dof_indices;

    for(const auto& cell : _bvp._smoothing_dof_handler.active_cell_iterators()){
      if (!cell->is_locally_owned())
        continue;

      Point<dim> cell_center = cell->center();
      double distance_from_shape = _mesh.DistanceFromShape(cell_center);
      if(distance_from_shape < boundary_zone)
        continue;

      dofs_per_cell = cell->get_fe().dofs_per_cell;
      local_dof_indices.resize(dofs_per_cell);
      cell->get_dof_indices(local_dof_indices);

      for (unsigned int i = 0; i < dofs_per_cell; ++i) {
        dof_index = local_dof_indices[i];
        double topo_sens;

        topo_sens = _sensitivity[dof_index];

        if (topo_sens <= _min_sensitivity) {
          _min_sensitivity = topo_sens;
        }
        if (topo_sens >= _max_sensitivity) {
          _max_sensitivity = topo_sens;
        }
      } // end of loop over dofs
    }

    std::vector<double> min_sensitivities = Utilities::MPI::all_gather(mpi_communicator, _min_sensitivity);
    std::vector<double> max_sensitivities = Utilities::MPI::all_gather(mpi_communicator, _max_sensitivity);

    _min_sensitivity = *(std::min_element(min_sensitivities.begin(),min_sensitivities.end()));
    _max_sensitivity = *(std::min_element(max_sensitivities.begin(),max_sensitivities.end()));

    std::cout << __FILE__ << ":" << __LINE__ << "| P:" << this_mpi_process
              << " min_sens= " << _min_sensitivity
              << " max_sens= " << _max_sensitivity << std::endl;

  }


  template<int dim>
  Point<dim> BubbleResponseComplianceAnalytical<dim>::GetBubblePosition() {
    TimerOutput::Scope t(this->compute_timer, "BubbleResponseComplianceAnalytical<dim>::GetBubblePosition");
    if(dim ==3)
      throw std::runtime_error ("BubbleResponseComplianceAnalytical<dim>::GetBubblePosition() works only for 2D, implement for 3D.");

    _ComputeSensitivity();

    Point<dim> min_position;
    double min_sensitivity = 1e20;

    double boundary_zone = ((6.0 * _bvp.min_face_length_base) < (1.5*_data.bubble_patch_radius)) ? (1.5*_data.bubble_patch_radius) : (6.0 * _bvp.min_face_length_base);
    unsigned int dofs_per_cell, dof_index;
    std::vector<unsigned int> local_dof_indices;
    bool valid_candidate = false;

    for(const auto& cell : _bvp._smoothing_dof_handler.active_cell_iterators()){
      if (!cell->is_locally_owned())
        continue;

      Point<dim> cell_center = cell->center();
      double distance_from_shape = _mesh.DistanceFromShape(cell_center);
      if(distance_from_shape < boundary_zone)
        valid_candidate = false;
      else
        valid_candidate = true;

      if(_data.mirror_patch ){
        double distance_from_mirror = std::abs(cell_center[_data.mirror_about_axis] - _data.mirror_center_coord);
        if(distance_from_mirror < boundary_zone)
          valid_candidate = false;
        else
          valid_candidate = true;
      }

      dofs_per_cell = cell->get_fe().dofs_per_cell;
      local_dof_indices.resize(dofs_per_cell);
      cell->get_dof_indices(local_dof_indices);

      for (unsigned int i = 0; i < dofs_per_cell; ++i) {
        dof_index = local_dof_indices[i];
        double topo_sens;

        topo_sens = _sensitivity[dof_index];

        if(valid_candidate) {
          if (topo_sens < min_sensitivity) {
            min_sensitivity = topo_sens;
            min_position = cell->vertex(i);
          }
        }
      } // end of loop over dofs
    }

    std::vector<Point<dim>> min_points = Utilities::MPI::all_gather(mpi_communicator, min_position);
    std::vector<double> min_sensitivities = Utilities::MPI::all_gather(mpi_communicator, min_sensitivity);

    int minElementIndex = std::min_element(min_sensitivities.begin(),min_sensitivities.end()) - min_sensitivities.begin();

    min_position = min_points[minElementIndex];

    return min_position;
  }

  template<int dim>
  void BubbleResponseComplianceAnalytical<dim>::_PrepareBubblePointsToRemove() {
    std::cout << __FILE__ << ":" << __LINE__ << "| P:" << this_mpi_process << " I am removing bubble" << std::endl;

    this->_points_to_remove.clear();

    _ComputeSensitivity();

    double boundary_zone = ((6.0 * _bvp.min_face_length_base) < (1.5*_data.bubble_patch_radius)) ? (1.5*_data.bubble_patch_radius) : (6.0 * _bvp.min_face_length_base);

    unsigned int dofs_per_cell, dof_index;
    std::vector<unsigned int> local_dof_indices;

    for(const auto& cell : _bvp._smoothing_dof_handler.active_cell_iterators()){
      if (!cell->is_locally_owned())
        continue;

      Point<dim> cell_center = cell->center();
      double distance_from_shape = _mesh.DistanceFromShape(cell_center);
      if(distance_from_shape < boundary_zone)
        continue;

      dofs_per_cell = cell->get_fe().dofs_per_cell;
      local_dof_indices.resize(dofs_per_cell);
      cell->get_dof_indices(local_dof_indices);

      for (unsigned int i = 0; i < dofs_per_cell; ++i) {
        dof_index = local_dof_indices[i];
        double topo_sens;

        topo_sens = _sensitivity[dof_index];

        if (topo_sens < (1.1*_min_sensitivity)) {
          this->_points_to_remove.push_back(cell->center());

//          cell->set_material_id(e_outside_cell);
          std::cout << __FILE__ << ":" << __LINE__ << "| P:" << this_mpi_process
                    << " Removing cell with center: " << cell->center()
                    << " Sensitivity = " << topo_sens
                    << " Min sensitivity = " << _min_sensitivity
                    << " Max sensitivity = " << _max_sensitivity << std::endl;
          continue;
        }
      } // end of loop over dofs
    }

  }

  template<int dim>
  void BubbleResponseComplianceAnalytical<dim>::PushBubbleOutputData(DataOutput<dim, BaseTriaType<dim>, hp::DoFHandler<dim>> &output) {

    std::vector<std::string> sens_names(1, "topo_sens");
    std::vector<DataComponentInterpretation::DataComponentInterpretation>
        sens_data_component_interpretation(1, DataComponentInterpretation::component_is_scalar);
    output.template PushDataName<LA::MPI::Vector>(_sensitivity, sens_names,
                                                                    sens_data_component_interpretation,
                                                                    &_bvp._smoothing_dof_handler);
  }// end of functions

} // End of StructuralOptimization namespace

template
class StructuralOptimization::BubbleResponseComplianceAnalytical<2>;

template
class StructuralOptimization::BubbleResponseComplianceAnalytical<3>;