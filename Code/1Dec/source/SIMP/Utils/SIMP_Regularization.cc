// C++ headers

// Deal.II headers

// Project headers
#include <SIMP_Regularization.h>

namespace StructuralOptimization {

  template<int dim>
  SIMP_Regularization<dim>::SIMP_Regularization(Parameter &par_)
      : _data(par_.data),
        mpi_communicator(par_.mpi_communicator),
        this_mpi_process(par_.this_mpi_process),
        compute_timer(par_.compute_timer) {}

  template<int dim>
  SIMP_Regularization<dim>::~SIMP_Regularization() = default;

  template<int dim>
  void SIMP_Regularization<dim>::_ComputeNeighbors() {
    _filter_radius = _data.initial_filter_radius;

  }

  template<int dim>
  void SIMP_Regularization<dim>::DensitySensitivityFiltering(DoFHandler<dim> &dof_handler,
                                                             std::map<CellId, double> &sensitivities,
                                                             std::map<CellId, double> &filtered_sensitivity) {

    // CDEV:
    // For mesh independent filter based on radius.
    // Creating neighbour list:
    //    Gather a list of cell center and CellId from all process.
    //    For each cell loop over the list and check which cells are inside the radius.
    //    Create a neighbour list of CellId and their distance form current cell within the radius.
    // Based on this list smoothing operation is performed.

    // code to create neighbour list ----------------------
    if (_neighbour_list.empty()) { // Assemble the list only once

      std::map<CellId, Point<dim>> cellId_center_proc;
      for (const auto &cell : dof_handler.active_cell_iterators()) {
        if (!cell->is_locally_owned())
          continue;
        cellId_center_proc[cell->id()] = cell->center();
      }

      std::vector<std::map<CellId, Point<dim>>> temp_center = Utilities::MPI::all_gather(
          mpi_communicator, cellId_center_proc);

      std::map<CellId, Point<dim>> cellId_center;

      for (const auto &center_map : temp_center)
        for (const auto&[cellid, val] : center_map)
          if (cellId_center.find(cellid) == cellId_center.end())
            cellId_center[cellid] = val;

      for (const auto &cell : dof_handler.active_cell_iterators()) {
        if (!cell->is_locally_owned())
          continue;

        for (const auto &[cellid, val] : cellId_center) {
          Point<dim> center = cell->center();
          double distance = center.distance(val);
          if (distance < _data.initial_filter_radius)
            _neighbour_list[cell->id()][cellid] = _data.initial_filter_radius - distance;
        }
      }
    }
    // end of neighbour list creation ----------------------

    // If neighbour list is still empty that means the filtering radius is smaller than the element size
    // In that case throw an error otherwise the topology optimization would produce checkboard patterns
    if (_neighbour_list.empty()) {
      throw std::runtime_error("Neighbour list for density filtering is empty. "
                               "That means the filtering radius was chosen smaller than the base element size. "
                               "Try increasing the filtering radius.");
    }

    for (const auto &cell : dof_handler.active_cell_iterators()) {
      if (!cell->is_locally_owned())
        continue;

      filtered_sensitivity[cell->id()] = 0; //= sensitivities[cell->id()];
      double sum_neighbour_weight = 0.0;
      for(const auto &neighbour : _neighbour_list[cell->id()]){
        if (sensitivities.find(neighbour.first) == sensitivities.end())
          continue;
        filtered_sensitivity[cell->id()] += sensitivities[neighbour.first] * neighbour.second;
        sum_neighbour_weight += neighbour.second;
      }
      filtered_sensitivity[cell->id()] /= (sum_neighbour_weight);

    } // end of loop over cells

  }

  template<int dim>
  void SIMP_Regularization<dim>::FractionSensitivityFiltering(DoFHandler<dim> &dof_handler,
                                                             std::map<CellId, double> &pseudo_fractions,
                                                             std::map<CellId, double> &sensitivities,
                                                             std::map<CellId, double> &filtered_sensitivity) {

    // CDEV:
    // For mesh independent filter based on radius.
    // Creating neighbour list:
    //    Gather a list of cell center and CellId from all process.
    //    For each cell loop over the list and check which cells are inside the radius.
    //    Create a neighbour list of CellId and their distance form current cell within the radius.
    // Based on this list smoothing operation is performed.

    std::map<CellId, double> all_pseudo_fractions;

    std::vector<std::map<CellId, double>> tmp_vec_fracs = Utilities::MPI::all_gather(mpi_communicator, pseudo_fractions);
    for (const auto &fracs_map : tmp_vec_fracs)
      for (const auto&[cellid, val] : fracs_map)
          all_pseudo_fractions[cellid] = val;



    // code to create neighbour list ----------------------
    if (_neighbour_list.empty()) { // Assemble the list only once

      std::map<CellId, Point<dim>> cellId_center_proc;
      for (const auto &cell : dof_handler.active_cell_iterators()) {
        if (cell->subdomain_id() != this->this_mpi_process)
          continue;
        cellId_center_proc[cell->id()] = cell->center();
      }

      std::vector<std::map<CellId, Point<dim>>> temp_center = Utilities::MPI::all_gather(
          mpi_communicator, cellId_center_proc);

      std::map<CellId, Point<dim>> cellId_center;

      for (const auto &center_map : temp_center)
        for (const auto&[cellid, val] : center_map)
          if (cellId_center.find(cellid) == cellId_center.end())
            cellId_center[cellid] = val;

      for (const auto &cell : dof_handler.active_cell_iterators()) {
        if (cell->subdomain_id() != this->this_mpi_process)
          continue;

        for (const auto &[cellid, val] : cellId_center) {
          Point<dim> center = cell->center();
          double distance = center.distance(val);
          if (distance < _data.initial_filter_radius)
            _neighbour_list[cell->id()][cellid] = _data.initial_filter_radius - distance;
        }
      }
    }
    // end of neighbour list creation ----------------------

    // If neighbour list is still empty that means the filtering radius is smaller than the element size
    // In that case throw an error otherwise the topology optimization would produce checkboard patterns
    if (_neighbour_list.empty()) {
      throw std::runtime_error("Neighbour list for density filtering is empty. "
                               "That means the filtering radius was chosen smaller than the base element size. "
                               "Try increasing the filtering radius.");
    }

    for (const auto &cell : dof_handler.active_cell_iterators()) {
      if (!cell->is_locally_owned())
        continue;

      filtered_sensitivity[cell->id()] = 0; //= sensitivities[cell->id()];
      double sum_neighbour_weight = 0.0;
      for (const auto &neighbour : _neighbour_list[cell->id()]) {
        if (sensitivities[neighbour.first] == 0.0 || sensitivities[neighbour.first] > 1.0)
          continue;
        filtered_sensitivity[cell->id()] += (all_pseudo_fractions[neighbour.first] * sensitivities[neighbour.first] *
                                             neighbour.second);
        sum_neighbour_weight += neighbour.second * all_pseudo_fractions[neighbour.first];
      }
      filtered_sensitivity[cell->id()] /= (sum_neighbour_weight);

    } // end of loop over cells

  }


}


template
class StructuralOptimization::SIMP_Regularization<2>;

template
class StructuralOptimization::SIMP_Regularization<3>;
