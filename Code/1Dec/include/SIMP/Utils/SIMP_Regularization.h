#pragma once

// C++ headers
#include <iostream>

// Deal.II headers
#include <deal.II/grid/grid_tools.h>

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_accessor.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/fe_q.h>

#include <deal.II/lac/diagonal_matrix.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/sparse_direct.h>
#include <deal.II/lac/affine_constraints.h>

#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/solver_control.h>

// Project headers
#include <Parameter.h>
#include <Utilities.h>


namespace StructuralOptimization {

  using namespace dealii;

  template<int dim>
  class SIMP_Regularization {
  public:
    SIMP_Regularization(Parameter &);

    ~SIMP_Regularization();

    void FilterDensity(DoFHandler<dim> &);

    /**
    * Sensitivity filter
    * @param dof_handler_base
    * @param pseudo_densities
    * @param sensitivities
    * @param filtered_sensitivity
    */
    void
    DensitySensitivityFiltering(DoFHandler<dim> &dof_handler_base,
                                std::map<CellId, double> &sensitivities,
                                std::map<CellId, double> &filtered_sensitivity);

    /**
    * Sensitivity filter
    * @param dof_handler_base
    * @param pseudo_densities
    * @param sensitivities
    * @param filtered_sensitivity
    */
    void
    FractionSensitivityFiltering(DoFHandler<dim> &dof_handler_base,
                                std::map<CellId, double> &pseudo_fractions,
                                std::map<CellId, double> &sensitivities,
                                std::map<CellId, double> &filtered_sensitivity);


  private:

    double _filter_radius;

    void _ComputeNeighbors();

    /// Neighbour list for mesh independent filter for density-based sensitivities. Assembled only once.
    /// The key is the cell value, and the value is the list of neighbours and their distance from the key.
    std::map<CellId, std::map<CellId, double>> _neighbour_list;

    Data &_data;
    MPI_Comm &mpi_communicator;
    const unsigned int &this_mpi_process;
    TimerOutput &compute_timer;
  };
}
