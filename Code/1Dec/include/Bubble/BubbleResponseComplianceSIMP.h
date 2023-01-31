#pragma once

// C++ headers
#include <iostream>

// Deal.II headers
#include <deal.II/base/timer.h>

// Project headers
#include <EddBVP_.h>
#include <Utils/Utilities.h>
#include <Parameter.h>
#include <BubbleResponse_.h>

namespace StructuralOptimization {
  using namespace dealii;

  template<int dim>
  class BubbleResponseComplianceSIMP: public BubbleResponse_<dim> {
  public:
    BubbleResponseComplianceSIMP(Parameter &, Mesh<dim> &, EddBVP_<dim> &);

    virtual ~BubbleResponseComplianceSIMP() = default;

    virtual Point<dim> GetBubblePosition() override;

    void _PrepareBubblePointsToRemove() override ;

    /**
     * Gaussian filter.
     * \f$ dGF_i = \frac{\sum{dF_i w_i}}{\sum{w_i}} \f$
     * Filter values will be updated in @_filtered_element_sensitivity and @_filtered_sensitivity
     */
    void _FilterSensitivity();

    /**
     * Function to add sensitivity data to output.
     * @param output
     */
    void PushBubbleOutputData(DataOutput<dim, BaseTriaType<dim>, hp::DoFHandler<dim>> &output) override;
  protected:

    void _ComputeElementSensitivity();

    MPI_Comm &mpi_communicator;
    const unsigned int &this_mpi_process;
    ConditionalOStream &pcout;
    TimerOutput &compute_timer;

    Data &_data;
    Mesh<dim> &_mesh;
    EddBVP_<dim> &_bvp;
    MaterialLinElastic<dim> _mat;

    /**
     * Map to retrive the element stiffness matrix during sensitivity computation.
     */
    std::map<CellId ,FullMatrix<double>> _element_stiffness_matrix;

    /**
     * Below measures of inside and outside cells are used to adapt the bubble radius.
     * TODO: Might be useless remove if bubble radius in not used, or better approach to find bubble radius.
     */
    unsigned int n_inside_cells, n_outside_cells;
    double inside_measure = 0.0, outside_measure = 0.0;
    double bubble_radius = 0.0;


    double _min_sensitivity=1e20, _max_sensitivity=0.0;

    /**
     * here maps are used with key CellId and value as sensitivity because, I should be able to retrieve
     * the sensitivity data based on the cell iterator information.
     */
    std::map<CellId ,double> _element_sensitivity;
    std::map<CellId ,double> _filtered_element_sensitivity;

    /**
     * Here I use multimap with key as sensitivity and value as cell iterator,
     * because I want to access sensitivity in ascending order to be able to use a certain number of
     * lowest sensitivty data then I need the cell iterator information to get the cell center.
     */
    std::multimap<double, typename hp::DoFHandler<dim>::active_cell_iterator> _map_sensitivity_cell;

    /**
     * These vectors are used only for output.
     */
    Vector<double> _sensitivity;
    Vector<double> _filtered_sensitivity;


  };

}