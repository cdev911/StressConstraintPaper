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
  class BubbleResponseComplianceAnalytical: public BubbleResponse_<dim> {
    /**
   * @brief This is an abstract base class to compute sensitivity.
   */
  public:
    BubbleResponseComplianceAnalytical(Parameter &, Mesh<dim> &, EddBVP_<dim> &);

    virtual ~BubbleResponseComplianceAnalytical() = default;

    Point<dim> GetBubblePosition() override;

    void _PrepareBubblePointsToRemove() override;

    /**
     * Function to add sensitivity data to output.
     * @param output
     */
    void PushBubbleOutputData(DataOutput<dim, BaseTriaType<dim>, hp::DoFHandler<dim>> &output) override;

  protected:

    void _ComputeSensitivity();

    MPI_Comm &mpi_communicator;
    const unsigned int &this_mpi_process;
    ConditionalOStream &pcout;
    TimerOutput &compute_timer;

    Data &_data;
    Mesh<dim> &_mesh;
    EddBVP_<dim> &_bvp;
    MaterialLinElastic<dim> _mat;

    LA::MPI::Vector _sensitivity;
    double _min_sensitivity=1e20, _max_sensitivity=0.0;

  };

}