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
  class BubbleResponseComplianceNlSIMP: public BubbleResponse_<dim> {
  public:
    BubbleResponseComplianceNlSIMP(Parameter &, Mesh<dim> &, EddBVP_<dim> &);

    virtual ~BubbleResponseComplianceNlSIMP() = default;

    virtual Point<dim> GetBubblePosition() override;

    void _PrepareBubblePointsToRemove() override ;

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
    std::unique_ptr<NonLinElasticMaterial<dim>> _mat;

    std::map<CellId ,FullMatrix<double>> _element_stiffness_matrix;

    std::map<CellId ,double> _element_sensitivity;
    std::map<CellId ,double> _filtered_element_sensitivity;

    Vector<double> _sensitivity;
    Vector<double> _filtered_sensitivity;

    double _min_sensitivity=1e20, _max_sensitivity=0.0;

  };

}