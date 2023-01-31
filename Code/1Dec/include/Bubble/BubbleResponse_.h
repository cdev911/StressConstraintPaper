#pragma once

// C++ headers
#include <iostream>

// Deal.II headers
#include <deal.II/base/timer.h>

// Project headers
#include <Mesh.h>
#include <EddBVP_.h>
#include <Utils/Utilities.h>
#include <Parameter.h>

namespace StructuralOptimization {
  using namespace dealii;

  template<int dim>
  class BubbleResponse_ {
    /**
     * @brief This is an abstract base class to handle topological sensitivity.
     */
  public:
    BubbleResponse_(Parameter &, Mesh<dim> &, EddBVP_<dim> &);

    virtual ~BubbleResponse_() = default;

    /**
     * @brief Given a position this function return a vector of points which form an octogon around the position.
     * 
     * @param position 
     * @return std::vector<Point<dim>> 
     */
    std::vector<Point<dim>> EstablishTopologicalPatch(const Point<dim> &position);

    /**
     * @brief Function to write an Abacus script to generate inp file for the next optimization run.
     * To run the script use `<Abaqus binary> cae noGUI=<script.py>`
     * @param position 
     */
    void WriteAbaqusScript(const Point<dim> &position);

    /**
     * @brief Pure virtual function to get the position of minimum sensitivity.
     * 
     * @return Point<dim> 
     */
    virtual Point<dim> GetBubblePosition() = 0;

    /**
     * @brief Pure virtual function to push bubble sensitivity data to output.
     * 
     * @param output 
     */
    virtual void PushBubbleOutputData(DataOutput<dim, BaseTriaType<dim>, hp::DoFHandler<dim>> &output) =0;

    /**
     * @brief Public function to return points to be markes as outside cell in future.
     * This information will be sent to MeshTracking class by optimizer.
     * @return
     */
    virtual std::vector<Point<dim>> GetPointsToRemove() final;

  protected:

    /**
    * @brief Pure virtual function to remove cells with min topo sensitivity.
    */
    virtual void _PrepareBubblePointsToRemove() = 0;

    std::vector<Point<dim>> _points_to_remove;

    MPI_Comm &mpi_communicator;
    const unsigned int &this_mpi_process;
    ConditionalOStream &pcout;
    TimerOutput &compute_timer;

    Data &_data;
    Mesh<dim> &_mesh;
    EddBVP_<dim> &_bvp;

    /**
     * TODO: CDEV this is used to measure percent of cells removed. Remove, when this information
     * is no longer useful.
     */
    unsigned int n_initial_inside_cells=0, n_initial_outside_cells=0;
    double initial_inside_measure = 0.0, initial_outside_measure = 0.0;

  };

}