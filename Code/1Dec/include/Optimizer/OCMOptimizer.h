#pragma once

// C++ headers

#include <Optimizer_.h>

namespace StructuralOptimization {

  /**
   * @brief Optamility criteria method.
   * 
   *
   */
  template<int dim>
  class OCMOptimizer : public Optimizer_<dim> {
  public:

    /**
     * @brief Construct a new OCMOptimizer object.
     * 
     * @param par_ 
     * @param mesh_ 
     * @param bvp_ 
     */
    OCMOptimizer(Parameter &par_, Mesh<dim> &mesh_, EddBVP_<dim> &bvp_);

    ~OCMOptimizer() = default;

    virtual void Run() override;

    virtual void SetRawInitialConstraintValues(std::map<unsigned int, double> &raw_initial_response_values) override;

  private:

    void _OcUpdate();

    void _AddShapeDataToOutput();

    void _PrintToConsole(const std::string&);

    void _ComputeDesignUpdate(const double& lagrange, DataOutput<dim - 1, ShapeTriaType<dim>, DoFHandler<dim - 1, dim>> &oc_update_output);

    double _ComputeVolumeFromShape();

    void _WriteConvergenceHistory();

    MPI_Comm &mpi_communicator;
    const unsigned int &this_mpi_process;
    ConditionalOStream &pcout;
    TimerOutput &compute_timer;

    unsigned int _opt_iteration = 0;
    double _change = 0.0;
    double _lagrange = 0.0;
    double normalizing_factor = 0.0;

    Vector<double> _original_shape;
    Vector<double> _al_shape_sensitivity;
    Vector<double> _shape_design_update;
    std::map<unsigned int, double> _current_response_values, _initial_response_values;

    std::vector<unsigned int> _list_of_set_initial_responses;

    std::map<std::string, std::vector<double>> _convergence_history;

  };

}
