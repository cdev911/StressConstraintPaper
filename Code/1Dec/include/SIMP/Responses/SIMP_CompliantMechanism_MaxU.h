#pragma once

#include <SIMP_Responses_.h>
#include <SIMP_AdjointElasticityCompliantMechanism.h>

namespace StructuralOptimization {
  template<int dim>
  class SIMP_CompliantMechanism_MaxU : public SIMP_Responses_<dim> {
  public:
    SIMP_CompliantMechanism_MaxU(Parameter &, BVP_<dim> &);

    ~SIMP_CompliantMechanism_MaxU();

    double GetFunction() override;

    /// Function to run the appropriate adjoint problem.
    void RunAdjointBVP() override;

    /**
    * Function to get output data of adjoint problem.
    * @param output
    */
    virtual void GetAdjointOutputData(DataOutput<dim, DomainParallelTriaType<dim>, DoFHandler<dim>> &output);

    /**
    * Computation of the density sensitivity for a given cell.
    *
    * @param cell - cell for which the gradient has to be integrated
    * @param cell_gradient_density - value to be computed
    */
    void ComputeCellDensityGradient(const typename DoFHandler<dim>::active_cell_iterator &cell,
                                    double &cell_gradient_density);

  protected:
    std::unique_ptr<NonLinElasticMaterial<dim>> _nl_mat;
    std::unique_ptr<MaterialLinElastic<dim>> _l_mat;

    MPI_Comm &mpi_communicator;
    const unsigned int &n_mpi_processes;
    const unsigned int &this_mpi_process;
    ConditionalOStream &pcout;
    TimerOutput &compute_timer;

    double _function_value;
    SIMP_AdjointElasticityCompliantMechanism<dim> adjoint_cm;

    std::map<unsigned int, double> _GetOutputSpringForces();

//    bool port_indices_computed = false;
//    std::vector<dealii::types::global_dof_index> global_output_port_indices;
//    void _SetupDofIndicesAtOutputPorts();



  };
}
