#pragma once

#include <SIMP_Responses_.h>
#include <SIMP_AdjointElasticityPNVMStress.h>

namespace StructuralOptimization {
  template<int dim>
  class SIMP_PNVMStress : public SIMP_Responses_<dim> {
  public:
    SIMP_PNVMStress(Parameter &, BVP_<dim> &);

    ~SIMP_PNVMStress();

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

    void _ComputeHelpVariablesCdev();
    double _FunctionPMeanCdev();

    void _ComputeHelpVariablesGab();
    double _FunctionPMeanGab();


    MPI_Comm &mpi_communicator;
    const unsigned int &n_mpi_processes;
    const unsigned int &this_mpi_process;
    ConditionalOStream &pcout;
    TimerOutput &compute_timer;

    MaterialLinElastic<dim> _mat;

    double _sum_pvm=0.0;
    double _integral_p_norm_vm=0.0;
    double _volume=0.0;
    double _max_norm_vm_stress = 0.0;
    SIMP_AdjointElasticityPNVMStress<dim> _adjoint_pnvm;

    bool _first_evaluation = true;
    double _previous_function = 0.0, _previous_max_stress = 0.0, _normalization_factor = 1.0;

    double _max_stress = 0.0;
    unsigned int _n_gauss_points = 0;
  };
}
