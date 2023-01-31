#pragma once

#include <SIMP_Responses_.h>

namespace StructuralOptimization {
  template<int dim>
  class SIMP_Compliance : public SIMP_Responses_<dim> {
  public:
    SIMP_Compliance(Parameter &, BVP_<dim> &);

    ~SIMP_Compliance();

    double GetFunction() override;

    /**
    * Compliance sensitivity is self-adjoint.
    */
    void RunAdjointBVP() override { /*compliance is self adjoint;*/}

    /**
    * Computation of the density sensitivity for a given cell.
    *
    * @param cell - cell for which the gradient has to be integrated
    * @param cell_gradient_density - value to be computed
    */
    void ComputeCellDensityGradient(const typename DoFHandler<dim>::active_cell_iterator &cell,
                                    double &cell_gradient_density);
    
    /**
    * Computation of the fraction sensitivity for a given cell.
    *
    * @param cell - cell for which the gradient has to be integrated
    * @param cell_gradient_fraction - value to be computed
    */
    void ComputeCellFractionGradient(const typename DoFHandler<dim>::active_cell_iterator &cell,
                                    double &cell_gradient_fraction);

  protected:
    std::unique_ptr<NonLinElasticMaterial<dim>> _nl_mat;
    std::unique_ptr<MaterialLinElastic<dim>> _l_mat;

    MPI_Comm &mpi_communicator;
    const unsigned int &n_mpi_processes;
    const unsigned int &this_mpi_process;
    ConditionalOStream &pcout;
    TimerOutput &compute_timer;

    double _function_value;

  };
}
