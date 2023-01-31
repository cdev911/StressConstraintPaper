#pragma once

#include <SIMP_Responses_.h>

namespace StructuralOptimization {
  template<int dim>
  class SIMP_Fraction : public SIMP_Responses_<dim> {

  public:
    SIMP_Fraction(Parameter &par_, BVP_<dim> &bvp_, bool is_converse = false);

    ~SIMP_Fraction();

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
    MPI_Comm &mpi_communicator;
    const unsigned int &n_mpi_processes;
    const unsigned int &this_mpi_process;
    ConditionalOStream &pcout;

    double _function_value;

    bool first_call = true;
    bool converse_response = false;
    // void _OutputResults() const;

  };
}
