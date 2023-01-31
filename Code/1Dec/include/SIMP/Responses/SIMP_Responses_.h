#pragma once

// C++ headers
#include <iostream>

// Deal.II headers
#include <deal.II/base/timer.h>

// Project headers
#include <Parameter.h>
#include <Utils/Utilities.h>
#include <BVP_.h>

namespace StructuralOptimization {
  using namespace dealii;

  // Virtual Base class
  template<int dim>
  class SIMP_Responses_ {
  public:

    SIMP_Responses_(Parameter &, BVP_<dim> &);

    virtual ~SIMP_Responses_() = default;

    virtual double GetFunction() = 0;

    /**
    * Pure virtual function. Defined only in those derived classes, for which running an adjoint BVP is necessary.
    */
    virtual void RunAdjointBVP() = 0;


    /**
     * Function to get output data of adjoint problem.
     * @param output
     */
    virtual void GetAdjointOutputData(DataOutput<dim, DomainParallelTriaType<dim>, DoFHandler<dim>> &output){
      (void) output;
      return;
    }

    virtual void ComputeCellDensityGradient(const typename DoFHandler<dim>::active_cell_iterator &cell,
                                            double &cell_gradient_density) {
      (void) cell;
      (void) cell_gradient_density;
      throw std::runtime_error("ComputeCellDensityGradient called from prue virtual SIMP_Responses_ class.");
    }

    virtual void ComputeCellFractionGradient(const typename DoFHandler<dim>::active_cell_iterator &cell,
                                            double &cell_gradient_fraction) {
      (void) cell;
      (void) cell_gradient_fraction;
      throw std::runtime_error("ComputeCellFractionGradient called from prue virtual SIMP_Responses_ class.");
    }

  protected:
    Data &_data;
    BVP_<dim> &_bvp;
  };
}
