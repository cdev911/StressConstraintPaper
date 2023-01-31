#pragma once

// C++ headers
#include <iostream>

// Project headers
#include <Parameter.h>
#include <Mesh.h>
#include <Material.h>
#include <EddBVP_.h>

namespace StructuralOptimization {

  /**
   * @brief Abstract base class for elastic adjoint problem.
   * Adjoint problems are solved to compute the sensitivity of the responses.
   * Typically in these problems only the RHS vector of the system changes. The RHS vector
   * depends on the response function.
   *
   * Base class has the implementation of common functions such as the system setup, solver and postprocessing.
   *
   * @tparam dim
   */
  template<int dim>
  class AdjointElasticityLin_ {
  public:
    /// Constructor
    AdjointElasticityLin_(Parameter &par_, EddBVP_<dim> &primary_bvp_);

    /// Destructor
    ~AdjointElasticityLin_();

    /// Function that call the relevant functions and solves the BVP.
    virtual void Run() final;

    /**
    * @brief Function to get the base output data that are displayed in optimization.
    *
    * @param output
    * @param name
    */
    virtual void GetOutputData(DataOutput<dim, BaseTriaType<dim>, hp::DoFHandler<dim>> &output, std::string name="") final;

    /**
     * Function to get the postprocessing data based on the flag.
     * @return
     */
    Vector<double> GetPostprocessingData(unsigned int &);

    /**
     * @brief We setup the Adjoint system.
     * #_adjoint_system_matrix is a copy of primary_bvp system matrix.
     * #_adjoint_rhs and #_adjoint_solution is also copied from primary_bvp and then set to 0.
     * (They were copied to have the same dof association as the primary bvp.)
     * Also the #_smoothing_matrix , #_smoothing_rhs and #_smoothing_solution are copied from the
     * primary_bvp.
     */
    virtual void _SetupSystem() final;

    /**
     * Function to setup the #quadrature_point_history vector and also set the user pointer
     * for each cell
     */
    virtual void _SetupQPointHistory() final;

    /**
     * Pure virtual function to assemble the RHS vector. This is dependent on the response function
     * so the concrete implementation will be in the derived class.
     */
    virtual void _AssembleAdjointRhs() = 0;

    /**
     * Function to solve the linear system.
     */
    virtual void _SolveSystem() final;

    /**
     * Function to do postprocessing. In this function we loop over the postprocessing flags and
     * and call the functions to assemble rhs and update post processing data.
     */
    virtual void _Postprocess() final;

    /**
     * Function to compute quantities at the quadrature points and then update the cell->user_pointer()
     */
    virtual void _UpdateQPointHistory() final;

    /**
     * Function to solve the smoothing system.
     * @param solver is already initialized with smoothing matrix.
     */
    virtual void _SolveSmoothingSystem() final;

    /**
     * This function gets the quadrature data from the quadrature point history and updates the #_smoothing_rhs.
     */
    virtual void _AssembleSmoothingRhs(unsigned int) final;

    /**
     * Function gets the data from the solved #_smoothing_solution and updates #postprocessing_data.
     */
    virtual void _UpdatePostprocessingData(unsigned int) final;

    MPI_Comm &mpi_communicator;
    const unsigned int &n_mpi_processes;
    const unsigned int &this_mpi_process;
    ConditionalOStream &pcout;
    TimerOutput &compute_timer;

    Data &data;

    EddBVP_<dim> &primary_bvp;

    MaterialLinElastic<dim> l_mat;

    FESystem<dim> _fe_void;
    FESystem<dim> _fe_solid;

    hp::FECollection<dim> _fe_collection;

    LA::MPI::Vector _adjoint_rhs;
    LA::MPI::Vector _adjoint_rhs_cm;
    LA::MPI::Vector _adjoint_solution;

//    LA::MPI::SparseMatrix _adjoint_system_matrix; // this will be a copy of primary_bvp _system_matrix
//    AffineConstraints<double> _adjoint_constraints;

    // System of equations to smooth the strain and stress output
//    LA::MPI::SparseMatrix _smoothing_matrix;
    LA::MPI::Vector _smoothing_solution;
    LA::MPI::Vector _smoothing_rhs;
//    AffineConstraints<double> _adjoint_smoothing_constraints;

    // Struct that stores the information about stress, strain and stiffness matrix at a specific quadrature point
    struct QPointHistory {
      SymmetricTensor<2, dim> sym_grad_U;
      Tensor<2, dim> grad_U;
    };
    // Vector of quadrature point history for all quadrature points of the base
    std::vector<QPointHistory> quadrature_point_history;

    struct PostprocessingData {
      Vector<double> base_sym_grad_U_11;
      Vector<double> base_sym_grad_U_12;
      Vector<double> base_sym_grad_U_22;
      Vector<double> base_sym_grad_U_13;
      Vector<double> base_sym_grad_U_23;
      Vector<double> base_sym_grad_U_33;
      Vector<double> grad_U_11;
      Vector<double> grad_U_12;
      Vector<double> grad_U_21;
      Vector<double> grad_U_22;
      Vector<double> grad_U_13;
      Vector<double> grad_U_23;
      Vector<double> grad_U_31;
      Vector<double> grad_U_32;
      Vector<double> grad_U_33;
    } postprocessing_data;

    DataOutput<dim, BaseTriaType<dim>, hp::DoFHandler<dim>> _adjoint_base_output;
    unsigned int cycle = 0;
    
  }; // end of AdjointElasticityLin_ class definition
} // end of StructuralOptimization namespace
