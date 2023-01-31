#pragma once

// C++ headers

// Deal.II headers

// Project headers
#include <BVP_.h>
#include <Material.h>

namespace StructuralOptimization {

  template<int dim>
  class ElasticityNonLin : public BVP_<dim> {
  public:
    ElasticityNonLin(Parameter &, Mesh<dim> &);

    ~ElasticityNonLin();

    virtual void Run(const unsigned int mode = 0) override;

    virtual Vector<double> GetPostprocessingData(unsigned int &data_flag) override;

  private:
    void _SetupSystem();

    void _SetupConstraints();

    void _AssembleSystem();

    void _AssembleSpringSystem();

    void _AssembleRhs();

    void _SolveNewtonUpdate(LA::MPI::Vector &newton_update);

    /*!Newton-Raphson algorithm looping over all newton iterations
      solution_delta Solution increment of the current load step*/
    void _SolveLoadStepNR();

    /*!Compute the total solution including the current, possibly not yet converged solution_delta.
     *This becomes useful for the Newton-Raphson method. This return the local solution of each proc.*/
    Vector<double> _GetTotalSolution(const LA::MPI::Vector &solution_delta) const;

    /*!Compute the L2-norm of the residual vector without considering constraint degrees of freedom. */
    double _GetErrorResidual();

    void _SetupQPointHistory();

    void _UpdateQPointHistory();

    void _AssembleSmoothingRhs(unsigned int);

    void _UpdatePostprocessingData(unsigned int);

    void _Postprocess();

    void _OutputResults(const unsigned int cycle);

    FESystem<dim> _fe;

    LA::MPI::Vector _solution_delta; // solution in each load step.
    LA::MPI::Vector _newton_update; // solution of each newton raphson step

    LA::MPI::Vector _residual; // residual of each newton raphson step.

    std::unique_ptr<NonLinElasticMaterial<dim>> _nl_mat;
    std::unique_ptr<MaterialLinElastic<dim>> _l_mat;

    // This is declared as a class variable so that we can use it to decide the load fraction for neumann conditions
    int newton_iteration = 0;
    int opt_iteration = 0;
    double curr_load = 1.0;
    double accum_load = 0.0;
    double init_load = 1.0;
    int load_step;

    int terminate_loadstep = 0;

    Errors error_NR;

    std::map<unsigned int, std::vector<typename DoFHandler<dim>::active_cell_iterator>> adjacency_map;

    // Struct that stores the information at a specific quadrature point
    struct QPointHistory {
      Tensor<2, dim> F;
      SymmetricTensor<2, dim> sym_grad_u;
      SymmetricTensor<2, dim> E;
      SymmetricTensor<2, dim> cauchy_lin;
      SymmetricTensor<2, dim> S;
      double strain_energy;
    };
    std::vector<QPointHistory> quadrature_point_history;
    //---------------------------------------------------

    DataOutput<dim, DomainParallelTriaType<dim>, DoFHandler<dim>> bvp_output;
    unsigned int cycle = 0;
    /**
    * @brief Struct to hold all the post processing data.
    */
    struct PostprocessingData {
      Vector<double> sym_grad_u11;
      Vector<double> sym_grad_u12;
      Vector<double> sym_grad_u22;
      Vector<double> sym_grad_u13;
      Vector<double> sym_grad_u23;
      Vector<double> sym_grad_u33;
      Vector<double> E11;
      Vector<double> E12;
      Vector<double> E22;
      Vector<double> E13;
      Vector<double> E23;
      Vector<double> E33;
      Vector<double> cauchy_s_lin11;
      Vector<double> cauchy_s_lin12;
      Vector<double> cauchy_s_lin22;
      Vector<double> cauchy_s_lin13;
      Vector<double> cauchy_s_lin23;
      Vector<double> cauchy_s_lin33;
      Vector<double> S11;
      Vector<double> S12;
      Vector<double> S22;
      Vector<double> S13;
      Vector<double> S23;
      Vector<double> S33;
      Vector<double> strain_energy;
    } postprocessing_data;

  }; // end of ElasticityNonLin class

} // end of StructuralOptimization namespace
