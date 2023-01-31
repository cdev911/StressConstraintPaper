#pragma once

// C++ headers

// Deal.II headers
#include <deal.II/lac/petsc_precondition.h>
#include <deal.II/lac/petsc_solver.h>
#include <deal.II/lac/slepc_solver.h>

// Project headers
#include <EddBVP_.h>
#include <Material.h>

namespace StructuralOptimization {

  template<int dim>
  class EddNormalModes : public EddBVP_<dim> {
    /**
     * @brief TODO: Description.
     * 
     */
  public:
    /// Constructor
    EddNormalModes(Parameter &, Mesh<dim> &);

    /// Destructor
    ~EddNormalModes();

    /// Solves the BVP.
    void Run() override;

    /**
     * Given an enumerator index corresponding to the requested scalar quantity,
     * this function returns a a Vector<double> of size corresponding to the number of nodes,
     * for which this quantity is available. 
     */
    Vector<double> GetPostprocessingData(unsigned int &) override;

    Vector<double> GetShapePostprocessingData(unsigned int &data_flag) override{
      (void)data_flag;
      std::string err = (std::string)__FILE__ + ":" + std::to_string(__LINE__) + " Not implemented";
      throw std::runtime_error(err);
    }

    /**
     * @brief Function to get the base output data that are displayed in optimization.
     *
     * @param output
     */
    void GetAllOutputData(DataOutput<dim, BaseTriaType<dim>, hp::DoFHandler<dim>> &output) override;

    virtual hp::FECollection<dim> GetBaseFE() override;

  private:

    /**
     * @brief Function to setup all the finite element and the linear algebra objects.
     */
    void _SetupSystem();

    /**
     * @brief Sets up #quadrature_point_history object to log the quadrature point data.
     */
    void _SetupQPointHistory();

    /**
     * @brief Function to compute the quadrature point data specified in #QPointHistory.
     */
    void _UpdateQPointHistory();

    void _AssembleStiffnessMass();

    void _DirichletPenaltyMatrix();

    void _Solve();

    /**
     * @brief Function to write the output.
     */
    void _OutputResults();

    /**
     * @brief Function to perform post processing. This function loops over the post processing flags
     * and calls the projction functions to compute and finally updates the data.
     */
    void _Postprocess();

    /**
     * @brief Assemble RHS with data corresponding to assembly_flag.
     * @param assembly_flag 
     */
    void _AssembleSmoothingRhs(unsigned int);

    /**
     * @brief Updates data in #postprocessing_data object based on the assembly_flag.
     * @param assembly_flag 
     */
    void _UpdatePostprocessingData(unsigned int);

    void _InitializeEigenvectors();

    MPI_Comm &mpi_communicator;
    const unsigned int &n_mpi_processes;
    const unsigned int &this_mpi_process;
    ConditionalOStream &pcout;
    TimerOutput &compute_timer;

    FESystem<dim> _fe_void;
    FESystem<dim> _fe_solid;
    FESystem<dim - 1, dim> _fe_shape;

    hp::FECollection<dim> _fe_collection;

    MaterialLinElastic<dim> _mat;

    DataOutput<dim, BaseTriaType<dim>, hp::DoFHandler<dim>> bvp_output;

    /// Struct that stores the information about eigenvector and its gradient at a specific quadrature point
    struct QPointHistory {
      SymmetricTensor<2, dim> phi_grad;
      SymmetricTensor<2, dim> s;
      Tensor<1, dim> eigvec;
      double strain_energy;
    };

    /// Vector of quadrature point history for all quadrature points of the base
    std::vector<QPointHistory> quadrature_point_history;

    /**
     * @brief Struct to hold all the post processing data.
     */
    struct PostprocessingData {
      Vector<double> base_phi_grad_11;
      Vector<double> base_phi_grad_12;
      Vector<double> base_phi_grad_22;
      Vector<double> base_s_11;
      Vector<double> base_s_12;
      Vector<double> base_s_22;
      Vector<double> base_phi_grad_13;
      Vector<double> base_phi_grad_23;
      Vector<double> base_phi_grad_33;
      Vector<double> base_s_13;
      Vector<double> base_s_23;
      Vector<double> base_s_33;
      Vector<double> eigvec_1;
      Vector<double> eigvec_2;
      Vector<double> eigvec_3;
      Vector<double> base_strain_energy;
    } postprocessing_data;

  }; // end of ElasticityLin class

} // end of StructuralOptimization namespace
