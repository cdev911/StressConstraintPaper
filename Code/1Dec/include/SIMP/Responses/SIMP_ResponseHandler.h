#pragma once

// C++ headers
#include <iostream>

// Deal.II headers
#include <deal.II/base/timer.h>

// Project headers
#include <BVP_.h>
#include <Utils/Utilities.h>
#include <Parameter.h>

#include <SIMP_Responses_.h>
#include <SIMP_Compliance.h>
#include <SIMP_Volume.h>
#include <SIMP_Fraction.h>
#include <SIMP_CompliantMechanism_MaxU.h>
#include <SIMP_PNVMStress.h>

namespace StructuralOptimization {

  using namespace dealii;

  template<int dim>
  class SIMP_ResponseHandler {
  public:
    SIMP_ResponseHandler(Parameter &, BVP_<dim> &);

    // Destructor of base class must always be virtual
    virtual ~SIMP_ResponseHandler() = default;

    // Computing functionality - performs the actual computation
    void ComputeValues();

    void ComputeGradients();

    /**
    * Public function that calls the adjoint BVP of each response, for which it is necessary.
    */
    void RunBVP();

    /**
    * Public function that calls the adjoint BVP of each response, for which it is necessary.
    */
    void RunAdjointBVP();

    /**
    * @brief Function to get the adjoint output data that are displayed in optimization.
    *
    * @param output
    */
    void GetAdjointOutputData(DataOutput<dim, DomainParallelTriaType<dim>, DoFHandler<dim>> &output);

    // Getter functionality - just returns the data
    std::vector<double> GetValues();

    std::map<unsigned int, double> GetValuesMap();

    /**
    * Public getter function. Calls _ComputeDensityGradients() and returns the raw gradients.
    *
    * @see _ComputeDensityGradients()
    * @return map of gradient vectors
    *
    */
    std::map<unsigned int, std::map<CellId, double>> GetDensityGradientsMap();

    /**
    * Public getter function. Calls _ComputeFractionGradients() and returns the raw gradients.
    *
    * @see _ComputeFractionGradients()
    * @return map of gradient vectors
    *
    */
    std::map<unsigned int, std::map<CellId, double>> GetFractionGradientsMap();

    unsigned int GetNResponses();

    void Run();

  protected:

    //Adds a response to the response vector
    void _AddResponse(const unsigned int &id, const std::string &response_name);

    void _OutputResults();

    MPI_Comm &mpi_communicator;
    const unsigned int &n_mpi_processes;
    const unsigned int &this_mpi_process;
    ConditionalOStream &pcout;
    TimerOutput &compute_timer;

    // Vector of values: scalar values of the response functions
    std::vector<double> _values;
    std::map<unsigned int, double> _values_map;
    std::map<unsigned int, std::map<CellId, double>> _density_gradients_map;
    std::map<unsigned int, std::map<CellId, double>> _fraction_gradients_map;

    std::map<unsigned int, std::unique_ptr<SIMP_Responses_<dim>>> _responses;
    std::map<unsigned int, std::string> _responses_names;
    std::vector<unsigned int> _response_id;

    Parameter &_par;
    BVP_<dim> &_bvp;

    DataOutput<dim, DomainParallelTriaType<dim>, DoFHandler<dim>> _SIMP_output;
  };

} //End of StructuralOptimization namespace
