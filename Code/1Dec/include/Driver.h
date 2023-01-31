#pragma once

// C++ headers
#include <iostream>
#include <memory> // smart pointers

// Deal.II headers

// Project headers
#include <Parameter.h>
#include <DataOutput.h>

#include <Mesh.h>

#include <BVP_.h>
#include <ElasticityLin.h>
#include <ElectroElasticityLin.h>
#include <ElasticityNonLin.h>
#include <NormalModes.h>
#include <BimorphPiezoStatic.h>
#include <BimorphPiezoNormalModes.h>
#include <ElastoPlasticLin.h>

#include <EddBVP_.h>
#include <EddElasticityLin.h>
#include <EddElasticityNonLin.h>
#include <EddElectroElasticityLin.h>
#include <EddNormalModes.h>
#include <EddBimorphPiezoStatic.h>
#include <EddBimorphPiezoNormalModes.h>

#include <SIMP_Responses_.h>
#include <SIMP_Compliance.h>
#include <SIMP_Volume.h>
#include <SIMP_Fraction.h>

#include <ResponseHandler.h>
#include <SIMP_ResponseHandler.h>

#include <Optimizer_.h>
#include <AlMoMOptimizer.h>
#include <OCMOptimizer.h>

#include <SIMP_Optimizer_.h>
#include <SIMP_AlMoMOptimizer.h>
#include <SIMP_OCM.h>

#include <HmgElectroElasticityLin.h>

namespace StructuralOptimization {

  template<int dim>
  class Driver {
    /**
     * @brief Interface class to setup all the run time objects based on the parameter file.
     * 
     */
  public:
    Driver(Parameter &_par);

    ~Driver() = default;

    /// Main function that runs the problem.
    void Run();

  private:
    MPI_Comm &mpi_communicator;
    const unsigned int &n_mpi_processes;
    const unsigned int &this_mpi_process;
    ConditionalOStream &pcout;
    TimerOutput &compute_timer;

    /**
     * @brief Based on the bvp_name corresponding BVP is initialized in this function.
     * 
     * @param bvp_name 
     */
    void InitializeBVP(const std::string &bvp_name);

    /**
     * @brief Based on the bvp_name corresponding BVP is initialized in this function.
     * 
     * @param bvp_name 
     */
    void InitializeEddBVP(const std::string &bvp_name);

    /**
     * @brief Based on the optimizer_name corresponding Optimizer is initialized in this function.
     * 
     * @param optimizer_name 
     */
    void InitializeOptimizer(const std::string &optimizer_name);

    /**
   * @brief Based on the optimizer_name corresponding Optimizer is initialized in this function.
   *
   * @param optimizer_name
   */
    void InitializeSimpOptimizer(const std::string &optimizer_name);

    /**
    * @brief Based on the bvp_name corresponding BVP for a homogenization problem is initialized in this function.
    *
    * @param bvp_name
    */
    void InitializeHomogenization(const std::string &bvp_name);
    void InitializeResponseHandler();

    std::string WriteRestartFile(const std::vector<std::vector<Point<dim>>> &vec_polygons,
                          const std::map<unsigned int, double> &initial_constraint_values,
                          const std::vector<Point<dim>> &stress_centers);

    std::vector<Point<dim>>  _GetStressEpicenters();


    Parameter &par;

    Mesh<dim> mesh;

    // InitiliseBVP will initilize this pointer
    std::unique_ptr<BVP_<dim>> bvp;
    std::unique_ptr<EddBVP_<dim>> edd_bvp;

    std::unique_ptr<Optimizer_<dim>> opt;
    std::unique_ptr<SIMP_Optimizer_<dim>> simp_opt;

    std::unique_ptr<ResponseHandler<dim>> response_handler;
    std::unique_ptr<SIMP_ResponseHandler<dim>> simp_response_handler;
    //------------------------------------------------------------

  };
} // end of StructuralOptimization namespace
