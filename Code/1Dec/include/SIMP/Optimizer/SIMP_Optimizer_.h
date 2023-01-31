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
#include <SIMP_ResponseHandler.h>
#include <SIMP_Regularization.h>
#include <SIMP_SurfaceReconstruction.h>


namespace StructuralOptimization {
  /**
   * @brief Optimizer base class.
   */

  template<int dim>
  class SIMP_Optimizer_ {
  public:

    /**
     * @brief Construct a new SIMP_Optimizer_ object. In the constructor the following objects are initialized: 
     * @param par_ 
     * @param mesh_ 
     * @param bvp_ 
     */
    SIMP_Optimizer_(Parameter &par_, Mesh<dim> &mesh_, BVP_<dim> &bvp_);

    /**
     * @brief Destroy the SIMP_Optimizer_ object
     */
    virtual ~SIMP_Optimizer_() = default;

    /**
     * @brief Pure virtual Run function.
     */
    virtual void Run() = 0;

    virtual void UpdateAlMoMLagrangeAndPenaltyValue(){
      throw std::runtime_error("This function should be called only from AlMoM. You have used it with a different optimizer.");
    }

    virtual std::map<unsigned int, double> GetRawInitialConstraintValues(){
      throw std::runtime_error("This function should be called only from AlMoM. You have used it with a different optimizer.");
      std::map<unsigned int, double> result;
      return result;
    }

    inline virtual void RunSurfaceReconstruction() final {
      _surface_reconstruct.SetPseudoDensity(_pseudo_densities);
      _surface_reconstruct.Run();
    }

    inline virtual std::map<CellId, double> GetPseudoDensity() final{
      return _pseudo_densities;
    }

    virtual void PushMapdataToOutput(std::map<CellId, double>& ,
                                      std::string ,
                                      DataOutput<dim, DomainParallelTriaType<dim>, DoFHandler<dim>>& ) final;

  protected:

    /**
   * @brief Function to write the output to file. Also the base output data is retrived here.
   * @param iter
   */
    virtual void _WriteDomainOutput(const unsigned int &iter) final;

    virtual void _GetNonDesignId() final;

    MPI_Comm &mpi_communicator;
    const unsigned int &this_mpi_process;
    ConditionalOStream &pcout;
    TimerOutput &compute_timer;

    Data &_data;
    Mesh<dim> &_mesh;
    BVP_<dim> &_bvp;
    SIMP_Regularization<dim> _regularization;
    SIMP_SurfaceReconstruction<dim> _surface_reconstruct;

    std::unique_ptr<SIMP_ResponseHandler<dim>> _response_handler;
    std::unique_ptr<DataOutput<dim, DomainParallelTriaType<dim>, DoFHandler<dim>>> _simp_output;

    std::map<CellId, double> _pseudo_densities, _pseudo_fraction;
    std::vector<CellId> _non_design_cells;

  public:

  };

} // End of StructuralOptimization namespace
