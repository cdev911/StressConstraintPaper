#pragma once

// C++ headers
#include <iostream>

// Project headers
#include <Parameter.h>
#include <Mesh.h>
#include <Material.h>
#include <EddBVP_.h>
#include <EddElasticityLin.h>
#include <AdjointElasticityLin_.h>

namespace StructuralOptimization {
  /**
   * Class to solve adjoint problem for Max displacement response.
   * \f$ \mathbf{u} \cdot \mathbf{l} \f$
   * @tparam dim
   */
  template<int dim>
  class AdjointElasticityAlCMStress : public AdjointElasticityLin_<dim> {
  public:
    /// Constructor
    AdjointElasticityAlCMStress(Parameter &par_, EddBVP_<dim> &primary_bvp_);

    /// Destructor
    ~AdjointElasticityAlCMStress();

    /**
     * Fucntion to assemble the #_adjoint_rhs.
     * where \f$ \mathbf{l} \f$ is a vector with entries = 1 where we want to maximize the displacement.
     * and 0 everywhere else.
     */
    virtual void _AssembleAdjointRhs() override;

    void _AssembleCompliantMechanismAdjointRhs();

    void _AssembleLocalStressAdjointRhs();

    void _AssembleGlobalStressAdjointRhs();

    /**
     * @brief Function to perform surface integral over the segment formed from segment_p1 and segment_p2 in case of 2D.
     * or surface integral over the surface formed by subtriangulation. Finally the results are in cell_rhs.
     *
     * @param cell
     * @param segment_p1
     * @param segment_p2
     * @param subtriangulation
     * @param comp
     * @param magnitude
     * @param cell_rhs
     */
    void _CompliantMechanismIntegrateCellRhs(typename hp::DoFHandler<dim>::active_cell_iterator &cell,
                                             Point<dim> &segment_p1, Point<dim> &segment_p2,
                                             std::vector<std::vector<Point<dim>>> &subtriangulation,
                                             unsigned int comp,
                                             double magnitude,
                                             Vector<double> &cell_rhs);

    inline void SetAlParameters(const double &al_penalty_r_, std::map<unsigned int, double> &slack_mu_){
      _al_penalty_r = al_penalty_r_;
      _slack_mu = slack_mu_;
      _are_values_set_from_response = true;
    }


    inline void SetHelpVariables(const double &integral_stress, const double &volume, const double &outer_contribution_machauly_bracket){
      _integral_p_norm_vm = integral_stress;
      _volume = volume;
      _outer_contribution_machauly_bracket = outer_contribution_machauly_bracket;
      _are_values_set_from_response = true;
    }

  private:

    MPI_Comm &mpi_communicator;
    const unsigned int &n_mpi_processes;
    const unsigned int &this_mpi_process;
    ConditionalOStream &pcout;
    TimerOutput &compute_timer;

    Data &data;

    double _al_penalty_r = 0.0;
    std::map<unsigned int, double> _slack_mu;

    double _integral_p_norm_vm = 0.0;
    double _volume = 0.0;
    double _outer_contribution_machauly_bracket = 0.0;

    bool _are_values_set_from_response = false;


  }; // end of AdjointElasticityAlCMStress class definition
} // end of StructuralOptimization namespace
