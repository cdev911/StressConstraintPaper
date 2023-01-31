
#include <SIMP_Optimizer_.h>

namespace StructuralOptimization {

  template<int dim>
  class SIMP_OCM : public SIMP_Optimizer_<dim> {
  public:


    SIMP_OCM(Parameter &par_, Mesh<dim> &mesh_, BVP_<dim> &bvp_);

    ~SIMP_OCM() = default;

    virtual void Run() override;

    virtual std::map<unsigned int, double> GetRawInitialConstraintValues(){
      std::map<unsigned int, double> result;
      for(auto& [id,val] : _initial_raw_response_values){
        if(std::find(this->_data.constraints_id.begin(),
                     this->_data.constraints_id.end(),
                     id) != this->_data.constraints_id.end() &&
           std::find(this->_data.simp_responses_to_ignore.begin(),
                     this->_data.simp_responses_to_ignore.end(),
                     id) == this->_data.simp_responses_to_ignore.end())
          result[id] = val;
      }

      return result;
    }

  private:

    void _OcUpdate();

    void _AddDensityDataToOutput();

    void _PrintToConsole(const std::string&);

    void _ComputeDensityStatistics();

    void _SmoothingGradients();

    double _ComputeVolumeFromDensity(std::map<CellId, double> &);

    void _ComputeGreyAndChange();

    MPI_Comm &mpi_communicator;
    const unsigned int &this_mpi_process;
    ConditionalOStream &pcout;
    TimerOutput &compute_timer;

    unsigned int opt_iteration = 0;
    double _change = 0.0;
    double _lagrange = 0.0;
    double _percent_of_grey = 1.0;

    std::map<CellId, double> _old_pseudo_densities;
    std::map<unsigned int, std::map<CellId, double>> _current_raw_gradients;
    std::map<CellId, double> _smooth_obj_gradients;
    std::map<unsigned int, double> _current_raw_response_values, _initial_raw_response_values;

  };
} // end of namespace
