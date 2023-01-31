// C++ headers

// Deal.II headers

// Project headers
#include <SIMP_ResponseHandler.h>

namespace StructuralOptimization {

  using namespace dealii;

  template<int dim>
  SIMP_ResponseHandler<dim>::SIMP_ResponseHandler(Parameter &par_, BVP_<dim> &bvp_)
      :
      mpi_communicator(par_.mpi_communicator),
      n_mpi_processes(par_.n_mpi_processes),
      this_mpi_process(par_.this_mpi_process),
      pcout(par_.pcout),
      compute_timer(par_.compute_timer),
      _par(par_),
      _bvp(bvp_),
      //_regularization(par_),
      _SIMP_output(par_.data, par_.mpi_communicator, par_.compute_timer, "simp_responses", bvp_._tria_domain_parallel) {
    for (unsigned int id = 0; id < par_.data.responses.size(); ++id) {
      if(std::find(_par.data.simp_responses_to_ignore.begin(),
                   _par.data.simp_responses_to_ignore.end(),
                   id) == _par.data.simp_responses_to_ignore.end())
        _AddResponse(id, par_.data.responses[id]);
    }
  }

  template<int dim>
  void SIMP_ResponseHandler<dim>::RunBVP() {
    PROJ_MPI_BARRIER
    const std::string response_name = _responses_names[_par.data.objectives_id[0]];
    if (response_name == "compliance" ) {
      if(_par.data.two_material_opt)
        _bvp.Run(3);
      else
        _bvp.Run();
    } else if (response_name == "compliant_mechanism_maxU" ) {
      _bvp.Run();
    } else
      _bvp.Run();


    PROJ_MPI_BARRIER
  }

  template<int dim>
  void SIMP_ResponseHandler<dim>::RunAdjointBVP() {
    PROJ_MPI_BARRIER
    // Run Adjoint BVP for shape
    for (auto &[id, response] : _responses)
      response->RunAdjointBVP();

    PROJ_MPI_BARRIER
  }


  template<int dim>
  void SIMP_ResponseHandler<dim>::GetAdjointOutputData(DataOutput<dim, DomainParallelTriaType<dim>, DoFHandler<dim>> &output){
    PROJ_MPI_BARRIER
    // Run Adjoint BVP for shape
    for (auto &[id, response] : _responses) {
      response->GetAdjointOutputData(output);
    }
    PROJ_MPI_BARRIER
  }

  template<int dim>
  void SIMP_ResponseHandler<dim>::ComputeValues() {

    TimerOutput::Scope t(compute_timer, "SIMP_ResponseHandler<dim>::ComputeValues");

    _values_map.clear();
    for (auto &[id, response] : _responses) {
      _values_map[id] = response->GetFunction();
    }
  }


  template<int dim>
  void SIMP_ResponseHandler<dim>::ComputeGradients() {

    TimerOutput::Scope t(compute_timer, "SIMP_ResponseHandler<dim>::ComputeGradients");

    // Store the sensitivities in the map _density_gradients: response id -> map of gradient values
    _density_gradients_map.clear();
    if(_par.data.with_void)
      _fraction_gradients_map.clear();
    double cell_gradient_density, cell_gradient_fraction;


    // Iterate over cells
    for (const auto &cell : _bvp._dof_handler.active_cell_iterators()) {
      if (!cell->is_locally_owned())
        continue;
      for (unsigned int response = 0; response < _responses_names.size(); ++response) {
        _responses[_response_id[response]]->ComputeCellDensityGradient(cell, cell_gradient_density);
        _density_gradients_map[_response_id[response]][cell->id()] = cell_gradient_density; // local to processor
        if (_par.data.with_void) {
          _responses[_response_id[response]]->ComputeCellFractionGradient(cell, cell_gradient_fraction);
          _fraction_gradients_map[_response_id[response]][cell->id()] = cell_gradient_fraction; // local to processor
        }
      }
    }


  }


  template<int dim>
  std::vector<double> SIMP_ResponseHandler<dim>::GetValues() {
    return _values;
  }

  template<int dim>
  std::map<unsigned int, double> SIMP_ResponseHandler<dim>::GetValuesMap() {
    ComputeValues();
    PROJ_MPI_BARRIER
    return _values_map;
  }

  template<int dim>
  std::map<unsigned int, std::map<CellId, double>> SIMP_ResponseHandler<dim>::GetDensityGradientsMap() {
    ComputeGradients();
    PROJ_MPI_BARRIER
    return _density_gradients_map;
  }

  template<int dim>
  std::map<unsigned int, std::map<CellId, double>> SIMP_ResponseHandler<dim>::GetFractionGradientsMap() {
//    ComputeGradients(); // already computed when the request is sent to the density computation.
//    PROJ_MPI_BARRIER
    return _fraction_gradients_map;
  }

  template<int dim>
  void SIMP_ResponseHandler<dim>::_AddResponse(const unsigned int &id, const std::string &response_name) {
    if (response_name == "compliance") {
      _responses[id] = std::make_unique<SIMP_Compliance<dim>>(_par, _bvp);
    } else if (response_name == "volume") {
      _responses[id] = std::make_unique<SIMP_Volume<dim>>(_par, _bvp);
    } else if (response_name == "fraction") {
      _responses[id] = std::make_unique<SIMP_Fraction<dim>>(_par, _bvp);
    } else if (response_name == "fraction_converse") {
      _responses[id] = std::make_unique<SIMP_Fraction<dim>>(_par, _bvp, true);
    } else if (response_name == "compliant_mechanism_maxU") {
      _responses[id] = std::make_unique<SIMP_CompliantMechanism_MaxU<dim>>(_par, _bvp);
    } else if (response_name == "PNVMStress") {
      _responses[id] = std::make_unique<SIMP_PNVMStress<dim>>(_par, _bvp);
    } else if (response_name == "compliant_mechanism_local_stress") {
      pcout << " compliant_mechanism_local_stress response not added in simp " << std::endl;
    } else
      throw std::runtime_error("Runtime error @ SIMP_ResponseHandler<dim>::_AddResponse:- Wrong response name.");
    _responses_names[id] = response_name;
    _response_id.push_back(id);
  }

  template<int dim>
  unsigned int SIMP_ResponseHandler<dim>::GetNResponses() {
    return _responses.size();
  }

  template<int dim>
  void SIMP_ResponseHandler<dim>::_OutputResults() {
    TimerOutput::Scope t(this->compute_timer,
                         "SIMP_ResponseHandler<dim>::_OutputResults");

    std::map<std::string, Vector<double>> raw_density_gradients;
    // pushing data to output vector
    for (unsigned int response = 0; response < _responses_names.size(); ++response) {
      raw_density_gradients[_responses_names[response]].reinit(_bvp._tria_domain_parallel.n_active_cells());
      unsigned int i = 0;
      for (auto cell : this->_bvp._dof_handler.active_cell_iterators()) {
        if (!cell->is_locally_owned()){
          ++i;
          continue;
        }
        raw_density_gradients[_responses_names[response]][i] = _density_gradients_map[_response_id[response]][cell->id()];
        ++i;
      }

    }

    for (unsigned int response = 0; response < _responses_names.size(); ++response) {
      std::vector<std::string> grad_names(1, _responses_names[response]+"_grad");
      std::vector<DataComponentInterpretation::DataComponentInterpretation>
          grad_component_interpretation(1, DataComponentInterpretation::component_is_scalar);
      _SIMP_output.template PushDataName<Vector<double>>(raw_density_gradients[_responses_names[response]], grad_names,
                                                         grad_component_interpretation, &_bvp._dof_handler);

    }

    _SIMP_output.WriteDataOutput();
  }

  template<int dim>
  void SIMP_ResponseHandler<dim>::Run(){

    std::map<CellId, double> pseudo_densities;
    for (const auto &cell : _bvp._dof_handler.active_cell_iterators())
      pseudo_densities[cell->id()] = _par.data.initial_density;

    _bvp.SetPseudoDensities(pseudo_densities);

    _bvp.Run();
    RunAdjointBVP();
    std::map<unsigned int, double> responses = GetValuesMap();
    pcout << "SIMP Responses are: " << std::endl;
    for(auto&[id, val] : responses)
      pcout << "  " << _par.data.responses[id] << " = " << val << std::endl;

    ComputeGradients();

    _bvp.GetAllOutputData(_SIMP_output);
    GetAdjointOutputData(_SIMP_output);
    _OutputResults();

  }

} // End of StructuralOptimization namespace


template
class StructuralOptimization::SIMP_ResponseHandler<2>;

template
class StructuralOptimization::SIMP_ResponseHandler<3>;
