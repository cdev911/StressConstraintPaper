// C++ headers

// Deal.II headers

// Project headers
#include <SIMP_Optimizer_.h>

namespace StructuralOptimization {

  template<int dim>
  SIMP_Optimizer_<dim>::SIMP_Optimizer_(Parameter &par_, Mesh<dim> &mesh_, BVP_<dim> &bvp_)
      :mpi_communicator(par_.mpi_communicator),
       this_mpi_process(par_.this_mpi_process),
       pcout(par_.pcout),
       compute_timer(par_.compute_timer),
       _data(par_.data),
       _mesh(mesh_),
       _bvp(bvp_),
       _regularization(par_),
       _surface_reconstruct(par_, mesh_, bvp_),
       _response_handler(std::make_unique<SIMP_ResponseHandler<dim>>(par_, bvp_)),
       _simp_output(std::make_unique<DataOutput<dim, DomainParallelTriaType<dim>, DoFHandler<dim>>>
                        (par_.data, par_.mpi_communicator, par_.compute_timer, "simp-opt", *mesh_.domain_parallel)) {

  }

  template<int dim>
  void SIMP_Optimizer_<dim>::_WriteDomainOutput(const unsigned int &iter) {

    _response_handler->GetAdjointOutputData(*_simp_output);
    PROJ_MPI_BARRIER

    _bvp.GetAllOutputData(*_simp_output);
    PROJ_MPI_BARRIER

    _simp_output->WriteDataOutput(iter);

  }

  template<int dim>
  void SIMP_Optimizer_<dim>::PushMapdataToOutput(std::map<CellId, double>& data,
                                                  std::string name,
                                                  DataOutput<dim, DomainParallelTriaType<dim>, DoFHandler<dim>>& output) {

    const unsigned int n_cells = _mesh.domain_parallel->n_active_cells();
    Vector<double> vec_data(n_cells);
    int i = 0;
    for (auto cell : this->_bvp._dof_handler.active_cell_iterators()) {
      if(!cell->is_locally_owned()) {
        ++i;
        continue;
      }
      vec_data[i] = data[cell->id()];
      ++i;
    }

    std::vector<std::string> names(1, name);
    std::vector<DataComponentInterpretation::DataComponentInterpretation>
        data_component_interpretation(DataComponentInterpretation::component_is_scalar);
    output.template PushDataName<Vector<double>>(vec_data, names,
                                                 data_component_interpretation,
                                                  &this->_bvp._dof_handler);

  }

  template<int dim>
  void SIMP_Optimizer_<dim>::_GetNonDesignId(){
    if(_non_design_cells.empty() && !_data.simp_non_design_id.empty()){
      for (const auto &cell : _bvp._dof_handler.active_cell_iterators()) {
        if (!cell->is_locally_owned())
          continue;

        if (cell->at_boundary()) {
          for (unsigned int f = 0; f<GeometryInfo<dim>::faces_per_cell; ++f) {
            if (std::find(_data.simp_non_design_id.begin(), _data.simp_non_design_id.end(),
                          cell->face(f)->boundary_id()) != _data.simp_non_design_id.end()) {
              _non_design_cells.push_back(cell->id());
              continue;
            }
          }
        }
      }
    }

  }


}// End of StructuralOptimization namespace


template
class StructuralOptimization::SIMP_Optimizer_<2>;

template
class StructuralOptimization::SIMP_Optimizer_<3>;
