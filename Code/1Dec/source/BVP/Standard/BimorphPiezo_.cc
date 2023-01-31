// C++ headers

// Deal.II headers

// Project headers
#include <BimorphPiezo_.h>

namespace StructuralOptimization {

  template<int dim>
  BimorphPiezo_<dim>::BimorphPiezo_(Parameter &par_, Mesh<dim> &mesh_)
      : BVP_<dim>(par_, mesh_),
        _fe_elast(FE_Q<dim>(par_.data.poly_degree), dim,      // displacement
                  FE_Nothing<dim>(), 1),                            // potential
        _fe_piezo(FE_Q<dim>(par_.data.poly_degree), dim,      // displacement
                  FE_Q<dim>(par_.data.poly_degree), 1),         // potential
        _dof_handler(*mesh_.domain),
        _mat_elast(par_.data),
        _mat_piezo(par_.data) {
    _fe_collection.push_back(_fe_elast);
    _fe_collection.push_back(_fe_piezo);
  }

  template<int dim>
  BimorphPiezo_<dim>::~BimorphPiezo_() {
    _dof_handler.clear();
  }

  template<int dim>
  void BimorphPiezo_<dim>::_Setup() {
    TimerOutput::Scope t(this->compute_timer, "BimorphPiezo_<dim>::_Setup()");

    _SetupActiveFEIndices();
    _SetupDoFs();
    _SetupElectrodes();
    _SetupConstraints();
    _SetupSystem();
  }

  // Based on the position and thickness of the piezoelectric layers given in the parameter file
  // we assign an active_fe_index of 1 to those cells, whose cell center is within the geometry
  // of the piezolectric layers.
  template<int dim>
  void BimorphPiezo_<dim>::_SetupActiveFEIndices() {
    unsigned int comp = 0;
    if (this->data.patch_normal == "y")
      comp = 1;
    else if (this->data.patch_normal == "z")
      comp = 2;

    for (auto &cell : _dof_handler.active_cell_iterators()) {

      if (cell->center()[comp] < this->data.patch_one_pos + 0.5 * this->data.patch_thickness &&
          cell->center()[comp] > this->data.patch_one_pos - 0.5 * this->data.patch_thickness) {
        cell->set_active_fe_index(1); // piezo
        cell->set_material_id(0); // positive poling

      } else if (cell->center()[comp] < this->data.patch_two_pos + 0.5 * this->data.patch_thickness &&
                 cell->center()[comp] > this->data.patch_two_pos - 0.5 * this->data.patch_thickness) {
        cell->set_active_fe_index(1); // piezo
        cell->set_material_id(1); // negative poling
      } else
        cell->set_active_fe_index(0); // elastic
    }

  }

  template<int dim>
  void BimorphPiezo_<dim>::_SetupDoFs() {
    GridTools::partition_triangulation(this->n_mpi_processes, this->_tria_domain);
    _dof_handler.distribute_dofs(_fe_collection);
    DoFRenumbering::subdomain_wise(_dof_handler);
  }

  template<int dim>
  void BimorphPiezo_<dim>::_SetupElectrodes() {
    _upper_electrode.clear();
    _lower_electrode.clear();
    _inner_electrodes.clear();

    std::vector<bool> dof_touched(this->_dof_handler.n_dofs());

    unsigned int comp = 0;
    if (this->data.patch_normal == "y")
      comp = 1;
    else if (this->data.patch_normal == "z")
      comp = 2;

    unsigned int potential_dof = 2;
    if (dim == 3) potential_dof = 3;

    // Gather all dofs corresponding to one electrode into an index set
    for (auto &cell : this->_dof_handler.active_cell_iterators()) {
      if (cell->active_fe_index() == 1) {
        for (unsigned int v = 0; v < GeometryInfo<dim>::vertices_per_cell; ++v) {
          unsigned int dof_index = cell->vertex_dof_index(v, potential_dof, cell->active_fe_index());
          if (dof_touched[dof_index])
            continue;
          dof_touched[dof_index] = true;
          if (std::abs(cell->vertex(v)[comp] - (this->data.patch_one_pos + 0.5 * this->data.patch_thickness)) <
              1e-6)
            _upper_electrode.push_back(dof_index);
          else if (std::abs(cell->vertex(v)[comp] - (this->data.patch_one_pos - 0.5 * this->data.patch_thickness)) <
                   1e-6
                   ||
                   std::abs(cell->vertex(v)[comp] - (this->data.patch_two_pos + 0.5 * this->data.patch_thickness)) <
                   1e-6)
            _inner_electrodes.push_back(dof_index);
          else if (std::abs(cell->vertex(v)[comp] - (this->data.patch_two_pos - 0.5 * this->data.patch_thickness)) <
                   1e-6)
            _lower_electrode.push_back(dof_index);
        }
      }
    }
  }

  template<int dim>
  void BimorphPiezo_<dim>::_SetupConstraints() {
    this->_constraints.clear();
    DoFTools::make_hanging_node_constraints(this->_dof_handler, this->_constraints);

    for (unsigned int i = 0; i < this->data.dbc_id.size(); ++i) {
      std::vector<bool> comp_vec(dim + 1);
      comp_vec[this->data.dbc_comp[i]] = true;
      ComponentMask comp_mask(comp_vec);
      VectorTools::interpolate_boundary_values(this->_dof_handler,
                                               this->data.dbc_id[i],
                                               Functions::ConstantFunction<dim>(this->data.dbc_value[i], dim + 1),
                                               this->_constraints,
                                               comp_mask);
    } // loop over all the given dbc id

    // Constrain ungrounded electrode
    for (unsigned int id = 1; id < _upper_electrode.size(); ++id) {
      this->_constraints.add_line(_upper_electrode[id]);
      this->_constraints.add_entry(_upper_electrode[id], _upper_electrode[id + 1], 1);

    }

    // Constrain inner electrodes
    for (unsigned int id = 0; id < _inner_electrodes.size() - 1; ++id) {
      this->_constraints.add_line(_inner_electrodes[id]);
      this->_constraints.add_entry(_inner_electrodes[id], _inner_electrodes[id + 1], 1);
    }

    // Ground electrode
    for (unsigned int id = 0; id < _lower_electrode.size(); ++id) {
      this->_constraints.add_line(_lower_electrode[id]);
      this->_constraints.set_inhomogeneity(_lower_electrode[id], 0);
    }

    this->_constraints.close();
  }

} // end of StructuralOptimization namespace

template
class StructuralOptimization::BVP_<2>;

template
class StructuralOptimization::BVP_<3>;

template
class StructuralOptimization::BimorphPiezo_<2>;

template
class StructuralOptimization::BimorphPiezo_<3>;

