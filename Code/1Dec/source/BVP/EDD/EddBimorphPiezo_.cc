// C++ headers

// Deal.II headers

// Project headers
#include <EddBimorphPiezo_.h>

namespace StructuralOptimization {

  template<int dim>
  EddBimorphPiezo_<dim>::EddBimorphPiezo_(Parameter &par_, Mesh<dim> &mesh_)
      :
      EddBVP_<dim>(par_, mesh_),
      mpi_communicator(par_.mpi_communicator),
      n_mpi_processes(par_.n_mpi_processes),
      this_mpi_process(par_.this_mpi_process),
      pcout(par_.pcout),
      compute_timer(par_.compute_timer),
      _fe_void(FE_Nothing<dim>(), dim, // displacement
               FE_Nothing<dim>(), 1),  // potential,
      _fe_solid_elast(FE_Q<dim>(par_.data.poly_degree), dim, // displacement
                      FE_Nothing<dim>(), 1), // potential,
      _fe_solid_piezo(FE_Q<dim>(par_.data.poly_degree), dim, // displacement
                      FE_Q<dim>(par_.data.poly_degree), 1),  // potential,
      _fe_shape(FE_Q<dim - 1, dim>(1), dim),
      _mat_elast(par_.data),
      _mat_piezo(par_.data) {
    // From this point remember in all collections the first item is void and the 2nd item is solid.
    _fe_collection.push_back(_fe_void);
    _fe_collection.push_back(_fe_solid_elast);
    _fe_collection.push_back(_fe_solid_piezo);

  }

  template<int dim>
  void EddBimorphPiezo_<dim>::_Setup() {
    TimerOutput::Scope t(compute_timer, "EddBimorphPiezo_<dim>::_Setup");

    _SetupActiveFEIndices();
    _SetupDoFs();
    _SetupElectrodes();
    _SetupConstraints();
    _SetupSystem();
    this->SetupSmoothingSystem();
    _SetupQPointHistory();
  }

  template<int dim>
  unsigned int EddBimorphPiezo_<dim>::_CellIsPiezo(const double &position_thickness) {

    if (position_thickness < this->data.patch_one_pos + 0.5 * this->data.patch_thickness &&
        position_thickness > this->data.patch_one_pos - 0.5 * this->data.patch_thickness)
      return 1; // piezo layer one
    else if (position_thickness < this->data.patch_two_pos + 0.5 * this->data.patch_thickness &&
        position_thickness > this->data.patch_two_pos - 0.5 * this->data.patch_thickness)
      return 2; // piezo layer two
    else
      return 0; // elastic
  }

  template<int dim>
  bool EddBimorphPiezo_<dim>::_CellIsProofMass(const double &position_length) {
    return position_length > this->data.proof_mass_dims[0];
  }

  template<int dim>
  bool EddBimorphPiezo_<dim>::_PointIsProofMass(Point<dim> point) {
    if(dim == 2) {
      if(point[0] > this->data.proof_mass_dims[0] && point[0] < this->data.proof_mass_dims[1])
        return true;
    }
    else if (dim == 3) {
      if(point[0] > this->data.proof_mass_dims[0] && point[0] < this->data.proof_mass_dims[1]
      && point[1] > this->data.proof_mass_dims[2] && point[1] < this->data.proof_mass_dims[3])
        return true;
    }
    return false;
  }

  template<int dim>
  void EddBimorphPiezo_<dim>::_SetupActiveFEIndices() {
    unsigned int comp = 0;
    if (this->data.patch_normal == "y")
      comp = 1;
    else if (this->data.patch_normal == "z")
      comp = 2;

    bool patch_one_found = false;
    bool patch_two_found = false;

    unsigned int piezo_flag;

    for (const auto &cell : this->_dof_handler_base.active_cell_iterators()) {
      if (!cell->is_locally_owned())
        continue;
      // Cell is outside - no assembly
      if (EddTools::CellIsOutside<dim>(cell))
        cell->set_active_fe_index(0); // void
      // Cell is inside - both inside and boundary cell
      else if (EddTools::CellIsInside<dim>(cell)) {
        // If cell is inside and proof mass - assign elastic FE element
        if (this->data.proof_mass) {
          if (_CellIsProofMass(cell->center()[0])) {
            cell->set_active_fe_index(1); // elastic
            cell->set_user_flag(); // proof mass
            continue;
          }
        }
        // All other inside elements - either piezo or elastic
        piezo_flag = _CellIsPiezo(cell->center()[comp]);
        // Elastic substrate has no user flag as opposed to proof mass
        if (piezo_flag == 0) {
          cell->set_active_fe_index(1); // elastic
        } else if (piezo_flag == 1) {
          cell->set_active_fe_index(2); // piezo
          // no flag for positive poling
          patch_one_found = true;
        } else if (piezo_flag == 2) {
          cell->set_active_fe_index(2); // piezo
          cell->set_user_flag(); // negative poling
          patch_two_found = true;
        }
      } else
        throw std::runtime_error("Cell is neither inside nor outside");
    }
    bool reduced_patch_one_found = false, reduced_patch_two_found = false;
    MPI_Allreduce(&patch_one_found, &reduced_patch_one_found,
                  1, MPI_CXX_BOOL, MPI_LOR, mpi_communicator);
    MPI_Allreduce(&patch_two_found, &reduced_patch_two_found,
                  1, MPI_CXX_BOOL, MPI_LOR, mpi_communicator);
    if (!reduced_patch_one_found)
      throw std::runtime_error("Patch one not found.");
    if (!reduced_patch_two_found)
      throw std::runtime_error("Patch two not found.");
  }

  template<int dim>
  void EddBimorphPiezo_<dim>::_SetupDoFs() {
    this->_dof_handler_base.distribute_dofs(_fe_collection);
    this->_dof_handler_shape.distribute_dofs(_fe_shape);
  }

  template<int dim>
  void EddBimorphPiezo_<dim>::_SetupElectrodes() {
    _upper_electrode.clear();
    _lower_electrode.clear();
    _inner_electrodes.clear();

    std::vector<bool> dof_touched(this->_dof_handler_base.n_dofs());

    std::vector<types::global_dof_index> local_dof_indices;
    unsigned int dofs_per_face, i_group, dof_index;

    unsigned int comp = 0;
    if (this->data.patch_normal == "y")
      comp = 1;
    else if (this->data.patch_normal == "z")
      comp = 2;

    // Gather all dofs corresponding to one electrode into an index set
    for (auto &cell : this->_dof_handler_base.active_cell_iterators()) {

      if (cell->active_fe_index() == 2) {

        local_dof_indices.resize(cell->get_fe().dofs_per_cell);
        cell->get_dof_indices(local_dof_indices);

        for (unsigned int f = 0; f < GeometryInfo<dim>::faces_per_cell; ++f) {
          if (std::abs(cell->face(f)->center()[comp] - (this->data.patch_one_pos + 0.5 * this->data.patch_thickness
                                               + 1e-3 * this->data.patch_thickness)) < 1e-6) {
            dofs_per_face = cell->get_fe().dofs_per_face;

            for (unsigned int i = 0; i < dofs_per_face; ++i) {
              i_group = this->_fe_solid_piezo.face_system_to_base_index(i).first.first;

              if (i_group == e_phi_dof) {
                dof_index = local_dof_indices[this->_fe_solid_piezo.face_to_cell_index(i,f)];

                if (dof_touched[dof_index])
                  continue;
                dof_touched[dof_index] = true;

                _upper_electrode.push_back(dof_index);
              }

            }
          }
          else if (std::abs(cell->face(f)->center()[comp] - (this->data.patch_one_pos - 0.5 * this->data.patch_thickness)) <
                   1e-6
                   ||
                   std::abs(cell->face(f)->center()[comp] - (this->data.patch_two_pos + 0.5 * this->data.patch_thickness)) <
                   1e-6) {
            dofs_per_face = cell->get_fe().dofs_per_face;

            for (unsigned int i = 0; i < dofs_per_face; ++i) {
              i_group = this->_fe_solid_piezo.face_system_to_base_index(i).first.first;

              if (i_group == e_phi_dof) {
                dof_index = local_dof_indices[this->_fe_solid_piezo.face_to_cell_index(i,f)];

                if (dof_touched[dof_index])
                  continue;
                dof_touched[dof_index] = true;

                _inner_electrodes.push_back(dof_index);
              }

            }
          }
          else if (std::abs(cell->face(f)->center()[comp] - (this->data.patch_two_pos - 0.5 * this->data.patch_thickness
                                                             - 1e-3 * this->data.patch_thickness)) < 1e-6) {
            dofs_per_face = cell->get_fe().dofs_per_face;

            for (unsigned int i = 0; i < dofs_per_face; ++i) {
              i_group = this->_fe_solid_piezo.face_system_to_base_index(i).first.first;

              if (i_group == e_phi_dof) {
                dof_index = local_dof_indices[this->_fe_solid_piezo.face_to_cell_index(i,f)];

                if (dof_touched[dof_index])
                  continue;
                dof_touched[dof_index] = true;

                _lower_electrode.push_back(dof_index);
              }
            }
          }

        }
      }
    }


    // Gather all dofs corresponding to one electrode into an index set
    /*for (auto &cell : this->_dof_handler_base.active_cell_iterators()) {

      if (cell->active_fe_index() == 2) {
        for (unsigned int v = 0; v < GeometryInfo<dim>::vertices_per_cell; ++v) {
          unsigned int dof_index = cell->vertex_dof_index(v, potential_dof, cell->active_fe_index());
          if (dof_touched[dof_index])
            continue;
          dof_touched[dof_index] = true;

          if (std::abs(cell->vertex(v)[comp] - (this->data.patch_one_pos + 0.5 * this->data.patch_thickness
                                                + 1e-4 * this->data.patch_thickness)) < 1e-6)
            _upper_electrode.push_back(dof_index);

          else if (std::abs(cell->vertex(v)[comp] - (this->data.patch_one_pos - 0.5 * this->data.patch_thickness)) <
                   1e-6
                   ||
                   std::abs(cell->vertex(v)[comp] - (this->data.patch_two_pos + 0.5 * this->data.patch_thickness)) <
                   1e-6)
            _inner_electrodes.push_back(dof_index);

          else if (std::abs(cell->vertex(v)[comp] - (this->data.patch_two_pos - 0.5 * this->data.patch_thickness
                                                     - 1e-4 * this->data.patch_thickness)) < 1e-6)
            _lower_electrode.push_back(dof_index);
        }
      }
    }*/

  }

  template<int dim>
  void EddBimorphPiezo_<dim>::_SetupConstraints() {

    this->_constraints.clear();
    this->shape_constraints.clear();

    // From deal.ii test- trillinos_step-27.cc
#ifdef DEBUG
    // We did not think about hp constraints on ghost cells yet.
    // Thus, we are content with verifying their consistency for now.
    IndexSet locally_active_dofs;
    DoFTools::extract_locally_active_dofs(this->_dof_handler_base, locally_active_dofs);

    AssertThrow(this->_constraints.is_consistent_in_parallel(
        this->_dof_handler_base.locally_owned_dofs_per_processor(),
        locally_active_dofs,
        mpi_communicator,
        /*verbose=*/true),
                ExcMessage(
                    "AffineConstraints object contains inconsistencies!"));
#endif

    DoFTools::make_hanging_node_constraints(this->_dof_handler_base, this->_constraints);
    DoFTools::make_hanging_node_constraints(this->_dof_handler_shape, this->shape_constraints);
    PROJ_MPI_BARRIER

    // We create another constraints object to build the electrode constraints, since there might be some
    // conflicts with the hanging node constraints. We resolve these conflicts by prioritizing
    // the electrode constraints using the flag "right_object_wins" in the merge function.
    AffineConstraints<double> electrode_constraints;

    // Constrain ungrounded electrode
    for (unsigned int id = 0; id < _upper_electrode.size() - 1; ++id) {
      electrode_constraints.add_line(_upper_electrode[id]);
      electrode_constraints.add_entry(_upper_electrode[id], _upper_electrode[_upper_electrode.size() - 1], 1);
    }

    // Constrain inner electrodes
    for (unsigned int id = 0; id < _inner_electrodes.size() - 1; ++id) {
      electrode_constraints.add_line(_inner_electrodes[id]);
      electrode_constraints.add_entry(_inner_electrodes[id], _inner_electrodes[_inner_electrodes.size() - 1], 1);
    }

    // Constrain lower electrode
    for (unsigned int id = 0; id < _lower_electrode.size() - 1; ++id) {
      electrode_constraints.add_line(_lower_electrode[id]);
      electrode_constraints.add_entry(_lower_electrode[id], _lower_electrode[_lower_electrode.size() - 1], 1);
    }

    this->_constraints.merge(electrode_constraints, AffineConstraints<double>::MergeConflictBehavior::right_object_wins);

    PROJ_MPI_BARRIER
    this->_constraints.close();

    // Shape constraints
    unsigned int dof_index;
    double comp = 0;

    for (const auto &shape_cell : this->_dof_handler_shape.active_cell_iterators()) {
      for (unsigned int id = 0; id < this->data.non_design_id.size(); ++id) {

        if (shape_cell->material_id() == (unsigned int) this->data.non_design_id[id]) {
          comp = this->data.non_design_comp[id];

          for (unsigned int v = 0; v < GeometryInfo<dim>::vertices_per_face; ++v) {
            dof_index = shape_cell->vertex_dof_index(v, comp);
            this->shape_constraints.add_line(dof_index);
            this->shape_constraints.set_inhomogeneity(dof_index, 0);
          }
        }
      }
    }

    this->shape_constraints.close();
  }

  template<int dim>
  hp::FECollection<dim> EddBimorphPiezo_<dim>::GetBaseFE() {
    return _fe_collection;
  }

} // end of StructuralOptimization namespace

template
class StructuralOptimization::EddBimorphPiezo_<2>;

template
class StructuralOptimization::EddBimorphPiezo_<3>;