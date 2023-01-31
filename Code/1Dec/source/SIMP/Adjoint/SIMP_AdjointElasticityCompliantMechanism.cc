// C++ headers

// Project headers
#include <SIMP_AdjointElasticityCompliantMechanism.h>


namespace StructuralOptimization {

  template<int dim>
  SIMP_AdjointElasticityCompliantMechanism<dim>::SIMP_AdjointElasticityCompliantMechanism(Parameter &par_,
                                                                                          BVP_<dim> &primary_bvp_)
      :SIMP_AdjointElasticityLin_<dim>(par_, primary_bvp_),
       mpi_communicator(par_.mpi_communicator),
       n_mpi_processes(par_.n_mpi_processes),
       this_mpi_process(par_.this_mpi_process),
       pcout(par_.pcout),
       compute_timer(par_.compute_timer),
       data(par_.data)
       {

       }

  template<int dim>
  SIMP_AdjointElasticityCompliantMechanism<dim>::~SIMP_AdjointElasticityCompliantMechanism() {}


  template<int dim>
  void SIMP_AdjointElasticityCompliantMechanism<dim>::_AssembleAdjointRhs()  {
    TimerOutput::Scope t(this->compute_timer,
                         "SIMP_AdjointElasticityCompliantMechanism<dim>::_AssembleAdjointRhs");

    this->_adjoint_rhs = 0.0;

    const QGauss<dim - 1> face_quadrature(this->_fe.degree * 2 + 1);

    FEFaceValues<dim> fe_face_values(this->_fe, face_quadrature,
                                     update_values | update_quadrature_points | update_JxW_values);
    unsigned int dofs_per_cell = this->_fe.dofs_per_cell;
    unsigned int n_q_points = face_quadrature.size();

    std::vector<unsigned int> local_dof_indices(dofs_per_cell);
    Vector<double> cell_rhs(dofs_per_cell);

    unsigned int output_id = 0;
    int output_comp = 0;

    //actual run to assemble rhs vector
    for (const auto &cell : this->primary_bvp._dof_handler.active_cell_iterators()) {
      // if cell belong to some other domain, do nothing
      if (!cell->is_locally_owned())
        continue;

      if(!cell->at_boundary())
        continue;

      cell_rhs = 0;

      for (unsigned int f = 0; f < GeometryInfo<dim>::faces_per_cell; ++f) {
        fe_face_values.reinit(cell, f);
        for (unsigned int id = 0; id < this->data.comp_mech_out_bnd_id.size(); ++id) {
          output_id = this->data.comp_mech_out_bnd_id[id];
          output_comp = this->data.comp_mech_out_comp[id];
          if (cell->face(f)->boundary_id() == output_id) {
            for (unsigned int q_point = 0; q_point < n_q_points; ++q_point) {
              for (unsigned int i = 0; i < dofs_per_cell; ++i) {
                const int component_i = this->_fe.system_to_component_index(i).first;
                if (component_i == output_comp) {
                  cell_rhs(i) += this->data.comp_mech_out_dummy_force[id]
                                * fe_face_values.shape_value(i, q_point)
                                * fe_face_values.JxW(q_point);
                }
              }
            }
          }
        }
      }

      cell->get_dof_indices(local_dof_indices);

      // we need to change this in order to allow for inhomogeneous dirichlet bc
      //constraints.distribute_local_to_global(cell_rhs, local_dof_indices, system_rhs);
      this->primary_bvp._constraints.distribute_local_to_global(cell_rhs,
                                                    local_dof_indices,
                                                    this->_adjoint_rhs);

    }

    this->_adjoint_rhs.compress(VectorOperation::add);

  }




} // end of StructuralOptimization namespace


template
class StructuralOptimization::SIMP_AdjointElasticityCompliantMechanism<2>;

template
class StructuralOptimization::SIMP_AdjointElasticityCompliantMechanism<3>;
