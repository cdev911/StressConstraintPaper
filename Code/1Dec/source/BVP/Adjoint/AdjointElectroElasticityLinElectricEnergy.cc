// C++ headers

// Project headers
#include <AdjointElectroElasticityLinElectricEnergy.h>

namespace StructuralOptimization {
  
  template<int dim>
  AdjointElectroElasticityLinElectricEnergy<dim>::AdjointElectroElasticityLinElectricEnergy(Parameter &par_,
                                                                  EddBVP_<dim> &primary_bvp_)
      :AdjointElectroElasticityLin_<dim>(par_, primary_bvp_),
       mpi_communicator(par_.mpi_communicator),
       n_mpi_processes(par_.n_mpi_processes),
       this_mpi_process(par_.this_mpi_process),
       pcout(par_.pcout),
       compute_timer(par_.compute_timer),
       data(par_.data)
    {
      
    }


  template<int dim>
  AdjointElectroElasticityLinElectricEnergy<dim>::~AdjointElectroElasticityLinElectricEnergy() {

  }



  template<int dim>
  void AdjointElectroElasticityLinElectricEnergy<dim>::_AssembleAdjointRhs() {
    TimerOutput::Scope t(this->compute_timer,
                         "AdjointElectroElasticityLinElectricEnergy<dim>::_AssembleAdjointRhs");

    this->_adjoint_rhs = 0.0;

    Vector<double> local_solution(this->primary_bvp._solution);

    // 2 different quadrature rules for inside and boundary cells,
    // For the inside cells, std quadrature formula,
    // For the boundary cells, we consider higher number of quadrature points
    QGauss<dim> quadrature_formula_inside(this->_fe_solid.degree + 1);
    QGauss<dim> quadrature_formula_boundary(this->data.cut_cell_quadrature);

    // We have 2 QCollection, for inside and boundary cells,
    // There are 2 FESystems in our problem, void and solid.
    // Remember the statement in constructor, in collection the first item is void, the next is solid.
    hp::QCollection<dim> q_collection_inside, q_collection_boundary;

    q_collection_inside.push_back(quadrature_formula_inside); // void cells
    q_collection_inside.push_back(quadrature_formula_inside); // solid cells

    q_collection_boundary.push_back(quadrature_formula_inside); // void cells
    q_collection_boundary.push_back(quadrature_formula_boundary); // solid cells

    // FEValues for inside
    hp::FEValues<dim> fe_values_hp_inside(this->_fe_collection, q_collection_inside,
                                          update_values | update_gradients | update_quadrature_points |
                                          update_JxW_values);

    // FEValues for boundary
    hp::FEValues<dim> fe_values_hp_boundary(this->_fe_collection, q_collection_boundary,
                                            update_values | update_gradients | update_quadrature_points |
                                            update_JxW_values);

    const FEValuesExtractors::Scalar phi_fe(dim);

    double q_point_contribution; //
    Point<dim> q_point; // This is used to determine if the q_point is inside or outside shape.

    unsigned int dofs_per_cell = this->_fe_solid.dofs_per_cell;

    // Variable to collect local cell contribution.
    Vector<double> cell_rhs(dofs_per_cell);

    std::vector<types::global_dof_index> local_dof_indices(dofs_per_cell);

    Tensor<2, dim> permitivity_tensor = this->mat.GetPermitivityTensorStressCharge();

    for (const auto &cell : this->primary_bvp._dof_handler_base.active_cell_iterators()) {
      // if cell belong to some other domain, do nothing
      if (!cell->is_locally_owned())
        continue;

      if (cell->material_id() == e_outside_cell)
        continue;

      cell_rhs = 0.0;

      fe_values_hp_inside.reinit(cell);
      fe_values_hp_boundary.reinit(cell);

      // Check if the cell is inside the domain, so after this condition we do not have to worry about the outside cells.
      if (EddTools::CellIsInside<dim>(cell)) {
        // Check if the cell is not boundary.
        if (cell->material_id() != e_boundary_cell) {
          const FEValues<dim> &fe_values_inside = fe_values_hp_inside.get_present_fe_values();

          //Vector to store the gradients of the solution at
          //n_q_points quadrature points
          std::vector<Tensor<1, dim> > solution_grads_phi(fe_values_inside.n_quadrature_points);
          //Fill the previous vector using get_function_gradients
          fe_values_inside[phi_fe].get_function_gradients(local_solution, solution_grads_phi);

          for (unsigned int q = 0; q < fe_values_inside.n_quadrature_points; ++q) {
            Tensor<1, dim> grad_phi = solution_grads_phi[q];
            //The quadrature weight for the current quadrature point
            const double JxW = fe_values_inside.JxW(q);

            for (unsigned int i = 0; i < dofs_per_cell; ++i) {
              const unsigned int i_group = this->_fe_solid.system_to_base_index(i).first.first;
              if (i_group == e_phi_dof) {
                Tensor<1, dim> grad_N_i = fe_values_inside[phi_fe].gradient(i, q);
                cell_rhs(i) -= contract3(grad_N_i, permitivity_tensor, grad_phi) * JxW;
              } //end of if i_group == e_phi_dof
            } // end of loop over i
          } // end of loop over quadrature

        }// end of cell->material_id() != 1

        if (cell->material_id() == e_boundary_cell) {
          const FEValues<dim> &fe_values_boundary = fe_values_hp_boundary.get_present_fe_values();

          //Vector to store the gradients of the solution at
          //n_q_points quadrature points
          std::vector<Tensor<1, dim> > solution_grads_phi(fe_values_boundary.n_quadrature_points);
          //Fill the previous vector using get_function_gradients
          fe_values_boundary[phi_fe].get_function_gradients(local_solution, solution_grads_phi);

          for (unsigned int q = 0; q < fe_values_boundary.n_quadrature_points; ++q) {

            q_point = fe_values_boundary.quadrature_point(q);
            q_point_contribution = 1;

            if (!GeometryAlgorithms::PointInShape(q_point, this->primary_bvp._tria_shape,
                                                  this->primary_bvp.min_face_length_base))
              q_point_contribution = this->data.weak_material;

            Tensor<1, dim> grad_phi = solution_grads_phi[q];
            //The quadrature weight for the current quadrature point
            const double JxW = fe_values_boundary.JxW(q);

            for (unsigned int i = 0; i < dofs_per_cell; ++i) {
              const unsigned int i_group = this->_fe_solid.system_to_base_index(i).first.first;
              if (i_group == e_phi_dof) {
                Tensor<1, dim> grad_N_i = fe_values_boundary[phi_fe].gradient(i, q);
                cell_rhs(i) -=
                    contract3(grad_N_i, permitivity_tensor, grad_phi) * JxW * q_point_contribution;
              } //end of if i_group == e_phi_dof
            } // end of loop over i
          } // end of loop over quadrature
        }// end of cell->material_id() == 1

        local_dof_indices.resize(cell->get_fe().dofs_per_cell);
        cell->get_dof_indices(local_dof_indices);

        this->_adjoint_constraints.distribute_local_to_global(cell_rhs,
                                                            local_dof_indices,
                                                            this->_adjoint_rhs);

      }// end of _CellIsInside()

    }// end of loop over cells.
    this->_adjoint_rhs.compress(VectorOperation::add);

  }


} // end of StructuralOptimization namespace


template
class StructuralOptimization::AdjointElectroElasticityLinElectricEnergy<2>;

template
class StructuralOptimization::AdjointElectroElasticityLinElectricEnergy<3>;
