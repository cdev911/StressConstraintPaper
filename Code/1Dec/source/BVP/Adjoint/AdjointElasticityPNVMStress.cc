// C++ headers

// Project headers
#include <AdjointElasticityPNVMStress.h>

namespace StructuralOptimization {
  
  template<int dim>
  AdjointElasticityPNVMStress<dim>::AdjointElasticityPNVMStress(Parameter &par_,
                                                          EddBVP_<dim> &primary_bvp_)
      :AdjointElasticityLin_<dim>(par_, primary_bvp_),
       mpi_communicator(par_.mpi_communicator),
       n_mpi_processes(par_.n_mpi_processes),
       this_mpi_process(par_.this_mpi_process),
       pcout(par_.pcout),
       compute_timer(par_.compute_timer),
       data(par_.data)
    {
      
    }


  template<int dim>
  AdjointElasticityPNVMStress<dim>::~AdjointElasticityPNVMStress() {

  }

  template<int dim>
  void AdjointElasticityPNVMStress<dim>::_AssembleAdjointRhs(){
    QGauss<dim> quadrature_formula_inside(this->_fe_solid.degree + 1), quadrature_formula_boundary(data.cut_cell_quadrature);
    QGauss<dim> quadrature_formula_void(1);

    hp::QCollection<dim> q_collection_inside, q_collection_boundary;

    q_collection_inside.push_back(quadrature_formula_void); // void cells
    q_collection_inside.push_back(quadrature_formula_inside); // solid cells

    q_collection_boundary.push_back(quadrature_formula_void); // void cells
    q_collection_boundary.push_back(quadrature_formula_boundary); // boundary cells

    // FEValues for inside
    hp::FEValues<dim> fe_values_hp_inside(this->_fe_collection, q_collection_inside,
                                          update_values | update_gradients | update_quadrature_points |
                                          update_JxW_values);

    hp::FEValues<dim> fe_values_hp_boundary(this->_fe_collection, q_collection_boundary,
                                            update_values | update_gradients | update_quadrature_points |
                                            update_JxW_values );

    const FEValuesExtractors::Vector u_fe(0);

    this->_adjoint_rhs = 0.0;

    Vector<double> local_solution(this->primary_bvp._solution);

    unsigned int dofs_per_cell = this->_fe_solid.dofs_per_cell;
    std::vector<types::global_dof_index> local_dof_indices(dofs_per_cell);
    Vector<double> cell_rhs(dofs_per_cell);

    Tensor<4, dim> elasticity_tensor = this->l_mat.GetElasticityTensor();

    // ElasticityNonLin data
    std::unique_ptr<NonLinElasticMaterial<dim>> nl_mat;
    if (data.material_law == "NeoHooke")
      nl_mat = std::make_unique<MaterialNeoHookeCompressible<dim>>(data);
    else if (data.material_law == "StVenant")
      nl_mat = std::make_unique<MaterialStVenant<dim>>(data);
    else {
      nl_mat = std::make_unique<MaterialStVenant<dim>>(data);
      throw std::runtime_error("Wrong model for nonlinear material.");
    }

    double outer_contribution = ( -1.0 / data.vm_p_norm_par
                                  * std::pow(_integral_p_norm_vm / _volume, (1.0 / data.vm_p_norm_par) - 1.0)
                                  / _volume);

    for (const auto &cell : this->primary_bvp._dof_handler_base.active_cell_iterators()) {

      // if cell belong to some other domain, do nothing
      if (!cell->is_locally_owned())
        continue;

      if (cell->material_id() == e_outside_cell)
        continue;

      cell_rhs = 0.0;

      if(cell->material_id() == e_inside_cell) {

        fe_values_hp_inside.reinit(cell);

        const FEValues<dim> &fe_values_inside = fe_values_hp_inside.get_present_fe_values();
        const unsigned int n_q_points = fe_values_inside.n_quadrature_points;
        std::vector<SymmetricTensor<2, dim> > sol_sym_grad_U(n_q_points);
        std::vector<Tensor<2, dim> > sol_grad_U(n_q_points);
        fe_values_inside[u_fe].get_function_symmetric_gradients(local_solution, sol_sym_grad_U);
        fe_values_inside[u_fe].get_function_gradients(local_solution, sol_grad_U);

        for (unsigned int q = 0; q < n_q_points; ++q) {

          if (data.bvp_type == "elasticityLin") {

            SymmetricTensor<2, dim> sym_grad_U = sol_sym_grad_U[q];
            SymmetricTensor<2, dim> stress = this->l_mat.GetCauchyStress(sym_grad_U);
            double vm_stress = this->l_mat.GetVonMisesStress(sym_grad_U);

            double q_gauss_contribution = data.vm_p_norm_par * std::pow(vm_stress / data.vm_stress_allow, data.vm_p_norm_par - 1.0)
                                          / data.vm_stress_allow
                                          * (0.5 / vm_stress) * fe_values_inside.JxW(q);

            // In some cases the vm_stress turn out to be zero this will result in nan error so this check.
            if(std::isnan(q_gauss_contribution))
              continue;

            for (unsigned int i = 0; i < dofs_per_cell; ++i) {
              SymmetricTensor<2, dim> sym_Grad_N_i = fe_values_inside[u_fe].symmetric_gradient(i, q);
              cell_rhs(i) +=  -1.0 * (stress * StandardTensors<dim>::I)
                              * contract3(StandardTensors<dim>::I, elasticity_tensor, sym_Grad_N_i) * q_gauss_contribution;
              cell_rhs(i) += 3.0 * contract3(stress, elasticity_tensor, sym_Grad_N_i) * q_gauss_contribution;

            } // end of loop over i

          } else if (data.bvp_type == "elasticityNonLin") {

            Tensor<2, dim> grad_U = sol_grad_U[q];
            Tensor<2, dim> F = Physics::Elasticity::Kinematics::F(grad_U);
            double J = determinant(F);
            SymmetricTensor<2, dim> cauchy_stress = nl_mat->GetCauchyStress(F);
            SymmetricTensor<2, dim> S = nl_mat->GetSecondPiolaStress(F);
            SymmetricTensor<4, dim> L_elasticity_tensor = nl_mat->GetLagrangianElasticityTensor(F);
            double vm_stress = nl_mat->GetVonMisesStress(F);
            double norm_stress = vm_stress / this->data.vm_stress_allow;

            double q_gauss_contribution = (data.vm_p_norm_par * std::pow(norm_stress, data.vm_p_norm_par - 1.0)
                                           / data.vm_stress_allow
                                           * (0.5 / vm_stress) * fe_values_inside.JxW(q));

            // In some cases the vm_stress turn out to be zero this will result in nan error so this check.
            if (std::isnan(q_gauss_contribution))
              continue;

            for (unsigned int i = 0; i < dofs_per_cell; ++i) {

              Tensor<2, dim> Grad_N_i = fe_values_inside[u_fe].gradient(i, q);

              SymmetricTensor<2, dim> der_E = symmetrize(transpose(F) *  Grad_N_i);

              SymmetricTensor<2, dim> der_cauchy_stress =
                  symmetrize(-1. / J * (double_contract<0,0,1,1>(transpose(invert(F)),Grad_N_i)) * contract<1,0>(F * S, transpose(F))
                  + 1. / J * contract<1,0>(Grad_N_i * S, transpose(F))
                  + 1. / J * contract<1,0>(F * (L_elasticity_tensor * der_E), transpose(F))
                  + 1. / J * contract<1,0>(F * S, transpose(Grad_N_i)));

              cell_rhs(i) +=  -1.0 * (der_cauchy_stress * StandardTensors<dim>::I)
                              * (cauchy_stress * StandardTensors<dim>::I) * q_gauss_contribution;
              cell_rhs(i) += 3.0 * der_cauchy_stress * cauchy_stress * q_gauss_contribution;

            } // end of loop over i

          }

        } // end of loop over quadrature
      } // end of if cell->material_id() == e_inside_cell

      if(cell->material_id() == e_boundary_cell) {

        fe_values_hp_boundary.reinit(cell);

        const FEValues<dim> &fe_values_boundary = fe_values_hp_boundary.get_present_fe_values();
        const unsigned int n_q_points = fe_values_boundary.n_quadrature_points;
        std::vector<SymmetricTensor<2, dim> > sol_sym_grad_U(n_q_points);
        fe_values_boundary[u_fe].get_function_symmetric_gradients(local_solution, sol_sym_grad_U);
        std::vector<Tensor<2, dim> > sol_grad_U(n_q_points);
        fe_values_boundary[u_fe].get_function_gradients(local_solution, sol_grad_U);

        for (unsigned int q = 0; q < n_q_points; ++q) {

          if (data.bvp_type == "elasticityLin") {

            Point<dim> q_point = fe_values_boundary.quadrature_point(q);

            if (!GeometryAlgorithms::PointInShape(q_point, this->primary_bvp._tria_shape,
                                                  this->primary_bvp.min_face_length_base))
              continue;

            SymmetricTensor<2, dim> sym_grad_U = sol_sym_grad_U[q];
            SymmetricTensor<2, dim> stress = this->l_mat.GetCauchyStress(sym_grad_U);
            double vm_stress = this->l_mat.GetVonMisesStress(sym_grad_U);
            double norm_stress = vm_stress / this->data.vm_stress_allow;

            double q_gauss_contribution = data.vm_p_norm_par * std::pow(norm_stress, data.vm_p_norm_par - 1.0)
                                          / data.vm_stress_allow
                                          * (0.5 / vm_stress) * fe_values_boundary.JxW(q);

            // In some cases the vm_stress turn out to be zero this will result in nan error so this check.
            if (std::isnan(q_gauss_contribution))
              continue;

            for (unsigned int i = 0; i < dofs_per_cell; ++i) {
              SymmetricTensor<2, dim> sym_Grad_N_i = fe_values_boundary[u_fe].symmetric_gradient(i, q);

              cell_rhs(i) += -1.0 * (stress * StandardTensors<dim>::I)
                             * contract3(StandardTensors<dim>::I, elasticity_tensor, sym_Grad_N_i)
                             * q_gauss_contribution;

              cell_rhs(i) += 3.0 * contract3(stress, elasticity_tensor, sym_Grad_N_i) * q_gauss_contribution;

//            if(std::isnan(cell_rhs(i)) )
//              std::cout << __LINE__ << " P: " << this_mpi_process << " q_gauss_contribution: " << q_gauss_contribution << " cell_rhs(i): " << cell_rhs(i) << std::endl;

            } // end of loop over i

          } else if (data.bvp_type == "elasticityNonLin") {
            Tensor<2, dim> grad_U = sol_grad_U[q];
            Tensor<2, dim> F = Physics::Elasticity::Kinematics::F(grad_U);
            double J = determinant(F);
            SymmetricTensor<2, dim> cauchy_stress = nl_mat->GetCauchyStress(F);
            SymmetricTensor<2, dim> S = nl_mat->GetSecondPiolaStress(F);
            SymmetricTensor<4, dim> L_elasticity_tensor = nl_mat->GetLagrangianElasticityTensor(F);
            double vm_stress = nl_mat->GetVonMisesStress(F);
            double norm_stress = vm_stress / this->data.vm_stress_allow;

            double q_gauss_contribution = data.vm_p_norm_par * std::pow(norm_stress, data.vm_p_norm_par - 1.0)
                                           / data.vm_stress_allow
                                           * (0.5 / vm_stress) * fe_values_boundary.JxW(q);

            // In some cases the vm_stress turn out to be zero this will result in nan error so this check.
            if (std::isnan(q_gauss_contribution))
              continue;

            for (unsigned int i = 0; i < dofs_per_cell; ++i) {

              Tensor<2, dim> Grad_N_i = fe_values_boundary[u_fe].gradient(i, q);

              SymmetricTensor<2, dim> der_E = symmetrize(transpose(F) * Grad_N_i);

              SymmetricTensor<2, dim> der_cauchy_stress =
                  symmetrize(-1. / J * (double_contract<0,0,1,1>(transpose(invert(F)),Grad_N_i)) * contract<1,0>(F * S, transpose(F))
                  + 1. / J * contract<1,0>(Grad_N_i * S, transpose(F))
                  + 1. / J * contract<1,0>(F * (L_elasticity_tensor * der_E), transpose(F))
                  + 1. / J * contract<1,0>(F * S, transpose(Grad_N_i)));

              cell_rhs(i) += -1.0 * (der_cauchy_stress * StandardTensors<dim>::I)
                              * (cauchy_stress * StandardTensors<dim>::I) * q_gauss_contribution;
              cell_rhs(i) += 3.0 * der_cauchy_stress * cauchy_stress * q_gauss_contribution;
            }
          }

        } // end of loop over quadrature

      }  // end of if cell->material_id() == e_boundary_cell

      local_dof_indices.resize(cell->get_fe().dofs_per_cell);
      cell->get_dof_indices(local_dof_indices);

      cell_rhs *= outer_contribution;

      this->primary_bvp._constraints.distribute_local_to_global(cell_rhs,
                                                                local_dof_indices,
                                                                this->_adjoint_rhs);

//      if(std::isnan(cell_rhs.l1_norm()) )
//        throw std::runtime_error("err");

    } // end of loop over cells

    this->_adjoint_rhs.compress(VectorOperation::add);
  }


} // end of StructuralOptimization namespace


template
class StructuralOptimization::AdjointElasticityPNVMStress<2>;

template
class StructuralOptimization::AdjointElasticityPNVMStress<3>;
