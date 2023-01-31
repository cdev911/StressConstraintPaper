

#include <SIMP_CompliantMechanism_MaxU.h>
#include <deal.II/lac/trilinos_sparse_matrix.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/numerics/vector_tools.h>
#include <deal.II/numerics/matrix_tools.h>

namespace StructuralOptimization {

  template<int dim>
  SIMP_CompliantMechanism_MaxU<dim>::SIMP_CompliantMechanism_MaxU(Parameter &par_, BVP_<dim> &bvp_)
      : SIMP_Responses_<dim>(par_, bvp_),
        mpi_communicator(par_.mpi_communicator),
        n_mpi_processes(par_.n_mpi_processes),
        this_mpi_process(par_.this_mpi_process),
        pcout(par_.pcout),
        compute_timer(par_.compute_timer),
        adjoint_cm(par_, bvp_) {

        if (par_.data.material_law == "NeoHooke")
          _nl_mat = std::make_unique<MaterialNeoHookeCompressible<dim>>(par_.data);
        else if (par_.data.material_law == "StVenant")
          _nl_mat = std::make_unique<MaterialStVenant<dim>>(par_.data);

        _l_mat = std::make_unique<MaterialLinElastic<dim>>(par_.data);

        }

  template<int dim>
  SIMP_CompliantMechanism_MaxU<dim>::~SIMP_CompliantMechanism_MaxU() = default;

  template<int dim>
  double SIMP_CompliantMechanism_MaxU<dim>::GetFunction() {

#ifdef STOP_USE_TRILINOS
    Vector<double> global_solution(this->_bvp._solution);
    Vector<double> global_rhs(adjoint_cm._adjoint_rhs);
    _function_value = global_solution * global_rhs;
#else
    _function_value = this->_bvp._solution * adjoint_cm._adjoint_rhs;
#endif

    _function_value *= -1.0;

    std::map<unsigned int, double> out_forces = _GetOutputSpringForces();
    for(auto &[id, force]:out_forces)
      pcout << "out id = " << id << " | force = " << force << std::endl;

    return _function_value;
  }

  template<int dim>
  void SIMP_CompliantMechanism_MaxU<dim>::RunAdjointBVP() {
    adjoint_cm.Run();
    PROJ_MPI_BARRIER
  }

  template<int dim>
  void SIMP_CompliantMechanism_MaxU<dim>::GetAdjointOutputData(DataOutput<dim, DomainParallelTriaType<dim>, DoFHandler<dim>> &output){
    adjoint_cm.GetOutputData(output, "adj_cm");
    PROJ_MPI_BARRIER
  }


  template<int dim>
  void
  SIMP_CompliantMechanism_MaxU<dim>::ComputeCellDensityGradient(const typename DoFHandler<dim>::active_cell_iterator &cell,
                                                                double &cell_gradient_density) {

    const FEValuesExtractors::Vector u_fe(0);
    QGauss<dim> quadrature_formula(this->_data.poly_degree + 1);
    const unsigned int n_q_points = quadrature_formula.size();
    FEValues<dim> fe_values(cell->get_fe(), quadrature_formula,
                            update_values | update_gradients | update_quadrature_points | update_JxW_values);
    fe_values.reinit(cell);
    std::vector<Tensor<2, dim>> sol_grads_u(n_q_points);
    std::vector<Tensor<2, dim>> adj_sol_grads_u(n_q_points);

    fe_values[u_fe].get_function_gradients(this->_bvp._solution, sol_grads_u);
    fe_values[u_fe].get_function_gradients(adjoint_cm._adjoint_solution, adj_sol_grads_u);

    double cell_density = this->_bvp.GetPseudoDensity(cell->id());
    double physical_density = GetPhysicalDensity(cell_density, this->_data.initial_penalty);
    double physical_density_der = GetPhysicalDensityDer(cell_density, this->_data.initial_penalty);

    cell_gradient_density = 0.;

    for (unsigned int q = 0; q < n_q_points; ++q) {

      if(this->_data.bvp_type == "elasticityLin") {
        SymmetricTensor<4, dim> elasticity_tensor = _l_mat->GetElasticityTensor();
        cell_gradient_density += symmetrize(adj_sol_grads_u[q]) * physical_density_der * elasticity_tensor * symmetrize(sol_grads_u[q]) * fe_values.JxW(q);

      } else if(this->_data.bvp_type == "elasticityNonLin") {
        double heaviside_gamma = 1.0;
        if(this->_data.energy_interpolation)
          heaviside_gamma = SmoothedHeavisideProjection(physical_density, this->_data.heaviside_beta, this->_data.heaviside_threshold, this->_data.heaviside_type);

        Tensor<2, dim> F_def_grad = Physics::Elasticity::Kinematics::F(heaviside_gamma * sol_grads_u[q]);
        SymmetricTensor<4, dim> C_elasticity_tensor = _l_mat->GetElasticityTensor();
        SymmetricTensor<2, dim> sec_pk_stress = _nl_mat->GetSecondPiolaStress(F_def_grad);
        SymmetricTensor<2, dim> e_strain_operator = symmetrize(transpose(F_def_grad) * adj_sol_grads_u[q] * heaviside_gamma);

        if(this->_data.energy_interpolation)
          cell_gradient_density += symmetrize( (1. - heaviside_gamma) * sol_grads_u[q]) * physical_density_der * C_elasticity_tensor * symmetrize((1. - heaviside_gamma) * adj_sol_grads_u[q]) * fe_values.JxW(q);


        cell_gradient_density +=
            physical_density_der * sec_pk_stress * e_strain_operator * fe_values.JxW(q);

      } else
        throw std::runtime_error("SIMP CompliantMechanism MaxU not implemented for current BVP type");
    }

    // TODO: Based on the Ole Sigmund textbook, they eliminate +ve sens for OCM method.
    if(cell_gradient_density > 0)
      cell_gradient_density = 1e-15;
  }

  template<int dim>
  std::map<unsigned int, double> SIMP_CompliantMechanism_MaxU<dim>::_GetOutputSpringForces(){

    const FEValuesExtractors::Vector u_fe(0);
    FESystem<dim> fe(FE_Q<dim>(this->_data.poly_degree), dim);
    const QGauss<dim - 1> face_quadrature(fe.degree * 2 + 1);
    const unsigned int n_q_points = face_quadrature.size();
    FEFaceValues<dim> fe_face_values(fe, face_quadrature,
                                     update_values | update_quadrature_points | update_JxW_values | update_normal_vectors);

    std::map<unsigned int, double> output_port_area, output_port_force, output_port_spring;
    for(unsigned int i=0; i < this->_data.comp_mech_out_bnd_id.size(); ++i) {
      output_port_area[this->_data.comp_mech_out_bnd_id[i]] = 0.0;
      output_port_force[this->_data.comp_mech_out_bnd_id[i]] = 0.0;
      output_port_spring[this->_data.comp_mech_out_bnd_id[i]] = this->_data.comp_mech_out_spring[i];
    }

    for(auto &cell : this->_bvp._dof_handler.active_cell_iterators()){
      if(!cell->is_locally_owned())
        continue;

      if(!cell->at_boundary())
        continue;

      for (const auto &face : cell->face_iterators()) {
        if (face->at_boundary()) {
          fe_face_values.reinit(cell, face);
          unsigned int mat_id = face->boundary_id();
          if( std::find(this->_data.comp_mech_out_bnd_id.begin(), this->_data.comp_mech_out_bnd_id.end(), mat_id) != this->_data.comp_mech_out_bnd_id.end() ){
            std::vector<Tensor<1, dim> > solution_u(n_q_points);
            fe_face_values[u_fe].get_function_values(this->_bvp._solution, solution_u);
            for (unsigned int q_point = 0; q_point < n_q_points; ++q_point) {
              Tensor<1,dim> normal = fe_face_values.normal_vector(q_point);
              output_port_force[mat_id] += output_port_spring[mat_id]*(normal*solution_u[q_point])*fe_face_values.JxW(q_point);
              output_port_area[mat_id] += fe_face_values.JxW(q_point);
            } // end of loop over q points
          } // face with matching material id
        } // if face->at_boundary()
      } // end of loop over faces
    } // end of loop over cells

    for(auto &[id,val]:output_port_force) {
      val = Utilities::MPI::sum(val, mpi_communicator);
      output_port_area[id] = Utilities::MPI::sum(output_port_area[id], mpi_communicator);
      if(val != 0.0 || output_port_area[id] != 0.0)
        val /= output_port_area[id];
    }

    return output_port_force;
  } // end of function

}

template
class StructuralOptimization::SIMP_CompliantMechanism_MaxU<2>;

template
class StructuralOptimization::SIMP_CompliantMechanism_MaxU<3>;
