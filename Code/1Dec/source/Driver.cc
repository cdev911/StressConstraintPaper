// C++ headers

// Deal.II headers

// Project headers
#include <Driver.h>

namespace StructuralOptimization {

  template<int dim>
  Driver<dim>::Driver(Parameter &_par)
      :
      mpi_communicator(_par.mpi_communicator),
      n_mpi_processes(_par.n_mpi_processes),
      this_mpi_process(_par.this_mpi_process),
      pcout(_par.pcout),
      compute_timer(_par.compute_timer),
      par(_par),
      mesh(_par) {
  }


// initializes BVP
  template<int dim>
  void Driver<dim>::InitializeBVP(const std::string &bvp_name) {
    if (bvp_name == "elasticityLin")
      bvp = std::make_unique<ElasticityLin<dim>>(par, mesh);
    else if (bvp_name == "electroElasticityLin")
      bvp = std::make_unique<ElectroElasticityLin<dim>>(par, mesh);
    else if (bvp_name == "elasticityNonLin")
      bvp = std::make_unique<ElasticityNonLin<dim>>(par, mesh);
    else if (bvp_name == "normalModes")
      bvp = std::make_unique<NormalModes<dim>>(par, mesh);
    else if (bvp_name == "bimorphPiezoStatic")
      bvp = std::make_unique<BimorphPiezoStatic<dim>>(par, mesh);
    else if (bvp_name == "bimorphPiezoNormalModes")
      bvp = std::make_unique<BimorphPiezoNormalModes<dim>>(par, mesh);
    else if (bvp_name == "elastoPlastic")
      bvp = std::make_unique<ElastoPlasticLin<dim>>(par, mesh);
    else
      std::cerr << __FILE__ << ":" << __LINE__ << "WRONG BVP NAME" << std::endl;
  }

  template<int dim>
  void Driver<dim>::InitializeEddBVP(const std::string &bvp_name) {
    if (bvp_name == "elasticityLin")
      edd_bvp = std::make_unique<EddElasticityLin<dim>>(par, mesh);
    else if (bvp_name == "electroElasticityLin")
      edd_bvp = std::make_unique<EddElectroElasticityLin<dim>>(par, mesh);
    else if (bvp_name == "elasticityNonLin")
      edd_bvp = std::make_unique<EddElasticityNonLin<dim>>(par, mesh);
    else if (bvp_name == "normalModes")
      edd_bvp = std::make_unique<EddNormalModes<dim>>(par, mesh);
    else if (bvp_name == "bimorphPiezoStatic")
      edd_bvp = std::make_unique<EddBimorphPiezoStatic<dim>>(par, mesh);
    else if (bvp_name == "bimorphPiezoNormalModes")
      edd_bvp = std::make_unique<EddBimorphPiezoNormalModes<dim>>(par, mesh);
    else
      std::cerr << __FILE__ << ":" << __LINE__ << "WRONG BVP NAME" << std::endl;
  }

  template<int dim>
  void Driver<dim>::InitializeOptimizer(const std::string &optimizer_name) {
    if (optimizer_name == "AlMoM")
      opt = std::make_unique<AlMoMOptimizer<dim>>(par, mesh, *edd_bvp);
    else if(optimizer_name == "OCM")
      opt = std::make_unique<OCMOptimizer<dim>>(par, mesh, *edd_bvp);
    else
      std::cerr << __FILE__ << ":" << __LINE__ << "WRONG OPTIMIZER NAME" << std::endl;
  }

  template<int dim>
  void Driver<dim>::InitializeSimpOptimizer(const std::string &optimizer_name) {
    if (optimizer_name == "AlMoM")
      simp_opt = std::make_unique<SIMP_AlMoMOptimizer<dim>>(par, mesh, *bvp);
    else if(optimizer_name == "OCM")
      simp_opt = std::make_unique<SIMP_OCM<dim>>(par, mesh, *bvp);
    else
      std::cerr << __FILE__ << ":" << __LINE__ << "WRONG OPTIMIZER NAME" << std::endl;
  }

  template<int dim>
  void Driver<dim>::InitializeHomogenization(const std::string &bvp_name) {
    if (bvp_name == "electroElasticityLin")
      bvp = std::make_unique<HmgElectroElasticityLin<dim>>(par, mesh);
    else
      std::cerr << __FILE__ << ":" << __LINE__ << "WRONG BVP NAME" << std::endl;
  }

  template<int dim>
  void Driver<dim>::InitializeResponseHandler(){
    response_handler = std::make_unique<ResponseHandler<dim>>(par, mesh, *edd_bvp);
    simp_response_handler = std::make_unique<SIMP_ResponseHandler<dim>>(par, *bvp);

  }

  template<int dim>
  std::string Driver<dim>::WriteRestartFile(const std::vector<std::vector<Point<dim>>> &vec_polygons,
                                     const std::map<unsigned int, double> &initial_constraint_values,
                                     const std::vector<Point<dim>> &stress_centers){
    // Write data to a file
    std::string filename = par.data.destination_path + par.data.analysis_name + "-restart.data";
    std::ofstream output(filename);
    output.precision(8);
    for(const auto& poly: vec_polygons){
      for(const auto& pt: poly){
        output << pt << " | ";
      }
      output << std::endl;
    }
    output << "%" << std::endl;
    for(auto &[id,val]:initial_constraint_values){
      output << par.data.responses[id] << " " << val << std::endl;
    }
    output << "$" << std::endl;
    for(auto &point:stress_centers)
      output << point << " | ";

    output.close();

    return filename;
  }

  template<int dim>
  std::vector<Point<dim>> Driver<dim>::_GetStressEpicenters(){
    // Prepration for output
    DataOutput<dim, DomainParallelTriaType<dim>, DoFHandler<dim>>
      cdev_driver_output(par.data,
                         par.mpi_communicator,
                         par.compute_timer,
                         "cdev_driver_output",
                         *mesh.domain_parallel);

    ////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
    std::map<CellId, double> cellid_stress;
    std::map<CellId, Point<dim>> cellid_center;
    FESystem<dim> fe(FE_Q<dim>(par.data.poly_degree), dim);
    const FEValuesExtractors::Vector u_fe(0);
    QGauss<dim> quadrature_formula(par.data.poly_degree+1);
    const unsigned int n_q_points = quadrature_formula.size();
    FEValues<dim> fe_values(fe, quadrature_formula,
                            update_values | update_gradients | update_quadrature_points | update_JxW_values );
    MaterialLinElastic<dim> mat(par.data);
    std::map<CellId, double> pseudo_density = simp_opt->GetPseudoDensity();
    simp_opt->PushMapdataToOutput(pseudo_density, "old_density", cdev_driver_output);
    /////////////////////////////////////////////////////////////////////////////////////////////////////////////////

    // Getting old stress for output
    Vector<double> output_old_vm_stress_data(mesh.domain_parallel->n_active_cells());
    unsigned int cell_index0 = 0;
    for (auto &cell : bvp->_dof_handler.active_cell_iterators()){
      if (!cell->is_locally_owned()) {
        ++cell_index0;
        continue;
      }

      fe_values.reinit(cell);
      std::vector<SymmetricTensor<2, dim>> solution_sym_grads_u(n_q_points);
      fe_values[u_fe].get_function_symmetric_gradients(bvp->_solution, solution_sym_grads_u);
      double vm_stress = 0;
      double volume = 0;
      for (unsigned int q = 0; q < n_q_points; ++q) {
        volume += pseudo_density[cell->id()] * fe_values.JxW(q);
        vm_stress += pseudo_density[cell->id()] * mat.GetVonMisesStress(solution_sym_grads_u[q]) * fe_values.JxW(q);
      } // end of loop over quadrature points
      vm_stress /= volume;

      output_old_vm_stress_data[cell_index0] = vm_stress;
      ++cell_index0;
    } // loop over cells

    /////////////////////////////////////////////////////////////////////////////////////////////////////////////////

    // Set pseudo density to 1 for all cells above threshold.
    for(auto &[cellid, density] : pseudo_density){
      if(density > par.data.quasi_solid_threshold)
        density = 1.0;
      else
        density = 0.0;
    }

    simp_opt->PushMapdataToOutput(pseudo_density, "new_density", cdev_driver_output);

    // Reevaluate BVP.
    bvp->SetPseudoDensities(pseudo_density);
    bvp->Run();

    // Compute smooth VM stress within a region.
    // 1. We need to get a global cell list.
    // 2. We need to get a global cellid to vm_stress map.
    // 3. Next i create a neighbour list map with key=cell iter, val=struct{vector<cell iter> , vm_stress=0}

    /////////////////////////////////////////////////////////////////////////////////////////////////////////////////
    Vector<double> output_vm_stress_data(mesh.domain_parallel->n_active_cells());
    unsigned int cell_index1 = 0;
    for (auto &cell : bvp->_dof_handler.active_cell_iterators()){
      if (!cell->is_locally_owned()) {
        ++cell_index1;
        continue;
      }

      if(pseudo_density[cell->id()] < 0.99) { //if density not 1 continue
        ++cell_index1;
        continue;
      }

      fe_values.reinit(cell);
      std::vector<SymmetricTensor<2, dim>> solution_sym_grads_u(n_q_points);
      fe_values[u_fe].get_function_symmetric_gradients(bvp->_solution, solution_sym_grads_u);
      double vm_stress = 0;
      for (unsigned int q = 0; q < n_q_points; ++q) {
        vm_stress += mat.GetVonMisesStress(solution_sym_grads_u[q]) * fe_values.JxW(q);
      } // end of loop over quadrature points
      vm_stress /= cell->measure();

      cellid_stress[cell->id()] = vm_stress;
      cellid_center[cell->id()] = cell->center();
      output_vm_stress_data[cell_index1] = vm_stress;
      ++cell_index1;
    } // loop over cells

    std::vector<std::map<CellId, double>>
        all_gathered_cellid_stress = Utilities::MPI::all_gather(mpi_communicator, cellid_stress);
    std::vector<std::map<CellId, Point<dim>>>
        all_gathered_cellid_center = Utilities::MPI::all_gather(mpi_communicator, cellid_center);

    for(unsigned int p=0; p< par.n_mpi_processes; ++p){
      if(p == this_mpi_process)
        continue;

      for(auto &[cellid, stress]:all_gathered_cellid_stress[p])
        cellid_stress[cellid] = stress;

      for(auto &[cellid, center]:all_gathered_cellid_center[p])
        cellid_center[cellid] = center;
    } // end of loop over process.
    /////////////////////////////////////////////////////////////////////////////////////////////////////////////////

    Vector<double> output_smooth_stress_data(mesh.domain_parallel->n_active_cells());
    Vector<double> output_n_neigh_data(mesh.domain_parallel->n_active_cells());
    unsigned int cell_index2 = 0;
    std::map<CellId, std::vector<CellId>> cellid_neighbours;
    std::map<CellId, double> cellid_smooth_stress;
    for (auto &cell : bvp->_dof_handler.active_cell_iterators()) {
      if (!cell->is_locally_owned()) {
        ++cell_index2;
        continue;
      }

      if(pseudo_density[cell->id()] < 0.99) {//if density not 1 continue
        ++cell_index2;
        continue;
      }

      double smooth_vm_stress = 0.0;
      double n_neighbour_weight = 0.0;
      for(auto &[cellid, center] : cellid_center){
        double distance = center.distance(cell->center());
        if(distance < (2.1*cell->diameter()))
          cellid_neighbours[cell->id()].push_back(cellid);
        double weight = par.data.stress_smooth_radius - distance;
        if(weight > 0 ){
          smooth_vm_stress += (cellid_stress[cellid]*weight);
          n_neighbour_weight += weight;
        } // end of if within distance
      } // end of loop over neighbour
      smooth_vm_stress /= n_neighbour_weight;
      cellid_smooth_stress[cell->id()] = smooth_vm_stress;
      output_smooth_stress_data[cell_index2] = smooth_vm_stress;
      output_n_neigh_data[cell_index2] = n_neighbour_weight;
      ++cell_index2;
    }

    // Find epicenter
    std::vector<std::map<CellId, double>>
        all_gathered_cellid_smooth_stress = Utilities::MPI::all_gather(mpi_communicator, cellid_smooth_stress);

    for(unsigned int p=0; p< par.n_mpi_processes; ++p){
      if(p == this_mpi_process)
        continue;

      for(auto &[cellid, stress]:all_gathered_cellid_smooth_stress[p])
        cellid_smooth_stress[cellid] = stress;

    } // end of loop over process.

    std::vector<Point<dim>> stress_centers;
    std::vector<CellId> alpha_cellid;
    for (auto &cell : bvp->_dof_handler.active_cell_iterators()) {
      if (!cell->is_locally_owned())
        continue;

      if(pseudo_density[cell->id()] < 0.99) //if density not 1 continue
        continue;

      const double smooth_stress = cellid_smooth_stress[cell->id()];
      bool i_am_highest = true;

      for(auto &neigh_cell_id:cellid_neighbours[cell->id()]){
        if(neigh_cell_id == cell->id())
          continue;
        if(smooth_stress <= cellid_smooth_stress[neigh_cell_id]){
          i_am_highest = false;
          break;
        }
      }

      if(i_am_highest) {
        stress_centers.push_back(cell->center());
        alpha_cellid.push_back(cell->id());
      }
    } // end of cells


    // Find epicenter
    std::vector<std::vector<Point<dim>>>
        all_gathered_stress_center = Utilities::MPI::all_gather(mpi_communicator, stress_centers);
    std::vector<std::vector<CellId>>
        all_gathered_alpha_cellid = Utilities::MPI::all_gather(mpi_communicator, alpha_cellid);

    for(unsigned int p=0; p< par.n_mpi_processes; ++p){
      if(p == this_mpi_process)
        continue;

      stress_centers.insert(stress_centers.end(), all_gathered_stress_center[p].begin(), all_gathered_stress_center[p].end());
      alpha_cellid.insert(alpha_cellid.end(), all_gathered_alpha_cellid[p].begin(), all_gathered_alpha_cellid[p].end());

    } // end of loop over process.




    for(auto &ec:stress_centers)
      pcout << "Epicenter: " << ec << std::endl;

    // Output the smooth VM stress.
    std::vector<std::string> old_vm_stress_names(1, "old_vm_stress"),
                              vm_stress_names(1, "vm_stress"),
                              n_neigh_names(1, "n_neigh"),
                              smooth_stress_names(1, "smooth_stress");
    std::vector<DataComponentInterpretation::DataComponentInterpretation>
        data_component_interpretation(DataComponentInterpretation::component_is_scalar);
    cdev_driver_output.template PushDataName<Vector<double>>(output_old_vm_stress_data, old_vm_stress_names,
                                                             data_component_interpretation,
                                                             &bvp->_dof_handler);
    cdev_driver_output.template PushDataName<Vector<double>>(output_vm_stress_data, vm_stress_names,
                                                             data_component_interpretation,
                                                             &bvp->_dof_handler);
    cdev_driver_output.template PushDataName<Vector<double>>(output_n_neigh_data, n_neigh_names,
                                                            data_component_interpretation,
                                                            &bvp->_dof_handler);
    cdev_driver_output.template PushDataName<Vector<double>>(output_smooth_stress_data, smooth_stress_names,
                                                            data_component_interpretation,
                                                            &bvp->_dof_handler);


    // Get the peaks.
    cdev_driver_output.WriteDataOutput();

    return stress_centers;
  }

  template<int dim>
  void Driver<dim>::Run() {

    bool solved_anything = false;
    // Generate mesh and output mesh.
    mesh.SetupMesh();
    if (par.data.output_mesh)
      mesh.OutputMesh();
    // Standard analysis
    if (par.data.problem_type == "std") {
      solved_anything = true;
      // Initialize BVP
      InitializeBVP(par.data.bvp_type);
      //  bvp->showType();
      bvp->Run();
    }
    // EDD analysis
    if (par.data.problem_type == "edd") {
      solved_anything = true;
      InitializeEddBVP(par.data.bvp_type);
      edd_bvp->Run();
    }
    // SIMP optimization
    if (par.data.problem_type == "simp") {
      solved_anything = true;
      InitializeBVP(par.data.bvp_type);
      InitializeSimpOptimizer(par.data.optimizer_type);
      simp_opt->Run();
      if(par.data.bvp_type == "elasticityLin" && par.data.surface_reconstruction) {
        simp_opt->RunSurfaceReconstruction();
        std::vector<std::vector<Point<dim>>> vec_polygons = mesh.GetVecPolygonsFromShape();
        std::map<unsigned int, double> initial_constraint_values = simp_opt->GetRawInitialConstraintValues();

        std::vector<Point<dim>> stress_center = _GetStressEpicenters();
        WriteRestartFile(vec_polygons, initial_constraint_values, stress_center);

      }
    }
    // Node-based optimization
    if (par.data.problem_type == "shape" || par.data.problem_type == "couple") {
      solved_anything = true;
      InitializeEddBVP(par.data.bvp_type);
      InitializeOptimizer(par.data.optimizer_type);

      opt->response_handler->InitializeResponses();

      opt->Run();
    }
    // Homogenization
    if (par.data.problem_type == "hmg") {
      solved_anything = true;
      InitializeHomogenization(par.data.bvp_type);
      bvp->Run();
    }

    if(par.data.problem_type == "sequel"){
      solved_anything = true;
      if(par.data.restart_sequel_opt) {
        InitializeEddBVP(par.data.bvp_type);
        InitializeOptimizer(par.data.optimizer_type);

        opt->RestartSequelOptimization(par.data.restart_sequel_filename);

        opt->response_handler->InitializeResponses();

      }
      else {
        InitializeBVP(par.data.bvp_type);
        InitializeSimpOptimizer(par.data.optimizer_type);
        simp_opt->Run();

        simp_opt->RunSurfaceReconstruction();
        std::vector<std::vector<Point<dim>>> vec_polygons = mesh.GetVecPolygonsFromShape();
        std::map<unsigned int, double> initial_constraint_values = simp_opt->GetRawInitialConstraintValues();

        std::vector<Point<dim>> stress_center = _GetStressEpicenters();

        std::string filename = WriteRestartFile(vec_polygons, initial_constraint_values, stress_center);

        InitializeEddBVP(par.data.bvp_type);
        InitializeOptimizer(par.data.optimizer_type);

        opt->RestartSequelOptimization(filename);

        opt->response_handler->InitializeResponses();
      }

      opt->Run();
    }

    if(par.data.problem_type == "responses"){
      solved_anything = true;
      InitializeBVP(par.data.bvp_type);
      InitializeEddBVP(par.data.bvp_type);
      InitializeResponseHandler();
      simp_response_handler->Run();
      response_handler->Run();

    }

    if (!solved_anything)
      std::cerr << __FILE__ << __LINE__ << " Did not solve any problem, wrong problem or optimization type."
                << std::endl;
  }
} // end of StructuralOptimization namespace

template
class StructuralOptimization::Driver<2>;

template
class StructuralOptimization::Driver<3>;
