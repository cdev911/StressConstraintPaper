// C++ headers

// Deal.II headers

// Project headers
#include <BubbleResponse_.h>

namespace StructuralOptimization {

  template<int dim>
  BubbleResponse_<dim>::BubbleResponse_(Parameter &par_, Mesh<dim> &mesh_, EddBVP_<dim> &bvp_)
      :
      mpi_communicator(par_.mpi_communicator),
      this_mpi_process(par_.this_mpi_process),
      pcout(par_.pcout),
      compute_timer(par_.compute_timer),
      _data(par_.data),
      _mesh(mesh_),
      _bvp(bvp_)
      {
        unsigned int n_inside_p=0, n_outside_p=0;
        double inside_measure_p=0.0, outside_measure_p=0.0;
        for(const auto &cell : bvp_._dof_handler_base.active_cell_iterators()){
          if(!cell->is_locally_owned())
            continue;
          if(cell->material_id() == e_outside_cell) {
            ++n_outside_p;
            outside_measure_p += cell->measure();
            continue;
          }
          if(cell->material_id() == e_inside_cell) {
            ++n_inside_p;
            inside_measure_p += cell->measure();
          }

        } // end of loop over cells.
        n_initial_inside_cells = Utilities::MPI::sum(n_inside_p, mpi_communicator);
        n_initial_outside_cells = Utilities::MPI::sum(n_outside_p, mpi_communicator);
        initial_inside_measure = Utilities::MPI::sum(inside_measure_p, mpi_communicator);
        initial_outside_measure = Utilities::MPI::sum(outside_measure_p, mpi_communicator);
      }

  template<int dim>
  std::vector<Point<dim>> BubbleResponse_<dim>::GetPointsToRemove(){
    TimerOutput::Scope t(this->compute_timer, "BubbleResponse_<dim>::GetPointsToRemove");
    _PrepareBubblePointsToRemove();

    // TODO: CDEV, only ComplianceSIMP has gathered sensitivity from all proc.
    // Below section might be necessary.
//    std::vector<std::vector<Point<dim>>> all_points_to_remove = Utilities::MPI::all_gather(mpi_communicator, _points_to_remove);
//    _points_to_remove.clear();
//    for(const auto &vec : all_points_to_remove) {
//      for (const auto &p : vec) {
//        if(std::find(_points_to_remove.begin(), _points_to_remove.end(), p) == _points_to_remove.end())
//          _points_to_remove.push_back(p);
//      }
//    }
    return _points_to_remove;
  }



  template<>
  std::vector<Point<2>> BubbleResponse_<2>::EstablishTopologicalPatch(const Point<2> &position){

    std::vector<Point<2>> topology_patch;

    const unsigned int n_patch_vertices = 8;
    double patch_radius;
    if(_data.bubble_patch_radius < (3.0 * _bvp.min_face_length_base))
      patch_radius = 3.0 * _bvp.min_face_length_base;
    else
      patch_radius = _data.bubble_patch_radius;

    double deg = 1.0/sqrt(2)*patch_radius;

    for(unsigned int i = 0; i < n_patch_vertices; ++i){
      Point<2> tmp;

      if(i==0){
        tmp[0] = position[0];
        tmp[1] = position[1] - patch_radius;
      }

      else if(i==1){
        tmp[0] = position[0] + deg;
        tmp[1] = position[1] - deg;
      }

      else if(i==2){
        tmp[0] = position[0] + patch_radius;
        tmp[1] = position[1];
      }

      else if(i==3){
        tmp[0] = position[0] + deg;
        tmp[1] = position[1] + deg;
      }

      else if(i==4){
        tmp[0] = position[0];
        tmp[1] = position[1] + patch_radius;
      }

      else if(i==5){
        tmp[0] = position[0] - deg;
        tmp[1] = position[1] + deg;
      }

      else if(i==6){
        tmp[0] = position[0] - patch_radius;
        tmp[1] = position[1];
      }

      else if(i==7){
        tmp[0] = position[0] - deg;
        tmp[1] = position[1] - deg;
      }

      topology_patch.push_back(tmp);
    }

    return topology_patch;
  }

  template<>
  std::vector<Point<3>> BubbleResponse_<3>::EstablishTopologicalPatch(const Point<3> &position){
    std::vector<Point<3>> result;
    (void) position;
    return result;
  }

  template<>
  void BubbleResponse_<2>::WriteAbaqusScript(const Point<2> &position) {
    PROJ_MPI_BARRIER
    if(this_mpi_process == 0){

      Point<2> vertex_a, vertex_b;

      std::ostringstream filename;
      filename << _data.destination_path << _data.analysis_name << "_bubble_abq_script.py";
      std::ofstream output(filename.str().c_str());

      output << "from abaqus import *" << std::endl;
      output << "from abaqusConstants import *" << std::endl;
      output << "import __main__" << std::endl;

      output << "import section" << std::endl;
      output << "import regionToolset" << std::endl;
      output << "import displayGroupMdbToolset as dgm" << std::endl;
      output << "import material" << std::endl;
      output << "import assembly" << std::endl;
      output << "import step" << std::endl;
      output << "import interaction" << std::endl;
      output << "import load" << std::endl;
      output << "import sketch" << std::endl;
      output << "import visualization" << std::endl;
      output << "import xyPlot" << std::endl;
      output << "import displayGroupOdbToolset as dgo" << std::endl;
      output << "import connectorBehavior" << std::endl;

      output << "session.viewports['Viewport: 1'].partDisplay.setValues(sectionAssignments=ON, engineeringFeatures=ON, mesh=OFF)" << std::endl;
      output << "session.viewports['Viewport: 1'].partDisplay.meshOptions.setValues( meshTechnique=OFF)" << std::endl;
      output << "session.viewports['Viewport: 1'].setValues(displayedObject=None) " << std::endl;
      output << "mdb.models['Model-1'].Material(name='Material-1') " << std::endl;
      output << "session.viewports['Viewport: 1'].partDisplay.setValues(sectionAssignments=OFF, engineeringFeatures=OFF) " << std::endl;
      output << "session.viewports['Viewport: 1'].partDisplay.geometryOptions.setValues(referenceRepresentation=ON) " << std::endl;
      output << "s = mdb.models['Model-1'].ConstrainedSketch(name='__profile__', sheetSize=200.0) " << std::endl;
      output << "g, v, d, c = s.geometry, s.vertices, s.dimensions, s.constraints " << std::endl;
      output << "s.setPrimaryObject(option=STANDALONE) " << std::endl;

      std::string mid_points;
      mid_points.append("pickedEdges = e.findAt( ");
      for(const auto &cell : _bvp._dof_handler_shape.active_cell_iterators()){
        vertex_a = cell->vertex(0);
        vertex_b = cell->vertex(1);
        output << "s.Line(point1=(";
        output << vertex_a[0] << ", " << vertex_a[1] << "), point2=(";
        output << vertex_b[0] << ", " << vertex_b[1] << "))" << std::endl;
        mid_points.append("((");
        mid_points.append(std::to_string((vertex_a[0] + vertex_b[0])*0.5));
        mid_points.append(",");
        mid_points.append(std::to_string((vertex_a[1] + vertex_b[1])*0.5));
        mid_points.append(", 0.0), ),");
      }

      mid_points.erase(mid_points.end()-1);
      mid_points.append(" )");

      // Writing the topology patch
      std::string patch_mid_points;
      patch_mid_points.append("pickedEdges = e.findAt( ");
      std::vector<Point<2> > topology_patch = EstablishTopologicalPatch(position);

      Point<2> vertex_patch_a, vertex_patch_b;
      for(unsigned int v=0; v<topology_patch.size(); ++v){
        vertex_patch_a = topology_patch[v];

        if(v != topology_patch.size()-1)
          vertex_patch_b = topology_patch[v+1];
        else
          vertex_patch_b = topology_patch[0];

        output << "s.Line(point1=(";
        output << vertex_patch_a[0] << ", " << vertex_patch_a[1] << "), point2=(";
        output << vertex_patch_b[0] << ", " << vertex_patch_b[1] << "))" << std::endl;

        patch_mid_points.append("((");
        patch_mid_points.append(std::to_string((vertex_patch_a[0] + vertex_patch_b[0])*0.5));
        patch_mid_points.append(",");
        patch_mid_points.append(std::to_string((vertex_patch_a[1] + vertex_patch_b[1])*0.5));
        patch_mid_points.append(", 0.0), ),");
      }

      // if required to mirror the topology patch
      if(_data.mirror_patch){
        Point<2> vertex_patch_a, vertex_patch_b;
        for(unsigned int v=0; v<topology_patch.size(); ++v){
          vertex_patch_a = topology_patch[v];

          if(v != topology_patch.size()-1)
            vertex_patch_b = topology_patch[v+1];
          else
            vertex_patch_b = topology_patch[0];

          vertex_patch_a[_data.mirror_about_axis] = 2.0 *_data.mirror_center_coord - vertex_patch_a[_data.mirror_about_axis];
          vertex_patch_b[_data.mirror_about_axis] = 2.0 *_data.mirror_center_coord - vertex_patch_b[_data.mirror_about_axis];
          output << "s.Line(point1=(";
          output << vertex_patch_a[0] << ", " << vertex_patch_a[1] << "), point2=(";
          output << vertex_patch_b[0] << ", " << vertex_patch_b[1] << "))" << std::endl;

          patch_mid_points.append("((");
          patch_mid_points.append(std::to_string((vertex_patch_a[0] + vertex_patch_b[0])*0.5));
          patch_mid_points.append(",");
          patch_mid_points.append(std::to_string((vertex_patch_a[1] + vertex_patch_b[1])*0.5));
          patch_mid_points.append(", 0.0), ),");
        }

      }

      patch_mid_points.erase(patch_mid_points.end()-1);
      patch_mid_points.append(" )");

      output << "p = mdb.models['Model-1'].Part(name='Part-1', dimensionality=TWO_D_PLANAR, type=DEFORMABLE_BODY)" << std::endl;
      output << "p = mdb.models['Model-1'].parts['Part-1']" << std::endl;
      output << "p.BaseShell(sketch=s)" << std::endl;
      output << "s.unsetPrimaryObject()" << std::endl;
      output << "p = mdb.models['Model-1'].parts['Part-1']" << std::endl;
      output << "session.viewports['Viewport: 1'].setValues(displayedObject=p)" << std::endl;
      output << "del mdb.models['Model-1'].sketches['__profile__']" << std::endl;
      output << "session.viewports['Viewport: 1'].partDisplay.setValues(sectionAssignments=ON, engineeringFeatures=ON)" << std::endl;
      output << "session.viewports['Viewport: 1'].partDisplay.geometryOptions.setValues(referenceRepresentation=OFF)" << std::endl;
      output << "mdb.models['Model-1'].HomogeneousSolidSection(name='Section-1', material='Material-1', thickness=1.0) " << std::endl;
      output << "p = mdb.models['Model-1'].parts['Part-1']" << std::endl;
      output << "f = p.faces" << std::endl;

      output << "faces = f.getSequenceFromMask(mask=('[#1 ]', ), ) " << std::endl;
      output << "region = regionToolset.Region(faces=faces) " << std::endl;
      output << "p = mdb.models['Model-1'].parts['Part-1'] " << std::endl;
      output << "p.SectionAssignment(region=region, sectionName='Section-1', offset=0.0, offsetType=MIDDLE_SURFACE, offsetField='', thicknessAssignment=FROM_SECTION)" << std::endl;

      output << "session.viewports['Viewport: 1'].partDisplay.meshOptions.setValues(meshTechnique=ON)" << std::endl;
      output << "p = mdb.models['Model-1'].parts['Part-1']" << std::endl;
      output << "f = p.faces" << std::endl;
      output << "pickedRegions = f.getSequenceFromMask(mask=('[#1 ]', ), )" << std::endl;
      output << "p.setMeshControls(regions=pickedRegions, elemShape=QUAD)" << std::endl;

      output << "p = mdb.models['Model-1'].parts['Part-1']" << std::endl;
      output << "e = p.edges" << std::endl;
      output << mid_points << std::endl;
      output << "p.seedEdgeByNumber(edges=pickedEdges, number=1, constraint=FINER)" << std::endl;

      output << "p = mdb.models['Model-1'].parts['Part-1']" << std::endl;
      output << "e = p.edges" << std::endl;
      output << patch_mid_points << std::endl;
      output << "p.seedEdgeByNumber(edges=pickedEdges, number="<< std::to_string(_data.abq_mesh_seed) << ", constraint=FINER)" << std::endl;

      output << "p = mdb.models['Model-1'].parts['Part-1']" << std::endl;
      output << "p.generateMesh()" << std::endl;
      output << "a = mdb.models['Model-1'].rootAssembly" << std::endl;
      output << "session.viewports['Viewport: 1'].setValues(displayedObject=a)" << std::endl;
      output << "a = mdb.models['Model-1'].rootAssembly" << std::endl;
      output << "a.DatumCsysByDefault(CARTESIAN)" << std::endl;
      output << "p = mdb.models['Model-1'].parts['Part-1']" << std::endl;
      output << "a.Instance(name='Part-1-1', part=p, dependent=ON)" << std::endl;
      std::string mod_analysis_name = _data.analysis_name + "-bubble";
      mod_analysis_name.erase(std::remove(mod_analysis_name.begin(), mod_analysis_name.end(),'.'), mod_analysis_name.end()); // abquas cannot run script if name contains period.
      output << "mdb.Job(name='" << mod_analysis_name <<
             "', model='Model-1', description='', type=ANALYSIS, atTime=None, waitMinutes=0, waitHours=0, queue=None, memory=90, \
        memoryUnits=PERCENTAGE, getMemoryFromAnalysis=True, explicitPrecision=SINGLE, nodalOutputPrecision=SINGLE, echoPrint=OFF, \
        modelPrint=OFF, contactPrint=OFF, historyPrint=OFF, userSubroutine='', scratch='', parallelizationMethodExplicit=DOMAIN, numDomains=1, \
        activateLoadBalancing=False, multiprocessingMode=DEFAULT, numCpus=1)" << std::endl;
      output << "mdb.jobs['" << mod_analysis_name <<"'].writeInput(consistencyChecking=OFF)" << std::endl;

      output.close();

    }
    PROJ_MPI_BARRIER
    return;
  }

  template<>
  void BubbleResponse_<3>::WriteAbaqusScript(const Point<3> &position) {
    (void) position;
    //TODO: not implemented for 3D.
  }

} // End of StructuralOptimization namespace

template
class StructuralOptimization::BubbleResponse_<2>;

template
class StructuralOptimization::BubbleResponse_<3>;