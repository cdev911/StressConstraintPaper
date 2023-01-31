
// C++ headers

// Deal.II headers

// Project headers
#include <SIMP_SurfaceReconstruction.h>



namespace StructuralOptimization {


  typedef CGAL::Exact_predicates_inexact_constructions_kernel  K;
  typedef K::FT                                                FT;
  typedef K::Point_2                                           Point_2;
  typedef K::Segment_2                                         Segment_2;
  typedef CGAL::Alpha_shape_vertex_base_2<K>                   Vb;
  typedef CGAL::Alpha_shape_face_base_2<K>                     Fb;
  typedef CGAL::Triangulation_data_structure_2<Vb,Fb>          Tds;
  typedef CGAL::Delaunay_triangulation_2<K,Tds>                Triangulation_2;
  typedef CGAL::Alpha_shape_2<Triangulation_2>                 Alpha_shape_2;
  typedef Alpha_shape_2::Alpha_shape_edges_iterator            Alpha_shape_edges_iterator;


  template<int dim>
  SIMP_SurfaceReconstruction<dim>::SIMP_SurfaceReconstruction(Parameter &par_, Mesh<dim> &mesh_, BVP_<dim> &bvp_)
      :mpi_communicator(par_.mpi_communicator),
       this_mpi_process(par_.this_mpi_process),
       pcout(par_.pcout),
       compute_timer(par_.compute_timer),
       _data(par_.data),
       _mesh(mesh_),
       _bvp(bvp_),
       _regularization(par_),
       _surface(mesh_.shape),
       _dof_handler_surface(mesh_.shape),
       _fe_surface(FE_Q<dim - 1, dim>(par_.data.poly_degree), dim),
       _pseudo_densities(),
       _surface_output(par_.data, par_.mpi_communicator, par_.compute_timer, "reconstructed", mesh_.shape)
  {

  }

  template<int dim>
  SIMP_SurfaceReconstruction<dim>::~SIMP_SurfaceReconstruction() {
    _dof_handler_surface.clear();
  }

  template<int dim>
  void SIMP_SurfaceReconstruction<dim>::_Setup(){

    _dof_handler_surface.clear();
    _dof_handler_surface.initialize(_mesh.shape, FESystem<dim - 1, dim>(FE_Q<dim - 1, dim>(_data.poly_degree), dim));

    _dof_handler_surface.distribute_dofs(_fe_surface);
    _surface_constraints.clear();
    DoFTools::make_hanging_node_constraints(_dof_handler_surface, _surface_constraints);

    // create a list of neumann_id with no repetition of neumann id.
    std::vector<int> unique_bnd_id = _data.boundary_ids;
    sort(unique_bnd_id.begin(), unique_bnd_id.end());
    unique_bnd_id.erase(std::unique(unique_bnd_id.begin(), unique_bnd_id.end()),
                        unique_bnd_id.end());

    unsigned int dof_index;
    for (const auto &surface_cell : _dof_handler_surface.active_cell_iterators()) {
      for (unsigned int id = 0; id < unique_bnd_id.size(); ++id) {

        if (surface_cell->material_id() == (unsigned int)unique_bnd_id[id]) {
          for (unsigned int v = 0; v < GeometryInfo<dim>::vertices_per_face; ++v) {
            for(unsigned int comp =0; comp < dim; ++comp) {
              dof_index = surface_cell->vertex_dof_index(v, comp);
              _surface_constraints.add_line(dof_index);
              _surface_constraints.set_inhomogeneity(dof_index, 0);
            }
          }
        }
      }
    }

    _surface_constraints.close();

  }

  template<int dim>
  void SIMP_SurfaceReconstruction<dim>::_WriteSurfaceOutput(const unsigned int iter){
    _surface_output.WriteDataOutput(iter);

  }

  template<int dim>
  void SIMP_SurfaceReconstruction<dim>::SetPseudoDensity(std::map<CellId, double> &pseudo_densities){
    _pseudo_densities.clear();
    _pseudo_densities = pseudo_densities;
  }

  template<int dim>
  void SIMP_SurfaceReconstruction<dim>::_GetSolidCellsCenter(){
    std::vector<Point<dim>> solid_cell_center_proc;
    std::vector<bool> vertex_touched(_bvp._tria_domain_parallel.n_vertices(), false);
    for (const auto &cell : _bvp._dof_handler.active_cell_iterators()) {
      // if cell belong to some other domain, do nothing
      if (!cell->is_locally_owned())
        continue;

      if(_pseudo_densities[cell->id()] > _data.quasi_solid_threshold) {
        for(unsigned int v = 0; v<GeometryInfo<dim>::vertices_per_cell; ++v) {
          unsigned int vertex_index = cell->vertex_index(v);
          if(vertex_touched[vertex_index])
            continue;

          solid_cell_center_proc.push_back(cell->vertex(v));
          vertex_touched[vertex_index] = true;
        } // end of loop over vertex
      }

    }// end of loop over cells

    std::vector<std::vector<Point<dim>>> gather_solid_cell_center = Utilities::MPI::all_gather(mpi_communicator, solid_cell_center_proc);
    std::vector<Point<dim>> all_solid_cell_center;
    for(const auto& vec_centers : gather_solid_cell_center)
      all_solid_cell_center.insert(all_solid_cell_center.end(),
                                   vec_centers.begin(), vec_centers.end());

    for(const auto& pt : all_solid_cell_center)
      cgal_all_solid_points.push_back({pt[0], pt[1]});

    if(this_mpi_process==0){ // output for debug only.
      std::ostringstream filename, filename2;
      filename << _data.destination_path
               << _data.analysis_name
               << "_cgal_points.dat";
      std::ofstream output(filename.str().c_str());
      for (auto &val : cgal_all_solid_points)
        output << val << std::endl;
      output.close();

    } // end of debug block

  }

  template<int dim>
  std::vector<std::vector<Point<dim>>> SIMP_SurfaceReconstruction<dim>::_ConvertAlphaShapeToPolygons(Alpha_shape_2 &solid_alpha_shape){

    std::vector<std::list<std::pair<Point<dim>, Point<dim>>>> closed_surfaces;
    std::vector<std::vector<Point<dim>>> closed_polygons;
    PROJ_MPI_BARRIER


    std::vector<Point<dim>> vec_point_1, vec_point_2;
    for (Alpha_shape_edges_iterator it = solid_alpha_shape.alpha_shape_edges_begin();
         it != solid_alpha_shape.alpha_shape_edges_end(); ++it) {
      Segment_2 seg = solid_alpha_shape.segment(*it);
//      segments.push_back(seg);
      vec_point_1.push_back({seg[0][0], seg[0][1]});
      vec_point_2.push_back({seg[1][0], seg[1][1]});
    } // end of loop over alpha edges.

    unsigned int surface_counter = 0;
    while (vec_point_1.size() != 0 && vec_point_2.size() != 0) {
      closed_surfaces.push_back({std::make_pair(vec_point_1[0], vec_point_2[0])});
      vec_point_1.erase(vec_point_1.begin());
      vec_point_2.erase(vec_point_2.begin());
      auto iter = closed_surfaces[surface_counter].begin();
      while (iter != closed_surfaces[surface_counter].end()) {
        Point<dim> point_2 = iter->second;
        if (vec_point_1.size() == 0)
          break;

        bool point_set = false;
        for (unsigned int i = 0; i < vec_point_1.size(); ++i) {
          if (point_2 == vec_point_1[i]) {
            closed_surfaces[surface_counter].push_back(std::make_pair(vec_point_1[i], vec_point_2[i]));
            vec_point_1.erase(vec_point_1.begin() + i);
            vec_point_2.erase(vec_point_2.begin() + i);
            point_set = true;
            break;
          }
        } // loop over points in vec_point_1
        if (point_set)
          ++iter;
        else
          break;

      } // loop over quest to find the next point
      ++surface_counter;
    } // end of while loop

    // clean up: closed polygons with less than 8 nodes are removed.
    closed_surfaces.erase(std::remove_if(closed_surfaces.begin(),
                                         closed_surfaces.end(),
                                         []
                                             (typename decltype(closed_surfaces)::value_type &elem) {
                                           return elem.size() < 8;
                                         }
                          ),
                          closed_surfaces.end());

    closed_polygons.clear();
    for (auto &surf : closed_surfaces) {
      closed_polygons.push_back(std::vector<Point<dim>>());
      for(auto &it: surf)
        closed_polygons.rbegin()->push_back(it.first);
    } // end of loop over surface

    PROJ_MPI_BARRIER

    std::vector<std::vector<Point<dim>>> result_closed_polygons;
    for(auto &poly:closed_polygons){
      std::vector<std::vector<Point<dim>>> all_poly = Utilities::MPI::all_gather(mpi_communicator, poly);
      result_closed_polygons.push_back(all_poly[0]);
    }

    return result_closed_polygons;

  }

  template<int dim>
  std::vector<std::vector<Point<dim>>> SIMP_SurfaceReconstruction<dim>::_CoarsenShapeGetPolygons(){

    std::vector<Point<dim>> vec_point_1, vec_point_2;
    for(const auto& cell : _surface.active_cell_iterators()){
      vec_point_1.push_back(cell->vertex(0));
      vec_point_2.push_back(cell->vertex(1));
    }

    std::vector<std::list<std::pair<Point<dim>, Point<dim>>>> closed_surfaces;

    unsigned int surface_counter = 0;
    while (vec_point_1.size() != 0 && vec_point_2.size() != 0) {
      closed_surfaces.push_back({std::make_pair(vec_point_1[0], vec_point_2[0])});
      vec_point_1.erase(vec_point_1.begin());
      vec_point_2.erase(vec_point_2.begin());
      auto iter = closed_surfaces[surface_counter].begin();
      while(iter != closed_surfaces[surface_counter].end()){
        Point<dim> point_2 = iter->second;
        if(vec_point_1.size() == 0)
          break;

        bool point_set = false;
        for (unsigned int i = 0; i < vec_point_1.size(); ++i) {
          if (point_2 == vec_point_1[i]) {
            closed_surfaces[surface_counter].push_back(std::make_pair(vec_point_1[i], vec_point_2[i]));
            vec_point_1.erase(vec_point_1.begin() + i);
            vec_point_2.erase(vec_point_2.begin() + i);
            point_set = true;
            break;
          }
        } // loop over points in vec_point_1
        if(point_set)
          ++iter;
        else
          break;

      } // loop over quest to find the next point
      ++surface_counter;
    } // end of while loop

    // clean up: closed polygons with less than 8 nodes are removed.
    closed_surfaces.erase(std::remove_if(closed_surfaces.begin(),
                                         closed_surfaces.end(),
                                         []
                                             ( typename decltype(closed_surfaces)::value_type & elem)
                                         { return elem.size() < 8; }
                          ),
                          closed_surfaces.end());


    std::map<int, int> bid_counter;
    for (unsigned int i = 0; i < _data.boundary_ids.size(); ++i) {
      if (bid_counter.find(_data.boundary_ids[i]) == bid_counter.end())
        bid_counter.insert(std::pair<int, int>(_data.boundary_ids[i], dim));
      else
        bid_counter.find(_data.boundary_ids[i])->second -= 1;
    }

    std::vector<std::vector<Point<dim>>> closed_polygons; // this is where the new set of points will be
    double cos_treshold = std::cos(dealii::numbers::PI * 10.0 / 180.0);

    // loop over each surface, from each surface collect points that meet the criterion in the closed_polygons
    for (auto &surf : closed_surfaces) {

      // if the points are small then all the points are added to the vector.
      if (surf.size() < 16) {
        auto it = surf.begin();
        closed_polygons.push_back({it->first});
        ++it;
        while (it != surf.end()) {
          closed_polygons.rbegin()->push_back(it->first);
          ++it;
        }
        continue;
      }

      auto it1 = surf.begin(),
          it2 = surf.begin();
      closed_polygons.push_back({it1->first});
      ++it2;
      while (it2 != surf.end()) { // loop till all the points in the surface are considered.

        Point<dim> point1 = it1->first;
        Tensor<1, dim> vec1 = it1->first - it2->first;
        bool segment_not_modified = true;
        while (vec1.norm() < _data.surf_reconst_ele_length) {
          Tensor<1, dim> vec2 = it2->first - it2->second;
          vec1 /= vec1.norm();
          vec2 /= vec2.norm();
          double cos = std::abs(vec1 * vec2);
          unsigned int id_of_point1 = _mesh.GetBoundaryID(_data, bid_counter, it2->first );
          unsigned int id_of_point2 = _mesh.GetBoundaryID(_data, bid_counter, it2->second);
          if (cos > cos_treshold &&
              std::find(_data.non_design_id.begin(), _data.non_design_id.end(), id_of_point1) == _data.non_design_id.end() &&
              std::find(_data.non_design_id.begin(), _data.non_design_id.end(), id_of_point2) == _data.non_design_id.end()) {
            ++it1;
            ++it2;
            vec1 = point1 - it2->first;
            segment_not_modified = false;
          } else
            break;
        }
        if(segment_not_modified) {
          ++it1;
          ++it2;
        }
        closed_polygons.rbegin()->push_back(it1->first);
      }

    }

    return closed_polygons;

  }


  template<int dim>
  void SIMP_SurfaceReconstruction<dim>::_GenerateAlphaShape(){

    // Steps to generate Alpha shape:
    // 1. Get the solid cells.
    // 2. Call the CGAL Alpha_shape_2 function, the CGAL object will have the segement data.
    // 3. Then we convert CGAL data to vector of polygons, the polygons are nothing but vec of points.
    // 4. Using these vec of polygons generate shape mesh.
    // 5. Smooth jagged shape edges.

    _GetSolidCellsCenter();

    // ------------------------------------------------------------------------------------------

    Alpha_shape_2 solid_alpha_shape(cgal_all_solid_points.begin(), cgal_all_solid_points.end(),
                    FT(std::sqrt(_bvp._dof_handler.begin_active()->diameter()*_data.surf_reconst_alpha)),
                    Alpha_shape_2::REGULARIZED);

    PROJ_MPI_BARRIER
    std::vector<std::vector<Point<dim>>> closed_polygons = _ConvertAlphaShapeToPolygons(solid_alpha_shape);
    PROJ_MPI_BARRIER
    _mesh.MergePolygonToShapeMesh(closed_polygons, false);
    PROJ_MPI_BARRIER
    _Setup();
    PROJ_MPI_BARRIER


    Vector<double> average_vector = _regularization.GetNodalAveragingVector(_dof_handler_surface, _surface_constraints);
    PROJ_MPI_BARRIER

    std::vector<std::string> names(2, "avg_vector");
    std::vector<DataComponentInterpretation::DataComponentInterpretation>
        component_interpretation(2, DataComponentInterpretation::component_is_part_of_vector);
    _surface_output.template PushDataName<Vector<double>>(average_vector, names,
                                                          component_interpretation,
                                                          &_dof_handler_surface);
    _WriteSurfaceOutput(0);

    Vector<double> before_shape;
    average_vector *= 0.5;
    _mesh.MoveShape(_dof_handler_surface, average_vector, before_shape);
    PROJ_MPI_BARRIER
    _Setup();

    _WriteSurfaceOutput(1);

    PROJ_MPI_BARRIER

    std::vector<std::vector<Point<dim>>> coarse_closed_polygons = _CoarsenShapeGetPolygons();
    _mesh.MergePolygonToShapeMesh(coarse_closed_polygons, false);
    PROJ_MPI_BARRIER

    _Setup();

    _WriteSurfaceOutput(2);

    average_vector = _regularization.GetNodalAveragingVector(_dof_handler_surface, _surface_constraints);
    PROJ_MPI_BARRIER

    average_vector *= 0.5;
    _mesh.MoveShape(_dof_handler_surface, average_vector, before_shape);
    _mesh.SetShapeBoundaryId();
    PROJ_MPI_BARRIER
    _Setup();


    _WriteSurfaceOutput(3);
    PROJ_MPI_BARRIER

  }


  template<int dim>
  void SIMP_SurfaceReconstruction<dim>::Run(){
    TimerOutput::Scope t(compute_timer,
                         "SIMP_SurfaceReconstruction<dim>::Run");

    _GenerateAlphaShape();

    _mesh.mesh_tracking->RunTracking();

    _WriteSurfaceOutput(4);

  }


}// End of StructuralOptimization namespace


template
class StructuralOptimization::SIMP_SurfaceReconstruction<2>;

template
class StructuralOptimization::SIMP_SurfaceReconstruction<3>;
