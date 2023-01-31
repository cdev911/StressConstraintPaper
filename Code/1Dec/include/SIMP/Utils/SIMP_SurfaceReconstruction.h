#pragma once

// C++ headers
#include <iostream>
#include <memory> // smart pointers

// Deal.II headers

// Project headers
#include <Parameter.h>
#include <DataOutput.h>
#include <Mesh.h>
#include <BVP_.h>
#include <Regularization.h>

// CGAL headers
#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>
#include <CGAL/Alpha_shape_2.h>
#include <CGAL/Alpha_shape_vertex_base_2.h>
#include <CGAL/Alpha_shape_face_base_2.h>
#include <CGAL/Delaunay_triangulation_2.h>
#include <CGAL/assertions.h>
#include <CGAL/IO/io.h>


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
  class SIMP_SurfaceReconstruction {
  public:

    SIMP_SurfaceReconstruction(Parameter &par_, Mesh<dim> &mesh_, BVP_<dim> &bvp_);


    ~SIMP_SurfaceReconstruction();

    void Run();

    void SetPseudoDensity(std::map<CellId, double> &pseudo_densities);

    void _GenerateAlphaShape();

  protected:

    void _Setup();

    void _WriteSurfaceOutput(const unsigned int iter);

    void _GetSolidCellsCenter();

    std::vector<std::vector<Point<dim>>> _ConvertAlphaShapeToPolygons(Alpha_shape_2 &solid_alpha_shape);

    std::vector<std::vector<Point<dim>>> _CoarsenShapeGetPolygons();

    MPI_Comm &mpi_communicator;
    const unsigned int &this_mpi_process;
    ConditionalOStream &pcout;
    TimerOutput &compute_timer;

    Data &_data;
    Mesh<dim> &_mesh;
    BVP_<dim> &_bvp;
    Regularization<dim> _regularization;

    ShapeTriaType<dim> &_surface;
    DoFHandler<dim - 1, dim> _dof_handler_surface;
    FESystem<dim - 1, dim> _fe_surface;
    AffineConstraints<double> _surface_constraints;

    std::map<CellId, double> _pseudo_densities;
    std::vector<Point_2> cgal_all_solid_points;
    DataOutput<dim - 1, ShapeTriaType<dim>, DoFHandler<dim - 1, dim>> _surface_output;

  };

} // End of StructuralOptimization namespace
