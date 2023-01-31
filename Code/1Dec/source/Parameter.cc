// C++ headers

// Deal.II headers

// Project headers
#include <Parameter.h>

namespace StructuralOptimization {
  Parameter::Parameter(std::string parameter_file_)
      :
      mpi_communicator(MPI_COMM_WORLD),
      this_mpi_process(Utilities::MPI::this_mpi_process(mpi_communicator)),
      n_mpi_processes(Utilities::MPI::n_mpi_processes(mpi_communicator)),
      pcout(std::cout, this_mpi_process == 0),
      compute_timer(pcout, TimerOutput::summary, TimerOutput::wall_times),
      parameter_file(parameter_file_) {
  }

// destructor
  Parameter::~Parameter() {
  }

// DeclareParameters
  void Parameter::DeclareParameters() {

// general
    prm.declare_entry("Analysis name", "stop", Patterns::Anything(),
                      "Name of the analysis to prefix the output files.");
    prm.declare_entry("Destination path", "./results/", Patterns::DirectoryName(),
                      "Destination path to write the output files.");
    prm.declare_entry("dim", "2", Patterns::Integer(2, 3),
                      "Number of space dimensions.");
    prm.declare_entry("Problem Type", "std", Patterns::Anything(),
                      "std | edd | shape | simp | couple | sequel");
    prm.declare_entry("BVP Type", "elasticityLin", Patterns::Anything(),
                      "elasticityLin | elasticityNonLin | electroElasticityLin | normalModes |"
                      " bimporphPiezoStatic | bimporphPiezoNormalModes");
    prm.declare_entry("Mesh Output", "false", Patterns::Bool(),
                      "Do you want to output mesh?");
    prm.declare_entry("Verbose Output", "false", Patterns::Bool(),
                      "Do you want to string output?");

    // Base Geometry
    prm.enter_subsection("Base");
    {
      prm.declare_entry("Base Point1", "-1,-1,-1",
                        Patterns::List(Patterns::Double()),
                        "Point 1: x,y,(z) (hyper_rectangle)");
      prm.declare_entry("Base Point2", "1,1,1",
                        Patterns::List(Patterns::Double()),
                        "Point 2: x,y,(z) (hyper_rectangle)");
      prm.declare_entry("Base Subdivisions", "1,1,1",
                        Patterns::List(Patterns::Integer()),
                        "Subdivision in : x,y,(z) (hyper_rectangle)");
      prm.declare_entry("Base refinements", "1", Patterns::Integer(0, 10),
                        "Number of global refinements");
      prm.declare_entry("Anisotropic refinement", "false", Patterns::Bool(),
                        "Used for energy harvesters - no refinement in the thickness direction");
      prm.declare_entry("Extended refinement", "true", Patterns::Bool(),
                        "Refine boundary neighbours? true | false");
      prm.declare_entry("Refinement criterion", "fixed", Patterns::Anything(),
                        "fixed | narrow");
      prm.declare_entry("Desired narrow", "0.1", Patterns::Double(1e-3, 1),
                        "Narrow criterion: Desired narrow for mesh tracking.");
      prm.declare_entry("Tracking refinements", "3", Patterns::Integer(0, 10),
                        "Fixed criterion: Number of tracking refinements");
      prm.declare_entry("Local tracking refinements", "0", Patterns::Integer(0, 10),
                        "Fixed criterion: Number of local shape-based tracking refinements.");
      prm.declare_entry("Tracking precision", "2", Patterns::Integer(1, 4),
                        "Levels: [1,4]; 1 - use just vertices, 2:4 - additional test points");

    }
    prm.leave_subsection();

    // Domain Geometry
    prm.enter_subsection("Domain");
    {
      prm.declare_entry("Geometry name", "hyper_rectangle", Patterns::Anything(),
                        "abaqus | hyper_rectangle | graded_hyper_rectangle | hyper_cube_with_hole");

      prm.enter_subsection("Abaqus");
      {
        prm.declare_entry("Input file", "./abq.inp", Patterns::Anything(),
                          "path to abaqus input file");
        prm.declare_entry("Abaqus refinements", "0", Patterns::Integer(0, 10),
                          "Number of global refinements after importing the mesh");
      }
      prm.leave_subsection();

      prm.enter_subsection("Hyper Rectangle");
      {
        prm.declare_entry("Hyper Rectangle Point1", "-1,-1,-1",
                          Patterns::List(Patterns::Double()),
                          "Point 1: x,y,(z) (hyper_rectangle)");
        prm.declare_entry("Hyper Rectangle Point2", "1,1,1",
                          Patterns::List(Patterns::Double()),
                          "Point 2: x,y,(z) (hyper_rectangle)");

        prm.declare_entry("Hyper Rectangle Subdivisions", "1,1,1",
                          Patterns::List(Patterns::Integer()),
                          "Subdivision in : x,y,(z) (hyper_rectangle)");

        prm.declare_entry("Hyper Rectangle refinements", "1", Patterns::Integer(0, 10),
                          "Number of global refinements");
      }
      prm.leave_subsection(); // leaving the Hyper Rectangle subsection.

      prm.enter_subsection("Graded Hyper Rectangle");
      {
        prm.declare_entry("Graded Hyper Rectangle Point1", "-1,-1,-1",
                          Patterns::List(Patterns::Double()),
                          "Point 1: x,y,(z) (graded_hyper_rectangle)");
        prm.declare_entry("Graded Hyper Rectangle Point2", "1,1,1",
                          Patterns::List(Patterns::Double()),
                          "Point 2: x,y,(z) (graded_hyper_rectangle)");

        prm.declare_entry("Steps x", "0.5,0.5",
                          Patterns::List(Patterns::Double()),
                          "Steps in x (graded_hyper_rectangle)");
        prm.declare_entry("Steps y", "0.1,0.8,0.1",
                          Patterns::List(Patterns::Double()),
                          "Steps in y (graded_hyper_rectangle)");
        prm.declare_entry("Steps z", "0.5,0.5",
                          Patterns::List(Patterns::Double()),
                          "Steps in z (graded_hyper_rectangle)");

        prm.declare_entry("Graded Hyper Rectangle refinements", "1", Patterns::Integer(0, 10),
                          "Number of global refinements");
      }
      prm.leave_subsection(); // leaving the Graded Hyper Rectangle subsection.

      prm.enter_subsection("Hyper Cube With Hole");
      {
        prm.declare_entry("Hyper Cube With Hole Inner Radius", "0.25",
                          Patterns::Double(), "Inner radius of the cylindrical hole");
        prm.declare_entry("Hyper Cube With Hole Outer Radius", "0.5",
                          Patterns::Double(), "Outer dimension of the cube");
        prm.declare_entry("Hyper Cube With Hole L", "0.5",
                          Patterns::Double(), "3D: Extrusion depth");
        prm.declare_entry("Hyper Cube With Hole Repetitions", "1",
                          Patterns::Integer(), "3D: Subdivisions along extrusion direction");
        prm.declare_entry("Hyper Cube With Hole Rotate", "false", Patterns::Bool(),
                          "Do you want to rotate the geometry.");
        prm.declare_entry("Hyper Cube With Hole Rotation angle", "0.0", Patterns::Double(),
                          "Rotation angle in radians");
        prm.declare_entry("Hyper Cube With Hole Refinements", "1", Patterns::Integer(0, 10),
                          "Number of global refinements");
        prm.declare_entry("Hyper Cube With Hole Rotation axis", "0", Patterns::Integer(0, 2),
                          "Rotation axis.");
      }
      prm.leave_subsection(); // leaving the Hyper Cube With Hole subsection.

      prm.enter_subsection("Restart");
      {
        prm.declare_entry("Geo Input file", "./restart.geo", Patterns::Anything(),
                          "path to geo input file");
        prm.declare_entry("Restart from Geo", "false", Patterns::Bool(),
                          "Do you want to restart from geo?");
        prm.declare_entry("Refine after restart", "false", Patterns::Bool(),
            "Do you want to apply one refinement step to the shape?");
      }
      prm.leave_subsection(); // leaving the Restart section

      prm.enter_subsection("Boundary");
      {
        prm.declare_entry("Boundary IDs", "0,0", Patterns::List(Patterns::Integer(0, 50)),
                          "List of boundary IDs to assign to a boundary, if two boundaries satisfy the condition only the first shall survive");
        prm.declare_entry("Boundary comp", "0,1", Patterns::List(Patterns::Integer(0, 2)),
                          "List of boundary components to be considered while deciding the boundary ID");
        prm.declare_entry("Boundary coord", "0,0", Patterns::List(Patterns::Double()),
                          "List of coordinates of the boundary, each value correspond to the component prescribed above.");
        prm.declare_entry("Boundary tol", "1e-4,1e-4", Patterns::List(Patterns::Double()),
                          "List of tolerance for each value to satisfy");
      }
      prm.leave_subsection(); // leaving boundary subsection.

    }
    prm.leave_subsection(); // leaving the Domain subsection

    prm.enter_subsection("EDD BVP");
    {
      prm.declare_entry("Cut cell quadrature", "5", Patterns::Integer(5, 10),
                        "Number of quadrature points to consider for boundary cells");
      prm.declare_entry("Weak material contribution", "1e-4", Patterns::Double(),
                        "Penalty for boundary cells gauss points outside domain");
      prm.declare_entry("Dirchlet Penalty", "1e9", Patterns::Double(),
                        "Penalty parameter for weak enforcement of essential boundary conditions");
    }
    prm.leave_subsection();

    prm.enter_subsection("BVP");
    {
      prm.declare_entry("Polynomial degree", "1", Patterns::Integer(1, 3),
                        "Basis function polynomial degree");

      // dirichlet_bc
      prm.enter_subsection("Dirichlet BC");
      {
        prm.declare_entry("Dirichlet ID", "0", Patterns::List(Patterns::Integer(0, 50)),
                          "List of Dirichlet IDs");

        // in range of (0,3) considering potential
        prm.declare_entry("Dirichlet comp", "0", Patterns::List(Patterns::Integer(0, 3)),
                          "List of Dirichlet comp");

        prm.declare_entry("Dirichlet value", "0", Patterns::List(Patterns::Double()),
                          "List of Dirichlet value");
      }
      prm.leave_subsection(); // leaving Dirichlet BC subsection.

      // neumann_bc
      prm.enter_subsection("Neumann BC");
      {
        prm.declare_entry("Neumann ID", "1", Patterns::List(Patterns::Integer(0, 50)),
                          "List of Neumann IDs");

        prm.declare_entry("Neumann comp", "0", Patterns::List(Patterns::Integer(0, 3)),
                          "List of Dirichlet comp");

        prm.declare_entry("Neumann value", "0", Patterns::List(Patterns::Double()),
                          "List of Neumann value");
      }
      prm.leave_subsection(); // leaving Neumann BC subsection.

      // periodic bc
      prm.enter_subsection("Periodic BC");
      {
        prm.declare_entry("Periodic faces first", "50", Patterns::List(Patterns::Integer(0, 100)),
                          "List of first faces of periodic pairs");
        prm.declare_entry("Periodic faces second", "51", Patterns::List(Patterns::Integer(0, 100)),
                          "List of first faces of periodic pairs");
        prm.declare_entry("Periodic comp", "0", Patterns::List(Patterns::Integer(0, 3)),
                          "List of periodic comps");
      }
      prm.leave_subsection();

      // symmetry
      prm.enter_subsection("Symmetry");
      {
        prm.declare_entry("Symmetry ID", "999", Patterns::Integer(),
            "Boudary ID responsible for symmetry constraint");
      }
      prm.leave_subsection();

      // electrode constraint
      prm.enter_subsection("Electrode Constraint");
      {
        prm.declare_entry("Constraint ID", "", Patterns::List(Patterns::Integer(0, 50)),
                          "List of Neumann IDs");
      }
      prm.leave_subsection(); // leaving Electrode Constraint subsection.

      // Newton Raphson
      prm.enter_subsection("Newton Raphson");
      {
        prm.declare_entry("Max Newton Iteration", "1", Patterns::Integer(1, 999),
                          "Max Newton Raphson Iteraions.");
        prm.declare_entry("Tolerance Newton Raphson", "1e-6", Patterns::Double(),
                          "Tolerance for error in Newton Raphson method.");
        prm.declare_entry("Number of Load Steps", "1", Patterns::Integer(1, 999),
                          "Number of Load Steps.");
        prm.declare_entry("Output Newton Raphson", "false", Patterns::Bool(),
                          "Do you want to output each Newton Raphson iteration?");
      }
      prm.leave_subsection();

      // Energy Interpolation
      prm.enter_subsection("Energy Interpolation");
      {
        prm.declare_entry("Energy Interpolation", "false", Patterns::Bool(),
                          "Use energy interpolation for topology optimization of a nonlinear system?");
        prm.declare_entry("Heaviside Type", "1", Patterns::Integer(1,3),
                                "Smoothed Heaviside projection type: 1,2 or 3");
        prm.declare_entry("Heaviside Beta", "500", Patterns::Double(1, 10000),
                                "Parameter controling the sharpness of heaviside projection: def = 500");
        prm.declare_entry("Heaviside Threshold", "0.01", Patterns::Double(0.0001,1.0),
                                "Threshold for the heaviside projection: def = 0.01");
      }
      prm.leave_subsection();
      // Elasto Plastic
      prm.enter_subsection("Elasto Plastic");
      {
        prm.declare_entry("Number of time steps", "1", Patterns::Integer(1, 999),
                          "Number of time steps.");
      }
      prm.leave_subsection();

    }
    prm.leave_subsection(); // leaving BVP subsection.

    // Material
    prm.enter_subsection("Material");
    {
      prm.declare_entry("Material Law", "StVenant",
                        Patterns::Anything(), "Name of Material law: StVenant, NeoHooke, orthotropic");
      // Elastic isotropic
      prm.enter_subsection("Elastic isotropic");
      {
        prm.declare_entry("lambda", "115",
                          Patterns::Double(), "Lamé's first parameter");
        prm.declare_entry("mu", "77",
                          Patterns::Double(), "Lamé's second parameter, shear modulus sometimes denoted as G");
        prm.declare_entry("density", "7.8e-6", Patterns::Double(), "Density");
      }
      prm.leave_subsection();


      prm.enter_subsection("Elastic orthotropic");
      {
        prm.declare_entry("Fiber axis", "0",
                          Patterns::Integer(0, 2),
                          "Max number of iteration, actual max iter = no_of_rows * max_iter");
        prm.declare_entry("Youngs moduluii", "0", Patterns::List(Patterns::Double()),
                          "List of youngs moduls, first value is fiber dir, 2nd value is transperse diretion");
        prm.declare_entry("Poission ratios", "0", Patterns::List(Patterns::Double(-1.,1.)),
                          "List of Poission ratios, first value is fiber dir, 2nd value is transperse diretion");
        prm.declare_entry("Shear Modulus", "0", Patterns::List(Patterns::Double()),
                          "List of Shear Modulus, first value is fiber dir, 2nd value is transperse diretion");
      }
      prm.leave_subsection();

      // Two Material Elastic isotropic
      prm.enter_subsection("Two Material Elastic isotropic");
      {
        prm.declare_entry("lambda 1", "115",
                          Patterns::Double(), "Lamé's first parameter");
        prm.declare_entry("mu 1", "77",
                          Patterns::Double(), "Lamé's second parameter, shear modulus sometimes denoted as G");
        prm.declare_entry("density 1", "7.8e-6", Patterns::Double(), "Density");
        prm.declare_entry("lambda 2", "5.769e-4 ",
                          Patterns::Double(), "Lamé's first parameter");
        prm.declare_entry("mu 2", "3.846e-4",
                          Patterns::Double(), "Lamé's second parameter, shear modulus sometimes denoted as G");
        prm.declare_entry("density 2", "7.8e-9", Patterns::Double(), "Density");
      }
      prm.leave_subsection();

      prm.enter_subsection("Two Material Elastic orthotropic");
      {
        prm.declare_entry("Fiber axis 1", "0",
                          Patterns::Integer(0, 2),
                          "Max number of iteration, actual max iter = no_of_rows * max_iter");
        prm.declare_entry("Youngs moduluii 1", "0", Patterns::List(Patterns::Double()),
                          "List of youngs moduls, first value is fiber dir, 2nd value is transperse diretion");
        prm.declare_entry("Poission ratios 1", "0", Patterns::List(Patterns::Double(-1.,1.)),
                          "List of Poission ratios, first value is fiber dir, 2nd value is transperse diretion");
        prm.declare_entry("Shear Modulus 1", "0", Patterns::List(Patterns::Double()),
                          "List of Shear Modulus, first value is fiber dir, 2nd value is transperse diretion");

        prm.declare_entry("Fiber axis 2", "0",
                          Patterns::Integer(0, 2),
                          "Max number of iteration, actual max iter = no_of_rows * max_iter");
        prm.declare_entry("Youngs moduluii 2", "0", Patterns::List(Patterns::Double()),
                          "List of youngs moduls, first value is fiber dir, 2nd value is transperse diretion");
        prm.declare_entry("Poission ratios 2", "0", Patterns::List(Patterns::Double(-1.,1.)),
                          "List of Poission ratios, first value is fiber dir, 2nd value is transperse diretion");
        prm.declare_entry("Shear Modulus 2", "0", Patterns::List(Patterns::Double()),
                          "List of Shear Modulus, first value is fiber dir, 2nd value is transperse diretion");

      }
      prm.leave_subsection();

      prm.enter_subsection("Elasto plastic");
      {
        prm.declare_entry("lambda", "115",
                          Patterns::Double(), "Lamé's first parameter");
        prm.declare_entry("mu", "77",
                          Patterns::Double(), "Lamé's second parameter, shear modulus sometimes denoted as G");
        prm.declare_entry("Isotropic hardening K", "7.8e-6", Patterns::Double(), "Isotropic hardening K");
        prm.declare_entry("Yield Stress", "7.8e-6", Patterns::Double(), "Yield stress");

      }
      prm.leave_subsection();


      // Piezoelectric
      prm.enter_subsection("Piezoelectric");
      {
        prm.declare_entry("Format", "strain-charge", Patterns::Anything(), "strain-charge | stress-charge");
        prm.declare_entry("Preferred direction", "z", Patterns::Anything(), "x | y | z");
        prm.declare_entry("density", "7.5e-6", Patterns::Double(), "Density");
        prm.declare_entry("elast_11", "16.5e-3", Patterns::Double(), "strain-charge: Compliance s_11 [m^2/N] | stress-charge: Stiffness c_11 [N/m^2]");
        prm.declare_entry("elast_33", "20.7e-3", Patterns::Double(), "strain-charge: Compliance s_33 [m^2/N] | stress-charge: Stiffness c_33 [N/m^2]");
        prm.declare_entry("elast_12", "-4.78e-3", Patterns::Double(), "strain-charge: Compliance s_12 [m^2/N] | stress-charge: Stiffness c_12 [N/m^2]");
        prm.declare_entry("elast_13", "-8.45e-3", Patterns::Double(), "strain-charge: Compliance s_13 [m^2/N] | stress-charge: Stiffness c_13 [N/m^2]");
        prm.declare_entry("elast_44", "43.5e-3", Patterns::Double(), "strain-charge: Compliance s_44 [m^2/N] | stress-charge: Stiffness c_44 [N/m^2]");
        prm.declare_entry("elast_66", "43.5e-3", Patterns::Double(), "strain-charge: Compliance s_66 [m^2/N] | stress-charge: Stiffness c_66 [N/m^2]");
        prm.declare_entry("perm_11", "27713e-9", Patterns::Double(),
                          "Absolute permittivity -> strain-charge: eps_t_11 [F/m] | stress-charge: eps_s_11 [F/m]");
        prm.declare_entry("perm_33", "30103e-9", Patterns::Double(),
                          "Absolute permittivity -> strain-charge: eps_t_33 [F/m] | stress-charge: eps_s_33 [F/m]");
        prm.declare_entry("piezo_15", "741e-6", Patterns::Double(), "Piezoelectric coeff. -> strain-charge: d_15 [C/N] | stress-charge: e_15 [C/m^2]");
        prm.declare_entry("piezo_31", "-274e-6", Patterns::Double(), "Piezoelectric coeff. -> strain-charge: d_31 [C/N] | stress-charge: e_31 [C/m^2]");
        prm.declare_entry("piezo_33", "593e-6", Patterns::Double(), "Piezoelectric coeff. -> strain-charge: d_33 [C/N] | stress-charge: e_33 [C/m^2]");
      }
      prm.leave_subsection();
    }
    prm.leave_subsection(); // leaving material section

    // Solver
    prm.enter_subsection("Solver");
    {
      prm.declare_entry("Solver name", "CG",
                        Patterns::Anything(), "Name of solver: CG, Direct, Amesos_Mumps, Amesos_Umfpack");
      prm.declare_entry("Postprocessor Solver name", "Amesos_Umfpack",
                        Patterns::Anything(), "Name of direct solver(use only direct sovler): Direct, Amesos_Mumps, Amesos_Umfpack");
      prm.declare_entry("Max iterations", "100",
                        Patterns::Integer(1, 9999),
                        "Max number of iteration, actual max iter = no_of_rows * max_iter");
      prm.declare_entry("Solver Tolerance", "1e-9",
                        Patterns::Double(1e-15, 1e15),
                        "Tolerance for iterative solver: actual_tol = _system_rhs.l2_norm() * solver_tol");
    }
    prm.leave_subsection(); // Leaving solver section.

    // Bimorph Piezo
    prm.enter_subsection("Bimorph Piezo");
    {
      prm.declare_entry("Patch normal", "y",
                        Patterns::Anything(), "Location of piezo patches is determined by their normal: x | y | z");
      prm.declare_entry("Patch thickness", "0.1",
                        Patterns::Double(), "Thickness of piezo patches");
      prm.declare_entry("Patch one position", "0.25",
                        Patterns::Double(), "Position of the first piezo patch");
      prm.declare_entry("Patch two position", "-0.25",
                        Patterns::Double(), "Position of the second piezo patch");
      prm.declare_entry("Number of thickness elements", "1",
          Patterns::Integer(1,10), "Initial number of elements along piezo patch thickness");
      prm.declare_entry("Proof mass", "false",
                        Patterns::Bool(), "Is proof mass attached?");
      prm.declare_entry("Proof mass density", "7.8e-5",
                        Patterns::Double(), "Density of the proof mass");
      prm.declare_entry("Proof mass dimensions", "1.0,1.2,-0.1,0.1",
                        Patterns::List(Patterns::Double()),
                        "3D: X,Y dimensions, 2D: X dimensions in a format: x_begin, x_end, y_begin, y_end");
    }
    prm.leave_subsection(); // Leaving solver section.

    // Normal Modes
    prm.enter_subsection("Normal Modes");
    {
      prm.declare_entry("Number of modes", "1",
                        Patterns::Integer(1, 100),
                        "Number of modes to be extracted");
      prm.declare_entry("Eigenvalue problem solver", "KrylovSchur",
                        Patterns::Anything(), "KrylovSchur | Lanczos | GeneralizedDavidson"
                                              " | JacobiDavidson");
      prm.declare_entry("EPS iter limit", "100",
                        Patterns::Integer(1, 1000),
                        "Iteration limit for eigenvalue problem solver [1,1000]: default = 0");
      prm.declare_entry("EPS tolerance", "1e-10", Patterns::Double(),
                        "Convergence tolerance for eigenvalue problem solver: default = 1e-10");
      prm.declare_entry("Initial Space", "false", Patterns::Bool(),
                        "Set initial guess for the eigenvectors? default = false");

      // Spectral Transformation
      prm.enter_subsection("Spectral Transformation");
      {
        prm.declare_entry("Spectral Transformation", "sinvert", Patterns::Anything(),
                          "Type of spectral transformation (SLEPc manual p.40): none | sinvert | shift | cayley | precond | shell | filter");
        prm.declare_entry("Shift parameter", "0", Patterns::Anything(),
                          "Shift parameter for transformations including shifting: 0 = SLEPc default");
        prm.declare_entry("Preconditioner", "jacobi",
                          Patterns::Anything(), "Preconditioner for Linear Solver (PETSc manual p.80): "
                                                "jacobi | bjacobi ...");
        prm.declare_entry("KSP type", "cg",
                          Patterns::Anything(),
                          "KSP linear solver type (PETSc manual p.77): cg | preonly | gmres ....");
        prm.declare_entry("KSP max iterations", "10000",
                          Patterns::Anything(),
                          "Iteration limit for the linear solver: default = 10000");
        prm.declare_entry("KSP tolerance", "1e-15", Patterns::Anything(),
                          "Convergence tolerance for the linear solver: default = 1e-15");
      }
      prm.leave_subsection(); // Leaving spectral transformation
    }
    prm.leave_subsection(); // Leaving normal modes.

    // Optimization
    prm.enter_subsection("Optimization");
    {
      prm.declare_entry("Optimizer type", "AlMoM", Patterns::Anything(),
                        "AlMoM | OCM");
      prm.declare_entry("Write refined geo", "false", Patterns::Bool(),
                        "Write refined geo file? default = false");
      prm.declare_entry("Output BVP", "false", Patterns::Bool(),
                        "Do you want to output BVP during optimization.");

      prm.enter_subsection("Restart sequel optimization");
      {
        prm.declare_entry("Restart file", "restart.data", Patterns::Anything(),
                          "What is the restart filename?");
        prm.declare_entry("Restart sequel", "false", Patterns::Bool(),
                          "Do you want to restart the sequel optimization? default = false");
      }
      prm.leave_subsection();

      prm.enter_subsection("AlMoM");
      {
        prm.declare_entry("Max total iterations", "500", Patterns::Integer(1, 2000),
                          "Maximum allowed number of total iterations [1, 2000]");
        prm.declare_entry("Max number of lagrange multiplier updates", "20", Patterns::Integer(1, 100),
                          "Number of times lagrange multiplier should be updated [1, 50]");
        prm.declare_entry("Max number of AL subproblem iterations", "50", Patterns::Integer(1, 500),
                          "Maximum number of augmented lagrange subproblem iterations");
        prm.declare_entry("Lagrange multiplier initial value", "0.0", Patterns::List(Patterns::Double(0, 1e20)),
                          "Initial value of Lagrange multiplier corresponding to inequality constraint");
        prm.declare_entry("Augmented lagrange penalty", "0.0", Patterns::Double(0, 1e20),
                          "Initial value of penalty in augmented lagrange function.");
        prm.declare_entry("Min Augmented lagrange penalty", "0.0", Patterns::Double(0, 1e20),
                          "Min value of penalty in augmented lagrange function.");
        prm.declare_entry("Step length contraction factor", "0.5", Patterns::Double(0.1, 1),
                          "Contraction factor for step length in backtracking algorithm.");
        prm.declare_entry("Armijo line search mu", "1e-4", Patterns::Double(0, 1),
                          "Armijo step length factor in backtracking algorithm.");
        prm.declare_entry("Max number of contraction", "1", Patterns::Integer(1, 20),
                          "Max number of backtracking contractions");
        prm.declare_entry("AL subproblem convergence tolerance", "5e-3", Patterns::Double(1e-6, 1e-1),
                          "Convergence tolerance of an augmented lagrange subproblem (stopping criterion)");
        prm.declare_entry("Constraint violation tolerance", "1e-5", Patterns::Double(1e-6, 1e-2),
                          "Constraint violation tolerance (stopping criterion)");
        prm.declare_entry("Design change tolerance", "1e-2", Patterns::Double(1e-6, 1e-1),
                          "Design change tolerance (stopping criterion)");
      }
      prm.leave_subsection();

      prm.enter_subsection("OCM");
      {
        prm.declare_entry("Max iterations", "20", Patterns::Integer(1, 1000),
                          "Max number of ocm iterations [1, 50]");
        prm.declare_entry("Design change tolerance", "0.01", Patterns::Double(1e-8, 1),
                          "Design change tolerance.");
        prm.declare_entry("Lagrange lower bound", "0.0", Patterns::Double(0,1e20),
                          "Guess for lagrange lower bound used in line search.");
        prm.declare_entry("Lagrange upper bound", "0.0", Patterns::Double(0,1e20),
                          "Guess for lagrange upper bound used in line search.");
        prm.declare_entry("Line search tolerance", "1e-4", Patterns::Double(1e-10,1),
                          "Line search tolerance.");
        prm.declare_entry("Line search damping factor", "0.5", Patterns::Double(1e-10,1),
                          "Line search damping factor.");
        prm.declare_entry("Terminate based on gery threshold", "true", Patterns::Bool(),
                          "Should optimizer terminate based on grey level?");
        prm.declare_entry("Grey cells threshold to stop optimizer", "1.0e-3", Patterns::Double(1.0e-20,1.0),
                          "At what %of grey cells do you want to stop the optimizer.");
      }
      prm.leave_subsection();

      prm.enter_subsection("Bubble");
      {
        prm.declare_entry("Bubble responses", "compliance", Patterns::Anything(),
                          "Response type to determine topological patch: compliance_analytical | compliance_simp ...");
        prm.declare_entry("Bubble patch radius", "0.1", Patterns::Double(1e-4, 999),
                          "Radius of topological patch [1e-4, 999]");
        prm.declare_entry("Mirror patch", "false", Patterns::Bool(),
                          "Do you want to mirror the topological patch? ");
        prm.declare_entry("Mirror axis", "0", Patterns::Integer(0, 2),
                          "Along which axis do you want to mirror?");
        prm.declare_entry("Mirror center coord", "0.0", Patterns::Double(-1e20,1e20),
                          "What is the center of the mirror along which axis do you want to mirror?");
        prm.declare_entry("Abaqus mesh seed", "1", Patterns::Integer(1, 10),
                          "Seed for the abaqus mesh.");
        prm.declare_entry("Fraction of cells to remove", "0.01", Patterns::Double(0.0,1.0),
                          "What fraction of inside cells do you want to remove?");
      }
      prm.leave_subsection();

      prm.enter_subsection("Density-based optimization");
      {
        prm.declare_entry("Initial density step length", "0.1", Patterns::Double(1e-10, 0.5),
                          "Initial density step length for line search.");
        prm.declare_entry("Initial density", "1.0", Patterns::Double(0.001,1.0),
            "Initial value of design variables");
        prm.declare_entry("Initial filter radius", "1.0", Patterns::Double(0.0,1e6),
                          "Starting value of the filter radius, should not be smaller than the target radius");
        prm.declare_entry("Initial penalty", "3.0", Patterns::Double(1.0,100.0),
                          "Initial penalization factor for intermediate densities");
        prm.declare_entry("Initial fraction", "3.0", Patterns::Double(1.0,5.0),
                          "Initial penalization factor for intermediate densities");
        prm.declare_entry("Minimum density", "1.0e-3", Patterns::Double(0.0,1.0),
                          "Minimum density value.");
        prm.declare_entry("Quasi void threshold", "0.01", Patterns::Double(1.0e-20,1.0),
                          "Void threshold value for heuristics.");
        prm.declare_entry("Quasi solid threshold", "0.99", Patterns::Double(1.0e-20,1.0),
                          "Solid threshold value for heuristics.");
        prm.declare_entry("Grey cells threshold", "1.0e-3", Patterns::Double(1.0e-20,1.0),
                          "At what %of grey cells do you want to check for clusters.");
        prm.declare_entry("Hole area threshold", "1.0e-3", Patterns::Double(1.0e-20,1.0e20),
                          "At what area of cluster should it be considered as a hole.");
        prm.declare_entry("Open void elimination factor", "0.2", Patterns::Double(0.1,0.5),
                          "Scaling factor for shape moving step, which projects the shape onto solid feature. [0.1, 0.5]");
        prm.declare_entry("Reconstruct surface after optimization", "false", Patterns::Bool(),
                          "Do you want to reconstruct surface after optimization? ");
        prm.declare_entry("Surface Reconstruction element length", "0.01", Patterns::Double(),
                          "What is the desired element length of the sruface? ");
        prm.declare_entry("Surface Reconstruction alpha multiplier", "0.01", Patterns::Double(),
                          "Alpha parameter for alpha shape generation, this parameter is multiplied with base cell dia to get the actual alpha. ");
        prm.declare_entry("Smooth radius stress", "0.01", Patterns::Double(),
                          "Smooth radius stress.");
        prm.declare_entry("Response IDs to ignore in SIMP", "", Patterns::List(Patterns::Integer(0, 10)),
                          "What are the responses to be ignored in SIMP? ");
        prm.declare_entry("Non design boundary id for SIMP", "", Patterns::List(Patterns::Integer(0, 100)),
                          "Design ids to ignore in SIMP, remember the cell corresponding to this id will be ignored? ");

      }
      prm.leave_subsection();

      prm.enter_subsection("Responses");
      {

        prm.declare_entry("Responses", "compliance", Patterns::List(Patterns::Anything()),
                          "compliance | volume | complianceNM | eigenvalue | energyConversion | eeDisplacement | eeFIDisplacement | Displacement | FIDisplacement | VMStress ...");
        //prm.declare_entry("Objective ID", "0", Patterns::Integer(0, 10),
        //"Which response is the objective?");
        prm.declare_entry("Objectives IDs", "", Patterns::List(Patterns::Integer(0, 1)),
                          "Which responses are the objectives?");
        prm.declare_entry("Objectives weights", "", Patterns::List(Patterns::Double(0, 10)),
                          "Weights of the objectives");

        prm.declare_entry("Constraints IDs", "1", Patterns::List(Patterns::Integer(0, 10)),
                          "Which responses are the constraints?");

        prm.declare_entry("UB Constraints IDs", "", Patterns::List(Patterns::Integer(0, 10)),
                          "Which responses are the constraints?");
        prm.declare_entry("LB Constraints IDs", "", Patterns::List(Patterns::Integer(0, 10)),
                          "Which responses are the constraints?");
        prm.declare_entry("EQ Constraints IDs", "", Patterns::List(Patterns::Integer(0, 10)),
                          "Which responses are the constraints?");

        prm.declare_entry("Constraints LB", "", Patterns::List(Patterns::Double(-1e20, 1e20)),
                          "Lower bounds for each constraint. Unbounded: -1e20");
        prm.declare_entry("Constraints UB", "", Patterns::List(Patterns::Double(-1e20, 1e20)),
                          "Upper bounds for each constraint. Unbounded: 1e20");
        prm.declare_entry("Constraints EQ", "", Patterns::List(Patterns::Double(-1e20, 1e20)),
                          "RHS of equality constraint.");

        prm.declare_entry("Gradient normalization", "magnitude", Patterns::Anything(),
                          "l2_norm | magnitude");

        prm.enter_subsection("Eigenvalue options");
        {
          prm.declare_entry("Eigenvalue response type", "plain", Patterns::Anything(),
                            "plain | target");
          prm.declare_entry("Target eigenvalue", "1e4", Patterns::Double(0, 1e20),
                            "Target eigenvalue (Hz^2)");
        }
        prm.leave_subsection();

        prm.enter_subsection("Compliant Mechanism options");
        {
          prm.declare_entry("Compliant Mechanism input port IDs", "", Patterns::List(Patterns::Integer(0, 99)),
                            "Boundary IDs of the input port of compliant mechanism.");
          prm.declare_entry("Compliant Mechanism input port components", "", Patterns::List(Patterns::Integer(0, 2)),
                            "Components of the input port of compliant mechanism.");
          prm.declare_entry("Compliant Mechanism input spring stiffness", "", Patterns::List(Patterns::Double(0, 1e20)),
                            "What is the spring stiffness of at the input port");
          prm.declare_entry("Compliant Mechanism output port IDs", "", Patterns::List(Patterns::Integer(0, 99)),
                            "Boundary IDs of the output port of compliant mechanism.");
          prm.declare_entry("Compliant Mechanism output port components", "", Patterns::List(Patterns::Integer(0, 2)),
                            "Components of the output port of compliant mechanism.");
          prm.declare_entry("Compliant Mechanism output port dummy force", "", Patterns::List(Patterns::Double()),
                            "Dummy force at the output port of compliant mechanism.");
          prm.declare_entry("Compliant Mechanism output spring stiffness", "", Patterns::List(Patterns::Double(0, 1e20)),
                            "What is the spring stiffness of at the output port");
        }
        prm.leave_subsection();

        prm.enter_subsection("Von-Mises options");
        {
          prm.declare_entry("Allowable Von-Mises", "1e4", Patterns::Double(1e-20, 1e20),
                            "Allowable Von-Mises Stress");
          prm.declare_entry("P-Norm Von-Mises value of P", "3", Patterns::Double(1, 1e20),
                            "Value of P in P-norm");
          prm.declare_entry("P-norm type", "mean", Patterns::Anything(),
                            "Type of P norm: mean | norm ");
          prm.declare_entry("Von-Mises penalty", "0.5", Patterns::Double(0, 1e20),
                            "Penalization factor for Von-Mises stress.");
          prm.declare_entry("Stress Constraint Type", "local", Patterns::Anything(),
                            "Type of stress constraint: local | global ");
        }
        prm.leave_subsection();

        prm.enter_subsection("Two Material");
        {
          prm.declare_entry("Two material optimization", "false", Patterns::Bool(),
                            "Do you want to do two material optimization?: true or false");
          prm.declare_entry("With void", "false", Patterns::Bool(),
                            "Do you want void in material distribution?: true or false");
          prm.declare_entry("Penalization type", "power", Patterns::Anything(),
                            "Penalization type for density?: power or hyperbolic");
          prm.declare_entry("Initial material fraction", "0", Patterns::Double(0.0, 1.0),
                            "Initial fraction of 2nd material");
          prm.declare_entry("Initial penalty for material fraction", "3.0", Patterns::Double(1.0, 10.0),
                            "Initial penalty for material fraction fraction of 2nd material");
        }
        prm.leave_subsection();

      }
      prm.leave_subsection();


      prm.enter_subsection("Node-based optimization");
      {
        prm.declare_entry("Initial shape step length", "0.1", Patterns::Double(1e-10, 10.0),
                          "Initial shape step length for line search.");
        prm.declare_entry("Number of shape refinements", "0", Patterns::Integer(0, 5),
                          "Number of repeated shape optimization runs with refined shape [0, 5]");
        prm.declare_entry("Adaptive shape refinement", "true", Patterns::Bool(),
                          "Apply adaptive shape refinement?");
        prm.declare_entry("Response IDs to ignore in shape", "", Patterns::List(Patterns::Integer(0, 10)),
                          "What are the responses to be ignored in shape optimization? ");

        prm.enter_subsection("Adaptive shape refinement options");
        {
          prm.declare_entry("Size threshold", "1.5", Patterns::Double(1.0, 10.0),
                            "Expressed as a multiplication of average element size of the initial design. [1.0, 10.0]");
          prm.declare_entry("Curvature threshold", "0.9", Patterns::Double(0.5, 1.0),
                            "Expressed as a cosinus of normal vectors between two adjacent shape cells. [0.5, 1.0]");
          prm.declare_entry("Minimum size ratio", "0.25", Patterns::Double(0.01, 1.0),
                            "Minimum allowable size of a shape element: minimum size ratio x avg element size");
        }
        prm.leave_subsection();

        prm.declare_entry("Non-design ID", "0", Patterns::List(Patterns::Integer(0, 50)),
                          "List of non-design IDs");
        prm.declare_entry("Non-design comp", "0", Patterns::List(Patterns::Integer(0, 3)),
                          "List of non-design comp");
        prm.declare_entry("Bounding box X values", "-1,1", Patterns::List(Patterns::Double(-1e3, 1e3)),
                          "Bounding values for X {low, upp}");
        prm.declare_entry("Bounding box Y values", "-1,1", Patterns::List(Patterns::Double(-1e3, 1e3)),
                          "Bounding values for Y {low, upp}");
        prm.declare_entry("Bounding box Z values", "-1,1", Patterns::List(Patterns::Double(-1e3, 1e3)),
                          "Bounding values for Z {low, upp}");
        prm.declare_entry("Sensitivity projection", "none", Patterns::Anything(),
                          "none | x | y | z");

        prm.enter_subsection("Regularization Options");
        {
          prm.declare_entry("Sensitivity Weighting", "true", Patterns::Bool(),
                            "Apply sensitivity weighting?: true or false");
          prm.declare_entry("Sensitivity Weighting Type", "field", Patterns::Anything(),
                            "field | component");
          prm.declare_entry("Dual Descent Smoothing", "true", Patterns::Bool(),
                            "Apply dual descent smoothing?: true or false");
          prm.declare_entry("Sufficient Decrease Coefficient", "0.85", Patterns::Double(0.0, 1.0),
                            "Sufficient decrease coefficient for dual descent smoothing: [0.0, 1.0]");

          prm.enter_subsection("Traction Method");
          {
            prm.declare_entry("Traction Method", "true", Patterns::Bool(),
                              "Apply regularization using traction method?: true or false");
            prm.declare_entry("Normal spring constant", "1", Patterns::Double(),
                              "Normal spring constant (stiffness)");
            prm.declare_entry("Tangent spring constant", "1", Patterns::Double(),
                              "Tangent spring constant (stiffness)");
            prm.declare_entry("Normal smoothing constant", "0.01", Patterns::Double(),
                              "Normal smoothing constant");
            prm.declare_entry("Tangent smoothing constant", "0.01", Patterns::Double(),
                              "Tangent smoothing constant");
            prm.declare_entry("Penalty constant", "1e9", Patterns::Double(),
                              "Penalty constant (geometrical constraints)");
          }
          prm.leave_subsection();
        }
        prm.leave_subsection();
      }
      prm.leave_subsection();

    }
    prm.leave_subsection(); // Leaving optimization section

  } // End of DeclareParameters function

  void Parameter::ParseParameters() {

    prm.parse_input(parameter_file);
    std::string arg;

    data.analysis_name = prm.get("Analysis name");
    data.destination_path = prm.get("Destination path");
    data.dim = prm.get_integer("dim");

    data.problem_type = prm.get("Problem Type");
    data.bvp_type = prm.get("BVP Type");

    data.output_mesh = prm.get_bool("Mesh Output");
    data.verbose = prm.get_bool("Verbose Output");

    prm.enter_subsection("Base");
    {
      arg = prm.get("Base Point1");
      string_to_vector_of_double(arg, data.base_point1);
      arg = prm.get("Base Point2");
      string_to_vector_of_double(arg, data.base_point2);
      arg = prm.get("Base Subdivisions");
      string_to_vector_of_int(arg, data.base_subdivision);
      data.base_refinements = prm.get_integer("Base refinements");
      data.anisotropic_refinement = prm.get_bool("Anisotropic refinement");
      data.extended_refinement = prm.get_bool("Extended refinement");
      data.refinement_criterion = prm.get("Refinement criterion");
      data.narrow = prm.get_double("Desired narrow");
      data.tracking_refinements = prm.get_integer("Tracking refinements");
      data.local_tracking_refinements = prm.get_integer("Local tracking refinements");
      data.tracking_precision = prm.get_integer("Tracking precision");
    }
    prm.leave_subsection();

    prm.enter_subsection("Domain");
    {
      data.geometry_name = prm.get("Geometry name");

      prm.enter_subsection("Abaqus");
      {
        data.abaqus_input = prm.get("Input file");
        data.abaqus_refinements = prm.get_integer("Abaqus refinements");
      }
      prm.leave_subsection();

      prm.enter_subsection("Hyper Rectangle");
      {
        arg = prm.get("Hyper Rectangle Point1");
        string_to_vector_of_double(arg, data.hyper_rectangle_point1);

        arg = prm.get("Hyper Rectangle Point2");
        string_to_vector_of_double(arg, data.hyper_rectangle_point2);

        arg = prm.get("Hyper Rectangle Subdivisions");
        string_to_vector_of_int(arg, data.hyper_rectangle_subdivision);

        data.hyper_rectangle_refinements = prm.get_integer("Hyper Rectangle refinements");
      }
      prm.leave_subsection();

      prm.enter_subsection("Graded Hyper Rectangle");
      {
        arg = prm.get("Graded Hyper Rectangle Point1");
        string_to_vector_of_double(arg, data.graded_hyper_rectangle_point1);
        arg = prm.get("Graded Hyper Rectangle Point2");
        string_to_vector_of_double(arg, data.graded_hyper_rectangle_point2);

        arg = prm.get("Steps x");
        string_to_vector_of_double(arg, data.steps_x);
        arg = prm.get("Steps y");
        string_to_vector_of_double(arg, data.steps_y);
        arg = prm.get("Steps z");
        string_to_vector_of_double(arg, data.steps_z);

        data.graded_hyper_rectangle_refinements = prm.get_integer("Graded Hyper Rectangle refinements");
      }
      prm.leave_subsection();

      prm.enter_subsection("Hyper Cube With Hole");
      {
        data.hyper_cube_with_hole_inner_radius = prm.get_double("Hyper Cube With Hole Inner Radius");
        data.hyper_cube_with_hole_outer_radius = prm.get_double("Hyper Cube With Hole Outer Radius");
        data.hyper_cube_with_hole_L = prm.get_double("Hyper Cube With Hole L");
        data.hyper_cube_with_hole_repetitions = prm.get_integer("Hyper Cube With Hole Repetitions");
        data.hyper_cube_with_hole_refinements = prm.get_integer("Hyper Cube With Hole Refinements");
        data.hyper_cube_with_hole_rotate = prm.get_bool("Hyper Cube With Hole Rotate");
        data.hyper_cube_with_hole_rotation_angle = prm.get_double("Hyper Cube With Hole Rotation angle");
        data.hyper_cube_with_hole_rotation_axis = prm.get_integer("Hyper Cube With Hole Rotation axis");

      }
      prm.leave_subsection();

      prm.enter_subsection("Restart");
      {
        data.geo_input = prm.get("Geo Input file");
        data.restart_from_geo = prm.get_bool("Restart from Geo");
        data.refine_after_restart = prm.get_bool("Refine after restart");
      }
      prm.leave_subsection(); // leaving the Restart section

      prm.enter_subsection("Boundary");
      {
        arg = prm.get("Boundary IDs");
        string_to_vector_of_int(arg, data.boundary_ids);

        arg = prm.get("Boundary comp");
        string_to_vector_of_int(arg, data.boundary_comp);

        arg = prm.get("Boundary coord");
        string_to_vector_of_double(arg, data.boundary_coord);

        arg = prm.get("Boundary tol");
        string_to_vector_of_double(arg, data.boundary_tol);

      }
      prm.leave_subsection();

    }
    prm.leave_subsection();

    prm.enter_subsection("EDD BVP");
    {
      data.cut_cell_quadrature = prm.get_integer("Cut cell quadrature");
      data.weak_material = prm.get_double("Weak material contribution");
      data.penalty = prm.get_double("Dirchlet Penalty");
    }
    prm.leave_subsection();

    prm.enter_subsection("BVP");
    {
      data.poly_degree = prm.get_integer("Polynomial degree");

      // dirichlet_bc
      prm.enter_subsection("Dirichlet BC");
      {
        arg = prm.get("Dirichlet ID");
        string_to_vector_of_int(arg, data.dbc_id);

        arg = prm.get("Dirichlet comp");
        string_to_vector_of_int(arg, data.dbc_comp);

        // A check to ensure the correct component is passed to Dirichlet BC
        if (data.dbc_comp.size() > 0) {
          if (data.bvp_type == "elasticityLin") {
            Assert(*(std::max_element(data.dbc_comp.begin(), data.dbc_comp.end())) < data.dim,
                   ExcMessage("Dirichlet comp > dim for elasticity problem, which is stupid!"));
          } else if (data.bvp_type == "electroElasticityLin") {
            Assert((*(std::max_element(data.dbc_comp.begin(), data.dbc_comp.end())) < (data.dim + 1)),
                   ExcMessage("Dirichlet comp > dim+1 for electroElasticity problem, which is stupid!"));
          }
        }

        arg = prm.get("Dirichlet value");
        string_to_vector_of_double(arg, data.dbc_value);
      }
      prm.leave_subsection(); // leaving Dirichlet BC subsection.

      // neumann_bc
      prm.enter_subsection("Neumann BC");
      {
        arg = prm.get("Neumann ID");
        string_to_vector_of_int(arg, data.nbc_id);

        arg = prm.get("Neumann comp");
        string_to_vector_of_int(arg, data.nbc_comp);

        // A check to ensure the correct component is passed to Dirichlet BC
        if (data.nbc_comp.size() > 0) {
          if (data.bvp_type == "elasticityLin") {
            Assert(*(std::max_element(data.nbc_comp.begin(), data.nbc_comp.end())) < data.dim,
                   ExcMessage("Neumann comp > dim for elasticity problem, which is stupid!"));
          } else if (data.bvp_type == "electroElasticityLin") {
            Assert((*(std::max_element(data.nbc_comp.begin(), data.nbc_comp.end())) < (data.dim + 1)),
                   ExcMessage("Neumann comp > dim+1 for electroElasticity problem, which is stupid!"));
          }
        }

        arg = prm.get("Neumann value");
        string_to_vector_of_double(arg, data.nbc_value);
      }
      prm.leave_subsection(); // leaving Neumann BC subsection.

      prm.enter_subsection("Periodic BC");
      {
        std::vector<int> faces_first, faces_second;

        arg = prm.get("Periodic faces first");
        string_to_vector_of_int(arg, faces_first);

        arg = prm.get("Periodic faces second");
        string_to_vector_of_int(arg, faces_second);

        for (unsigned int i = 0; i < faces_first.size(); ++i)
          data.periodic_id.push_back(std::make_pair(faces_first[i], faces_second[i]));

        arg = prm.get("Periodic comp");
        string_to_vector_of_int(arg, data.periodic_comp);
      }
      prm.leave_subsection();

      prm.enter_subsection("Symmetry");
      {
        data.symmetry_id = prm.get_integer("Symmetry ID");
      }
      prm.leave_subsection();

      // electrode constraint
      prm.enter_subsection("Electrode Constraint");
      {
        arg = prm.get("Constraint ID");
        string_to_vector_of_int(arg, data.ec_id);
      }
      prm.leave_subsection(); // leaving Electrode Constraint subsection.


      // Newton Raphson
      prm.enter_subsection("Newton Raphson");
      {
        data.max_NR_iter = prm.get_integer("Max Newton Iteration");
        data.tol_residual_NR = prm.get_double("Tolerance Newton Raphson");
        data.number_load_steps = prm.get_integer("Number of Load Steps");
        data.output_NR = prm.get_bool("Output Newton Raphson");
      }
      prm.leave_subsection();

      prm.enter_subsection("Energy Interpolation");
      {
        data.energy_interpolation = prm.get_bool("Energy Interpolation");
        data.heaviside_type = prm.get_integer("Heaviside Type");
        data.heaviside_beta = prm.get_double("Heaviside Beta");
        data.heaviside_threshold = prm.get_double("Heaviside Threshold");
      }
      prm.leave_subsection();

      // Elasto Plastic
      prm.enter_subsection("Elasto Plastic");
      {
        data.time_steps = prm.get_integer("Number of time steps");
      }
      prm.leave_subsection();

    }
    prm.leave_subsection(); // leaving BVP subsection.

    // Material
    prm.enter_subsection("Material");
    {
      data.material_law = prm.get("Material Law");
      prm.enter_subsection("Elastic isotropic");
      {
        data.mat_elastic_isotropic.lambda = prm.get_double("lambda");
        data.mat_elastic_isotropic.mu = prm.get_double("mu");
        data.mat_elastic_isotropic.density = prm.get_double("density");
      }
      prm.leave_subsection();

      prm.enter_subsection("Elastic orthotropic");
      {
        data.mat_elastic_orthotropic.fiber_dir = prm.get_integer("Fiber axis");
        arg = prm.get("Youngs moduluii");
        string_to_vector_of_double(arg, data.mat_elastic_orthotropic.Es);
        arg = prm.get("Poission ratios");
        string_to_vector_of_double(arg, data.mat_elastic_orthotropic.Nus);
        arg = prm.get("Shear Modulus");
        string_to_vector_of_double(arg, data.mat_elastic_orthotropic.Mus);
      }
      prm.leave_subsection();


      // Two Material Elastic isotropic
      prm.enter_subsection("Two Material Elastic isotropic");
      {
        data.two_mat_elastic_isotropic.lambda_1 = prm.get_double("lambda 1");
        data.two_mat_elastic_isotropic.mu_1 = prm.get_double("mu 1");
        data.two_mat_elastic_isotropic.density_1 = prm.get_double("density 1");
        data.two_mat_elastic_isotropic.lambda_2 = prm.get_double("lambda 2");
        data.two_mat_elastic_isotropic.mu_2 = prm.get_double("mu 2");
        data.two_mat_elastic_isotropic.density_2 = prm.get_double("density 2");
      }
      prm.leave_subsection();

      prm.enter_subsection("Two Material Elastic orthotropic");
      {
        data.two_mat_elastic_orthotropic.mat_1.fiber_dir = prm.get_integer("Fiber axis 1");
        arg = prm.get("Youngs moduluii 1");
        string_to_vector_of_double(arg, data.two_mat_elastic_orthotropic.mat_1.Es);
        arg = prm.get("Poission ratios 1");
        string_to_vector_of_double(arg, data.two_mat_elastic_orthotropic.mat_1.Nus);
        arg = prm.get("Shear Modulus 1");
        string_to_vector_of_double(arg, data.two_mat_elastic_orthotropic.mat_1.Mus);

        data.two_mat_elastic_orthotropic.mat_2.fiber_dir = prm.get_integer("Fiber axis 2");
        arg = prm.get("Youngs moduluii 2");
        string_to_vector_of_double(arg, data.two_mat_elastic_orthotropic.mat_2.Es);
        arg = prm.get("Poission ratios 2");
        string_to_vector_of_double(arg, data.two_mat_elastic_orthotropic.mat_2.Nus);
        arg = prm.get("Shear Modulus 2");
        string_to_vector_of_double(arg, data.two_mat_elastic_orthotropic.mat_2.Mus);

      }
      prm.leave_subsection();

      prm.enter_subsection("Elasto plastic");
      {
        data.mat_elastoplastic.lambda = prm.get_double("lambda");
        data.mat_elastoplastic.mu = prm.get_double("mu");
        data.mat_elastoplastic.isotropic_hardening_K = prm.get_double("Isotropic hardening K");
        data.mat_elastoplastic.yield_stress = prm.get_double("Yield Stress");
      }
      prm.leave_subsection();


      prm.enter_subsection("Piezoelectric");
      {
        data.mat_piezoelectric.format = prm.get("Format");
        data.mat_piezoelectric.preferred_dir = prm.get("Preferred direction");
        data.mat_piezoelectric.density = prm.get_double("density");
        data.mat_piezoelectric.elast_11 = prm.get_double("elast_11");
        data.mat_piezoelectric.elast_33 = prm.get_double("elast_33");
        data.mat_piezoelectric.elast_12 = prm.get_double("elast_12");
        data.mat_piezoelectric.elast_13 = prm.get_double("elast_13");
        data.mat_piezoelectric.elast_44 = prm.get_double("elast_44");
        data.mat_piezoelectric.elast_66 = prm.get_double("elast_66");
        data.mat_piezoelectric.perm_11 = prm.get_double("perm_11");
        data.mat_piezoelectric.perm_33 = prm.get_double("perm_33");
        data.mat_piezoelectric.piezo_15 = prm.get_double("piezo_15");
        data.mat_piezoelectric.piezo_31 = prm.get_double("piezo_31");
        data.mat_piezoelectric.piezo_33 = prm.get_double("piezo_33");
      }
      prm.leave_subsection();
    }
    prm.leave_subsection(); // leaving material section

    // Solver
    prm.enter_subsection("Solver");
    {
      data.solver_name = prm.get("Solver name");
      data.pp_solver_name = prm.get("Postprocessor Solver name");
      data.max_iter = prm.get_integer("Max iterations");
      data.solver_tol = prm.get_double("Solver Tolerance");
    }
    prm.leave_subsection(); // leaving solver section

    // Bimorph Piezo
    prm.enter_subsection("Bimorph Piezo");
    {
      data.patch_normal = prm.get("Patch normal");
      data.patch_thickness = prm.get_double("Patch thickness");
      data.patch_one_pos = prm.get_double("Patch one position");
      data.patch_two_pos = prm.get_double("Patch two position");
      data.n_thickness_elements_piezo = prm.get_integer("Number of thickness elements");
      data.proof_mass = prm.get_bool("Proof mass");
      data.proof_mass_density = prm.get_double("Proof mass density");
      arg = prm.get("Proof mass dimensions");
      string_to_vector_of_double(arg, data.proof_mass_dims);
    }
    prm.leave_subsection(); // leaving solver section

    // Normal Modes
    prm.enter_subsection("Normal Modes");
    {
      data.n_modes = prm.get_integer("Number of modes");
      data.eigensolver = prm.get("Eigenvalue problem solver");
      data.eps_iter_limit = prm.get_integer("EPS iter limit");
      data.eps_tol = prm.get_double("EPS tolerance");
      data.initial_space = prm.get_bool("Initial Space");

      // Spectral Transformation
      prm.enter_subsection("Spectral Transformation");
      {
        data.spectral_transformation = prm.get("Spectral Transformation");
        data.shift_parameter = prm.get("Shift parameter");
        data.preconditioner = prm.get("Preconditioner");
        data.ksp_type = prm.get("KSP type");
        data.ksp_max_it = prm.get("KSP max iterations");
        data.ksp_tol = prm.get("KSP tolerance");
      }
      prm.leave_subsection();
    }
    prm.leave_subsection(); // leaving solver section

    // Optimization
    prm.enter_subsection("Optimization");
    {

      data.optimizer_type = prm.get("Optimizer type");
      data.write_refine_geo = prm.get_bool("Write refined geo");
      data.output_bvp = prm.get_bool("Output BVP");

      prm.enter_subsection("Restart sequel optimization");
      {
        data.restart_sequel_opt = prm.get_bool("Restart sequel");
        data.restart_sequel_filename = prm.get("Restart file");
      }
      prm.leave_subsection();

      prm.enter_subsection("AlMoM");
      {
        data.max_total_iters = prm.get_integer("Max total iterations");
        data.max_lagrange_updates = prm.get_integer("Max number of lagrange multiplier updates");
        data.max_al_iterations = prm.get_integer("Max number of AL subproblem iterations");

        arg = prm.get("Lagrange multiplier initial value");
        string_to_vector_of_double(arg, data.almom_lambda);

        data.almom_penalty_c = prm.get_double("Augmented lagrange penalty");
        data.min_almom_penalty_c = prm.get_double("Min Augmented lagrange penalty");
        data.contraction_step_length = prm.get_double("Step length contraction factor");
        data.armijo_factor_mu = prm.get_double("Armijo line search mu");
        data.max_contractions = prm.get_integer("Max number of contraction");
        data.al_convergence_tol = prm.get_double("AL subproblem convergence tolerance");
        data.constraint_violation_tol = prm.get_double("Constraint violation tolerance");
        data.al_design_change_tol = prm.get_double("Design change tolerance");
      }
      prm.leave_subsection();

      prm.enter_subsection("OCM");
      {
        data.ocm_max_iteration = prm.get_integer("Max iterations");
        data.design_change_tol = prm.get_double("Design change tolerance");
        data.lagrange_lower = prm.get_double("Lagrange lower bound");
        data.lagrange_upper = prm.get_double("Lagrange upper bound");
        data.line_search_tol = prm.get_double("Line search tolerance");
        data.line_search_damping = prm.get_double("Line search damping factor");
        data.terminate_based_on_grey_threshold = prm.get_bool("Terminate based on gery threshold");
        data.grey_threshold_ocm = prm.get_double("Grey cells threshold to stop optimizer");

      }
      prm.leave_subsection();

      prm.enter_subsection("Bubble");
      {
        data.bubble_response = prm.get("Bubble responses");
        data.bubble_patch_radius = prm.get_double("Bubble patch radius");
        data.mirror_patch = prm.get_bool("Mirror patch");
        data.mirror_about_axis = prm.get_integer("Mirror axis");
        data.mirror_center_coord = prm.get_double("Mirror center coord");
        data.abq_mesh_seed = prm.get_integer("Abaqus mesh seed");
        data.frac_of_cells_remove = prm.get_double("Fraction of cells to remove");
      }
      prm.leave_subsection();

      prm.enter_subsection("Density-based optimization");
      {
        data.initial_density_step_length = prm.get_double("Initial density step length");
        data.initial_density = prm.get_double("Initial density");
        data.initial_filter_radius = prm.get_double("Initial filter radius");
        data.initial_penalty = prm.get_double("Initial penalty");
        data.initial_fraction = prm.get_double("Initial fraction");
        data.min_density = prm.get_double("Minimum density");
        data.quasi_void_threshold = prm.get_double("Quasi void threshold");
        data.quasi_solid_threshold = prm.get_double("Quasi solid threshold");
        data.grey_threshold = prm.get_double("Grey cells threshold");
        data.hole_area_threshold = prm.get_double("Hole area threshold");
        data.open_void_elim_factor = prm.get_double("Open void elimination factor");
        data.surface_reconstruction = prm.get_bool("Reconstruct surface after optimization");
        data.surf_reconst_ele_length = prm.get_double("Surface Reconstruction element length");
        data.surf_reconst_alpha = prm.get_double("Surface Reconstruction alpha multiplier");
        data.stress_smooth_radius = prm.get_double("Smooth radius stress");

        arg = prm.get("Response IDs to ignore in SIMP");
        string_to_vector_of_int(arg, data.simp_responses_to_ignore);
        arg = prm.get("Non design boundary id for SIMP");
        string_to_vector_of_int(arg, data.simp_non_design_id);

      }
      prm.leave_subsection();

      prm.enter_subsection("Responses");
      {
        arg = prm.get("Responses");
        string_to_vector_of_strings(arg, data.responses);

        arg = prm.get("Objectives IDs");
        string_to_vector_of_int(arg, data.objectives_id);

        arg = prm.get("Objectives weights");
        string_to_vector_of_double(arg, data.objectives_weights);

        arg = prm.get("Constraints IDs");
        string_to_vector_of_int(arg, data.constraints_id);

        arg = prm.get("UB Constraints IDs");
        string_to_vector_of_int(arg, data.constraints_ub_id);

        arg = prm.get("LB Constraints IDs");
        string_to_vector_of_int(arg, data.constraints_lb_id);

        arg = prm.get("EQ Constraints IDs");
        string_to_vector_of_int(arg, data.constraints_eq_id);

        arg = prm.get("Constraints LB");
        string_to_vector_of_double(arg, data.constraints_lb);

        arg = prm.get("Constraints UB");
        string_to_vector_of_double(arg, data.constraints_ub);

        arg = prm.get("Constraints EQ");
        string_to_vector_of_double(arg, data.constraints_eq);

        data.gradient_normalization = prm.get("Gradient normalization");

        prm.enter_subsection("Eigenvalue options");
        {
          data.eigenvalue_response_type = prm.get("Eigenvalue response type");
          data.target_eigenvalue = prm.get_double("Target eigenvalue");
        }
        prm.leave_subsection();

        prm.enter_subsection("Compliant Mechanism options");
        {
          arg = prm.get("Compliant Mechanism input port IDs");
          string_to_vector_of_int(arg, data.comp_mech_in_bnd_id);

          arg = prm.get("Compliant Mechanism input port components");
          string_to_vector_of_int(arg, data.comp_mech_in_comp);

          arg = prm.get("Compliant Mechanism input spring stiffness");
          string_to_vector_of_double(arg, data.comp_mech_in_spring);

          arg = prm.get("Compliant Mechanism output port IDs");
          string_to_vector_of_int(arg, data.comp_mech_out_bnd_id);

          arg = prm.get("Compliant Mechanism output port components");
          string_to_vector_of_int(arg, data.comp_mech_out_comp);


          arg = prm.get("Compliant Mechanism output port dummy force");
          string_to_vector_of_double(arg, data.comp_mech_out_dummy_force);

          arg = prm.get("Compliant Mechanism output spring stiffness");
          string_to_vector_of_double(arg, data.comp_mech_out_spring);

        }
        prm.leave_subsection();


        prm.enter_subsection("Von-Mises options");
        {
          data.vm_stress_allow = prm.get_double("Allowable Von-Mises");
          data.vm_p_norm_par = prm.get_double("P-Norm Von-Mises value of P");
          data.vm_penalty = prm.get_double("Von-Mises penalty");
          data.vm_norm_type = prm.get("P-norm type");
          data.stress_constraint_type = prm.get("Stress Constraint Type");
        }
        prm.leave_subsection();

        prm.enter_subsection("Two Material");
        {
          data.two_material_opt = prm.get_bool("Two material optimization");
          data.with_void = prm.get_bool("With void");
          data.penal_type = prm.get("Penalization type");
          data.initial_fraction = prm.get_double("Initial material fraction");
          data.initial_fraction_penalty = prm.get_double("Initial penalty for material fraction");
        }
        prm.leave_subsection();

      }
      prm.leave_subsection();


      prm.enter_subsection("Node-based optimization");
      {
        data.initial_shape_step_length = prm.get_double("Initial shape step length");
        data.n_shape_refinements = prm.get_integer("Number of shape refinements");

        data.adaptive_shape_refinement = prm.get_bool("Adaptive shape refinement");

        arg = prm.get("Response IDs to ignore in shape");
        string_to_vector_of_int(arg, data.shape_responses_to_ignore);

        prm.enter_subsection("Adaptive shape refinement options");
        {
          data.adaptive_shape_ref_size_threshold = prm.get_double("Size threshold");
          data.adaptive_shape_ref_cos_threshold = prm.get_double("Curvature threshold");
          data.adaptive_shape_ref_min_size_ratio = prm.get_double("Minimum size ratio");
        }
        prm.leave_subsection();

        arg = prm.get("Non-design ID");
        string_to_vector_of_int(arg, data.non_design_id);

        arg = prm.get("Non-design comp");
        string_to_vector_of_int(arg, data.non_design_comp);

        arg = prm.get("Bounding box X values");
        string_to_vector_of_double(arg, data.bb_x);

        arg = prm.get("Bounding box Y values");
        string_to_vector_of_double(arg, data.bb_y);

        arg = prm.get("Bounding box Z values");
        string_to_vector_of_double(arg, data.bb_z);

        data.sensitivity_projection = prm.get("Sensitivity projection");

        prm.enter_subsection("Regularization Options");
        {
          data.sensitivity_weighting = prm.get_bool("Sensitivity Weighting");
          data.sensitivity_weighting_type = prm.get("Sensitivity Weighting Type");
          data.dual_descent_smoothing = prm.get_bool("Dual Descent Smoothing");
          data.sufficient_decrease_coeff = prm.get_double("Sufficient Decrease Coefficient");

          prm.enter_subsection("Traction Method");
          {
            data.traction_method = prm.get_bool("Traction Method");
            data.tm_normal_spring_constant = prm.get_double("Normal spring constant");
            data.tm_tangent_spring_constant = prm.get_double("Tangent spring constant");
            data.tm_normal_smoothing_constant = prm.get_double("Normal smoothing constant");
            data.tm_tangent_smoothing_constant = prm.get_double("Tangent smoothing constant");
            data.tm_penalty_constant = prm.get_double("Penalty constant");
          }
          prm.leave_subsection();
        }
        prm.leave_subsection();
      }
      prm.leave_subsection();

    }
    prm.leave_subsection();

  } // End of ParseParameters fucntion


  void Parameter::OutputDefaultParameters() {
    const std::string out_file = "default.prm";
    std::ofstream parameter_out(out_file);
    prm.print_parameters(parameter_out, ParameterHandler::Text);
  }

} // End of namespace StructuralOptimization
