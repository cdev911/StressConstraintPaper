interfaces/README.C          Elizabeth Wong                09  July    2014


===========================================================================
USING THE SNOPT C INTERFACE
===========================================================================

0) C/C++ interface enabled with      ./configure --with-api
   Note: The interface requires gfortran 4.4 or higher.


1) An example solving the Toy problem (described below) in the pdf
   documentation of SNOPT is included in the package:

     toyB  -- solved using SNOPTB
     toyC  -- solved using SNOPTC

   Assuming there were no problems making the executables, to run
   a simple example "sntoya" simply perform the following in the
   directory $SNOPT/interfaces/cexamples:

      % ./toyB
      % ./toyC


2) The class snProblem is used to store problem data for SNOPTB and SNOPTC.

   The user MUST call
         snInit ( snProblem* prob, char* name, int iprint, int isumm );
   first to initialize workspace and printing output.

   After that, the user should call

         setProblemSize( snProblem* prob, int m, int n, int ne,
			 int nnCon, int nnJac, int nnObj );
   This call will allocate space to hold the problem data inside the
   snProblem structure.

   In particular, the following items inside the struct are allocated:
     typedef struct {
       double *valJ; // size ne
       int    *indJ; // size ne
       int    *locJ; // size n+1

       double *bl;   // size n+m
       double *bu;   // size n+m
       int    *hs;   // size n+m
       double  *x;   // size n+m
       double *pi;   // size m
       double *rc;   // size n+m
     } snProblem;


     To initialize the struct (MUST be called before anything else):
         snInit ( snProblem* prob, char* name, int iprint, int isumm );

             iprint and isumm indicate the file units for the print file
	     and summary file (usually, iprint = 9, isumm = 6).


     Set problem data:
         setProblemSize( snProblem* prob, int m, int n, int ne,
			 int nnCon, int nnJac, int nnObj );
         setObjective  ( snProblem* prob, int iObj, double ObjAdd );

         setUserFun    ( snProblem* prob, snFunC usrfun );
         setFuncon     ( snProblem* prob, snConB funcon );
         setFunobj     ( snProblem* prob, snObjB funobj );


     To solve the problem:
         solve           ( snProblem* prob, int start );


     To get an option parameter:
         getParameter    ( snProblem* prob, char *stroptin, char *stroptout );
         getIntParameter ( snProblem* prob, char *stropt,   int    opt );
         getRealParameter( snProblem* prob, char *stropt,   double opt );

     To set an option:
         setParameter    ( snProblem* prob, char *stroptin );
         setIntParameter ( snProblem* prob, char *stropt,   int     opt );
         setRealParameter( snProblem* prob, char *stropt,   double  opt );

     To read in an specification file:
         setSpecsFile    ( snProblem* prob, char *specname );

     To set the print file:
         setPrintFile    ( snProblem* prob, char *prtname );

     To set the problem name:
         setProbName     ( snProblem* prob, char *Prob );


3) The Toy Problem:

       min  x(2)

       subject to   x(1)^2 + 4x(2)^2      <= 4,
                    (x(1) - 2)^2 + x(2)^2 <= 5,
                                        x >= 0.

   For SNOPTC:
     Nonlinear functions must appear first for SNOPTC.  Therefore, the ordering
     is slightly different from the above example for SNOPTA.

     Only the nonlinear parts of the objective and constraints are defined by the
     user-supplied functions (e.g., toycon and toyobj for sntoyc).

     The nonlinear parts of the objective and constraints are defined by:
       fObj    = 0;    // since the objective is linear
       fCon[0] =  x[0]*x[0] + 4*x[1]*x[1];
       fCon[1] = (x[0] - 2)*(x[0] - 2) + x[1]*x[1];

     The nonlinear parts of the constraint gradients are defined by:
       gCon[0] = 2*x[0];
       gCon[1] = 2*(x[0] - 2);
       gCon[2] = 8*x[1];
       gCon[3] = 2*x[1];

     The structure of the Jacobian is:
       [  2*x[0]           8*x[1]  ]
       [  2*(x[0] - 2)     2*x[1]  ]
       [  0                1       ]

     For SNOPTC, we require sparse-by-column format such that
         locJ[0] = 0    AND  loc[n] = the number of nonzero elements

       // Column "0"   derivatives wrt x[0]
       locJ[0] = 0;

       indJ[0] = 0;     // Row 0
       valJ[0] = 0;     // Nonlinear 2*x[0]

       indJ[1] = 1;     // Row 1
       valJ[1] = 0;     // Nonlinear 2(x[0] - 2)

       // Column "1"   derivatives wrt x[1]
       locJ[1] = 2;

       indJ[2] = 0;     // Row 0
       valJ[2] = 0;     // Nonlinear 8*x[1]

       indJ[3] = 1;     // Row 1
       valJ[3] = 0;     // Nonlinear 2*x[1]

       indJ[4] = 2;     // Row 2
       valJ[4] = 1;     // Linear component must be defined here

       locJ[2] = 5;     // neJ = 5, the number of nonzero elements
