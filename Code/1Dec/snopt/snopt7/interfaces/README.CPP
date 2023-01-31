interfaces/README.CPP       Josh D. Griffin                27  January 2004
                             Elizabeth Wong                09  July    2014


===========================================================================
USING THE SNOPT C++ INTERFACE
===========================================================================
0) C/C++ interface enabled with      ./configure --with-api
   Note: The interface requires gfortran 4.4 or higher.


1) Three examples solving the Toy problem (described below) in the pdf
   documentation of SNOPT are included in the package:

     sntoya   -- solves using SNOPTA without derivatives and with
                 derivatives, using the same instance of the snoptProblemA
		 class for both solves

     sntoya2  -- same as sntoya, but with 2 separate instances of
                 snoptProblemA class to solve without and with derivatives

     sntoyc   -- solves using SNOPTC

   Assuming there were no problems making the executables, to run
   a simple example "sntoya" simply perform the following in the
   directory $SNOPT/interfaces/cppexamples:

      % ./sntoya
      % ./sntoya2
      % ./sntoyc


2) The class snoptProblem defines
            snoptProblemA   for SNOPTA
   and      snoptProblemC   for SNOPTC.


   Common functions:

     To get an option parameter:
         myProb.getParameter    ( const char *stroptin, char *stroptout );
         myProb.getIntParameter ( const char *stropt,   int    &opt );
         myProb.getRealParameter( const char *stropt,   double &opt );

     To set an option:
         myProb.setParameter    ( const char *stroptin );
         myProb.setIntParameter ( const char *stropt,   int     opt );
         myProb.setRealParameter( const char *stropt,   double  opt );

     To read in an specification file:
         myProb.setSpecsFile    ( const char *specname );

     To set the print file:
         myProb.setPrintFile    ( const char *prtname );

     To set integer and/or real workspace, which will be accessible
     in user-defined functions:
         myProb.setUserI        ( int    *iu, int leniu );
         myProb.setUserR        ( double *ru, int lenru );
         myProb.setUserspace    ( int    *iu, int leniu, double *ru, int lenru );

     To set the problem name:
         myProb.setProbName     ( const char *Prob );

     To solve the problem:
         myProb.solve           ( int start );


   SNOPTA functions:
     Constructors:
         snoptProblemA  myProbA;
         snoptProblemA  myProbA("myprobA");   // problem name provided and
                                              // used as print file name

     Set problem data:
         myProbA.setProblemSize( int n, int neF );
         myProbA.setObjective  ( int ObjRow, double ObjAdd );

         myProbA.setA          ( int lenA, int *iAfun, int *jAvar, double *A );
         myProbA.setG          ( int lenG, int *iGfun, int *jGvar );
         myProbA.setNeA        ( int neA );
         myProbA.setNeG        ( int neG );

         myProbA.setX          ( double *x, double *xlow, double *xupp,
                                 double *xmul, int *xstate );
         myProbA.setF          ( double *F, double *Flow, double *Fupp,
                                 double *Fmul, int *Fstate );
         myProbA.setUserFun    ( snFunA usrfun );


   SNOPTC functions:
     Constructor:
         snoptProblemC  myProbC;
         snoptProblemC  myProbC("myprobC");   // problem name provided and
                                              // used as print file name

     Set problem data:
         myProbC.setProblemSize( int m, int n, int nnCon, int nnJac, int nnObj );
         myProbC.setObjective  ( int iObj, double ObjAdd );

         myProbC.setJ          ( int ne, double *Jval, int *indJ, int *locJ );

         myProbC.setX          ( double *bl, double *bu, double *x,
   	      	                 double *pi, double *rc, int *hs );
         myProbC.setUserFun    ( snFunC usrfun );


3) The Toy Problem:

       min  x(2)

       subject to   x(1)^2 + 4x(2)^2      <= 4,
                    (x(1) - 2)^2 + x(2)^2 <= 5,
                                        x >= 0.

    For SNOPTA (sntoya/sntoya2):
      With the vector F(x) of problem functions defined by:

       F(x) = [ x(2)
                x(1)^2      + 4x(2)^2
               (x(1) - 2)^2 +  x(2)^2 ]

     Then in C++, we have
       F[0] = x[1];
       F[1] = x[0]*x[0] + 4*x[1]*x[1];
       F[2] = (x[0] - 2)*(x[0] - 2) + x[1]*x[1];

     and the index of the objective row is

       ObjRow = 0;

     Similarly, (assuming no linear variables are indicated)

       iGfun[0] = 0; jGvar[0] = 0;  G[0] = 0;
       iGfun[1] = 0; jGvar[1] = 1;  G[1] = 1;
       iGfun[2] = 1; jGvar[2] = 0;  G[2] = 2*x[0];
       iGfun[3] = 1; jGvar[3] = 1;  G[3] = 8*x[1];
       iGfun[4] = 2; jGvar[4] = 0;  G[4] = 2*(x[0] - 2);
       iGfun[5] = 2; jGvar[5] = 1;  G[5] = 2*x[1];


   For SNOPTC (sntoyc):
     Nonlinear functions must appear first for SNOPTC.  Therefore, the ordering
     is slightly different from the above example for SNOPTA.

     Only the nonlinear parts of the objective and constraints are defined by the
     user-supplied functions (e.g., toyusrfun for sntoyc).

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
