================================
SNOPT mex Files in $SNOPT/matlab
================================

The distribution includes several precompiled mex files for SNOPT and
its QP solver SQOPT

  % $SNOPT/matlab/snoptmex.mexa64
  % $SNOPT/matlab/snoptmex.mexmaci64
  % $SNOPT/matlab/snoptmex.mexw64

  % $SNOPT/matlab/sqoptmex.mexa64
  % $SNOPT/matlab/sqoptmex.mexmaci64
  % $SNOPT/matlab/sqoptmex.mexw64


You may also compile your own mex files.  To do so, you provide the
location of MATLAB on your machine using:

  >>  ./configure --with-matlab=/path/to/matlab
  >>  make mex

The mex file will be compiled during the make process and placed in the
$SNOPT/matlab directory.


==========================================
Using the SNOPT mex Files in $SNOPT/matlab
==========================================

 Run Matlab in the directory $SNOPT/matlab.

 Typing
  >> more on
  >> help Contents
from Matlab provides an overview of the package.

 At the Matlab prompt, type

  >> runNPExamples    % to test the NLP (snopt) interface
  >> runQPExamples    % to test the QP  (sqopt) interface

This script sets an appropriate matlab path.

The subdirectory  $SNOPT/matlab/examples  contains sample problems that
demonstrate how to use the various snOpt Matlab interfaces.
Read the "Contents" for more information.

Problems may be run individually from $SNOPT/matlab as follows.

    >> setpath    % (if you haven't already called runAllExamples)

    >> addpath examples
    >> addpath examples/snmain
    >> snoptmain  % (this is one of the examples)
