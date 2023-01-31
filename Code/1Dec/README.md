# README #

This README would normally document whatever steps are necessary to get your application up and running.

## TODO:
* Improving current implementation
    * Improve shape adaptive refinement - curvature control - Gabriel
    * Convergence criteria - Chaitanya

* Code maintenance
    * Clean-up - both
    * Documentation - both
    * Output for base file
    
* Adaptive base refinement
    * Pseudo density field
    
* Debugging of coupled opt
    * Infinite loops when small segments appear - Gabriel

* Design of compliant mechanisms - Chaitanya

## Installation guide

### SNOPT Installation

1. Check if you have gfortran and libblas installed on your pc:
`gfortran --version` should output the current version of gfortran
`apt-cache policy libblas-dev` should output `Installed: 3.7.1-4ubuntu1` or other version.
2. If any of these installations is not available, install gfortran-4.6 (or later) and libblas-dev. (`sudo apt-get install libblas-dev`)
3. Extract `snopt7.5-1.4.tar.gz` to `~/Solvers`.
4. `cd ~/Solvers/snopt7`
5. Now you will need to export your gfortran compiler, e.g.
   `export FC=/usr/bin/gfortran-4.6`
6. Replace the directories with what is on your pc: `./configure --prefix=/calculate/gabriel/Solvers/snopt --with-matlab=/opt/MATLAB/R2018b/bin --with-blas="-L/usr/lib/x86_64-linux-gnu -lblas" --with-c-cpp --with-pic`
7. `make`
8. `make install`
9. Add the library path in your `.bash_aliases`:
    `export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/calculate/gabriel/Solvers/snopt/lib/`
    Will concatenate the snopt library path to other already defined.
10. Instructions on how to use snopt in cmake below.

### Deal.II Installation
To install deal.ii develop version from spack. Run the following commands. 
```
git clone https://github.com/llnl/spack.git
cd spack
git checkout 4beb9fc5d36ab85cb5d2e43e451b26204f36cdcd
bin/spack install -j4 dealii@develop target=x86_64 && bin/spack bootstrap
```
Once the installation is complete. Add the below commands in .bash_alias
```
SPACK_ROOT=$HOME/software/spack
export PATH=$SPACK_ROOT/bin:$PATH
ENV_ROOT=`spack location -i environment-modules`
source $ENV_ROOT/init/bash
. $SPACK_ROOT/share/spack/setup-env.sh

spack load openmpi
spack load trilinos
spack load p4est
spack load dealii
```

## Running the code
The executable of our project is called **`stop`**

If not parameter file is avaliable, below command will generate `default.prm`

**mpirun -np x stop**

To run the code with input paramters

**mpirun -np x stop input.prm**

## Cmake notes
### Using SNOPT
Exemplary cmake code to use snopt. We need to link fortran snopt, c++ wrapper for snopt, gfortran and blas libraries.

```
find_library(SNOPT_CPP libsnopt7_cpp.a /calculate/gabriel/Solvers/snopt/lib)
find_library(SNOPT libsnopt7.a /calculate/gabriel/Solvers/snopt/lib)
find_library(BLAS libblas.a /usr/lib/x86_64-linux-gnu)
find_library(SNOPT_CPP2 libsnopt7_cpp.so /calculate/gabriel/Solvers/snopt/lib)
find_library(SNOPT2 libsnopt7.so /calculate/gabriel/Solvers/snopt/lib)
find_library(BLAS2 libblas.so /usr/lib/x86_64-linux-gnu)
find_library(FORTRAN libgfortran.so.4 usr/libx86_64-linux-gnu)

add_executable(snoptExample main.cpp)

target_link_libraries(snoptExample ${SNOPT} ${SNOPT_CPP} ${SNOPT2} ${SNOPT_CPP2} ${FORTRAN} ${BLAS} ${BLAS2})

find_path(SNOPT_INCLUDE_DIR NAMES snoptProblem.hpp PATHS /calculate/gabriel/Solvers/snopt/include)
if (SNOPT_INCLUDE_DIR)
    target_include_directories(snoptExample PUBLIC ${SNOPT_INCLUDE_DIR})
endif()
```

## Coding Standards
### Naming Convention
Class names: BaseClassName_ , DerivedClassName

Function names: PublicFunctionName , _PrivateFunctionName

Variable names: public_variable_name , _private_variable_name

Adviced to use the macro **COUT_DEBUG<< "some text" << number << "more" << std::endl;** and **PCOUT_DEBUG"some text" << number << "more" << std::endl;** to output reference messages. This rule for is for all the messages which are not useful in release mode. 

## Useful commands
To search keyword in all files in a folder
```
grep -rnw "Patterns::Bool()" /path/to/folder
```
To generate cmake project for eclipse.
```
cmake -G"Eclipse CDT4 - Unix Makefiles" -D_ECLIPSE_VERSION=4.13 ..
```
To find a file in folder
```
find /path/to/look/in -name "somefile.name"
```

## Useful work from home commands
To do ssh easily. Add the following lines in ~/.ssh/config file.
```
Host ltm-work
    HostName fautm223.ltm.uni-erlangen.de
    User cdev
    Port 53741
```
Now I can do ssh to office system by just typing `ssh ltm-work` in terminal.

To sync folder to your laptop. This is mainly to copy large vtu files. Add the following lines in .bashrc
```
alias sync-work='rsync -vxtr -e "ssh -p 53741" cdev@fautm223.ltm.uni-erlangen.de:/calculate/cdev/Documents/GIT/StructuralOptimization/ $HOME/ltm-git-stop'
```

then just type `sync-work` in terminal to copy files to your laptop.

## Useful code snippit
```c++
  std::filebuf fb_mat;
  fb_mat.open ("matrix"+Utilities::int_to_string(this->this_mpi_process)+".l_mat",std::ios::out);
  std::ostream os_mat(&fb_mat);
  _system_matrix.print(os_mat);
  fb_mat.close();
```

## Useful GIT commands
To create a new branch for eg. "cdev_working_branch"
```
git checkout -b cdev_working_branch
```

To list all branches
```
git branch -a
```

To megre branch to master: before you merge, commit changes to loacal branch.
```
git checkout master
git merge new-branch
```
after `git merge new-branch` an editor in terminal will open, where you have to give some merge message, 
put some meaningful message (if the editor is not vim and you want to use vim add `export EDITOR=vim` to your .bash_aliases). 
Finally do `git push` to have the changes in reomte branch. 

Resolving merge conflict https://help.github.com/en/github/collaborating-with-issues-and-pull-requests/resolving-a-merge-conflict-using-the-command-line


After merge (https://stackoverflow.com/questions/26024586/how-can-i-merge-a-branch-into-master-but-continue-working-on-the-branch)
```
git checkout master
git merge Farmcrops
git push origin master
git branch -d Farmcrops
git checkout master
git checkout -b Farmcrops
```
continue your commits on the branch Farmcrops...
