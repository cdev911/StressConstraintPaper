#!/bin/bash
set -e
# Script to install snopt

# Get the path of SNOPT sourse to set all the realtive paths.
SCRIPT_PATH=$( cd "$(dirname "${BASH_SOURCE[0]}")" ; pwd -P )
INSTALL_DIR=$SCRIPT_PATH/install
WORKING_DIR=$SCRIPT_PATH/working_dir

# TODO: check if the sourse code of snopt and this scipt exists in cmake. So at this point all the ingrediatns to install are avaliable.
echo "Snopt Installation."

### Check if a sourse code directory exist, if not extract. ###
if [ ! -d "$SCRIPT_PATH/snopt7" ] 
then
    
    echo "Directory snopt7 DOES NOT exists. Extracting the snopt sourse code"
    tar -xf ../snopt7.5-1.4.tar.gz -C $SCRIPT_PATH
fi

# Setting fortran compiler
export FC=/usr/bin/gfortran

export CPPFLAGS=-O3

$SCRIPT_PATH/snopt7/configure --prefix=$INSTALL_DIR --with-blas="-L/usr/lib/x86_64-linux-gnu -lblas" --with-c-cpp --with-pic

make -C $WORKING_DIR
make -C $WORKING_DIR install

