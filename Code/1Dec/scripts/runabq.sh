#!/bin/bash

# The first argument is the name of the script
SCRIPT="${1}"

# Here I find the Abaqus binary
ABQ=$(locate Commands/abq2018)

# Running the abaqus script
$ABQ cae noGUI=$SCRIPT

# Error message if the run fails.
if [ $? -ne 0 ]; then
    echo "Failed to run the script."
    echo "The input command was: "
    echo $ABQ cae noGUI=$SCRIPT
    exit 1
fi

# Normal exit.
exit 0
