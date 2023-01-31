#!/usr/bin/env python3

import argparse

import os
import sys
import time

# The function opens the file with filename, 
# Replace key in file with corresponding value from local_dict 
# and writes a new file with file name new_filename
def ReplaceValueInPrm (filename, local_dict, new_filename):
    file = open(filename, "r")
    content = file.read()
    file.close()

    new_content = content.format(**local_dict)
    new_file = open(new_filename, "w")
    new_file.write(new_content)
    new_file.close()

# This function runs the program and return True if program was run without error, else false
# np = number of mpi process to use
# exe = executable
# prm = <parameterFile.prm>
def RunPrg (np, exe, prm):
    name = prm[:-4]
    cmd = 'mpirun -np ' + str(np) + ' ' + exe + ' ' + prm + ' > ' + name + '.txt'
    try:
        print(cmd)
        if os.system(cmd) == 0:
            success = True
        else:
            raise Exception('Problem not solved.')
            success = False
    except:
        success = False

    print(success)
    return success


def GenerateAbqScript():
    filename = "runabq.sh"
    if os.path.exists(filename):
        return filename

    f = open(filename, "w")
    f.write('#!/bin/bash\n')
    f.write('SCRIPT="${1}"\n')
    f.write('ABQ=$(locate Commands/abq2018)\n')
    f.write('$ABQ cae noGUI=$SCRIPT\n')
    f.write('if [ $? -ne 0 ]; then\n')
    f.write('   echo "Failed to run the script. The input command was:"\n')
    f.write('   echo $ABQ cae noGUI=$SCRIPT\n')
    f.write('   exit 1\n')
    f.write('fi\n')
    f.write('exit 0\n')
    f.close()
    os.chmod(filename, 0o755)

    return filename


# This function will run the abqscript using the bashscript
def RunAbaqusScript(bashscript, abqscript):
    cmd = './' + bashscript + ' ' + abqscript
    try:
        print(cmd)
        if os.system(cmd) == 0:
            success = True
        else:
            raise Exception('Abaqus script failed.')
            success = False
    except:
        success = False


#TODO: copy geo or inp files 
# find results/ -name "*.inp" -exec cp {} ../c/ \;
def CopyGeoAbqFiles(type):
    if not os.path.exists('restart'):
        os.mkdir('restart')
    if type == 'abq':
        cmd = 'find . -maxdepth 1 -name "*.inp" -exec cp {} ./restart/ \;'
        try:
            print(cmd)
            if os.system(cmd) == 0:
                success = True
            else:
                raise Exception('Copy of .inp failed.')
                success = False
        except:
            success = False

    elif type == 'geo':
        cmd = 'find ./results/ -name "*.prm" -exec cp {} ./restart/ \;'
        try:
            print(cmd)
            if os.system(cmd) == 0:
                success = True
            else:
                raise Exception('Copy of .prm failed.')
                success = False
        except:
            success = False

# parse arguments
parser = argparse.ArgumentParser()
parser.add_argument('-f' , '--file' , help="Base parameter file name. " , required = True)
parser.add_argument('-n' , '--n' , help="Number of mpi cores to use. " , type=int , required = True)
parser.add_argument('-e' , '--exe' , help="Executable" , default='stop')
parser.add_argument('-a' , '--abq' , help="Flag to run abaqus script" , default=False , action="store_true" )
parser.add_argument('-r' , '--restart' , help="Type of restart. " , choices=['geo','abq'])

args = parser.parse_args()

# pair is (lambda, mu)
material_pair_name = ['__lambda__', '__mu__']
#material_pairs = [(5.291,47.62),(18.63,43.48),(40,40),(86.42,37.04),(310.3,34.48)]
#loads = [-0.1,-10]

material_pairs = [(5.291,47.62),(18.63,43.48)]
loads = [-0.1]

if args.abq:
    bashscript = GenerateAbqScript()

# loop over material values
for lam, mu in  material_pairs:
    
    # loop over load values
    for load in loads:
        start = time.time()
        name = args.file[:-4]

        analysis_name = name + '-' + \
                    'lam_' + str(lam) + '-' + \
                    'mu_' + str(mu) + '-' + \
                    'L_' + str(load)
        new_filename = analysis_name + '.prm'

        local_dict = {'__name__':analysis_name ,
                    material_pair_name[0]:lam ,
                    material_pair_name[1]:mu ,
                    '__load__':load}
        
        ReplaceValueInPrm(args.file, local_dict, new_filename)

        if RunPrg(args.n, args.exe, new_filename):
            print("OPT took: " + str(time.time() - start))
            if args.abq:
                abqscript = './results/' + analysis_name + '_abq_script.py'
                RunAbaqusScript(bashscript, abqscript)

        else:
            break

#copy files
CopyGeoAbqFiles(args.restart)






# abqscript = analysis_name.replace(".","")
# abqscript = './results/' + abqscript + '_abq_script.py'


# geo_name_temp = analysis_name + '_restart.prm'
# geo_name_list = list(geo_name_temp)
# geo_name_list[-13] = 'a'
# geo_name = "".join(geo_name_list)
