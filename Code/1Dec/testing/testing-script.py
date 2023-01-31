#!/usr/bin/env python3
import os
import subprocess as sb
import numpy as np

# This function reads the data in a list of files and return 3 np.array and the size of matrix
# row, col, value, N, M
def ReadTrillinosSparseMatrix(matFiles):
    
    row = np.array([])
    col = np.array([])
    value = np.array([])

    for ifile, file in enumerate(matFiles):
        f = open(file, 'r')
        data = f.readlines()  # All the details of the file are stored here
        f.close()

        if ifile is 0:
            line = data[1]
            split = line.split()
            M = int(split[-1])
            line = data[2]
            split = line.split()
            N = int(split[-1])
            data = data[14:]
        else:
            data = data[7:] # incomplete

        for line in data:
            split = line.split()
            row = np.append(row, int(split[1]))
            col = np.append(col, int(split[2]))
            value = np.append(value, float(split[3]))

    print(M, N, len(value))
    return row, col, value, M, N

# Given a list of files, a vector will be created from these files.
# 2 cases here.
# Only 1 file: number of entries is the number of lines. Only data in each line
# More than 1 file: number of entries in written in first line. Each line has index and data
def ReadTrillinosVector(vecFiles):

    if len(vecFiles) is 1:
        f = open(vecFiles[0], 'r')
        data = f.readlines()  # All the details of the file are stored here
        f.close()
        if len(data[-1]) is 1:
            data = data[0:-1]

        # get the size of vector
        n = len(data)
        Vec = np.zeros([n])
        for i, line in enumerate(data):
            Vec[i] = float(line)

        return Vec

    else:
        for ifile, vecFile in enumerate(vecFiles):
            f = open(vecFile, 'r')
            data = f.readlines()  # All the details of the file are stored here
            f.close()
            if len(data[-1]) is 1:
                data = data[0:-1]
            if ifile is 0:
                line = data[0]
                line = line.replace(':',' ')
                line = line.split()
                n = int(line[1])
                Vec = np.zeros([n])
            data = data[1:]
                

            for i, line in enumerate(data):
                line = line.replace("[","")
                line = line.replace("]","")
                line = line.replace(":","")
                split_line = line.split()
                Vec[int(split_line[0])] = float(split_line[1])
        return Vec

test_dir = os.getcwd()
cpu_count = os.cpu_count()

# get the list of test cases(folders)
dir_list = os.listdir(test_dir)
test_list = []
for test in dir_list:
    if os.path.isdir(os.path.join(test_dir, test)):
        test_list.append(os.path.join(test_dir, test))

print('Running following test:')
# print(test_list)

# compile the code in a different directory
debug_dir = os.path.join(test_dir, 'debug')
release_dir = os.path.join(test_dir, 'release')
if not os.path.exists(debug_dir):
    os.mkdir(debug_dir)
    
if not os.path.exists(release_dir):
    os.mkdir(release_dir)
    
cmd = 'cd ' +debug_dir + ' && cmake -DCMAKE_BUILD_TYPE="Debug" ../../ && make -j' + str(cpu_count)
sb.call(cmd, shell=True)

cmd = 'cd ' +release_dir + ' && cmake -DCMAKE_BUILD_TYPE="Release" ../../ && make -j' + str(cpu_count)
sb.call(cmd, shell=True)

# enter each directory
## perform the run the code.
## compare the results.
for test in test_list:
    cmd = 'mpirun -np ' + str(cpu_count) + ' ' + debug_dir + '/stop ' + test + '.prm'
    sb.call(cmd, shell=True)
    os.rmdir(test + '/results')
    cmd = 'mpirun -np ' + str(cpu_count) + ' ' + release_dir + '/stop ' + test + '.prm'
    sb.call(cmd, shell=True)
    os.rmdir(test + '/results')
    
os.rmdir(debug_dir)
os.rmdir(release_dir)
