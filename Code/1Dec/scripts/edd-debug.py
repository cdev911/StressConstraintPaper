#/usr/bin python

import os
import sys
import numpy as np

import matplotlib.pyplot as plt


# This function should read the data in a list of files and return 3 np.array and the size namely
# row, col, value
def read_sparse_matrix_file(matFiles):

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




# Given a rwo, col and data, this fucntion will return a matrix
def initilize_matrix(row, col, value, M, N):
    Mat = np.zeros((M,N))
    for i, val in enumerate(value):
        Mat[int(row[i]), int(col[i])] = float(val)
    return Mat


# Given a list of files, a vector will be created a vector from these files.
# 2 cases here.
# Only 1 file: number of entries is the number of lines. Only data in each line
# More than 1 file: number of entries in written in first line. Each line has index and data
def initilize_vector_from_files(vecFiles):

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


rhs_files_np1 = ['rhs-n1-p0.vec']
rhs_files_np4 = ['rhs-n4-p0.vec','rhs-n4-p1.vec','rhs-n4-p2.vec','rhs-n4-p3.vec']
rhs_vec_np1 = initilize_vector_from_files(rhs_files_np1)
rhs_vec_np4 = initilize_vector_from_files(rhs_files_np4)
diff_rhs = rhs_vec_np4 - rhs_vec_np1

plt.plot(diff_rhs, 'r')
# plt.show()


mat_files_np1 = ['matrix-n1-p0.mat']
mat_files_np4 = ['matrix-n2-p0.mat','matrix-n2-p1.mat']
# mat_files_np4 = ['matrix-n4-p0.mat','matrix-n4-p1.mat','matrix-n4-p2.mat','matrix-n4-p3.mat']
row, col, value, M, N = read_sparse_matrix_file(mat_files_np1)
# np.set_printoptions(threshold=np.inf)
mat_np1 = initilize_matrix(row, col, value, M, N)
mat_np1[np.diag_indices_from(mat_np1)] = 0.
mat_np1_sq = mat_np1**2
row, col, value, M, N = read_sparse_matrix_file(mat_files_np4)
mat_np4 = initilize_matrix(row, col, value, M, N)
mat_np4[np.diag_indices_from(mat_np4)] = 0.
mat_np4_sq = mat_np4**2

mat_diff = mat_np1_sq - mat_np4_sq

# print("Values bigger than 10 =", mat_diff[mat_diff>0.0001])
non_zeros = np.nonzero(mat_diff>0.0001)
print('non_zeros[0][it]', 'non_zeros[1][it]' , ' = ' , 'mat_np1' , '|' , 'mat_np4' )
for it, buu in enumerate(non_zeros[0]):
    print(non_zeros[0][it], non_zeros[1][it] , ' = ' , mat_np1[non_zeros[0][it], non_zeros[1][it]] , '|' , mat_np4[non_zeros[0][it], non_zeros[1][it]] )


plt.imshow(mat_diff, origin="lower", cmap='Greys', interpolation='nearest')
plt.colorbar()

fig = plt.figure()
ax1 = fig.add_subplot(121)
# Bilinear interpolation - this will look blurry
cax1 = ax1.imshow(mat_np1_sq, interpolation='nearest', cmap='Greys',origin="lower")
ax1.title.set_text('Np1')
fig.colorbar(cax1)

ax2 = fig.add_subplot(122)
# 'nearest' interpolation - faithful but blocky
cax2 = ax2.imshow(mat_np4_sq, interpolation='nearest', cmap='Greys',origin="lower")
ax2.title.set_text('Np4')
fig.colorbar(cax2)

plt.show()
