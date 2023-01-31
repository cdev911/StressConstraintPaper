#!/usr/bin/env python3

import argparse

import os
import sys

import matplotlib.pyplot as plt
import csv
from itertools import cycle

# parse arguments
parser = argparse.ArgumentParser()
parser.add_argument('-f' , '--file' , help="CSV file name. " , required = True)
parser.add_argument('-x' , '--x_axis' , help="Which is the x axis column" , type=int , required = True)
parser.add_argument('-y' , '--y_axis' , help="Which is the x axis column" , type=int , nargs="+", required = True)

args = parser.parse_args()

x = []
ys = [[]]
y_labels = []
# x_label

with open(args.file,'r') as csvfile:
    plots = csv.reader(csvfile, delimiter=',')
    ignore_this_row = True
    for row in plots:
        if(ignore_this_row):
            ignore_this_row = False
            x_label = row[args.x_axis]
            for idx, y_ax in enumerate(args.y_axis):
                y_labels.append(row[y_ax])
                ys.append([])
            continue

        x.append(float(row[args.x_axis]))
        for idx, y_ax in enumerate(args.y_axis):
            ys[idx].append(float(row[y_ax]))


colors=['r', 'g', 'b', 'y', 'k', 'c', 'm']
color_pool = cycle(colors)

markers=['x', 'o', '^', 's', '*']
marker_pool = cycle(markers)

axes = []
lns = []
fig = plt.figure()

for idx, y_ax in enumerate(args.y_axis):
    ax = fig.add_subplot()
    if idx == 0:
        ax.set_xlabel(x_label)
    else:
        ax = axes[0].twinx()
        ax.spines['right'].set_position(('outward', idx*50))

    clr = next(color_pool)
    mark = next(marker_pool)

    ax.set_ylabel(y_labels[idx], color=clr)
    ax.tick_params(axis='y', labelcolor=clr, direction='out', pad=0.0)        

    p, = ax.plot(x, ys[idx], label=y_labels[idx], color=clr, marker=mark)
    lns.append(p)
    
    axes.append(ax)

axes[0].legend(handles=lns, loc='best')
axes[0].grid(True, which='both', axis='x')
fig.tight_layout()  # otherwise the right y-label is slightly clipped
plt.draw()
plt.show()