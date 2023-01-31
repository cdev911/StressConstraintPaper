########################################################################
# SNOPT  GNUmakefile.in
########################################################################

#-----------------------------------------------------------------------

# Available modules:
#    src  examples  interfaces  mex  ampl
modules =  src examples interfaces
modsrc  = $(modules:%=$(srcdir)/%)


#-----------------------------------------------------------------------
# Compilers and linker flags
#-----------------------------------------------------------------------
FC           = /usr/bin/gfortran
FCFLAGS      = -O 
FCLIBS       =  -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-haswell/gcc-9.3.0/py-matplotlib-3.3.0-aocayjwnlsclpcvfxzvqcivnt656zfci/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-haswell/gcc-9.3.0/qhull-2020.1-7c45wsi5hfnblaa75xszarpssd2augqf/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-haswell/gcc-9.3.0/py-setuptools-49.2.0-3bibwuoap677phhfkw34dtbpbvxsuqrj/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-haswell/gcc-9.3.0/py-python-dateutil-2.8.0-ski23ftsxc7qeaitqzfjqoeyfkth766t/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-haswell/gcc-9.3.0/py-pyparsing-2.4.2-w6mqdt5admlcnw3rpmkn7dmkl7rmlf4b/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-haswell/gcc-9.3.0/py-pillow-7.0.0-ywwe64hup3hc7zsjzwbdssphz5jnem7y/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-haswell/gcc-9.3.0/libjpeg-turbo-2.0.4-epqfqopfffky4gvh56zee4lt3ijxwglb/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-haswell/gcc-9.3.0/py-numpy-1.19.1-r74cxf2q3sv7urjql2iq5rdq6ys4ised/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-haswell/gcc-9.3.0/openblas-0.3.10-hmlgo3wapmkpn3cj2domzjfa7z434jho/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-haswell/gcc-9.3.0/py-kiwisolver-1.1.0-mw5lfvvxymwskoefo7ke6tx2clxtlidt/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-haswell/gcc-9.3.0/py-cycler-0.10.0-abbddmb4lxdni522xqwhkzuffmycdfvy/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-haswell/gcc-9.3.0/py-six-1.14.0-hvwyqgvawx24ftufm6yx5eeyyyxiu2au/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-haswell/gcc-9.3.0/python-3.7.8-4lp6fjjb4jammmnuglykjs6mx34ihkft/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-haswell/gcc-9.3.0/sqlite-3.31.1-smvgryhulwkdbqvm5optpbcjcevn2rio/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-haswell/gcc-9.3.0/openssl-1.1.1g-urrk2nybfbrxw6vyilglbf2zn2eatwgs/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-haswell/gcc-9.3.0/libffi-3.3-vwmycxteseprmckzq6n3ni2f4ivuxs3r/lib64/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-haswell/gcc-9.3.0/libffi-3.3-vwmycxteseprmckzq6n3ni2f4ivuxs3r/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-haswell/gcc-9.3.0/gettext-0.20.2-vwmmw4qexpfowcqq4o4o2hujitbtix5r/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-haswell/gcc-9.3.0/libxml2-2.9.10-w27rjha53glcxfuqucdn4qksn5id5p3w/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-haswell/gcc-9.3.0/xz-5.2.5-dzzbk7kjcuzrkjuu3maioetmy2rwlymj/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-haswell/gcc-9.3.0/libiconv-1.16-54mcrzznxiikvpubq5xyqpfkcykfiuwq/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-haswell/gcc-9.3.0/gdbm-1.18.1-kmjdqghm5taadjwwysh335it75jwxagu/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-haswell/gcc-9.3.0/readline-8.0-qsjcemkpqaoxhx72rdti775qct4voppa/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-haswell/gcc-9.3.0/ncurses-6.2-k3exugl43c4qiba6qeixjlm5awrlf3wr/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-haswell/gcc-9.3.0/expat-2.2.9-f6fsmpqx3azjvqytrdyztspelz66inau/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-haswell/gcc-9.3.0/libbsd-0.10.0-5uu4eq62d5apgezw4wrflx7iugkblk65/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-haswell/gcc-9.3.0/freetype-2.10.1-wf745e3jil6t724papwm3hosifuapeho/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-haswell/gcc-9.3.0/libpng-1.6.37-3zosn3hkfza33uvxcxfoodosmmovaf33/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-haswell/gcc-9.3.0/zlib-1.2.11-j4wat75647blmpdi3jbvah5t4qdkgjvr/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-haswell/gcc-9.3.0/bzip2-1.0.8-c4rh3bg7afvksmghunog7b2bpfhxy3ot/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/dealii-9.2.0-zdgbqczzbi2d4m4bu2yxyivixq4sptzx/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/trilinos-12.18.1-flgyspjahyyhaizgee43bzxkgbznyo3m/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/mumps-5.3.3-glwg5pwouqc2ja3v5dyyb2uqmpcugczt/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/matio-1.5.13-bidf7pr3nubq3upncdbw5kvhkbzimrp6/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/glm-0.9.7.1-ag2eu3xbcb4eh6fxyft77tupbtuty23d/lib/x86_64-linux-gnu -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/glm-0.9.7.1-ag2eu3xbcb4eh6fxyft77tupbtuty23d/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/symengine-0.6.0-shofcd4jzn7kijyll5i77x2hjx7mctwh/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/mpc-1.1.0-dniikh7p4redsicol7y2c2kh4nqr4dhn/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/mpfr-4.0.2-uq5artb5jlkzvrixkzxw6btkq5yuwpcu/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/sundials-3.2.1-7tsavsfexsi7jmhg5ce7mfbrl4fvtnom/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/suite-sparse-5.7.2-7h3i62slmxj4mxw5aqsqdrwctgo2ecay/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/slepc-3.13.3-gdykbhhfplhdzbrrhkhuk4ta57oziix5/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/petsc-3.13.1-nitedt6nj26xund4h3lu3epmia6odmu4/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/superlu-dist-6.3.0-4tibt3hgqd32kxizjdyvymp2iddnlfwy/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/parmetis-4.0.3-qnzvpgpvaxliaw76yecf3qoaoatv62xs/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/hypre-2.18.2-4p5pol7rszaqrkjo2k2ly5mc6nqenumo/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/p4est-2.2-7rll2rzv32kxatsdkcgqgtdo7kh5dv5b/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/netlib-scalapack-2.1.0-4wfqxlour2rg4pj7iv6yqzzhaakf7cli/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/netcdf-cxx-4.2-6ybqi2v5spyk3xu62w7e3nbukrhlwfsl/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/netcdf-c-4.7.3-djgidkqbzl46g7hr6x5kz5yvq44jjxtl/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/nanoflann-1.2.3-bhndfjb3eth2oiy7kc44xs3w5qltqwpb/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/muparser-2.2.6.1-zudvuazzi2oigtzsq3ixmggu5gb54kcl/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/metis-5.1.0-aene2vvuincrglihb3zbg7du5qal5lfr/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/hdf5-1.10.6-b2rnlsawbq6xgwzfrkl6hovubp375jwz/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/gsl-2.5-dy4tq736eryhst56kn5jp4xj2xif34ik/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/gmsh-4.5.4-fcgqyo4cihrxoaqushswgq3ax3iax2f6/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/tetgen-1.5.0-tx5bgkchy3wxr6otzmdnftevedrcg6cg/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/oce-0.18.3-5meawio3oq42ihxo6jhuvtodvwu2wb2q/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/intel-tbb-2020.3-4uea4yoewooz7rgwye2ippln5kmg6lxp/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/netgen-5.3.1-w5r4opciecz23viujhau77fult6iz6w3/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/gmp-6.1.2-77cgajq4x2gcsga7ukevlh4i2d6wmqlm/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/ginkgo-1.1.1-b4fqdoh3urnxcitujrsluqzkx54vvgsw/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/assimp-4.0.1-lxeuulvqvwak2m2kub5ct5xqhj3mw4lr/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/boost-1.73.0-l5u57jfxhy3zorj2br3z4toqvipvxkid/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/bzip2-1.0.8-j6gerxrfkqjbgxxvc3v33xnfgh2mq3vt/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/arpack-ng-3.7.0-mds4af7juvgmqqtcqt6vjd633tqdxkju/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/openmpi-3.1.6-yojdjtcaga5vplv6uq2tflvt5ho6hmfo/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/hwloc-1.11.11-mozunuwrhxlmhxmcyrugspufzwn4wtch/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/numactl-2.0.12-ppx4mw53ix6fw24qcwd4dul2v6rehq3i/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/libxml2-2.9.10-cnxu3zinwhv2c7m5gtichrojuh5vhknj/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/zlib-1.2.11-cqck4xltqqtchm2vkfz3eatofh7qhbeq/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/xz-5.2.5-jaivkxu2ieufivxh5bnbfyqkttr7klok/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/libiconv-1.16-qxhrizf3i66677wt4fdbimbqgewwd35f/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/libpciaccess-0.13.5-fl4skrdhydibr7ggnzi3j63ok5oi7vk7/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/openblas-0.3.10-xdey5hk6l735jv732qe2u3hjmquupc35/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-7.4.0/gcc-9.3.0-br5twkcpsmhwtzgju22cnnx4xe6iav73/lib64/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-7.4.0/gcc-9.3.0-br5twkcpsmhwtzgju22cnnx4xe6iav73/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-7.4.0/zlib-1.2.11-o2viq7yriiaw6nwqpaa7ltpyzqkaonhb/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-7.4.0/mpc-1.1.0-wr6z6h2qx6zrkej3jplu6hjs7xhtvjvm/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-7.4.0/mpfr-3.1.6-7u2652a5ucglgpoytqoz2zxs5i5unyj5/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-7.4.0/isl-0.20-rgcxkmsybd276oresawzdw5rkq6obtpm/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-7.4.0/gmp-6.1.2-fz3lzqixnahwwqeqsxwevhek4eejmz3z/lib/../lib -L/usr/lib/gcc/x86_64-linux-gnu/7 -L/usr/lib/gcc/x86_64-linux-gnu/7/../../../x86_64-linux-gnu -L/usr/lib/gcc/x86_64-linux-gnu/7/../../../../lib -L/lib/x86_64-linux-gnu -L/lib/../lib -L/usr/lib/x86_64-linux-gnu -L/usr/lib/../lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-haswell/gcc-9.3.0/py-matplotlib-3.3.0-aocayjwnlsclpcvfxzvqcivnt656zfci/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-haswell/gcc-9.3.0/qhull-2020.1-7c45wsi5hfnblaa75xszarpssd2augqf/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-haswell/gcc-9.3.0/py-setuptools-49.2.0-3bibwuoap677phhfkw34dtbpbvxsuqrj/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-haswell/gcc-9.3.0/py-python-dateutil-2.8.0-ski23ftsxc7qeaitqzfjqoeyfkth766t/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-haswell/gcc-9.3.0/py-pyparsing-2.4.2-w6mqdt5admlcnw3rpmkn7dmkl7rmlf4b/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-haswell/gcc-9.3.0/py-pillow-7.0.0-ywwe64hup3hc7zsjzwbdssphz5jnem7y/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-haswell/gcc-9.3.0/libjpeg-turbo-2.0.4-epqfqopfffky4gvh56zee4lt3ijxwglb/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-haswell/gcc-9.3.0/py-numpy-1.19.1-r74cxf2q3sv7urjql2iq5rdq6ys4ised/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-haswell/gcc-9.3.0/openblas-0.3.10-hmlgo3wapmkpn3cj2domzjfa7z434jho/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-haswell/gcc-9.3.0/py-kiwisolver-1.1.0-mw5lfvvxymwskoefo7ke6tx2clxtlidt/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-haswell/gcc-9.3.0/py-cycler-0.10.0-abbddmb4lxdni522xqwhkzuffmycdfvy/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-haswell/gcc-9.3.0/py-six-1.14.0-hvwyqgvawx24ftufm6yx5eeyyyxiu2au/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-haswell/gcc-9.3.0/python-3.7.8-4lp6fjjb4jammmnuglykjs6mx34ihkft/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-haswell/gcc-9.3.0/sqlite-3.31.1-smvgryhulwkdbqvm5optpbcjcevn2rio/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-haswell/gcc-9.3.0/openssl-1.1.1g-urrk2nybfbrxw6vyilglbf2zn2eatwgs/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-haswell/gcc-9.3.0/libffi-3.3-vwmycxteseprmckzq6n3ni2f4ivuxs3r/lib64 -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-haswell/gcc-9.3.0/libffi-3.3-vwmycxteseprmckzq6n3ni2f4ivuxs3r/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-haswell/gcc-9.3.0/gettext-0.20.2-vwmmw4qexpfowcqq4o4o2hujitbtix5r/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-haswell/gcc-9.3.0/libxml2-2.9.10-w27rjha53glcxfuqucdn4qksn5id5p3w/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-haswell/gcc-9.3.0/xz-5.2.5-dzzbk7kjcuzrkjuu3maioetmy2rwlymj/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-haswell/gcc-9.3.0/libiconv-1.16-54mcrzznxiikvpubq5xyqpfkcykfiuwq/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-haswell/gcc-9.3.0/gdbm-1.18.1-kmjdqghm5taadjwwysh335it75jwxagu/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-haswell/gcc-9.3.0/readline-8.0-qsjcemkpqaoxhx72rdti775qct4voppa/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-haswell/gcc-9.3.0/ncurses-6.2-k3exugl43c4qiba6qeixjlm5awrlf3wr/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-haswell/gcc-9.3.0/expat-2.2.9-f6fsmpqx3azjvqytrdyztspelz66inau/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-haswell/gcc-9.3.0/libbsd-0.10.0-5uu4eq62d5apgezw4wrflx7iugkblk65/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-haswell/gcc-9.3.0/freetype-2.10.1-wf745e3jil6t724papwm3hosifuapeho/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-haswell/gcc-9.3.0/libpng-1.6.37-3zosn3hkfza33uvxcxfoodosmmovaf33/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-haswell/gcc-9.3.0/zlib-1.2.11-j4wat75647blmpdi3jbvah5t4qdkgjvr/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-haswell/gcc-9.3.0/bzip2-1.0.8-c4rh3bg7afvksmghunog7b2bpfhxy3ot/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/dealii-9.2.0-zdgbqczzbi2d4m4bu2yxyivixq4sptzx/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/trilinos-12.18.1-flgyspjahyyhaizgee43bzxkgbznyo3m/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/mumps-5.3.3-glwg5pwouqc2ja3v5dyyb2uqmpcugczt/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/matio-1.5.13-bidf7pr3nubq3upncdbw5kvhkbzimrp6/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/glm-0.9.7.1-ag2eu3xbcb4eh6fxyft77tupbtuty23d/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/symengine-0.6.0-shofcd4jzn7kijyll5i77x2hjx7mctwh/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/mpc-1.1.0-dniikh7p4redsicol7y2c2kh4nqr4dhn/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/mpfr-4.0.2-uq5artb5jlkzvrixkzxw6btkq5yuwpcu/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/sundials-3.2.1-7tsavsfexsi7jmhg5ce7mfbrl4fvtnom/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/suite-sparse-5.7.2-7h3i62slmxj4mxw5aqsqdrwctgo2ecay/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/slepc-3.13.3-gdykbhhfplhdzbrrhkhuk4ta57oziix5/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/petsc-3.13.1-nitedt6nj26xund4h3lu3epmia6odmu4/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/superlu-dist-6.3.0-4tibt3hgqd32kxizjdyvymp2iddnlfwy/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/parmetis-4.0.3-qnzvpgpvaxliaw76yecf3qoaoatv62xs/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/hypre-2.18.2-4p5pol7rszaqrkjo2k2ly5mc6nqenumo/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/p4est-2.2-7rll2rzv32kxatsdkcgqgtdo7kh5dv5b/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/netlib-scalapack-2.1.0-4wfqxlour2rg4pj7iv6yqzzhaakf7cli/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/netcdf-cxx-4.2-6ybqi2v5spyk3xu62w7e3nbukrhlwfsl/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/netcdf-c-4.7.3-djgidkqbzl46g7hr6x5kz5yvq44jjxtl/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/nanoflann-1.2.3-bhndfjb3eth2oiy7kc44xs3w5qltqwpb/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/muparser-2.2.6.1-zudvuazzi2oigtzsq3ixmggu5gb54kcl/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/metis-5.1.0-aene2vvuincrglihb3zbg7du5qal5lfr/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/hdf5-1.10.6-b2rnlsawbq6xgwzfrkl6hovubp375jwz/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/gsl-2.5-dy4tq736eryhst56kn5jp4xj2xif34ik/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/gmsh-4.5.4-fcgqyo4cihrxoaqushswgq3ax3iax2f6/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/tetgen-1.5.0-tx5bgkchy3wxr6otzmdnftevedrcg6cg/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/oce-0.18.3-5meawio3oq42ihxo6jhuvtodvwu2wb2q/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/intel-tbb-2020.3-4uea4yoewooz7rgwye2ippln5kmg6lxp/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/netgen-5.3.1-w5r4opciecz23viujhau77fult6iz6w3/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/gmp-6.1.2-77cgajq4x2gcsga7ukevlh4i2d6wmqlm/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/ginkgo-1.1.1-b4fqdoh3urnxcitujrsluqzkx54vvgsw/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/assimp-4.0.1-lxeuulvqvwak2m2kub5ct5xqhj3mw4lr/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/boost-1.73.0-l5u57jfxhy3zorj2br3z4toqvipvxkid/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/bzip2-1.0.8-j6gerxrfkqjbgxxvc3v33xnfgh2mq3vt/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/arpack-ng-3.7.0-mds4af7juvgmqqtcqt6vjd633tqdxkju/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/openmpi-3.1.6-yojdjtcaga5vplv6uq2tflvt5ho6hmfo/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/hwloc-1.11.11-mozunuwrhxlmhxmcyrugspufzwn4wtch/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/numactl-2.0.12-ppx4mw53ix6fw24qcwd4dul2v6rehq3i/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/libxml2-2.9.10-cnxu3zinwhv2c7m5gtichrojuh5vhknj/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/zlib-1.2.11-cqck4xltqqtchm2vkfz3eatofh7qhbeq/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/xz-5.2.5-jaivkxu2ieufivxh5bnbfyqkttr7klok/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/libiconv-1.16-qxhrizf3i66677wt4fdbimbqgewwd35f/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/libpciaccess-0.13.5-fl4skrdhydibr7ggnzi3j63ok5oi7vk7/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/openblas-0.3.10-xdey5hk6l735jv732qe2u3hjmquupc35/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-9.3.0/adol-c-2.7.2-qouyomoowv6p3wtvjzyqym3lxacf66mx/lib64 -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-7.4.0/gcc-9.3.0-br5twkcpsmhwtzgju22cnnx4xe6iav73/lib64 -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-7.4.0/gcc-9.3.0-br5twkcpsmhwtzgju22cnnx4xe6iav73/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-7.4.0/zlib-1.2.11-o2viq7yriiaw6nwqpaa7ltpyzqkaonhb/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-7.4.0/mpc-1.1.0-wr6z6h2qx6zrkej3jplu6hjs7xhtvjvm/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-7.4.0/mpfr-3.1.6-7u2652a5ucglgpoytqoz2zxs5i5unyj5/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-7.4.0/isl-0.20-rgcxkmsybd276oresawzdw5rkq6obtpm/lib -L/calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-7.4.0/gmp-6.1.2-fz3lzqixnahwwqeqsxwevhek4eejmz3z/lib -L/usr/lib/gcc/x86_64-linux-gnu/7/../../.. -lgfortran -lm -lquadmath

CC           = /calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-7.4.0/gcc-9.3.0-br5twkcpsmhwtzgju22cnnx4xe6iav73/bin/gcc
CFLAGS       = -O 

CXX          = /calculate/cdev/software/spack-dealii-9.2.0/opt/spack/linux-ubuntu18.04-x86_64/gcc-7.4.0/gcc-9.3.0-br5twkcpsmhwtzgju22cnnx4xe6iav73/bin/g++
CXXFLAGS     = -O

LDFLAGS      = 

LTFLAGS      = --quiet

matlab       = no
MATLABDIR    = 
MEX          = 
MEXFLAGS     = -O

amplDIR      = /calculate/cdev/Documents/GIT/StructuralOptimization/snopt/snopt7/ampl/solvers
amplBLD      = no

F2C          = 
F2COPTS      = -ec -ARw8 -Nn802 -Nq300 -Nx400
F2CINCLUDE   = 
F2CLIBRARY   = 
f2cBLD       = no
f2c_enabled  = no

c_enabled    = yes
cpp_enabled  = yes

#-----------------------------------------------------------------------
# Location of external libraries
#-----------------------------------------------------------------------

blas         = yes
ifeq ($(blas),yes)
  blasLIB    = -L/usr/lib/x86_64-linux-gnu -lblas
endif

shared       = yes
static       = yes

#-----------------------------------------------------------------------

SHELL        = /bin/bash
LIBTOOL      = $(SHELL) $(top_builddir)/libtool
LIBTOOL_DEPS = /calculate/cdev/Documents/GIT/StructuralOptimization/snopt/snopt7/config/ltmain.sh
INSTALL      = /usr/bin/install -c

prefix       = /calculate/cdev/Documents/GIT/StructuralOptimization/snopt/install
exec_prefix  = ${prefix}
datarootdir  = ${prefix}/share
datadir      = ${datarootdir}
bindir       = ${exec_prefix}/bin
libdir       = ${exec_prefix}/lib
incdir       = ${prefix}/include
mandir       = ${datarootdir}/man
srcdir       = /calculate/cdev/Documents/GIT/StructuralOptimization/snopt/snopt7

top_srcdir   = /calculate/cdev/Documents/GIT/StructuralOptimization/snopt/snopt7
top_builddir = .

#-----------------------------------------------------------------------

LIBDIR       = $(top_builddir)/lib
INCDIR       = $(top_builddir)/include
MODDIR       = $(top_builddir)/mod
BINDIR       = $(top_builddir)/bin

SRCDIR       = $(top_srcdir)/src
OBJDIR       = $(top_builddir)/src

EX_SRCDIR    = $(top_srcdir)/examples
EX_OBJDIR    = $(top_builddir)/examples

AMPL_TOPSRC  = $(top_srcdir)/ampl
AMPL_TOPOBJ  = $(top_builddir)/ampl

MATDIR       = $(top_srcdir)/matlab

MEX_SRCDIR   = $(top_srcdir)/mex
MEX_OBJDIR   = $(top_builddir)/mex

#-----------------------------------------------------------------------

F2CSRCDIR    = $(top_srcdir)/csrc
F2COBJDIR    = $(top_builddir)/csrc

F2CEX_SRCDIR = $(top_srcdir)/cexamples
F2CEX_OBJDIR = $(top_builddir)/cexamples

CMEX_SRCDIR  = $(top_srcdir)/cmex
CMEX_OBJDIR  = $(top_builddir)/cmex

F2C_SRCDIR   = $(top_srcdir)/f2c/src
F2CL_SRCDIR  = $(top_srcdir)/f2c/libf2c

F2C_DIR      = ${top_builddir}/f2c
F2C_OBJDIR   = $(F2C_DIR)/src
F2CL_OBJDIR  = $(F2C_DIR)/libf2c

MODLOC       = -J$(MODDIR)
MODINC       = -I$(MODDIR)
MODFLAGS     = $(MODLOC) $(MODINC)

#-----------------------------------------------------------------------

COMPILE_F    = $(LIBTOOL) --mode=compile --tag=FC  $(LTFLAGS) $(FC)
LINK_F       = $(LIBTOOL) --mode=link    --tag=FC  $(LTFLAGS) $(FC)

COMPILE_C    = $(LIBTOOL) --mode=compile --tag=CC  $(LTFLAGS) $(CC)
LINK_C       = $(LIBTOOL) --mode=link    --tag=CC  $(LTFLAGS) $(CC)

COMPILE_CXX  = $(LIBTOOL) --mode=compile --tag=CXX $(LTFLAGS) $(CXX)
LINK_CXX     = $(LIBTOOL) --mode=link    --tag=CXX $(LTFLAGS) $(CXX)

LINK_MEX     = $(LIBTOOL) --mode=link    --tag=CC  $(LTFLAGS) $(MEX)

CLEAN        = $(LIBTOOL) --mode=clean     $(LTFLAGS)
INSTALL_LIB  = $(LIBTOOL) --mode=install   $(LTFLAGS) $(INSTALL)
FINISH       = $(LIBTOOL) --mode=finish    $(LTFLAGS)
UNINSTALL    = $(LIBTOOL) --mode=uninstall $(LTFLAGS)

#-----------------------------------------------------------------------
# Library names
VERSION       = 7.5-1.1
SNOPTLIBS     = snopt7
SQOPTLIBS     = sqopt7

SNOPTLIBS_LA  = $(LIBDIR)/lib$(SNOPTLIBS).la
SQOPTLIBS_LA  = $(LIBDIR)/lib$(SQOPTLIBS).la

SNOPTLIBS_INS  = $(libdir)/lib$(SNOPTLIBS).la
SQOPTLIBS_INS  = $(libdir)/lib$(SQOPTLIBS).la

SNOPT_LIBS       = -L$(LIBDIR) -l$(SNOPTLIBS) $(LDFLAGS) $(blasLIB)
SNOPT_CPP_LIBS   = -L$(LIBDIR) -l$(SNOPTLIBS)_cpp -l$(SNOPTLIBS) $(LDFLAGS) $(blasLIB)
SNOPT_C_LIBS     = -L$(LIBDIR) -l$(SNOPTLIBS)_c -l$(SNOPTLIBS) $(LDFLAGS) $(blasLIB)

#-----------------------------------------------------------------------

all: lib_snopt

snopt: lib_snopt
sqopt: lib_sqopt
interface:
c:
cpp:
ampl:
matlab:

#-----------------------------------------------------------------------

install: install_snopt install_sqopt
uninstall: uninstall_snopt uninstall_sqopt

install_snopt: lib_snopt $(libdir)
	$(INSTALL_LIB) $(SNOPTLIBS_LA) $(libdir)
	$(FINISH) $(libdir)

uninstall_snopt:
	$(UNINSTALL) rm -f $(SNOPTLIBS_INS)
	$(CLEAN) rm -f $(SNOPTLIBS_LA)

#-----------------------------------------------------------------------

install_sqopt: lib_sqopt $(libdir)
	$(INSTALL_LIB) $(SQOPTLIBS_LA) $(libdir)
	$(FINISH) $(libdir)

uninstall_sqopt:
	$(UNINSTALL) rm -f $(SQOPTLIBS_INS)
	$(CLEAN) rm -f $(SQOPTLIBS_LA)

#-----------------------------------------------------------------------
include $(patsubst %,%/Submakefile,$(modsrc))
#-----------------------------------------------------------------------

lib_snopt: src_snopt $(LIBDIR) $(SNOPTLIBS_LA)

$(SNOPTLIBS_LA): $(SNSRC_LO)
	$(LINK_F) $(LDFLAGS) $(FCFLAGS) -o $@ $^ -rpath $(libdir)

#-----------------------------------------------------------------------

lib_sqopt: src_sqopt $(LIBDIR) $(SQOPTLIBS_LA)

$(SQOPTLIBS_LA): $(SQSRC_LO)
	$(LINK_F) $(LDFLAGS) $(FCFLAGS) -o $@ $^ -rpath $(libdir)

#-----------------------------------------------------------------------
ifeq ($(f2cBLD),yes)
include $(patsubst %,%/Submakefile,$(srcdir)/f2c)
else
all_f2c:
endif

#-----------------------------------------------------------------------

clean:
veryclean:

distclean: veryclean
	-rm -rf $(LIBDIR) $(BINDIR) $(INCDIR) $(MODDIR)
	-rm -f config.cache config.log config.status GNUmakefile libtool

libtool: $(LIBTOOL_DEPS)
	$(SHELL) ./config.status libtool

config.status:  $(top_srcdir)/configure
	./config.status --recheck

GNUmakefile: $(top_srcdir)/GNUmakefile.in $(top_builddir)/config.status
	./config.status

$(top_builddir):
	if [ ! -d $(top_builddir) ]; then mkdir $@; fi

$(incdir):
	if [ ! -d $(incdir) ]; then mkdir -p $@; fi

$(libdir):
	echo $(libdir)
	if [ ! -d $(libdir) ]; then mkdir -p $@; fi

$(LIBDIR): $(top_builddir)
	if [ ! -d $(LIBDIR) ]; then mkdir $@; fi

mod_dir: $(top_builddir)
	if [ ! -d $(MODDIR) ]; then mkdir $(MODDIR); fi

bin_dir: $(top_builddir)
	if [ ! -d $(BINDIR) ]; then mkdir $(BINDIR); fi

$(INCDIR): $(top_builddir)
	if [ ! -d $(INCDIR) ]; then mkdir $@; fi

.SUFFIXES:

check: examples
	@echo "Checking the installation.  This may take a while..."
ifneq ($(EX_SRCDIR),$(EX_OBJDIR))
	@-cp ${EX_SRCDIR}/check ${EX_SRCDIR}/runLP ${EX_OBJDIR}/;
endif
	@cd ${EX_OBJDIR}; ./check > check.log;
#	@cd ${EX_OBJDIR}; rm -f ./check.log; $(foreach ex,$(_EXE),./$(ex) >> ./check.log;)
ifneq ($(EX_SRCDIR),$(EX_OBJDIR))
	@-rm ${EX_OBJDIR}/check ${EX_OBJDIR}/runLP;
endif
	@grep EXIT ${EX_SRCDIR}/check.log0 > /tmp/EXITs0.txt
	@grep EXIT ${EX_OBJDIR}/check.log  > /tmp/EXITs.txt
	@echo " "
	@echo "Comparing expected EXIT messages  (from examples/check.log0)"
	@echo "with those from this installation (from examples/check.log )"
	@echo "The differences are listed in /tmp/EXITdiffs.txt"
	@echo "      0 /tmp/EXITdiffs.txt    is good news (no differences)"
	@echo " "
	@diff  /tmp/EXITs0.txt /tmp/EXITs.txt > /tmp/EXITdiffs.txt
	@wc -l /tmp/EXITdiffs.txt


help:
	@echo " "
	@echo "Options for makefile"
	@echo "  all:  build everything enabled"
	@echo "  snopt: build SNOPT Fortran library"
	@echo "  interface: build SNOPT Fortran library and C/C++ interface"
	@echo "  c: build C interface only"
	@echo "  cpp: build C++ interface only"
	@echo " "
	@echo "  examples: compile the examples"
	@echo " "
	@echo "  check: check examples are running correctly"
	@echo " "
	@echo "  clean: remove all .o files"
	@echo "  veryclean: remove all .o files and executables"
	@echo "  distclean: remove all configured files, build objects, and executables"
	@echo " "
	@echo "  install: install libraries to specified location"
	@echo "  uninstall: uninstall libraries"


.PHONY: all matlab examples interface sqopt snopt lib_sqopt lib_snopt \
        install uninstall check clean veryclean distclean help
