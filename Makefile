AMREX_HOME ?= $(HOME)/amrex
HDF5_HOME ?= /usr/lib/x86_64-linux-gnu/hdf5/openmpi

DEBUG = FALSE
COMP = gnu
CXXSTD = c++23
DIM = 3
USE_PARTICLES = TRUE
USE_MPI = TRUE
USE_OMP = FALSE
USE_CUDA = FALSE
USE_HIP = FALSE
USE_HDF5 = TRUE
PRECISION = DOUBLE
TINY_PROFILE = TRUE
PROFILE = FALSE
# Use matrices for curl B
USE_CURLB_MATRIX = FALSE
# Use matrices for curl E
USE_CURLE_MATRIX = FALSE
# Use matrices for current due to E (mass matrices)
USE_CURRENT_MATRIX = FALSE
# Use current-free system as gmres preconditioner
USE_CURRENT_FREE_PRECOND = TRUE

include Make.package
include $(AMREX_HOME)/Tools/GNUMake/Make.defs
include $(AMREX_HOME)/Src/AmrCore/Make.package
include $(AMREX_HOME)/Src/Base/Make.package
include $(AMREX_HOME)/Src/Boundary/Make.package
include $(AMREX_HOME)/Src/Particle/Make.package
include $(AMREX_HOME)/Src/LinearSolvers/Make.package

ifeq ($(USE_CURLB_MATRIX),TRUE)
    DEFINES += -DUSE_CURLB_MATRIX=1
else
    DEFINES += -DUSE_CURLB_MATRIX=0
endif
ifeq ($(USE_CURLE_MATRIX),TRUE)
    DEFINES += -DUSE_CURLE_MATRIX=1
else
    DEFINES += -DUSE_CURLE_MATRIX=0
endif
ifeq ($(USE_CURRENT_MATRIX),TRUE)
    DEFINES += -DUSE_CURRENT_MATRIX=1
else
    DEFINES += -DUSE_CURRENT_MATRIX=0
endif
ifeq ($(USE_CURRENT_FREE_PRECOND),TRUE)
    DEFINES += -DUSE_CURRENT_FREE_PRECOND=1
else
    DEFINES += -DUSE_CURRENT_FREE_PRECOND=0
endif

include $(AMREX_HOME)/Tools/GNUMake/Make.rules

test_dir = $(shell dirname $(realpath $(firstword $(MAKEFILE_LIST))))
test_name = $(shell basename $(test_dir))

t: test
test: aPICtest
aPICtest: ok

ok: $(executable) Makefile
	@cd $(test_dir) && echo -n RUN $(test_name)"...  " && ./$< > /dev/null && touch ok && echo ok

c: aPICclean
aPICclean: clean
	rm -f $(test_dir)/ok
