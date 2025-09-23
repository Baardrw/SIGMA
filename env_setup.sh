#!/bin/bash

export BASE_PATH="/shared/src/ActsGpuSegmentFitter"
export BUILD_PATH="${BASE_PATH}/build"
export SOURCE_PATH="${BASE_PATH}/src/acts"

# LCG setup
lcg_release=LCG_105
lcg_compiler=gcc13
lcg_os=el9
lcg_platform=x86_64-${lcg_os}-${lcg_compiler}-opt
lcg_view=/cvmfs/sft.cern.ch/lcg/views/${lcg_release}/${lcg_platform}

echo "Setting up LCG environment..."
source ${lcg_view}/setup.sh
echo $lcg_view


# Update paths for the build (keep LCG's modifications to PATH and LD_LIBRARY_PATH)
export LD_LIBRARY_PATH="${BUILD_PATH}:${LD_LIBRARY_PATH}" 
export LD_LIBRARY_PATH="${BUILD_PATH}/build/lib64:${LD_LIBRARY_PATH}" 
export ROOT_INCLUDE_PATH="${BUILD_PATH}/include:${ROOT_INCLUDE_PATH}"
export ROOT_INCLUDE_PATH="${BUILD_PATH}/build/include:${ROOT_INCLUDE_PATH}"
export PATH="${BUILD_PATH}/bin:${PATH}"
export PATH="${BUILD_PATH}build/bin:${PATH}"



# Optional: If you want to completely restore PATH and LD_LIBRARY_PATH to pre-LCG state
# and then only add your specific directories, uncomment these lines:
# export PATH="$SAVED_PATH"
# export LD_LIBRARY_PATH="$SAVED_LD_LIBRARY_PATH"
# export LD_LIBRARY_PATH="${INSTALL_DIR}/lib:${LD_LIBRARY_PATH}" 
# export PATH="${INSTALL_DIR}/bin:${PATH}"

#lsetup "views LCG_107a_ATLAS_9 x86_64-el9-gcc13-opt"
# source /cvmfs/sft.cern.ch/lcg/views/LCG_105/x86_64-el9-gcc13-opt/setup.sh

source ${BUILD_PATH}/build/python/setup.sh
