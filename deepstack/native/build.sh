#!/usr/bin/env bash
# Build the native CFR solver next to this script, where cfr_bridge.py looks
# for it. The build command used to live only inside an ImportError message.
#
#   bash deepstack/native/build.sh            # with GPU offload
#   CFR_METAL=0 bash deepstack/native/build.sh  # CPU only
#
# At runtime CFR_GPU=0 disables the GPU without rebuilding.
set -euo pipefail
cd "$(dirname "$0")"

case "$(uname -s)" in
  Darwin)
    if [ "${CFR_METAL:-1}" = "1" ]; then
      gcc -O2 -shared -fPIC -DACCELERATE_NEW_LAPACK -DCFR_USE_METAL \
          -ffp-contract=off -fobjc-arc \
          -framework Accelerate -framework Metal \
          -framework MetalPerformanceShaders -framework Foundation \
          -o libcfr.dylib cfr_solver.c cfr_metal.m
    else
      gcc -O2 -shared -fPIC -DACCELERATE_NEW_LAPACK -ffp-contract=off \
          -framework Accelerate -o libcfr.dylib cfr_solver.c
    fi
    echo "built libcfr.dylib"
    ;;
  Linux)
    gcc -O3 -march=native -fopenmp -shared -fPIC -ffp-contract=off \
        -Wl,--no-as-needed -lmkl_rt -o libcfr.so cfr_solver.c
    echo "built libcfr.so"
    ;;
  *)
    echo "unsupported platform: $(uname -s)" >&2
    exit 1
    ;;
esac
