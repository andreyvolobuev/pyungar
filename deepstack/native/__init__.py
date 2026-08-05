"""Native C CFR solver extension.

Build:
    cd cfr_native
    gcc -O2 -shared -fPIC -DACCELERATE_NEW_LAPACK -framework Accelerate \
        -o libcfr.dylib cfr_solver.c

Usage:
    from deepstack.native.cfr_bridge import solve_native
"""
