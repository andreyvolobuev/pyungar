#!/usr/bin/env python3
"""TDD: adaptive batch size by pot for batched generation.

Measured (box, CUDA):
  4090 small pot 300 (deep):   N=8 -> 208/h, N=16 -> 315/h
  4090 big pot 18000 (shallow):N=8 -> 1136/h, N=16 -> 825/h
  5090 small pot 300 (deep):   N=16 -> 361/h, N=32 -> 493/h
  5090 big pot 18000 (shallow):N=8 -> 1492/h, N=16 -> 1416/h
=> small/deep pots want the FULL batch (16 on 4090, 32 on 5090);
   big/shallow pots are fastest at an ABSOLUTE small N=8 (both GPUs).
"""
from deepstack.datagen.batched_gen import batch_n_for_pot


def check(name, cond):
    print(("  PASS " if cond else "  FAIL ") + name)
    assert cond, name


check("small pot (300) keeps full batch @16", batch_n_for_pot(300, 16) == 16)
check("small pot (300) keeps full batch @32", batch_n_for_pot(300, 32) == 32)
check("mid pot (4000) keeps full batch", batch_n_for_pot(4000, 16) == 16)
check("big pot (18000) -> 8 from base 16", batch_n_for_pot(18000, 16) == 8)
check("big pot (18000) -> 8 from base 32 (5090)", batch_n_for_pot(18000, 32) == 8)
check("big pot floors at >=1", batch_n_for_pot(18000, 1) >= 1)
print("all adaptive-batch checks passed")
