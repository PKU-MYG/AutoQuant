"""Numerical kernels for block-wise PTQ.

These modules implement the per-layer math (weight quantizer, Hessian helpers,
GPTQ / GPTAQ error feedback, and ReQuant coordinate descent).

Every module here imports ``torch`` at import time and is only loaded lazily by
the algorithm drivers, so ``import auto_quant`` works without torch installed.
"""
