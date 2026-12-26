"""Running AutoQuant checkpoints inside vLLM, with every transform and quantizer their weights were made for.

* :mod:`~auto_quant.serving.plan`: what a checkpoint needs, read back from the wrappers the HF loader restores;
* :mod:`~auto_quant.serving.rows`: the arithmetic on the rows of an activation, also split over tensor parallel ranks;
* :mod:`~auto_quant.serving.rows_triton`: the same in fused GPU kernels;
* :mod:`~auto_quant.serving.vllm_plugin`: the vLLM quantization method, found by vLLM through its plugin entry point.

Weights and activations keep their floating-point type: this is the fake quantization of the evaluation, not low-bit
arithmetic, and neither faster nor smaller than the original model.
"""
