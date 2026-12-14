# LaDCast core

`DCAE.py`, `LaDCast_3D_model.py`, `embeddings.py` and `sphere_conv.py` come from
[tonyzyl/ladcast](https://github.com/tonyzyl/ladcast) at commit `112143fa9021bfb1f0d9a828bb70863850938ca0`.
See the source headers, upstream license notice and included license texts.

The local changes switch project imports to relative imports, supply APIs missing
in diffusers 0.30.3, and explicitly disable autocast around original FP32 operations.
Polar convolution builds flipped kernels without mutating parameters, so the pole rows retain their gradients.
The training wrapper is outside this directory.
