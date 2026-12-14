# TianXing-S2S core

The coupled denoiser comes from [yuxuan-9909/TianXing-S2S](https://github.com/yuxuan-9909/TianXing-S2S) at commit `5159a4199f75f45d8f8bf06aa74621cc3786d077` under the MIT license.
The Sana linear-attention processor comes from [diffusers v0.32.2](https://github.com/huggingface/diffusers/blob/v0.32.2/src/diffusers/models/attention_processor.py) under Apache 2.0.
Local changes supply the normalization and attention APIs for diffusers 0.30.3 and use optional non-reentrant gradient checkpointing during training.

The patch embedding builds positions on the configured rectangular grid and retains its projection keys.
