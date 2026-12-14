# PreDiff 的 Multi-STL 降水训练

```bash
python main.py --train -mod prediff -dc prediff -ex prediff_tp -gpus 0 -b 2
python main.py --test -ex prediff_tp -gpus 0 -b 2
```

当前路径沿用已有 Multi-STL Cuboid Transformer 结构和权重键，使用 WeatherBench 的 `tp`，输入和预测各 12 个逐小时帧。网络源码和所需工具已内置。默认训练于数据标准化空间，使用完整 DDPM 或跨步 DDIM 采样。采样步数小于训练噪声步数时，结果会因跨步调度修正而变化。

`System` 按集合均值计算物理量指标。`sample_ensemble()` 可返回完整成员，由 `models.PreDiff.utils.ensemble_crps` 计算 CRPS。模型配置类可读取 `models/PreDiff/configs/<配置名>.json` 调整成员数与采样步数。

本地扩散模型可配置冻结的 diffusers VAE。使用 `prediff_vae_ckpt_path` 指向与配置结构匹配的纯 VAE 权重。优化器只更新扩散阶段。论文的 SEVIR-LR、VAE 训练与知识对齐流程属于独立复现路径。

[PreDiff 论文](https://papers.neurips.cc/paper_files/paper/2023/hash/f82ba6a6b981fbbecf5f2ee5de7db39c-Abstract-Conference.html)
