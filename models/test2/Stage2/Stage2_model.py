"""Stage2 的组合网络：来源预测的平均值，加上本阶段学习的修正量。

来源模块由训练框架先加载，再通过 sources 字典注入；本文件只定义计算连接。
来源配置、工程名和 checkpoint 选择均不进入这里，便于替换任一阶段的网络实现。
"""

import torch
from torch import nn


class Stage2Net(nn.Module):
    """把一个或多个冻结来源当作子网络，训练自己的 refiner。

    sources 的键为调用方声明的阶段名/别名，值为已构建好的 nn.Module。
    示例要求来源都能接受同一份 x，且输出的 Tout、Cout、H、W 与当前网络兼容。
    调用方负责冻结来源参数；本网络负责前向连接及保持来源的 eval 状态。
    """

    # 所有 sources.* 参数和 buffer 属于来源工程，当前阶段保存时必须排除。
    # 归属按模块路径判断，不以 requires_grad 判断，避免误删本工程自己的冻结参数。
    external_state_prefixes = ("sources.",)

    def __init__(self, configs, sources):
        """使用当前阶段配置构建 refiner，来源网络继续持有各自的配置和权重。"""
        super().__init__()
        if not sources:
            raise ValueError("Stage2Net requires explicitly supplied source networks")
        # 普通 Python 字典不注册子模块；ModuleDict 让 .to()、状态遍历等看到来源网络。
        # 注册也会让来源进入整网 state_dict，所以训练类必须配套保存过滤。
        self.sources = nn.ModuleDict(sources)
        self.tin, self.tout = map(int, configs.total_seq)
        self.cin, self.cout = len(configs.in_category), len(configs.out_category)
        hidden, kernel = int(configs.hidden_channels), int(configs.kernel_size)
        if min(hidden, kernel) <= 0 or kernel % 2 != 1:
            raise ValueError("Positive hidden_channels and an odd kernel_size are required")
        # 特征通道 = 历史输入 Tin*Cin + K 份来源预测各自的 Tout*Cout。
        channels = self.tin * self.cin + len(self.sources) * self.tout * self.cout
        self.refiner = nn.Sequential(nn.Conv2d(channels, hidden, kernel, padding=kernel // 2),
                                     nn.BatchNorm2d(hidden), nn.GELU(),
                                     nn.Conv2d(hidden, self.tout * self.cout, kernel, padding=kernel // 2))

    def train(self, mode=True):
        """当前阶段可切换 train/eval，来源始终使用 eval。

        ModelLoader 子类已经锁定 eval；这里也兼容调试时直接注入的原始冻结网络。
        eval 只管理运行模式，不能代替调用方对来源执行 requires_grad_(False)。
        """
        super().train(mode)
        for source in self.sources.values():
            source.eval()
        return self

    def forward(self, x):
        """使用来源的最终预测张量生成当前阶段预测，不读取工程或配置文件。

        输入 x: [B, Tin, Cin, H, W]。
        每个来源输出: [B, Tout, Cout, H, W]。
        输出: mean(来源预测) + refiner(拼接特征) 恢复后的修正量。
        """
        b, t, c, h, w = x.shape
        if (t, c) != (self.tin, self.cin):
            raise ValueError(f"Expected T,C={(self.tin, self.cin)}, got {(t, c)}")
        # 每个来源接收相同的历史输入；字典顺序决定拼接后的通道顺序。
        # 不使用 no_grad/detach，保留需要时从来源输入回传到上游可训练模块的路径。
        predictions = [source(x) for source in self.sources.values()]
        # 仅合并时间和变量维，沿通道维拼接，空间 H、W 保持不变。
        features = torch.cat([x.reshape(b, t * c, h, w)] +
                             [value.reshape(b, self.tout * self.cout, h, w) for value in predictions], dim=1)
        # refiner 只生成修正量，训练损失由训练框架对最终预测计算。
        delta = self.refiner(features).reshape(b, self.tout, self.cout, h, w)
        # 单来源时基础项就是 Stage1 预测；多来源时对这些预测逐元素取平均。
        return torch.stack(predictions).mean(dim=0) + delta


if __name__ == "__main__":
    import json
    from pathlib import Path
    import sys
    from types import SimpleNamespace

    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from models.test2.Stage1.Stage1_model import Stage1Net

    # 只调试网络连接，不读取真实工程；随机种子用于方便重复比较。
    torch.manual_seed(7)
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 来源与当前阶段采用独立配置，隐藏通道数不同也能连接，避免依赖参数被错误合并。
    source_configs = SimpleNamespace(
        total_seq=[2, 3], in_category=["tp"], out_category=["tp"],
        hidden_channels=5, kernel_size=3,
    )
    configs = SimpleNamespace(
        total_seq=[2, 3], in_category=["tp"], out_category=["tp"],
        hidden_channels=12, kernel_size=3,
    )
    batch_size, height, width = 2, 8, 8
    # 此处来源是随机初始化的原始网络，因此显式冻结；正常训练由 ModelLoader 负责。
    source = Stage1Net(source_configs).requires_grad_(False).eval()
    model = Stage2Net(configs, sources={"Stage1": source}).to(device).train()
    # 保存包含 buffer 的完整快照，检查外层 train() 和反向传播后来源保持不变。
    source_before = {key: value.detach().clone() for key, value in source.state_dict().items()}
    x = torch.randn(batch_size, configs.total_seq[0], len(configs.in_category),
                    height, width, device=device, requires_grad=True)

    prediction = model(x)
    expected_shape = (batch_size, configs.total_seq[1], len(configs.out_category), height, width)
    assert tuple(prediction.shape) == expected_shape
    assert torch.isfinite(prediction).all()

    prediction.square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
    gradients = [value.grad for value in model.parameters() if value.requires_grad]
    assert gradients and all(value is not None and torch.isfinite(value).all() for value in gradients)
    assert sum(float(value.abs().sum()) for value in gradients) > 0
    assert not source.training and all(value.grad is None for value in source.parameters())
    assert all(torch.equal(value, source_before[key]) for key, value in source.state_dict().items())

    print(json.dumps({"stage": "Stage2", "device": str(device),
                      "source": "randomly initialized frozen Stage1Net",
                      "input_shape": list(x.shape), "output_shape": list(prediction.shape),
                      "gradient_tensors": len(gradients), "frozen_sources_unchanged": True}, indent=2))
    print("All checks passed!")
