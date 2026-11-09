"""Stage1 的纯网络：输入历史序列，输出固定长度的预测序列。

本例用二维卷积演示阶段接口，时间和变量维先合并到通道维。
训练、来源工程选择、checkpoint 读写和数据标准化均由网络外部负责。
"""

from torch import nn


class Stage1Net(nn.Module):
    """可由自己的训练框架或后续阶段的冻结加载器独立构建的网络。"""

    # 空元组表示本网络没有属于其他工程的子模块；所有状态均由本工程拥有。
    external_state_prefixes = ()

    def __init__(self, configs):
        """从所属工程配置取得 Tin/Tout、变量数和卷积参数，不固定批次大小。"""
        super().__init__()
        self.tin, self.tout = map(int, configs.total_seq)
        self.cin, self.cout = len(configs.in_category), len(configs.out_category)
        hidden, kernel = int(configs.hidden_channels), int(configs.kernel_size)
        if min(self.tin, self.tout, hidden, kernel) <= 0 or kernel % 2 != 1:
            raise ValueError("Positive dimensions and an odd kernel_size are required")
        # 奇数卷积核搭配 kernel//2 的 padding，使两次卷积都保持 H、W。
        # 输入通道 Tin*Cin 承载全部历史时间步和输入变量。
        self.encoder = nn.Sequential(nn.Conv2d(self.tin * self.cin, hidden, kernel, padding=kernel // 2),
                                     nn.BatchNorm2d(hidden), nn.GELU())
        # 输出通道 Tout*Cout 会在 forward 中恢复为时间维和变量维。
        self.predictor = nn.Conv2d(hidden, self.tout * self.cout, kernel, padding=kernel // 2)

    def forward(self, x):
        """[B, Tin, Cin, H, W] -> [B, Tout, Cout, H, W]。

        B、H、W 从实际输入取得；仅 T、C 必须符合构造该网络时的配置。
        网络不改变输入的标准化尺度，也不访问来源工程目录。
        """
        b, t, c, h, w = x.shape
        if (t, c) != (self.tin, self.cin):
            raise ValueError(f"Expected T,C={(self.tin, self.cin)}, got {(t, c)}")
        # 只合并 T 和 C，空间轴保持原样，便于使用常规 Conv2d。
        prediction = self.predictor(self.encoder(x.reshape(b, t * c, h, w)))
        return prediction.reshape(b, self.tout, self.cout, h, w)


if __name__ == "__main__":
    import json
    from types import SimpleNamespace

    import torch

    # 仅用于独立调试：固定随机输入和随机初始化，普通导入不会运行本段。
    torch.manual_seed(7)
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 可直接修改这些小配置；检查纯网络不需要数据集或已训练工程。
    configs = SimpleNamespace(
        total_seq=[2, 3], in_category=["tp"], out_category=["tp"],
        hidden_channels=8, kernel_size=3,
    )
    batch_size, height, width = 2, 8, 8
    model = Stage1Net(configs).to(device).train()
    x = torch.randn(batch_size, configs.total_seq[0], len(configs.in_category),
                    height, width, device=device, requires_grad=True)

    prediction = model(x)
    expected_shape = (batch_size, configs.total_seq[1], len(configs.out_category), height, width)
    assert tuple(prediction.shape) == expected_shape
    assert torch.isfinite(prediction).all()

    # 反向检查输入及可训练参数的计算图，便于替换网络结构后快速定位断梯度问题。
    prediction.square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
    gradients = [value.grad for value in model.parameters() if value.requires_grad]
    assert gradients and all(value is not None and torch.isfinite(value).all() for value in gradients)
    assert sum(float(value.abs().sum()) for value in gradients) > 0

    print(json.dumps({"stage": "Stage1", "device": str(device),
                      "input_shape": list(x.shape), "output_shape": list(prediction.shape),
                      "gradient_tensors": len(gradients)}, indent=2))
    print("All checks passed!")
