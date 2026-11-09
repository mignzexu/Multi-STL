"""来源阶段的只读加载基类。

给定工程目录和纯网络构造接口，使用该工程自己的配置重建网络、恢复权重，
并固定为冻结模块。它不选择工程、不询问用户，也不创建来源训练框架或优化器。
来源选择由当前阶段的 Model.load_model() 管理，前向接口由加载器子类实现。
"""

import json
import os
from argparse import Namespace

import torch
from torch import nn


class ModelLoader(nn.Module):
    """把一个能够独立构建的来源网络加载为 nn.Module 子模块。

    obj_dir 是来源工程目录，需包含 obj_config.json 和 model/epoch*.ckpt。
    network 约定为支持 network(configs) 的纯网络类，而不是 Model(System)。
    self.obj_configs 保留来源配置；self.model 是恢复后的网络实例。

    当前基类严格加载完整纯网络状态。来源本身含有未保存的外部子模块时，
    调用方必须另行适配依赖构建和自身权重恢复；本类不自动递归重建依赖。
    """

    def __init__(self, obj_dir, network):
        """先按来源配置构建网络，再恢复权重，最后统一冻结和设置 eval。"""
        super().__init__()
        self.obj_dir = obj_dir

        # 使用来源工程自己的配置构建网络，不能用当前阶段的 configs 替代它。
        # 每次读取 JSON 并构造新网络，使各次加载拥有独立的配置对象和参数存储。
        self.obj_configs = self.load_object_config()
        self.model = network(self.obj_configs)

        # 参数包括卷积权重等；缓冲区包括 BatchNorm 的运行均值、方差和计数器。
        self.load_model_weights()

        # requires_grad 控制参数求导；eval 控制 BatchNorm、Dropout 等层的行为。
        # 两者作用不同。这里同时执行，固定标准层的参数和运行统计量。
        self.requires_grad_(False)
        self.eval()

    def load_object_config(self):
        """只读来源配置并转为顶层 Namespace，嵌套 JSON 对象仍是字典。

        来源配置不会合并到当前阶段配置，也不会被复制保存到当前工程。
        纯网络只读取构造和前向所需字段，不应据此启动来源训练流程。
        """
        config_path = os.path.join(self.obj_dir, "obj_config.json")
        with open(config_path, encoding="utf-8") as handle:
            return Namespace(**json.load(handle))

    def load_model_weights(self):
        """从来源工程恢复网络参数及缓冲区，不恢复优化器或训练进度。

        公共 Trainer 当前保留一个最佳 epoch*.ckpt 和 last.ckpt。
        本方法只接受唯一的 epoch*.ckpt；零个或多个匹配都会明确报错，
        不根据文件时间或名称排序猜测应该使用哪一份权重。
        """
        checkpoint_dir = os.path.join(self.obj_dir, "model")
        checkpoint_files = sorted(
            name for name in os.listdir(checkpoint_dir)
            if name.startswith("epoch") and name.endswith(".ckpt")
            and os.path.isfile(os.path.join(checkpoint_dir, name))
        )
        if not checkpoint_files:
            raise FileNotFoundError(f"未找到 epoch 开头的 checkpoint：{checkpoint_dir}")
        if len(checkpoint_files) != 1:
            raise RuntimeError(f"无法唯一确定 epoch checkpoint：{checkpoint_files}")
        checkpoint_path = os.path.join(checkpoint_dir, checkpoint_files[0])

        # 先把张量读到 CPU，避免依赖保存时的物理 GPU 编号。
        # 注册到后阶段网络后，外层 .to(device) 或 Lightning 会统一迁移设备。
        # weights_only 控制反序列化类型；具体取哪些网络状态由后面的键过滤决定。
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )

        # 来源训练框架通过 self.model 注册纯网络，因此 checkpoint 键为 model.*。
        # 纯网络自身的 state_dict 没有这一层前缀，需要且只需要剥掉一次 model.。
        # System 的标准化/指标状态不属于纯网络，因此不在这里恢复。
        state_dict = {
            key[len("model."):]: value
            for key, value in checkpoint["state_dict"].items()
            if key.startswith("model.")
        }

        # strict=True 检查缺失和额外状态，PyTorch 同时检查张量形状。
        # 它不能判断同名同形网络的前向语义是否被修改，来源网络代码仍须匹配工程。
        self.model.load_state_dict(state_dict, strict=True)

    def train(self, mode=True):
        """锁定 eval，防止外层 .train() 递归改变冻结来源的运行模式。

        mode 保留 nn.Module.train 的标准签名，但来源模块始终使用 False。
        train/eval 不修改 requires_grad；参数冻结已经由构造函数单独完成。
        """
        return super().train(False)

    def forward(self, *args, **kwargs):
        """由子类声明输入输出接口，基类不替业务网络安排前向计算。

        多输入网络可以沿用 *args、**kwargs；单输入网络可定义 forward(self, x)。
        子类直接调用 self.model 即可，不应在需要上游训练时使用 no_grad 或 detach。
        """
        raise NotImplementedError("请在子类中实现 forward 方法。")


if __name__ == "__main__":
    import sys
    from pathlib import Path

    # 确保从任意工作目录直接运行本文件时，都能导入项目中的阶段网络。
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from models.test2.Stage1.Stage1_model import Stage1Net

    class Stage1Loader(ModelLoader):
        """调试用子类，仅定义已加载 Stage1 网络的前向调用。"""

        def forward(self, x):
            return self.model(x)

    # 可在此处更换来源工程和调试批次大小；不读取数据集、不启动训练。
    obj_dir = project_root / "work_dirs" / "test2_stage1_20261102_01"
    batch_size = 2
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 固定调试随机输入，便于重复比较；已保存的权重仍由 checkpoint 恢复。
    torch.manual_seed(7)
    torch.set_num_threads(1)

    # 这里检查真实工程加载流程；普通 import 不会执行此调试入口。
    source = Stage1Loader(obj_dir, Stage1Net).to(device)
    configs = source.obj_configs
    height, width = configs.img_size
    x = torch.randn(
        batch_size, configs.total_seq[0], len(configs.in_category),
        height, width, device=device,
    )

    # 输入的 T、C、H、W 来自来源配置，B 独立设置，不沿用预训练时的 batch_size。
    prediction = source(x)
    expected_shape = (
        batch_size, configs.total_seq[1], len(configs.out_category),
        height, width,
    )
    assert tuple(prediction.shape) == expected_shape, "前向输出形状与来源配置不符"
    assert torch.isfinite(prediction).all(), "前向输出包含非有限数值"
    # 同时检查参数冻结和运行模式；只检查其中一项不能覆盖另一项。
    assert all(not p.requires_grad for p in source.parameters()), "来源参数未完全冻结"
    assert all(not module.training for module in source.modules()), "来源网络未保持 eval 状态"

    print(f"来源工程：{obj_dir}")
    print(f"运行设备：{device}")
    print(f"输入形状：{tuple(x.shape)}")
    print(f"输出形状：{tuple(prediction.shape)}")
    print("Stage1 权重加载、参数冻结及前向传播检查通过。")
