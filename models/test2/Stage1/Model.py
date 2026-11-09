"""Stage1 独立训练框架。

本文件定义本阶段怎样训练；Stage1_model.py 定义网络怎样前向计算。
后续阶段复用 Stage1Net，而不实例化本训练类，因此不会连带恢复这里的优化器。
"""

import torch

from models.Model_system import System
from models.test2.Stage1.Stage1_model import Stage1Net


class Model(System):
    """第一阶段的训练实现，不需要任何来源工程，也不读取 prework。"""

    def __init__(self, configs):
        """由 System 初始化数据接口、网络和指标，再声明本阶段损失。"""
        # System.__init__ 会先保存 configs，再调用本类的 get_model()。
        super().__init__(configs)
        self.criterion = torch.nn.MSELoss()

    def get_model(self):
        """用本阶段自己的运行配置构建纯网络。"""
        return Stage1Net(self.configs)

    def forward(self, batch_x, batch_y=None, **kwargs):
        """测试/推理接口，支持裁剪预测长度或逐块滚动预测。

        batch_x 为 [B, Tin, Cin, H, W]。训练步骤直接调用 self.model，
        每次预测完整 Tout；这里根据 test_seq 决定实际需要返回多少时间步。
        batch_y、kwargs 保留公共训练框架的调用接口，当前实现不使用它们。
        """
        prediction = self.model(batch_x)
        # 所需长度不超过一次输出时，只截取对应的时间范围。
        if self.test_seq <= self.aft_seq_length:
            return prediction[:, :self.test_seq]
        if self.configs.in_category != self.configs.out_category:
            raise ValueError("Rolling prediction requires identical input/output variable order")
        # 长时预测把上一块输出接回历史窗口；变量名称与顺序必须一致。
        pieces, remaining, history = [], self.test_seq, batch_x
        while remaining:
            count = min(remaining, self.aft_seq_length)
            pieces.append(prediction[:, :count])
            remaining -= count
            if remaining:
                # 只保留最新 Tin 步，使下一次输入仍满足网络的固定时间接口。
                history = torch.cat((history, prediction), dim=1)[:, -self.pre_seq_length:]
                prediction = self.model(history)
        return torch.cat(pieces, dim=1)

    def training_step(self, batch, batch_idx):
        """计算本阶段训练损失，返回公共 System 汇总日志所需的字段。"""
        x, y = batch
        prediction = self.model(x)
        # y 的变量维按数据配置中的 label_idx 选取，需与网络 Cout 对齐。
        label = y[:, :, self.label_idx[0]:self.label_idx[1]]
        loss = self.criterion(prediction, label)
        # loss 保留计算图供 Lightning 反向；日志值分离计算图并附实际批次大小。
        return {"loss": loss, "train_loss": loss.detach(), "batch_size": x.shape[0]}

    def validation_step(self, batch, batch_idx):
        """返回验证损失及预测/标签，由 System 反标准化并累计物理量指标。"""
        x, y = batch
        prediction = self.model(x)
        label = y[:, :, self.label_idx[0]:self.label_idx[1]]
        loss = self.criterion(prediction, label)
        return {"val_loss": loss.detach(), "batch_size": x.shape[0],
                "output": prediction.detach(), "label": label.detach()}

    def configure_optimizers(self):
        """仅为本阶段可训练参数新建优化器，学习率完全来自本阶段配置。"""
        parameters = [value for value in self.model.parameters() if value.requires_grad]
        if not parameters:
            raise ValueError("Stage1 has no trainable parameters")
        constructors = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW, "sgd": torch.optim.SGD}
        try:
            constructor = constructors[self.configs.optimizer.lower()]
        except KeyError:
            raise ValueError(f"Unsupported optimizer: {self.configs.optimizer}") from None
        optimizer = constructor(parameters, lr=self.configs.learning_rate, weight_decay=self.configs.weight_decay)
        # 公共 System.current_lr() 通过此引用读取实际学习率，不能作为调试字段删除。
        self._last_configured_optimizer = optimizer
        return optimizer
