"""Stage2 独立训练框架与来源工程的连接处。

get_model 声明来源类型，load_model 确认工程名并调用公共冻结加载器。
Stage2Net 只接收已构建的来源字典，决定怎样使用来源输出；本训练类维护
自己的损失、优化器及 checkpoint 归属。公共 System 不承担来源依赖管理。
"""

import os
from pathlib import Path

import torch

from ...Model_system import System
from ..Config import read_json, write_json
from ..Model_Loader import ModelLoader
from ..Stage1.Stage1_model import Stage1Net
from .Stage2_model import Stage2Net


class StageModelLoader(ModelLoader):
    """给公共加载基类提供本阶段需要的单输入前向接口。

    构造、配置读取、权重恢复和冻结均继承 ModelLoader；只有输入输出连接
    属于这里。需要多输入或取特定输出的模型，可在专用子类的 forward 中适配。
    """

    def forward(self, x):
        """直接调用已恢复的来源网络，保持输入所需的梯度路径。"""
        return self.model(x)


class Model(System):
    """第二阶段训练类，与 Stage1 的训练实例和优化器相互独立。"""

    def __init__(self, configs):
        """先构建完整网络，再根据测试标志冻结当前阶段的全部参数。"""
        # System 会在初始化过程中调用本类 get_model，此时 self.configs 已可用。
        super().__init__(configs)
        self.criterion = torch.nn.MSELoss()
        if getattr(configs, "test", False):
            # 测试使用独立实例，连同本阶段 refiner 一起冻结；训练分支不执行此操作。
            # requires_grad 不会被 load_state_dict 自动重新开启，也与 train/eval 独立。
            self.requires_grad_(False)
            self.eval()

    def get_model(self):
        """由本阶段声明来源类型，再把已加载的字典传入纯网络。

        networks 是本阶段允许使用的纯网络类映射；source_projects 是所需名称列表。
        这些名称应唯一，并与 Model_default.json 的键一致；工程名不填在此列表中。
        扩展来源时由本阶段增加映射，不让 Instrument 猜测阶段间的依赖关系。
        """
        networks = {"Stage1": Stage1Net}
        # 先用局部字典收集；Stage2Net 再统一注册为 ModuleDict，避免重复注册同一来源。
        sources = {}
        for stage in self.configs.source_projects:
            if stage not in networks:
                raise ValueError(f"Stage2 未配置阶段网络：{stage}")
            self.load_model(sources, stage, networks[stage])
        return Stage2Net(self.configs, sources=sources)

    def load_model(self, sources, stage, network):
        """确认一个来源工程，构建冻结实例，并按 stage 名写入 sources 字典。

        sources: get_model 创建的局部字典，通过本方法逐项填入，方法本身不返回网络。
        stage: 来源阶段名或本阶段自定义的唯一别名，也用作默认工程名表的键。
        network: 接收来源 configs 的纯网络类，不是来源阶段的 Model(System)。

        工程名唯一来自 Model_default.json；默认值不会从历史训练工程扫描取得。
        加载失败直接抛出异常；只有本来源成功构建后才更新它对应的手动默认值。
        """
        mode = self.configs.prework
        if mode not in ("manual", "default"):
            raise ValueError("prework 只能为 manual 或 default")

        # 项目级共享默认表只保存工程名；每个来源自己的配置仍在其工程目录中。
        default_path = Path(__file__).resolve().parents[1] / "Configs" / "Model_default.json"
        defaults = read_json(default_path)
        is_worker = "LOCAL_RANK" in os.environ or "RANK" in os.environ
        if mode == "default" or is_worker:
            # 所有所需工程名齐全后才开始加载，未使用的空项不会阻止当前阶段运行。
            # 普通 Lightning 启动方式由父进程确认，DDP 子进程只读已保存的默认值。
            missing = [name for name in self.configs.source_projects
                       if not isinstance(defaults.get(name), str) or not defaults[name].strip()]
            if missing:
                raise ValueError(f"Model_default.json 中所需阶段的工程名为空：{missing}")

        default_project = defaults.get(stage) or ""
        if not isinstance(default_project, str):
            raise ValueError(f"{stage} 的默认工程名必须是字符串")
        default_project = default_project.strip()
        if mode == "manual" and not is_worker:
            # 有默认值时，空格后回车或直接回车都接受默认；也允许输入新工程名。
            if default_project:
                answer = input(f"[{stage}] 默认工程名：{default_project}；输入空格后回车确认，或输入新工程名：")
                project_name = answer.strip() or default_project
            else:
                project_name = input(f"[{stage}] 默认工程名为空，请输入工程名：").strip()
        else:
            # 默认模式无交互：打印所采用的工程名，实际加载错误交由调用方处理。
            project_name = default_project
            print(f"[{stage}] 默认工程名：{project_name}", flush=True)
        if not project_name:
            raise ValueError(f"{stage} 的工程名不能为空")
        if project_name in (".", "..") or "/" in project_name or "\\" in project_name:
            raise ValueError(f"{stage} 只接受 work_dirs 下的工程名，不接受路径：{project_name}")

        # 此处接收工程名并定位目录；公共 ModelLoader 接收的是完整工程目录。
        project = (Path(self.configs.work_dirs) / project_name).resolve()
        # 构造函数内部已完成来源 JSON/权重恢复与冻结，不创建来源训练框架。
        source = StageModelLoader(project, network)
        sources[stage] = source

        # 更新发生在本来源加载成功之后，不等待 Stage2 前向或整场训练结束。
        # 以单个来源为单位更新：后续来源失败，不会回滚此前已成功更新的项目。
        if mode == "manual" and not is_worker:
            defaults[stage] = project_name
            write_json(default_path, defaults)

    def forward(self, batch_x, batch_y=None, **kwargs):
        """测试/推理接口：裁剪一次预测，或用最新历史窗口逐块滚动。

        调用 self.model 会执行完整 Stage2Net，包括已加载的来源网络和本阶段 refiner。
        网络输出仍在数据加载器使用的标准化空间，物理量指标由公共 System 处理。
        """
        prediction = self.model(batch_x)
        if self.test_seq <= self.aft_seq_length:
            return prediction[:, :self.test_seq]
        if self.configs.in_category != self.configs.out_category:
            raise ValueError("Rolling prediction requires identical input/output variable order")
        # 只有输入输出变量及顺序一致，才能把预测直接反馈到下一轮输入。
        pieces, remaining, history = [], self.test_seq, batch_x
        while remaining:
            count = min(remaining, self.aft_seq_length)
            pieces.append(prediction[:, :count])
            remaining -= count
            if remaining:
                history = torch.cat((history, prediction), dim=1)[:, -self.pre_seq_length:]
                prediction = self.model(history)
        return torch.cat(pieces, dim=1)

    def training_step(self, batch, batch_idx):
        """对最终预测计算损失，只训练当前阶段可训练部分。

        损失不是单独监督修正量 delta，而是监督来源基础预测加修正量后的结果。
        来源参数已冻结；计算图在需要时仍可经过来源输入，传回更前面的训练模块。
        """
        x, y = batch
        prediction = self.model(x)
        label = y[:, :, self.label_idx[0]:self.label_idx[1]]
        loss = self.criterion(prediction, label)
        # loss 供 Lightning 反向，分离后的日志值和实际 B 供 System 加权汇总。
        return {"loss": loss, "train_loss": loss.detach(), "batch_size": x.shape[0]}

    def validation_step(self, batch, batch_idx):
        """输出标准化空间的预测/标签，由 System 反标准化并累计验证指标。"""
        x, y = batch
        prediction = self.model(x)
        label = y[:, :, self.label_idx[0]:self.label_idx[1]]
        loss = self.criterion(prediction, label)
        return {"val_loss": loss.detach(), "batch_size": x.shape[0],
                "output": prediction.detach(), "label": label.detach()}

    def configure_optimizers(self):
        """为本阶段新建优化器，完全使用当前阶段的学习率和优化器类型。

        来源工程的 optimizer_states 不会被公共加载器恢复；过滤 requires_grad
        可确保已冻结来源不进入当前参数组。本阶段自己的冻结参数也不参加优化，
        但仍按本阶段状态保存，保存归属不由这个过滤条件决定。
        """
        parameters = [value for value in self.model.parameters() if value.requires_grad]
        if not parameters:
            raise ValueError("Stage2 has no trainable parameters")
        constructors = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW, "sgd": torch.optim.SGD}
        try:
            constructor = constructors[self.configs.optimizer.lower()]
        except KeyError:
            raise ValueError(f"Unsupported optimizer: {self.configs.optimizer}") from None
        optimizer = constructor(parameters, lr=self.configs.learning_rate, weight_decay=self.configs.weight_decay)
        # 公共 System.current_lr() 依赖此引用来显示当前学习率。
        self._last_configured_optimizer = optimizer
        return optimizer

    def on_load_checkpoint(self, checkpoint):
        """衔接“只保存自身权重”与 Lightning 的整网严格恢复。

        Model 构造时已通过 get_model/load_model 从来源工程恢复 Stage1。
        但来源是已注册子模块，Lightning 的 strict=True 仍要求其键出现在恢复字典中。
        因此仅用当前已恢复的来源状态补齐内存字典，再由 Lightning 正常严格加载。

        本阶段自身状态不补默认值：缺失、额外状态或形状错误仍由严格加载报错。
        此方法不写 checkpoint 文件；来源权重始终由各自来源工程决定。
        """
        prefixes = tuple("model." + prefix for prefix in getattr(self.model, "external_state_prefixes", ()))
        # 仅补齐内存中的状态映射，供 Lightning 严格加载；不会写回工程文件。
        for key, value in self.state_dict().items():
            if key.startswith(prefixes):
                checkpoint["state_dict"][key] = value

    def on_save_checkpoint(self, checkpoint):
        """按归属排除来源状态，使当前工程只保存自身的参数及缓冲区。

        external_state_prefixes 由当前纯网络声明，转换为训练框架中的 model.* 路径。
        筛选依据是模块路径，而非 requires_grad：测试时整网已冻结，自己的权重
        仍属于当前工程；来源的 BatchNorm buffer 也必须一并排除。
        """
        prefixes = tuple("model." + prefix for prefix in getattr(self.model, "external_state_prefixes", ()))
        checkpoint["state_dict"] = {
            key: value for key, value in checkpoint["state_dict"].items()
            if not key.startswith(prefixes)
        }
