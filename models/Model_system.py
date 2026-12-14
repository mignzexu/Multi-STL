"""
Model_system.py: 单进程训练基类 System 与多卡层分配类 LayerParallel。
- training_step 返回: {"loss": loss, "train_loss": loss.detach(), "batch_size": batch_x.shape[0]}
- validation_step 返回: {"val_loss": loss.detach(), "batch_size": batch_x.shape[0], "output": ..., "label": ...}
"""

import os
import json
import math
import inspect
from pathlib import Path
from collections.abc import Mapping
import numpy as np

import torch
import torch.nn as nn
import lightning as l

from utils import Recorder
from Instrument.standardizer import Load_Standardizer


class LayerParallel:
    """按模型目录 layer_p.json 的策略编号，将子层分配到指定物理 GPU 组合。"""

    def __init__(self, system):
        self.system = system
        self.configs = system.configs
        self.handles = []

    @staticmethod
    def _move(obj, device):
        if isinstance(obj, torch.Tensor):
            return obj if obj.device == device else obj.to(device, non_blocking=True)
        if isinstance(obj, tuple):
            return tuple(LayerParallel._move(x, device) for x in obj)
        if isinstance(obj, list):
            return [LayerParallel._move(x, device) for x in obj]
        if isinstance(obj, dict):
            return {k: LayerParallel._move(v, device) for k, v in obj.items()}
        return obj

    def _confirm_single_device(self, strategy_id):
        if getattr(self.configs, "accelerator", "cpu") == "gpu" and int(getattr(self.configs, "gpu_count", 0)) >= 2:
            return strategy_id
        prompt = f"[LayerParallel] 当前为单卡/CPU，但指定了多卡策略 -lp {strategy_id}。按回车忽略继续，输入 n 停止报错："
        while True:
            ans = input(prompt)
            if ans == "":
                self.configs.layer_parallel = "0"
                return "0"
            if ans == "n":
                raise ValueError(f"已取消：单卡/CPU 无法执行多卡策略 -lp {strategy_id}")
            prompt = "输入无效，请按回车继续或输入 n 停止报错："

    def _parse_gpus(self):
        raw = getattr(self.configs, "gpus", None)
        if raw == "all":
            return [str(i) for i in range(int(self.configs.gpu_count))]
        return [g.strip() for g in str(raw).replace("，", ",").split(",") if g.strip()]

    def _resolve_targets(self, root, path):
        if "[" in path and path.endswith("]"):
            base, rng = path[:-1].split("[", 1)
            container = root.get_submodule(base)
            start, stop = (int(x) if x else None for x in rng.split(":"))
            return [container[i] for i in range(len(container))[slice(start, stop)]]
        return [root.get_submodule(path)]

    def apply(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()

        strategy_id = str(getattr(self.configs, "layer_parallel", "0")).strip() or "0"
        if strategy_id != "0":
            strategy_id = self._confirm_single_device(strategy_id)

        model = self.system.model
        if strategy_id == "0":
            model._managed_by_layer_parallel = False
            model.to(self.system.device)
            return

        cfg_path = Path(inspect.getfile(type(self.system))).resolve().parent / "layer_p.json"
        with cfg_path.open("r", encoding="utf-8") as f:
            strategy = json.load(f)[strategy_id]

        if strategy.get("mode") == "single":
            model._managed_by_layer_parallel = False
            model.to(self.system.device)
            return

        gpus = self._parse_gpus()
        slot_dev = {i + 1: torch.device(f"cuda:{i}") for i in range(len(gpus))}

        default_slot = int(strategy.get("default_slot", 1))
        model.to(slot_dev[default_slot])

        for rule in strategy["rules"]:
            dev = slot_dev[int(rule["slot"])]
            for sub in self._resolve_targets(model, rule["module"]):
                sub.to(dev)
                self.handles.append(
                    sub.register_forward_pre_hook(
                        lambda _m, args, kwargs, d=dev: (self._move(args, d), self._move(kwargs, d)),
                        with_kwargs=True,
                    )
                )

        main_dev = slot_dev[1]
        self.handles.append(
            model.register_forward_hook(lambda _m, _a, out: self._move(out, main_dev))
        )
        model._managed_by_layer_parallel = True

        mapping = ", ".join(f"分配编号{s}->物理卡{gpus[s - 1]}({d})" for s, d in slot_dev.items())
        print(f"[LayerParallel] 策略 {strategy_id} ({cfg_path.name}): {mapping}", flush=True)


def resolve_manual_parallel_devices(configs, main_device, required_gpus=2):
    main_device = torch.device(main_device)
    devices = tuple(main_device for _ in range(required_gpus))

    if main_device.type != "cuda":
        return devices

    visible_gpus = int(
        configs.get("gpu_count", torch.cuda.device_count())
        if isinstance(configs, dict)
        else getattr(configs, "gpu_count", torch.cuda.device_count())
    )
    if visible_gpus < required_gpus:
        return devices

    return tuple(torch.device(f"cuda:{idx}") for idx in range(required_gpus))


def distribute_model_layers(inner_model, configs, main_device):
    if not hasattr(inner_model, '_get_layer_groups'):
        return

    main_device = torch.device(main_device)

    lp = configs.get("layer_parallel") if isinstance(configs, dict) else getattr(configs, "layer_parallel", None)
    if getattr(inner_model, "_managed_by_layer_parallel", False) or str(lp) == "0":
        inner_model._layer_devices = (main_device, main_device)
        return

    visible_gpus = int(
        configs.get("gpu_count", 0)
        if isinstance(configs, dict)
        else getattr(configs, "gpu_count", 0)
    )
    devices = (main_device, main_device) if visible_gpus < 2 else resolve_manual_parallel_devices(configs, main_device)

    if getattr(inner_model, '_layer_devices', None) == devices:
        return

    for module, device in inner_model._get_layer_groups(devices):
        module.to(device)
    inner_model._layer_devices = devices


class System(l.LightningModule):

    def __init__(self, configs):
        super().__init__()

        self.configs = configs

        self.pre_seq_length = self.configs.total_seq[0]
        self.aft_seq_length = self.configs.total_seq[1]
        self.label_idx = self.configs.label_idx
        self.test_seq = self.configs.test_seq
        self.batch_size = self.configs.batch_size

        self.model = self.get_model()
        self.criterion = nn.MSELoss()

        self.standardizer = Load_Standardizer(self.configs).standardizer
        self.standardizer.metric_params()

        self.recoder = Recorder(self.configs)

        # checkpoint 统一按验证集物理量 MSE（val_mse）挑选，输出为单一模态。
        if "mse" not in set(map(str, getattr(configs, "metrics", []) or [])):
            raise ValueError("数据配置的 metrics 需包含 'mse'，才能按验证 MSE 挑选 checkpoint。")

        self.best_valid_loss = float("inf")
        self.best_valid_epoch = 0

        self.train_loss_sum = None
        self.train_loss_count = None
        self.valid_loss_sum = None
        self.valid_loss_count = None

        self.test_outputs = []
        self.save = False
        self.save_list = []
        self.label_list = []
        self.data_idx = []
        self.save_interval = getattr(self.configs, "save_interval", 1)
        self.layer_parallel = LayerParallel(self)

    def on_fit_start(self):
        self.layer_parallel.apply()

    def on_test_start(self):
        self.layer_parallel.apply()

    # =========================
    # stats helpers（保留 3 个单进程兼容桩供 FlowCast 等模型调用）
    # =========================

    def _dist_is_ready(self):
        return False

    def _is_global_zero(self):
        return True

    def _all_reduce_sum(self, tensor):
        return tensor

    def _new_scalar(self, value=0.0):
        return torch.tensor(float(value), device=self.device, dtype=torch.float32)

    def _reset_train_stats(self):
        self.train_loss_sum = self._new_scalar(0.0)
        self.train_loss_count = self._new_scalar(0.0)

    def _reset_valid_stats(self):
        self.valid_loss_sum = self._new_scalar(0.0)
        self.valid_loss_count = self._new_scalar(0.0)

    def _update_loss_stats(self, loss_sum_attr, loss_count_attr, loss, batch_size):
        if loss is None:
            return

        if isinstance(loss, torch.Tensor):
            loss = loss.detach().to(self.device).float()
        else:
            loss = torch.tensor(float(loss), device=self.device, dtype=torch.float32)

        batch_size = int(batch_size)
        if batch_size <= 0:
            batch_size = 1

        current_sum = getattr(self, loss_sum_attr)
        current_count = getattr(self, loss_count_attr)

        current_sum += loss * float(batch_size)
        current_count += float(batch_size)

    def _global_average(self, local_sum, local_count):
        return local_sum / local_count.clamp_min(1.0)

    # =========================
    # subclass interfaces
    # =========================

    @staticmethod
    def unpack_batch(batch):
        """Return [B,T,C,H,W] history and target tensors plus optional metadata."""
        if not isinstance(batch, (tuple, list)) or len(batch) not in (2, 3):
            raise ValueError("Expected (history, target) or (history, target, metadata)")
        history, target = batch[:2]
        metadata = batch[2] if len(batch) == 3 else {}
        for name, field in (("history", history), ("target", target)):
            if not isinstance(field, torch.Tensor) or field.ndim != 5:
                raise ValueError(f"{name} must be a [B,T,C,H,W] tensor")
        if history.shape[0] != target.shape[0]:
            raise ValueError("History and target must have the same batch size")
        if not isinstance(metadata, Mapping):
            raise ValueError("Batch metadata must be a mapping of model keyword arguments")
        return history, target, metadata

    def get_model(self):
        raise NotImplementedError

    def configure_optimizers(self):
        raise NotImplementedError

    def optimizer_steps(self):
        steps = self.trainer.estimated_stepping_batches
        if not math.isfinite(steps) or steps < 1:
            raise ValueError("A finite training step budget is required for the published LR schedule")
        return int(steps)

    def step_lr(self, optimizer, *, warmup_steps, start_factor=0.0, min_factor=0.0,
                constant=False, step_offset=0):
        """Build an opt-in LR schedule measured in Lightning optimizer steps."""
        total_steps = self.optimizer_steps()
        warmup_steps = int(getattr(self.configs, "lr_warmup_steps", warmup_steps))
        if warmup_steps < 0 or not (0 <= start_factor <= 1 and 0 <= min_factor <= 1):
            raise ValueError("LR warmup steps must be nonnegative and LR factors must be in [0,1]")

        def factor(step):
            step += step_offset
            if step < warmup_steps:
                return start_factor + (1 - start_factor) * step / warmup_steps
            if constant:
                return 1.0
            progress = min((step - warmup_steps) / max(1, total_steps - warmup_steps), 1.0)
            return min_factor + 0.5 * (1 - min_factor) * (1 + math.cos(math.pi * progress))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
        return {"scheduler": scheduler, "interval": "step", "frequency": 1}

    def current_lr(self):
        optimizer = getattr(self, "_last_configured_optimizer", None)
        if optimizer is None:
            return self.opt_config["lr"]
        return optimizer.param_groups[0]["lr"]

    def forward(self, batch_x, batch_y=None, **kwargs):
        raise NotImplementedError

    # =========================
    # train
    # =========================


    def on_train_epoch_start(self):
        epoch = self.current_epoch + 1

        self._reset_train_stats()
        self._reset_valid_stats()
        self.recoder.register_epoch(epoch)

    def training_step(self, batch, batch_idx):
        raise NotImplemented

    def on_train_batch_end(self, outputs, batch, batch_idx):
        if outputs is None or not isinstance(outputs, dict):
            return

        self._update_loss_stats(
            loss_sum_attr="train_loss_sum",
            loss_count_attr="train_loss_count",
            loss=outputs.get("train_loss", None),
            batch_size=outputs.get("batch_size", 1),
        )

    def on_train_epoch_end(self):
        avg_loss_tensor = self._global_average(
            self.train_loss_sum,
            self.train_loss_count,
        )

        avg_loss = float(avg_loss_tensor.detach().cpu())

        self.log(
            "train_loss",
            avg_loss_tensor.detach(),
            on_step=False,
            on_epoch=True,
            prog_bar=False,
        )

        self.recoder.train_step(avg_loss, self.current_lr())
        # 每轮训练结束时统一保存一次，保证 metrics.json 中该轮 train/valid 都已写入
        self.recoder.save_process()

    # =========================
    # validation
    # =========================

    def on_validation_epoch_start(self):
        self._reset_valid_stats()

    def validation_step(self, batch, batch_idx):
        raise NotImplementedError

    def on_validation_batch_end(self, outputs, batch, batch_idx):
        if outputs is None or not isinstance(outputs, dict):
            return

        self._update_loss_stats(
            loss_sum_attr="valid_loss_sum",
            loss_count_attr="valid_loss_count",
            loss=outputs.get("val_loss", None),
            batch_size=outputs.get("batch_size", 1),
        )

        if "output" in outputs and "label" in outputs:
            output = self.standardizer.de_standardizing(outputs["output"], "metric")
            label = self.standardizer.de_standardizing(outputs["label"], "metric")
            self.recoder.within_the_epoch(output, label)

    def on_validation_epoch_end(self):
        avg_loss_tensor = self._global_average(
            self.valid_loss_sum,
            self.valid_loss_count,
        )

        avg_loss = float(avg_loss_tensor.detach().cpu())

        self.log(
            "val_loss",
            avg_loss_tensor.detach(),
            on_step=False,
            on_epoch=True,
            prog_bar=True,
        )

        metrics = self.recoder.metrics_statistics()
        self.recoder.valid_step(avg_loss, metrics=metrics)

        values = [
            float(cate_metrics["mse"])
            for cate_metrics in metrics.values()
            if "mse" in cate_metrics
        ]
        if not values:
            raise RuntimeError("本轮验证指标中未取到 mse，无法按验证 MSE 挑选 checkpoint。")

        monitor_value = sum(values) / len(values)
        self.log(
            "val_mse",
            torch.tensor(float(monitor_value), device=self.device),
            on_step=False,
            on_epoch=True,
            prog_bar=True,
        )

        if monitor_value < self.best_valid_loss:
            self.best_valid_loss = monitor_value
            self.best_valid_epoch = self.current_epoch + 1
            print(
                f"当前最佳验证MSE: {self.best_valid_loss:.4e}, "
                f"发生在第{self.best_valid_epoch}轮",
                flush=True,
            )

    # =========================
    # test
    # =========================

    def test_prepare(self, data_idx, is_save):
        self.data_idx = data_idx
        self.save_interval = self.configs.save_interval
        self.save_list = []
        self.label_list = []
        self.save = is_save

    def test_sample(self, batch_idx, output):
        start = batch_idx * self.batch_size
        end = min(start + output.shape[0], len(self.data_idx))

        for i, lab in enumerate(range(start, end)):
            if lab % self.save_interval == 0:
                self.save_list.append(output[i].detach().cpu())
                self.label_list.append(self.data_idx[lab])
                break

    def test_step(self, batch, batch_idx):
        batch_x, batch_y, metadata = self.unpack_batch(batch)

        output = self(batch_x, **metadata)
        label = batch_y[:, :, self.label_idx[0]: self.label_idx[1], :, :]

        output = self.standardizer.de_standardizing(output, "metric")
        label = self.standardizer.de_standardizing(label, "metric")

        self.recoder.within_the_epoch(output, label)

        if self.save is True:
            self.test_sample(batch_idx, output)

    def test_save(self, path):
        if len(self.save_list) == 0:
            return

        data = torch.stack(self.save_list, dim=0).numpy()

        save_path = os.path.join(path, "outputs")
        os.makedirs(save_path, exist_ok=True)

        data_file = os.path.join(save_path, "out_data.npy")
        label_file = os.path.join(save_path, "out_label.json")

        np.save(data_file, data)

        with open(label_file, "w", encoding="utf-8") as f:
            json.dump(self.label_list, f, ensure_ascii=False, indent=4)

    def on_test_epoch_end(self):
        self.recoder.test_step()
        print(f"测试完成，结果已保存到 {self.configs.obj_dir}。", flush=True)

        if self.save is True:
            self.test_save(self.configs.obj_dir)
