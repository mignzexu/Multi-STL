import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from lightning.pytorch.utilities.types import OptimizerLRScheduler
from torch import optim

if __package__ in (None, ""):
    PROJECT_ROOT = Path(__file__).resolve().parents[2]
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from models.MSRadar.MS_RadarFormer.MS_RadarFormer import MsRadarFormer
    from models.MSRadar.loss import WindWeightedLoss
    from models.Model_system import System
else:
    from .MS_RadarFormer.MS_RadarFormer import MsRadarFormer
    from .loss import WindWeightedLoss
    from ..Model_system import System


class Model(System):
    def __init__(self, configs):
        super().__init__(configs)
        self.criterion = WindWeightedLoss("l2")

    def get_model(self):
        return MsRadarFormer(self.configs)

    def _predict(self, batch_x):
        return self.model(batch_x)

    def _predict_horizon(self, batch_x, horizon):
        step = min(self.pre_seq_length, self.aft_seq_length)
        if horizon <= step:
            pred_y = self._predict(batch_x)
            return pred_y if horizon == self.pre_seq_length else pred_y[:, :horizon]
        if len(self.configs.out_category) != len(self.configs.in_category):
            raise ValueError("输入输出通道一致才能滚动预测。")
        preds = []
        cur_seq = batch_x
        remaining = horizon
        while remaining > 0:
            out_seq = self._predict(cur_seq)[:, :step]
            take = min(step, remaining)
            preds.append(out_seq[:, :take])
            remaining -= take
            if remaining > 0:
                if step == self.pre_seq_length:
                    cur_seq = out_seq
                else:
                    cur_seq = torch.cat((cur_seq[:, step:], out_seq), dim=1)
        return torch.cat(preds, dim=1)

    def forward(self, batch_x, batch_y=None, **kwargs):
        return self._predict_horizon(batch_x, self.test_seq)

    def configure_optimizers(self) -> OptimizerLRScheduler:
        optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.configs.learning_rate,
            weight_decay=self.configs.weight_decay,
        )

        scheduler = optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=self.configs.learning_rate,
            total_steps=self.trainer.estimated_stepping_batches,
            pct_start=self.configs.pct_start,
        )

        self._last_configured_optimizer = optimizer

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
            },
        }

    def training_step(self, batch, batch_idx):
        batch_x, batch_y, _ = self.unpack_batch(batch)
        pred = self._predict_horizon(batch_x, self.aft_seq_length)
        pred = self.standardizer.de_standardizing(pred, "metric")
        label = batch_y[:, :, self.label_idx[0] : self.label_idx[1], :, :]
        label = self.standardizer.de_standardizing(label, "metric")
        loss = self.criterion(pred, label)

        return {
            "loss": loss,
            "train_loss": loss.detach(),
            "batch_size": batch_x.shape[0],
        }

    def validation_step(self, batch, batch_idx):
        batch_x, batch_y, _ = self.unpack_batch(batch)
        pred_norm = self._predict_horizon(batch_x, self.aft_seq_length)
        label_norm = batch_y[:, :, self.label_idx[0] : self.label_idx[1], :, :]
        pred = self.standardizer.de_standardizing(pred_norm, "metric")
        label = self.standardizer.de_standardizing(label_norm, "metric")
        loss = self.criterion(pred, label)

        # System.on_validation_batch_end 会对 output/label 做反标准化，这里返回归一化空间张量避免二次反标准化。
        return {
            "val_loss": loss.detach(),
            "batch_size": batch_x.shape[0],
            "output": pred_norm.detach(),
            "label": label_norm.detach(),
        }


if __name__ == "__main__":
    torch.manual_seed(0)

    class DebugConfigs(SimpleNamespace):
        def __getitem__(self, key):
            return getattr(self, key)

        def __setitem__(self, key, value):
            setattr(self, key, value)

    def build_debug_configs():
        debug_dir = Path(__file__).resolve().parent / "_debug"
        debug_dir.mkdir(parents=True, exist_ok=True)
        return DebugConfigs(
            total_seq=[6, 6],
            test_seq=6,
            label_idx=[0, 1],
            in_category=["wind", "aux", "radar"],
            out_category=["wind"],
            img_size=[16, 32],
            patch_size=1,
            model_patch_size=[3, 2, 2],
            window_size=[3, 5, 5],
            embed_dim=32,
            num_heads=4,
            depths=2,
            drop_rate=0.0,
            attn_drop_rate=0.0,
            drop_path_rate=0.0,
            use_multi_resolution_branch=0,
            use_multi_scale_patch_embedding=0,
            learning_rate=1e-4,
            weight_decay=0.0,
            pct_start=0.3,
            epoch=1,
            batch_size=2,
            std_method="z_score",
            std_params={
                "dataset": {
                    "mean": [[[[0.0]], [[0.0]], [[0.0]]]],
                    "std": [[[[30.0]], [[1.0]], [[70.0]]]],
                },
                "metric": {
                    "mean": [[[[[0.0]]]]],
                    "std": [[[[[30.0]]]]],
                },
            },
            threshold=[[8.0]],
            metrics=["mae", "mse"],
            obj_dir=str(debug_dir),
        )

    def ensure_shape(tensor, expected_shape, tag):
        actual_shape = tuple(tensor.shape)
        if actual_shape != expected_shape:
            raise RuntimeError(
                f"{tag} expected shape {expected_shape}, but got {actual_shape}."
            )

    def ensure_input_grad(tensor, tag):
        if tensor.grad is None:
            raise RuntimeError(f"{tag} backward did not produce input gradients.")
        if not torch.isfinite(tensor.grad).all():
            raise RuntimeError(f"{tag} input gradients contain non-finite values.")

    def summarize_gradients(module, tag):
        grad_param_count = 0
        grad_abs_sum = 0.0
        for _, param in module.named_parameters():
            if param.grad is None:
                continue
            grad_param_count += 1
            grad_abs_sum += param.grad.detach().abs().sum().item()

        if grad_param_count == 0:
            raise RuntimeError(f"{tag} backward did not produce parameter gradients.")
        if grad_abs_sum == 0.0:
            raise RuntimeError(f"{tag} backward gradients are all zeros.")
        return grad_param_count, grad_abs_sum

    configs = build_debug_configs()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    debug_model = Model(configs).to(device)
    debug_model.train()

    input_btchw = torch.randn(2, 6, len(configs.in_category), 16, 32, device=device)
    expected_output_shape = (2, 6, 1, 16, 32)
    debug_summary = {
        "device": str(device),
        "input_btchw_shape": list(input_btchw.shape),
    }

    debug_model.zero_grad(set_to_none=True)
    model_input = input_btchw.detach().clone().requires_grad_(True)
    model_output = debug_model.model(model_input)
    ensure_shape(model_output, expected_output_shape, "self.model")
    model_loss = model_output.square().mean()
    model_loss.backward()
    ensure_input_grad(model_input, "self.model")
    model_grad_count, model_grad_abs_sum = summarize_gradients(
        debug_model.model, "self.model"
    )
    debug_summary["self.model"] = {
        "output_btchw_shape": list(model_output.shape),
        "loss": float(model_loss.detach().cpu().item()),
        "grad_param_count": model_grad_count,
        "grad_abs_sum": model_grad_abs_sum,
        "input_grad_abs_sum": float(model_input.grad.detach().abs().sum().item()),
    }

    debug_model.zero_grad(set_to_none=True)
    forward_input = input_btchw.detach().clone().requires_grad_(True)
    forward_output = debug_model(forward_input)
    ensure_shape(forward_output, expected_output_shape, "forward")
    forward_loss = forward_output.square().mean()
    forward_loss.backward()
    ensure_input_grad(forward_input, "forward")
    forward_grad_count, forward_grad_abs_sum = summarize_gradients(
        debug_model.model, "forward"
    )
    debug_summary["forward"] = {
        "output_btchw_shape": list(forward_output.shape),
        "loss": float(forward_loss.detach().cpu().item()),
        "grad_param_count": forward_grad_count,
        "grad_abs_sum": forward_grad_abs_sum,
        "input_grad_abs_sum": float(forward_input.grad.detach().abs().sum().item()),
    }

    print(json.dumps(debug_summary, ensure_ascii=False, indent=2))
