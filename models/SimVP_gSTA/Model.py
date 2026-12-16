import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.optim.lr_scheduler import OneCycleLR

if __package__ in (None, ""):
    PROJECT_ROOT = Path(__file__).resolve().parents[2]
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from gSTA_model import gSTA_Model
    from models.Model_system import System
    from models.SimVP_gSTA.utils import configure_training
else:
    from .gSTA_model import gSTA_Model
    from ..Model_system import System
    from .utils import configure_training


class Model(System):
    def __init__(self, configs):
        super().__init__(configs)

    def get_model(self):
        return gSTA_Model(self.configs)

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

    def configure_optimizers(self):
        return configure_training(self)

    def backward(self, loss, *args, **kwargs):
        # AdaHessian computes Hessian-vector products from parameter gradients.
        if getattr(self.configs, "optimizer", "").lower().split("_")[-1] == "adahessian":
            kwargs["create_graph"] = True
        super().backward(loss, *args, **kwargs)

    def lr_scheduler_step(self, scheduler, metric):
        if isinstance(scheduler, OneCycleLR):
            scheduler.step()
        else:
            scheduler.step(epoch=self.current_epoch)

    def training_step(self, batch, batch_idx):
        batch_x, batch_y, _ = self.unpack_batch(batch)
        pred = self._predict_horizon(batch_x, self.aft_seq_length)
        label = batch_y[:, :, self.label_idx[0] : self.label_idx[1], :, :]
        loss = self.criterion(pred, label)

        return {
            "loss": loss,
            "train_loss": loss.detach(),
            "batch_size": batch_x.shape[0],
        }

    def validation_step(self, batch, batch_idx):
        batch_x, batch_y, _ = self.unpack_batch(batch)
        pred = self._predict_horizon(batch_x, self.aft_seq_length)
        label = batch_y[:, :, self.label_idx[0] : self.label_idx[1], :, :]
        loss = self.criterion(pred, label)

        return {
            "val_loss": loss.detach(),
            "batch_size": batch_x.shape[0],
            "output": pred.detach(),
            "label": label.detach(),
        }


if __name__ == "__main__":
    torch.manual_seed(0)

    def build_debug_configs():
        debug_dir = Path(__file__).resolve().parent / "_debug"
        debug_dir.mkdir(parents=True, exist_ok=True)
        return SimpleNamespace(
            total_seq=[2, 2],
            test_seq=2,
            batch_size=2,
            label_idx=[0, 1],
            in_category=["tp"],
            out_category=["tp"],
            img_size=[8, 8],
            N_S=2,
            N_T=2,
            hid_S=4,
            hid_T=8,
            mlp_ratio=2.0,
            drop=0.0,
            drop_path=0.0,
            spatio_kernel_enc=3,
            spatio_kernel_dec=3,
            learning_rate=5e-4,
            weight_decay=0.0,
            lr_min=1e-6,
            warmup_lr_init=1e-5,
            warmup_t=0,
            k_decay=1.0,
            epoch=1,
            std_method="z_score",
            std_params={
                "dataset": {
                    "mean": [[[[0.0]]]],
                    "std": [[[[1.0]]]],
                },
                "metric": {
                    "mean": [[[[[0.0]]]]],
                    "std": [[[[[1.0]]]]],
                },
            },
            threshold=[[0.5]],
            metrics=["mae", "mse"],
            obj_dir=str(debug_dir),
        )

    def bcthw_to_btchw(tensor):
        return tensor.permute(0, 2, 1, 3, 4).contiguous()

    def btchw_to_bcthw(tensor):
        return tensor.permute(0, 2, 1, 3, 4).contiguous()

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

    def ensure_input_grad(tensor, tag):
        if tensor.grad is None:
            raise RuntimeError(f"{tag} backward did not produce input gradients.")
        if not torch.isfinite(tensor.grad).all():
            raise RuntimeError(f"{tag} input gradients contain non-finite values.")

    def ensure_shape(tensor, expected_shape, tag):
        actual_shape = tuple(tensor.shape)
        if actual_shape != expected_shape:
            raise RuntimeError(
                f"{tag} expected BCTHW shape {expected_shape}, but got {actual_shape}."
            )

    debug_configs = build_debug_configs()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    debug_model = Model(debug_configs).to(device)
    debug_model.train()

    batch_size = 2
    channels = len(debug_configs.in_category)
    timesteps = debug_configs.total_seq[0]
    height, width = debug_configs.img_size
    input_bcthw = torch.randn(batch_size, channels, timesteps, height, width, device=device)
    expected_output_shape = (
        batch_size,
        len(debug_configs.out_category),
        debug_configs.total_seq[1],
        height,
        width,
    )

    debug_summary = {
        "device": str(device),
        "input_bcthw_shape": list(input_bcthw.shape),
    }

    debug_model.zero_grad(set_to_none=True)
    model_input_bcthw = input_bcthw.detach().clone().requires_grad_(True)
    model_output_btchw = debug_model.model(bcthw_to_btchw(model_input_bcthw))
    model_output_bcthw = btchw_to_bcthw(model_output_btchw)
    ensure_shape(model_output_bcthw, expected_output_shape, "self.model")
    model_loss = model_output_bcthw.square().mean()
    model_loss.backward()
    ensure_input_grad(model_input_bcthw, "self.model")
    model_grad_count, model_grad_abs_sum = summarize_gradients(debug_model.model, "self.model")
    debug_summary["self.model"] = {
        "output_bcthw_shape": list(model_output_bcthw.shape),
        "loss": float(model_loss.detach().cpu().item()),
        "grad_param_count": model_grad_count,
        "grad_abs_sum": model_grad_abs_sum,
        "input_grad_abs_sum": float(model_input_bcthw.grad.detach().abs().sum().item()),
    }

    debug_model.zero_grad(set_to_none=True)
    forward_input_bcthw = input_bcthw.detach().clone().requires_grad_(True)
    forward_output_btchw = debug_model(bcthw_to_btchw(forward_input_bcthw))
    forward_output_bcthw = btchw_to_bcthw(forward_output_btchw)
    ensure_shape(forward_output_bcthw, expected_output_shape, "forward")
    forward_loss = forward_output_bcthw.square().mean()
    forward_loss.backward()
    ensure_input_grad(forward_input_bcthw, "forward")
    forward_grad_count, forward_grad_abs_sum = summarize_gradients(debug_model.model, "forward")
    debug_summary["forward"] = {
        "output_bcthw_shape": list(forward_output_bcthw.shape),
        "loss": float(forward_loss.detach().cpu().item()),
        "grad_param_count": forward_grad_count,
        "grad_abs_sum": forward_grad_abs_sum,
        "input_grad_abs_sum": float(forward_input_bcthw.grad.detach().abs().sum().item()),
    }

    print(json.dumps(debug_summary, indent=2, ensure_ascii=False))

