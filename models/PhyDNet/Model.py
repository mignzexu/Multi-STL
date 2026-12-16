import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.optim.lr_scheduler import OneCycleLR

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from models.Model_system import System
from models.PhyDNet.PhyDNet_model import PhyDNet_Model
from models.PhyDNet.utils import configure_training


class Model(System):
    def __init__(self, configs):
        super().__init__(configs)
        self.register_buffer("constraints", torch.eye(49).reshape(49, 7, 7), persistent=False)

    def get_model(self):
        return PhyDNet_Model(vars(self.configs), self.device)

    def _predict(self, batch_x):
        return self._target(self.model(batch_x)["pred"])

    def forward(self, batch_x, batch_y=None, **kwargs):
        if self.test_seq <= self.aft_seq_length:
            return self._predict(batch_x)[:, :self.test_seq]
        if len(self.configs.out_category) != len(self.configs.in_category):
            raise ValueError("Rolling prediction requires matching input and output channels.")
        predictions = []
        for _ in range(0, self.test_seq, self.aft_seq_length):
            frames = self._predict(batch_x)
            predictions.append(frames)
            batch_x = torch.cat((batch_x, frames), dim=1)[:, -self.pre_seq_length:]
        return torch.cat(predictions, dim=1)[:, :self.test_seq]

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
        ratio = max(0.0, 1.0 - self.current_epoch * 0.003)
        loss = self.model(batch_x, batch_y, self.constraints, ratio)["loss"]
        return {"loss": loss, "train_loss": loss.detach(), "batch_size": batch_x.shape[0]}

    def validation_step(self, batch, batch_idx):
        batch_x, batch_y, _ = self.unpack_batch(batch)
        pred = self._predict(batch_x)
        label = self._target(batch_y)
        loss = torch.nn.functional.mse_loss(pred, label)
        return {
            "val_loss": loss.detach(), "batch_size": batch_x.shape[0],
            "output": pred.detach(), "label": label.detach(),
        }

    def _target(self, frames):
        if frames.shape[2] == len(self.configs.in_category):
            return frames[:, :, slice(*self.label_idx)]
        return frames


if __name__ == "__main__":
    torch.manual_seed(0)
    import random
    random.seed(0)

    def build_debug_configs():
        debug_dir = Path(__file__).resolve().parent / "_debug"
        debug_dir.mkdir(parents=True, exist_ok=True)
        return SimpleNamespace(
            total_seq=[2, 2],
            test_seq=2,
            label_idx=[0, 1],
            in_category=["tp"],
            out_category=["tp"],
            img_size=[16, 16],
            patch_size=2,
            learning_rate=1e-4,
            weight_decay=0.0,
            batch_size=2,
            epoch=1,
            std_method="z_score",
            std_params={
                "dataset": {"mean": [[[[0.0]]]], "std": [[[[1.0]]]]},
                "metric": {"mean": [[[[[0.0]]]]], "std": [[[[[1.0]]]]]},
            },
            threshold=[[0.5]],
            metrics=["mae", "mse"],
            obj_dir=str(debug_dir),
            save_interval=1,
        )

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

    configs = build_debug_configs()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    debug_model = Model(configs).to(device)
    debug_model.train()

    batch_size = configs.batch_size
    channels = len(configs.in_category)
    height, width = configs.img_size
    batch_x = torch.rand(batch_size, configs.total_seq[0], channels, height, width, device=device)
    batch_y = torch.rand(batch_size, configs.total_seq[1], channels, height, width, device=device)
    expected_shape = (batch_size, configs.total_seq[1], channels, height, width)

    debug_model.zero_grad(set_to_none=True)
    model_input = batch_x.detach().clone().requires_grad_(True)
    model_output = debug_model.model(
        model_input,
        batch_y,
        debug_model.constraints.to(device),
        teacher_forcing_ratio=0.5,
    )
    if tuple(model_output["pred"].shape) != expected_shape:
        raise RuntimeError(f"self.model expected {expected_shape}, got {tuple(model_output['pred'].shape)}")
    model_output["loss"].backward()
    ensure_input_grad(model_input, "self.model")
    model_grad_count, model_grad_sum = summarize_gradients(debug_model.model, "self.model")

    debug_model.zero_grad(set_to_none=True)
    forward_input = batch_x.detach().clone().requires_grad_(True)
    forward_output = debug_model(forward_input)
    if tuple(forward_output.shape) != expected_shape:
        raise RuntimeError(f"forward expected {expected_shape}, got {tuple(forward_output.shape)}")
    forward_loss = forward_output.square().mean()
    forward_loss.backward()
    ensure_input_grad(forward_input, "forward")
    forward_grad_count, forward_grad_sum = summarize_gradients(debug_model.model, "forward")

    debug_model.test_seq = configs.total_seq[1] + 1
    rolling_output = debug_model(batch_x)
    rolling_expected_shape = (batch_size, debug_model.test_seq, channels, height, width)
    if tuple(rolling_output.shape) != rolling_expected_shape:
        raise RuntimeError(f"rolling forward expected {rolling_expected_shape}, got {tuple(rolling_output.shape)}")
    debug_model.test_seq = configs.test_seq

    print(json.dumps({
        "device": str(device),
        "self.model_shape": list(model_output["pred"].shape),
        "self.model_grad_params": model_grad_count,
        "self.model_grad_sum": model_grad_sum,
        "forward_shape": list(forward_output.shape),
        "forward_grad_params": forward_grad_count,
        "forward_grad_sum": forward_grad_sum,
    }, indent=2))
