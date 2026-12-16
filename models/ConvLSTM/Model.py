import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.optim.lr_scheduler import OneCycleLR

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from models.Model_system import System
from models.ConvLSTM.ConvLSTM_model import ScheduledSamplingWrapper
from models.ConvLSTM.utils import configure_training, sampling_mask


class Model(System):
    def __init__(self, configs):
        super().__init__(configs)
        self.eta = float(configs.sampling_start_value)

    def get_model(self):
        return ScheduledSamplingWrapper(vars(self.configs))

    def _predict(self, batch_x):
        return self.model(batch_x)["pred"]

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

    def on_save_checkpoint(self, checkpoint):
        checkpoint["sampling_eta"] = self.eta

    def on_load_checkpoint(self, checkpoint):
        self.eta = checkpoint.get("sampling_eta", self.eta)

    def training_step(self, batch, batch_idx):
        batch_x, batch_y, _ = self.unpack_batch(batch)
        self.eta, mask = sampling_mask(batch_x, self.configs, self.global_step, self.eta)
        loss = self.model(batch_x, batch_y, mask, return_loss=True)["loss"]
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


def _build_debug_configs():
    debug_dir = Path(__file__).resolve().parent / "_debug"
    debug_dir.mkdir(parents=True, exist_ok=True)
    return SimpleNamespace(
        total_seq=[2, 2], test_seq=2, batch_size=2, label_idx=[0, 1], in_category=["tp"], out_category=["tp"],
        img_size=[8, 8], reverse_scheduled_sampling=0, r_sampling_step_1=25000, r_sampling_step_2=50000,
        r_exp_alpha=5000, scheduled_sampling=1, sampling_stop_iter=50000, sampling_start_value=1.0,
        sampling_changing_rate=0.00002, num_hidden="4,4", filter_size=3, stride=1, patch_size=2, layer_norm=0,
        learning_rate=5e-4, weight_decay=0.0, epoch=1, std_method="z_score",
        std_params={"dataset": {"mean": [[[[0.0]]]], "std": [[[[1.0]]]]}, "metric": {"mean": [[[[[0.0]]]]], "std": [[[[[1.0]]]]]}},
        threshold=[[0.5]], metrics=["mae", "mse"], obj_dir=str(debug_dir), save_interval=1,
    )


def _summarize_gradients(module, tag):
    grad_param_count = 0
    grad_abs_sum = 0.0
    for param in module.parameters():
        if param.grad is not None:
            grad_param_count += 1
            grad_abs_sum += param.grad.detach().abs().sum().item()
    if grad_param_count == 0 or grad_abs_sum == 0.0:
        raise RuntimeError(f"{tag} backward did not produce parameter gradients.")
    return grad_param_count, grad_abs_sum


if __name__ == "__main__":
    torch.manual_seed(0)
    configs = _build_debug_configs()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    debug_model = Model(configs).to(device)
    batch_x = torch.randn(2, configs.total_seq[0], 1, 8, 8, device=device, requires_grad=True)
    batch_y = torch.randn(2, configs.total_seq[1], 1, 8, 8, device=device)
    debug_model.zero_grad(set_to_none=True)
    train_out = debug_model.training_step((batch_x, batch_y), 0)
    train_out["loss"].backward()
    grad_count, grad_sum = _summarize_gradients(debug_model.model, "training_step")
    print(f"[training_step] loss: {train_out['loss'].item():.6f}, grad params: {grad_count}, grad sum: {grad_sum:.4f}")
    debug_model.zero_grad(set_to_none=True)
    forward_input = batch_x.detach().clone().requires_grad_(True)
    forward_output = debug_model(forward_input)
    forward_output.square().mean().backward()
    grad_count, grad_sum = _summarize_gradients(debug_model.model, "forward")
    print(f"[forward] output shape: {tuple(forward_output.shape)}, grad params: {grad_count}, grad sum: {grad_sum:.4f}")
    print("All checks passed!")
