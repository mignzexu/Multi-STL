"""Multi-STL training and point-forecast adapter for CEF ensembles."""

import sys
from pathlib import Path

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from models.CEF.CEF_model import CEFNet
    from models.CEF.utils import (
        estimate_residual_std,
        resolve_cef_runtime,
        resolve_channel_order,
        validate_residual_std,
    )
    from models.Model_system import System
else:
    from ..Model_system import System
    from .CEF_model import CEFNet
    from .utils import (
        estimate_residual_std,
        resolve_cef_runtime,
        resolve_channel_order,
        validate_residual_std,
    )


class Model(System):
    def __init__(self, configs):
        super().__init__(configs)
        expected = (self.model.direct_frames * self.model.frame_hours, self.model.channels)
        residual_std = validate_residual_std(getattr(configs, "cef_residual_std", None), expected)
        self.register_buffer("residual_std", residual_std, persistent=False)

    def get_model(self):
        cfg = self.configs
        runtime = resolve_cef_runtime(cfg, self.pre_seq_length, self.aft_seq_length, self.label_idx)
        self._runtime = runtime
        self._iter_hours = runtime["iter_hours"]
        self._train_lead_stride = runtime["train_lead_stride"]

        channels, static_channels, self._channel_order = resolve_channel_order(
            cfg.in_category,
            cfg.out_category,
            self.label_idx,
            runtime["static_variables"],
        )
        attn_resolutions = tuple(getattr(cfg, "cef_attn_resolutions", (32,)))
        model = CEFNet(
            channels=channels,
            static_channels=static_channels,
            img_size=cfg.img_size,
            filters=cfg.cef_filters,
            frame_hours=runtime["frame_hours"],
            history_hours=runtime["history_hours"],
            direct_hours=runtime["direct_hours"],
            variant=cfg.cef_variant,
            attn_resolutions=attn_resolutions,
        )
        if (
            self.pre_seq_length < model.history_frames
            or not 1 <= self._train_lead_stride <= self.aft_seq_length <= model.direct_frames
        ):
            raise ValueError(
                f"CEF history/target sequence [{self.pre_seq_length}, {self.aft_seq_length}] does not fit "
                f"configured schedule (history_frames={model.history_frames}, direct_frames={model.direct_frames}, "
                f"train_lead_stride={self._train_lead_stride})"
            )
        if self._iter_hours is not None:
            if (
                self._iter_hours <= 0
                or self._iter_hours % model.frame_hours
                or self._iter_hours > runtime["direct_hours"]
            ):
                raise ValueError(
                    "CEF cef_iter_hours must be a positive multiple of cef_frame_hours within cef_direct_hours"
                )
        sampler = getattr(cfg, "cef_sampler", "heun")
        if sampler not in {"heun", "edm"}:
            raise ValueError(f"Unknown CEF sampler {sampler!r}")
        s_churn = float(getattr(cfg, "cef_s_churn", 2.5))
        s_min = float(getattr(cfg, "cef_s_min", 0.75))
        s_max = float(getattr(cfg, "cef_s_max", 80.0))
        s_noise = float(getattr(cfg, "cef_s_noise", 1.05))
        if s_churn < 0 or s_noise <= 0 or s_min < 0 or s_max < s_min:
            raise ValueError("Invalid CEF EDM sampler parameters")
        if bool(getattr(cfg, "cef_auto_residual_std", False)):
            max_batches = int(getattr(cfg, "cef_residual_std_max_batches", 64))
            if max_batches < 1:
                raise ValueError(f"cef_residual_std_max_batches must be >= 1, got {max_batches}")
        if runtime["adapted"]:
            print(
                f"[CEF] 已按数据集配置动态适配: frame_hours={runtime['frame_hours']}, "
                f"history_hours={runtime['history_hours']} ({model.history_frames}帧), "
                f"direct_hours={runtime['direct_hours']} ({model.direct_frames}帧), "
                f"iter_hours={self._iter_hours}, static={runtime['static_variables']}",
                flush=True,
            )
        return model

    def on_train_start(self):
        super().on_train_start()
        if self.residual_std is not None:
            return
        if not bool(getattr(self.configs, "cef_auto_residual_std", False)):
            return
        trainer = self.__dict__.get("_trainer")
        loader = getattr(trainer, "train_dataloader", None) if trainer is not None else None
        if loader is None and trainer is not None and getattr(trainer, "datamodule", None) is not None:
            loader = trainer.datamodule.train_dataloader()
        if loader is None:
            return
        max_batches = int(getattr(self.configs, "cef_residual_std_max_batches", 64))
        estimated = estimate_residual_std(
            loader,
            unpack_batch=self.unpack_batch,
            prepare_history=self._prepare_history,
            extract_targets=self._targets,
            channels=self.model.channels,
            frame_hours=self.model.frame_hours,
            direct_frames=self.model.direct_frames,
            max_batches=max_batches,
        )
        if estimated is not None:
            self.residual_std = estimated.to(device=self.device, dtype=torch.float32)
            print(
                f"[CEF] 自动统计训练集残差标准差完成: shape={tuple(self.residual_std.shape)}, "
                f"max_batches={max_batches}",
                flush=True,
            )

    def on_save_checkpoint(self, checkpoint):
        super().on_save_checkpoint(checkpoint)
        if self.residual_std is not None:
            checkpoint["cef_residual_std"] = self.residual_std.detach().cpu()

    def on_load_checkpoint(self, checkpoint):
        super().on_load_checkpoint(checkpoint)
        saved = checkpoint.get("cef_residual_std")
        if saved is not None and self.residual_std is None:
            expected = (self.model.direct_frames * self.model.frame_hours, self.model.channels)
            self.residual_std = validate_residual_std(saved, expected).to(device=self.device)

    def _prepare_history(self, batch_x):
        if self._channel_order is None:
            return batch_x
        index = torch.tensor(self._channel_order, device=batch_x.device, dtype=torch.long)
        return batch_x.index_select(2, index)

    def _targets(self, batch_y):
        lo, hi = self.label_idx[0], self.label_idx[1]
        if batch_y.shape[2] == hi - lo:
            return batch_y
        return batch_y[:, :, lo:hi]

    def sample_ensemble(self, batch_x, *, frames=None, members=None, steps=None,
                        iter_hours=None, sampler=None, generator=None):
        cfg = self.configs
        if members is None:
            members = 1 if cfg.cef_variant == "deterministic" else cfg.cef_members
        return self.model.sample(
            self._prepare_history(batch_x),
            frames=self.test_seq if frames is None else frames,
            members=members,
            steps=cfg.cef_sampling_steps if steps is None else steps,
            alpha=cfg.cef_alpha,
            iter_hours=self._iter_hours if iter_hours is None else iter_hours,
            sampler=getattr(cfg, "cef_sampler", "heun") if sampler is None else sampler,
            s_churn=float(getattr(cfg, "cef_s_churn", 2.5)),
            s_min=float(getattr(cfg, "cef_s_min", 0.75)),
            s_max=float(getattr(cfg, "cef_s_max", 80.0)),
            s_noise=float(getattr(cfg, "cef_s_noise", 1.05)),
            generator=generator,
        )

    def forward(self, batch_x, batch_y=None, **kwargs):
        return self.sample_ensemble(
            batch_x,
            frames=kwargs.get("frames"),
            members=kwargs.get("members"),
            steps=kwargs.get("steps"),
            iter_hours=kwargs.get("iter_hours"),
            sampler=kwargs.get("sampler"),
            generator=kwargs.get("generator"),
        ).mean(dim=1)

    def configure_optimizers(self):
        cfg = self.configs
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=cfg.learning_rate,
            weight_decay=cfg.weight_decay,
        )
        self._last_configured_optimizer = optimizer
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, int(cfg.epoch)),
            eta_min=float(getattr(cfg, "lr_min", 0.0)),
        )
        warmup_steps = int(getattr(cfg, "lr_warmup_steps", 0))
        if warmup_steps > 0:
            warmup = torch.optim.lr_scheduler.LinearLR(
                optimizer,
                start_factor=float(getattr(cfg, "lr_warmup_start_factor", 0.001)),
                end_factor=1.0,
                total_iters=warmup_steps,
            )
            return [optimizer], [
                {"scheduler": warmup, "interval": "step", "frequency": 1},
                {"scheduler": cosine, "interval": "epoch", "frequency": 1},
            ]
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": cosine, "interval": "epoch", "frequency": 1},
        }

    def training_step(self, batch, batch_idx):
        x, y, _ = self.unpack_batch(batch)
        loss = self.model.training_loss(
            self._prepare_history(x),
            self._targets(y),
            self._train_lead_stride,
            self.residual_std,
        )
        return {"loss": loss, "train_loss": loss.detach(), "batch_size": x.shape[0]}

    def validation_step(self, batch, batch_idx):
        x, y, _ = self.unpack_batch(batch)
        history = self._prepare_history(x)
        target = self._targets(y)
        cfg = self.configs
        seed = int(getattr(cfg, "seed", 0))
        generator = torch.Generator(device=x.device).manual_seed(seed + int(batch_idx))
        loss = self.model.training_loss(
            history,
            target,
            self._train_lead_stride,
            self.residual_std,
            generator,
        )
        ensemble = self.sample_ensemble(
            x,
            frames=target.shape[1],
            steps=cfg.cef_validation_steps,
            members=1 if cfg.cef_variant == "deterministic" else cfg.cef_validation_members,
            generator=generator,
        )
        return {
            "val_loss": loss.detach(),
            "batch_size": x.shape[0],
            "output": ensemble.mean(dim=1).detach(),
            "label": target.detach(),
        }


if __name__ == "__main__":
    from argparse import Namespace
    from tempfile import TemporaryDirectory

    from models.CEF.config import CEF_Config

    torch.manual_seed(0)
    with TemporaryDirectory(prefix="cef-self-check-") as directory:
        options = CEF_Config("weatherbench_auto").model_config
        options.update(
            cef_filters=4,
            cef_sampling_steps=2,
            cef_validation_steps=2,
            cef_members=2,
        )
        cfg = Namespace(
            **options,
            dataset="weatherbench",
            total_seq=[2, 2],
            test_seq=3,
            label_idx=[0, 1],
            batch_size=2,
            epoch=2,
            in_category=["t2m"],
            out_category=["t2m"],
            img_size=[8, 8],
            std_method="z_score",
            std_params={"metric": {"mean": [[[[[0.0]]]]], "std": [[[[[1.0]]]]]}},
            metrics=["mse"],
            threshold=[[]],
            obj_dir=directory,
            seed=0,
        )
        model = Model(cfg)
        x, y = torch.randn(2, 2, 1, 8, 8), torch.randn(2, 2, 1, 8, 8)
        loss = model.training_step((x, y, {"tag": "smoke"}), 0)["loss"]
        loss.backward()
        assert any(
            parameter.grad is not None and parameter.grad.abs().sum() > 0
            for parameter in model.model.parameters()
        )
        model.eval()
        with torch.no_grad():
            val_out = model.validation_step((x, y, {"tag": "smoke"}), 0)
            assert val_out["output"].shape == (2, 2, 1, 8, 8)
            assert model(x, tag="ignored_metadata").shape == (2, 3, 1, 8, 8)
            assert model.sample_ensemble(x).shape == (2, 2, 3, 1, 8, 8)
        print("CEF training gradient, validation, and rolling ensemble shapes verified.")
