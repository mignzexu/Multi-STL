"""Stage2 owns the velocity model, the frozen codec reference, and checkpoint restore."""

import json
from pathlib import Path
from tempfile import TemporaryFile

import torch

from ...Model_system import System
from ..framework import TestSampleOrder, step_lr, unpack_batch
from ..weatherbench import target_fields, validate_data_config
from .codec_source import FrozenCodec
from .Stage2_model import LatentFlow
from .verification import EnsembleVerification, write_ensemble


class Model(System):
    source_prefix = "model." + LatentFlow.external_state_prefixes[0]

    def __init__(self, configs):
        validate_data_config(configs)
        super().__init__(configs)
        variables = list(configs.out_category)
        self.tp_channel = variables.index("tp") if "tp" in variables else None
        self._ensemble_spool = None

    def get_model(self):
        codec = FrozenCodec(self.configs)
        self.codec_signature = codec.signature
        return LatentFlow(self.configs, codec)

    def on_train_start(self):
        super().on_train_start()
        if self.model.stats_fitted:
            return
        # Every rank sees the same evenly spaced training histories, independent
        # of the shuffled/distributed sampler. Validation/test never fit moments.
        dataset = self.trainer.train_dataloader.dataset
        limit = self.configs.flowcast_calibration_windows
        if limit < 0:
            raise ValueError("flowcast_calibration_windows must be nonnegative (0 = all training windows)")
        count = min(limit or len(dataset), len(dataset))
        indices = torch.linspace(0, len(dataset) - 1, steps=count, dtype=torch.float64).round().long().tolist()
        histories = (dataset[i][0].unsqueeze(0).to(self.device) for i in indices)
        self.model.fit_latent_stats(histories)

    def configure_optimizers(self):
        cfg = self.configs
        params = (p for p in self.model.field.parameters() if p.requires_grad)
        optimizer = torch.optim.AdamW(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
        self._last_configured_optimizer = optimizer
        # The optimizer hook runs after actual updates, including with accumulation/AMP.
        optimizer.register_step_post_hook(lambda *_: self.model.update_ema())
        return {"optimizer": optimizer, "lr_scheduler": step_lr(self, optimizer)}

    def training_step(self, batch, batch_idx):
        history, target, _ = unpack_batch(batch)
        loss = self.model.training_loss(history, target_fields(target, self.configs))
        return {"loss": loss, "train_loss": loss.detach(), "batch_size": history.shape[0]}

    def validation_step(self, batch, batch_idx):
        history, target, _ = unpack_batch(batch)
        label = target_fields(target, self.configs)
        world_size = self._trainer.world_size if self._trainer is not None else 1
        seed = self.configs.seed + world_size * batch_idx + self.global_rank
        generator = torch.Generator(device=history.device).manual_seed(seed)
        # The frozen encoder's output is shared; the live and EMA fields still
        # project auxiliary inputs independently.
        history_latent = self.model.encode_history(history)
        loss = self.model.training_loss(history, label, generator, history_latent=history_latent)
        ensemble = self.sample_ensemble(history, frames=label.shape[1], members=self.configs.flowcast_validation_members,
                                        generator=generator, history_latent=history_latent)
        mean = self._nonnegative_tp(ensemble.mean(dim=1))
        return {"val_loss": loss.detach(), "batch_size": history.shape[0],
                "output": mean.detach(), "label": label.detach()}

    def _nonnegative_tp(self, forecasts, *, physical=False):
        if self.tp_channel is None:
            return forecasts
        index = self.tp_channel
        minimum = 0.0
        if not physical:
            offset = self.standardizer.metric_mean[..., index:index + 1, :, :].float()
            scale = self.standardizer.metric_std[..., index:index + 1, :, :].float()
            minimum = -offset / scale
            # Use the closest representable lower bound that denormalizes to >= 0.
            higher = torch.nextafter(minimum, torch.full_like(minimum, torch.inf))
            minimum = torch.where(minimum * scale + offset < 0, higher, minimum)
        tp = forecasts[..., index:index + 1, :, :].float()
        tp = torch.where(torch.isfinite(tp), tp.clamp_min(minimum), tp)
        if forecasts.shape[-3] == 1:
            return tp
        return torch.cat((forecasts[..., :index, :, :], tp, forecasts[..., index + 1:, :, :]), dim=-3)

    def sample_ensemble(self, history, *, frames=None, members=None, steps=None, generator=None, history_latent=None):
        ensemble = self.model.sample_ensemble(
            history, frames=self.test_seq if frames is None else frames,
            members=self.configs.flowcast_members if members is None else members,
            steps=self.configs.flowcast_steps if steps is None else steps,
            generator=generator, history_latent=history_latent,
        )
        return self._nonnegative_tp(ensemble)

    def forward(self, batch_x, batch_y=None, *, frames=None, members=None, steps=None, generator=None, **kwargs):
        ensemble = self.sample_ensemble(batch_x, frames=frames, members=members, steps=steps, generator=generator)
        return self._nonnegative_tp(ensemble.mean(dim=1))

    def test_prepare(self, data_idx, is_save):
        super().test_prepare(data_idx, is_save)
        # Our save logic uses sampler indices into the original dataset order.
        self.data_idx = data_idx

    def on_test_epoch_start(self):
        super().on_test_epoch_start()
        self.recoder._reset_epoch_accumulators()
        self.save_list.clear()
        self.label_list.clear()
        self._ensemble_verification = EnsembleVerification(self.configs, self.device)
        interval = self.save_interval if self.save else None
        self._test_order = TestSampleOrder(self.trainer.test_dataloaders.sampler, interval)

    def test_step(self, batch, batch_idx):
        history, target, metadata = unpack_batch(batch)
        count, saved = self._test_order.next_batch(history.shape[0])
        if count == 0:
            return

        options = {key: metadata[key] for key in ("frames", "members", "steps", "generator") if key in metadata}
        ensemble = self.sample_ensemble(history[:count], **options)
        ensemble = self.standardizer.de_standardizing(ensemble.float(), "metric").float()
        ensemble = self._nonnegative_tp(ensemble, physical=True)
        target = target_fields(target[:count], self.configs)
        label = self.standardizer.de_standardizing(target.float(), "metric").float()
        mean = ensemble.mean(dim=1)
        self._ensemble_verification.update(ensemble, mean, label)
        self.recoder.within_the_epoch(mean, label)

        if saved is not None:
            offset, index = saved
            if self._ensemble_spool is None:
                self._ensemble_spool = TemporaryFile(dir=self.configs.obj_dir)
            self._ensemble_spool.write(ensemble[offset].detach().cpu().numpy().tobytes())
            self.save_list.append(mean[offset].detach().cpu())
            self.label_list.append(self.data_idx[index])

    def test_save(self, path):
        super().test_save(path)
        if self._ensemble_spool is not None:
            suffix = f"_rank{self.global_rank}" if self._dist_is_ready() else ""
            shape = (len(self.save_list), self.configs.flowcast_members, *self.save_list[0].shape)
            write_ensemble(Path(path) / "outputs" / f"out_ensemble{suffix}.npy", self._ensemble_spool, shape)
            self._ensemble_spool.close()
            self._ensemble_spool = None

    def on_test_epoch_end(self):
        super().on_test_epoch_end()
        report = self._ensemble_verification.result(self._all_reduce_sum)
        if self._is_global_zero():
            path = Path(self.configs.obj_dir) / "ensemble_result.json"
            path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    def teardown(self, stage):
        super().teardown(stage)
        if self._ensemble_spool is not None:
            self._ensemble_spool.close()
            self._ensemble_spool = None

    def on_save_checkpoint(self, checkpoint):
        super().on_save_checkpoint(checkpoint)
        checkpoint["flowcast_codec_signature"] = self.codec_signature
        checkpoint["state_dict"] = {key: value for key, value in checkpoint["state_dict"].items()
                                    if not key.startswith(self.source_prefix)}

    def on_load_checkpoint(self, checkpoint):
        super().on_load_checkpoint(checkpoint)
        if checkpoint.get("flowcast_codec_signature") != self.codec_signature:
            raise ValueError("FlowCast checkpoint requires its original Stage1 codec project")
        checkpoint["state_dict"].update((key, value) for key, value in self.state_dict().items()
                                        if key.startswith(self.source_prefix))
