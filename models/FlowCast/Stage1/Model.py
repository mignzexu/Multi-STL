"""Stage1 trains the frame codec on standardized WeatherBench fields."""

from itertools import chain

import torch

from ...Model_system import System
from ..framework import TestSampleOrder, step_lr, unpack_batch
from ..weatherbench import target_fields, validate_data_config
from .Stage1_model import FrameCodec, PatchDiscriminator


class Model(System):
    def __init__(self, configs):
        validate_data_config(configs)
        super().__init__(configs)
        if min(configs.flowcast_kl_weight, configs.flowcast_disc_weight, configs.flowcast_disc_warmup_epochs) < 0:
            raise ValueError("FlowCast codec loss weights and discriminator warmup must be nonnegative")
        self.discriminator = None
        if configs.flowcast_disc_weight > 0:
            if min(configs.img_size) < 24:
                raise ValueError("FlowCast PatchGAN needs grid dimensions >= 24; use flowcast_disc_weight=0 on tiny grids")
            self.discriminator = PatchDiscriminator(len(configs.out_category))

    def get_model(self):
        return FrameCodec(self.configs)

    def configure_optimizers(self):
        cfg = self.configs
        params = self.model.parameters()
        if self.discriminator is not None:
            params = chain(params, self.discriminator.parameters())
        optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, params),
                                      lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
        self._last_configured_optimizer = optimizer
        return {"optimizer": optimizer, "lr_scheduler": step_lr(self, optimizer)}

    def forward(self, batch_x, batch_y=None, **kwargs):
        return self.model(target_fields(batch_x, self.configs))

    def _reconstruction_loss(self, pixels):
        prediction, kl = self.model.reconstruct(pixels)
        absolute_error = (prediction.float() - pixels).abs().reshape(-1, *pixels.shape[-3:])
        nll = absolute_error.flatten(1).sum(dim=1).mean()
        # The released codec loss divides its frame-mean KL once more by batch size.
        loss = nll + self.configs.flowcast_kl_weight * kl / absolute_error.shape[0]
        return prediction, nll, loss

    def on_before_optimizer_step(self, optimizer):
        super().on_before_optimizer_step(optimizer)
        # Clip the VAE and PatchGAN separately after Lightning unscales gradients.
        limit = getattr(self.configs, "flowcast_codec_clip_norm", 1.0)
        if limit > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), limit)
            if self.discriminator is not None:
                torch.nn.utils.clip_grad_norm_(self.discriminator.parameters(), limit)

    def training_step(self, batch, batch_idx):
        history, target, _ = unpack_batch(batch)
        frames = torch.cat((target_fields(history, self.configs), target_fields(target, self.configs)), dim=1)
        # The upstream codec trains on individual frames, not entire video volumes.
        index = torch.randint(frames.shape[1], (frames.shape[0],), device=frames.device)
        pixels = frames[torch.arange(frames.shape[0], device=frames.device), index]
        prediction, nll, loss = self._reconstruction_loss(pixels)
        if self.discriminator is not None:
            loss = loss + self.discriminator.adversarial_loss(
                pixels, prediction, nll, self.model.vae.decoder.conv_out.weight,
                self.configs.flowcast_disc_weight, self.current_epoch >= self.configs.flowcast_disc_warmup_epochs,
            )
        return {"loss": loss, "train_loss": loss.detach(), "batch_size": history.shape[0]}

    def validation_step(self, batch, batch_idx):
        _, target, _ = unpack_batch(batch)
        label = target_fields(target, self.configs)
        prediction, _, loss = self._reconstruction_loss(label)
        return {"val_loss": loss.detach(), "batch_size": label.shape[0],
                "output": prediction.detach(), "label": label.detach()}

    def test_prepare(self, data_idx, is_save):
        super().test_prepare(data_idx, is_save)
        self.data_idx = data_idx  # Saving uses original dataset indices.

    def on_test_epoch_start(self):
        super().on_test_epoch_start()
        self.recoder._reset_epoch_accumulators()
        self.save_list.clear()
        self.label_list.clear()
        interval = self.save_interval if self.save else None
        self._test_order = TestSampleOrder(self.trainer.test_dataloaders.sampler, interval)

    def test_step(self, batch, batch_idx):
        # Stage1 evaluates reconstruction of known frames. Only Stage2 is a forecaster.
        _, target, _ = unpack_batch(batch)
        count, saved = self._test_order.next_batch(target.shape[0])
        if count == 0:
            return
        label = target_fields(target[:count], self.configs)
        output = self.standardizer.de_standardizing(self.model(label), "metric")
        label = self.standardizer.de_standardizing(label, "metric")
        self.recoder.within_the_epoch(output, label)
        if saved is not None:
            offset, index = saved
            self.save_list.append(output[offset].detach().cpu())
            self.label_list.append(self.data_idx[index])
