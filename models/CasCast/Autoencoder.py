"""Multi-STL Stage2 trainer for CasCast frame compression."""

import torch
from torch.nn import functional as F

from ..Model_system import System
from .CasCast_model import FrameCodec, PatchDiscriminator


class Model(System):
    def __init__(self, configs):
        super().__init__(configs)
        if configs.cascast_kl_weight < 0 or configs.cascast_disc_weight < 0 or configs.cascast_disc_start < 0:
            raise ValueError("CasCast VAE loss weights and discriminator start must be nonnegative")
        self.discriminator = PatchDiscriminator(len(configs.out_category)) if configs.cascast_disc_weight else None
        self.automatic_optimization = self.discriminator is None

    def get_model(self):
        if list(self.configs.in_category) != list(self.configs.out_category):
            raise ValueError("CasCast compression expects the same input and output channels")
        return FrameCodec(self.configs)

    def configure_optimizers(self):
        cfg = self.configs
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
        self._last_configured_optimizer = optimizer
        if self.discriminator is None:
            if getattr(cfg, "published_lr", False):
                return {"optimizer": optimizer, "lr_scheduler": self._step_lr(optimizer)}
            return optimizer
        discriminator = torch.optim.AdamW(
            self.discriminator.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay,
        )
        if getattr(cfg, "published_lr", False):
            return [optimizer, discriminator], [self._step_lr(optimizer), self._step_lr(discriminator)]
        return [optimizer, discriminator]

    def _step_lr(self, optimizer):
        warmup = round(0.1 * self.optimizer_steps() / self.trainer.max_epochs)
        lr_factor = 1e-6 / self.configs.learning_rate
        return self.step_lr(optimizer, warmup_steps=warmup, start_factor=lr_factor, min_factor=lr_factor)

    def forward(self, batch_x, batch_y=None, **kwargs):
        return self.model(batch_x)

    def _reconstruction_loss(self, frames, stochastic):
        prediction, kl = self.model.reconstruct(frames, stochastic=stochastic)
        loss = F.l1_loss(prediction, frames) + self.configs.cascast_kl_weight * kl
        return loss, prediction

    def training_step(self, batch, batch_idx):
        history, target, _ = self.unpack_batch(batch)
        frames = torch.cat((history, target), dim=1)
        if self.discriminator is None:
            loss, _ = self._reconstruction_loss(frames, stochastic=True)
        else:
            autoencoder, discriminator = self.optimizers()
            adversarial = self.global_step >= self.configs.cascast_disc_start
            self.toggle_optimizer(autoencoder)
            autoencoder.zero_grad()
            loss, prediction = self._reconstruction_loss(frames, stochastic=True)
            if adversarial:
                loss = loss - self.configs.cascast_disc_weight * self.discriminator(prediction).mean()
            self.manual_backward(loss)
            autoencoder.step()
            if getattr(self.configs, "published_lr", False):
                self.lr_schedulers()[0].step()
            self.untoggle_optimizer(autoencoder)
            if adversarial:
                self.toggle_optimizer(discriminator)
                discriminator.zero_grad()
                real = self.discriminator(frames)
                fake = self.discriminator(prediction.detach())
                disc_loss = 0.5 * (F.relu(1 - real).mean() + F.relu(1 + fake).mean())
                self.manual_backward(disc_loss)
                discriminator.step()
                if getattr(self.configs, "published_lr", False):
                    self.lr_schedulers()[1].step()
                self.untoggle_optimizer(discriminator)
        return {"loss": loss, "train_loss": loss.detach(), "batch_size": history.shape[0]}

    def validation_step(self, batch, batch_idx):
        _, target, _ = self.unpack_batch(batch)
        loss, prediction = self._reconstruction_loss(target, stochastic=False)
        return {"val_loss": loss.detach(), "batch_size": target.shape[0],
                "output": prediction.detach(), "label": target}

    def test_step(self, batch, batch_idx):
        # In Stage2 the task is reconstruction of known frames.
        _, target, _ = self.unpack_batch(batch)
        return super().test_step((target, target), batch_idx)
