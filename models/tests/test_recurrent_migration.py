"""CPU tests for the recurrent forecasting models and MMVP.

Run with python -m pytest models/tests/ -q.
Only the reference comparisons require a separate OpenSTL checkout.
"""

import importlib
import inspect
import json
import os
from pathlib import Path
import random
import runpy
import sys
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Instrument.models import Model_Instrument
SOURCE = Path(os.environ.get("OPENSTL_ROOT", ROOT.parents[1] / "OpenSTL")).resolve()
MODELS = {
    "convlstm": "ConvLSTM", "e3dlstm": "E3DLSTM", "mau": "MAU", "mim": "MIM",
    "predrnn": "PredRNN", "predrnnpp": "PredRNNpp", "predrnnv2": "PredRNNv2",
    "phydnet": "PhyDNet", "swinlstm_d": "SwinLSTM_D", "swinlstm_b": "SwinLSTM_B",
    "mmvp": "MMVP",
}
EXACT = dict(rtol=0, atol=0)


def registered(name, *, mc=None, subset=False):
    h = 32 if name == "mmvp" else 16
    w = h + 16 if subset else h
    cfg = SimpleNamespace(
        load_model=name, model_config=mc, total_seq=[3, 3], test_seq=3, img_size=[h, w],
        in_category=["u", "tp"] if subset else ["tp"], out_category=["tp"],
        label_idx=[1, 2] if subset else [0, 1], epoch=5, batch_size=2,
        metrics=["mse"], std_method=None, threshold=[[0.5]], layer_parallel="0",
    )
    cls = Model_Instrument(cfg, "train").model
    if hasattr(cfg, "num_hidden"):
        cfg.num_hidden = "8,8,8"
    if name == "mmvp":
        cfg.hid_S, cfg.hid_T = 8, 8
    if name.startswith("swinlstm"):
        cfg.embed_dim, cfg.window_size = 16, 2
        if name == "swinlstm_b":
            cfg.depths, cfg.num_heads = 2, 2
        else:
            cfg.depths_downsample = cfg.depths_upsample = "2,2"
            cfg.num_heads = "2,4"
    return cls, cfg


def seed():
    torch.manual_seed(1314)
    random.seed(1314)
    np.random.seed(1314)


class CpuTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        cls.addClassCleanup(torch.set_rng_state, torch.get_rng_state())
        cls.addClassCleanup(random.setstate, random.getstate())
        cls.addClassCleanup(np.random.set_state, np.random.get_state())
        torch.set_num_threads(2)


class LocalTests(CpuTest):
    def test_weatherbench_configs_only(self):
        allowed = {
            "tp_5_625", "mv_4_s6_5_625", "r_5_625", "t2m_1_40625",
            "t2m_5_625", "tcc_5_625", "uv10_5_625", "weather",
        }
        for name in MODELS:
            with self.subTest(model=name):
                cfg = SimpleNamespace(load_model=name)
                cls = Model_Instrument(cfg, "train").model
                profiles = runpy.run_path(str(Path(inspect.getfile(cls)).with_name("config.py")))["CONFIGS"]
                self.assertLessEqual(set(profiles), allowed)
                self.assertEqual(vars(cfg), {"load_model": name, **profiles["tp_5_625"]})

    def test_routes_and_scheduler_intervals(self):
        self.assertIs(registered("swinlstm")[0], registered("swinlstm_d")[0])
        for name in MODELS:
            with self.subTest(model=name):
                cls, cfg = registered(name)
                with self.assertRaisesRegex(ValueError, "Unknown -mc"):
                    registered(name, mc="unknown")
                self.assertIs(Model_Instrument(cfg, "test").model, cls)
                module = cls(cfg)
                module.trainer = SimpleNamespace(estimated_stepping_batches=15, current_epoch=0)
                spec = module.configure_optimizers()["lr_scheduler"]
                if cfg.scheduler == "onecycle":
                    self.assertEqual(spec["interval"], "step")
                    self.assertEqual(spec["scheduler"].total_steps, 15)
                else:
                    self.assertEqual(spec["interval"], "epoch")
                plans = Path(inspect.getfile(cls)).with_name("layer_p.json")
                for rule in json.loads(plans.read_text(encoding="utf-8"))["1"]["rules"]:
                    self.assertTrue(module.layer_parallel._resolve_targets(module.model, rule["module"]))

    def test_channel_selection_and_no_future_input(self):
        for name in MODELS:
            with self.subTest(model=name):
                cls, cfg = registered(name, subset=True)
                module = cls(cfg)
                x, y = torch.randn(2, 2, 3, 2, *cfg.img_size)
                label = y[:, :, 1:]
                loss = module.training_step((x, label, {}), 0)["loss"]
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                module.eval()
                with torch.no_grad():
                    val = module.validation_step((x, y), 0)
                    changed = module.validation_step((x, label + 100, {}), 1)
                    torch.testing.assert_close(val["label"], label, **EXACT)
                    torch.testing.assert_close(val["output"], changed["output"], **EXACT)
                    torch.testing.assert_close(val["output"], module(x), **EXACT)
                    torch.testing.assert_close(val["val_loss"], F.mse_loss(module(x), label))
                    self.assertEqual(module(x[:1]).shape, label[:1].shape)

    def test_sampling_and_checkpoint_state(self):
        cls, cfg = registered("predrnn")
        module = cls(cfg)
        cfg.sampling_changing_rate = 0.25
        module.training_step(tuple(torch.randn(2, 2, 3, 1, 16, 16)), 0)
        checkpoint = {}
        module.on_save_checkpoint(checkpoint)
        restored = cls(cfg)
        restored.on_load_checkpoint(checkpoint)
        self.assertEqual(restored.eta, 0.75)
        cfg.scheduled_sampling = 0
        restored.training_step(tuple(torch.randn(2, 2, 3, 1, 16, 16)), 1)
        self.assertEqual(restored.eta, 0.0)
        self.assertEqual(registered("predrnnv2")[1].reverse_scheduled_sampling, 1)

    def test_legacy_state_dicts(self):
        cls, cfg = registered("mim")
        module = cls(cfg)
        state = module.state_dict()
        for i, layer in enumerate(("stlstm_layer", "stlstm_layer_diff")):
            for key in list(state):
                if f".{layer}." in key:
                    state[key.replace(f".{layer}.", f".cell_list.{i}.")] = state[key]
        cls(cfg).load_state_dict(state, strict=True)

        cls, cfg = registered("mmvp")
        module = cls(cfg).eval()
        old = type(module.model)(dict(vars(cfg), total_seq=[6, 3])).eval()
        state = {"model." + k: v for k, v in old.state_dict().items()}
        module.load_state_dict(state, strict=True)
        x = torch.randn(2, 3, 1, *cfg.img_size)
        with torch.no_grad():
            expected = old(torch.cat((x, x[:, -1:].expand_as(x)), dim=1))["pred"]
            torch.testing.assert_close(module(x, torch.randn_like(x)), expected, **EXACT)


@unittest.skipUnless((SOURCE / "openstl").is_dir(), "OpenSTL checkout unavailable")
class ReferenceTests(CpuTest):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        sys.path.insert(0, str(SOURCE))
        cls.addClassCleanup(sys.path.remove, str(SOURCE))
        import openstl.models as reference
        from openstl.utils.parser import default_parser

        if SOURCE not in Path(reference.__file__).resolve().parents:
            raise RuntimeError("Unexpected reference checkout")
        cls.reference = reference
        cls.defaults = default_parser()

    def test_published_weatherbench_profiles(self):
        weather = SOURCE / "configs" / "weather"
        self.assertTrue(weather.is_dir())
        for name, model in MODELS.items():
            for path in weather.rglob(model.replace("_", "-") + ".py"):
                mc = path.parent.name
                with self.subTest(model=name, profile=mc):
                    cfg = SimpleNamespace(load_model=name, model_config=mc)
                    Model_Instrument(cfg, "train")
                    for key, value in runpy.run_path(str(path)).items():
                        if key.startswith("_") or key in {
                            "method", "batch_size", "val_batch_size", "drop_last",
                        }:
                            continue
                        key = {"lr": "learning_rate", "sched": "scheduler"}.get(key, key)
                        self.assertEqual(getattr(cfg, key), value, key)

    def test_sampling_boundaries(self):
        from openstl.utils import reserve_schedule_sampling_exp, schedule_sampling

        for name in ("predrnn", "predrnnv2"):
            cls, cfg = registered(name)
            sampling = importlib.import_module(cls.__module__).sampling_mask
            cfg.in_shape = (3, 1, 16, 16)
            cfg.pre_seq_length = cfg.aft_seq_length = 3
            cfg.total_length, cfg.device = 6, "cpu"
            x = torch.zeros(10, *cfg.in_shape)
            for step in (0, 25000, 36000, 50000):
                seed()
                _, compact = sampling(x, cfg, step, 0.55)
                seed()
                if cfg.reverse_scheduled_sampling:
                    expected = reserve_schedule_sampling_exp(step, 10, cfg)
                else:
                    _, expected = schedule_sampling(0.55, step, 10, cfg)
                torch.testing.assert_close(compact.expand_as(expected), expected, **EXACT)

    def build_reference(self, name, cfg):
        core = getattr(self.reference, MODELS[name] + "_Model")
        if name == "mmvp":
            return core(**vars(cfg))
        if name == "swinlstm_d":
            return core([2, 2], [2, 2], [2, 4], cfg)
        if name in ("phydnet", "swinlstm_b"):
            return core(cfg)
        return core(3, [8] * 3, cfg)

    def compute(self, name, ref, cfg, x, y, constraints=None):
        from openstl.utils import (
            reshape_patch, reshape_patch_back, reserve_schedule_sampling_exp, schedule_sampling,
        )

        if name == "mmvp":
            prediction = ref(x)
            return prediction, F.mse_loss(prediction, y)
        if name == "phydnet":
            if ref.training:
                return None, ref(x, y, constraints, teacher_forcing_ratio=1.0)
            return ref.inference(x, y, constraints, return_loss=False)
        frames = torch.cat((x, y), dim=1).permute(0, 1, 3, 4, 2).contiguous()
        if name.startswith("swinlstm"):
            result, loss = ref(frames)
        else:
            frames = reshape_patch(frames, cfg.patch_size)
            reverse = getattr(cfg, "reverse_scheduled_sampling", False)
            if ref.training:
                if reverse:
                    mask = reserve_schedule_sampling_exp(0, len(x), cfg)
                else:
                    _, mask = schedule_sampling(1.0, 0, len(x), cfg)
            else:
                mask = torch.zeros_like(frames[:, :4 if reverse else 2])
                if reverse:
                    mask[:, :2] = 1
            result, loss = ref(frames, mask, return_loss=ref.training)
            if name == "mau":
                return result[:, -3:], loss
            result = reshape_patch_back(result, cfg.patch_size)
        return result[:, -3:].permute(0, 1, 4, 2, 3), loss

    def test_predictions_losses_gradients_and_learning_rates(self):
        for name in MODELS:
            with self.subTest(model=name):
                self.compare(name)

    def compare(self, name):
        from openstl.core import get_optim_scheduler

        cls, cfg = registered(name)
        cfg.in_shape = (3, 1, *cfg.img_size)
        cfg.pre_seq_length = cfg.aft_seq_length = 3
        cfg.total_length, cfg.device = 6, "cpu"
        seed()
        ref = self.build_reference(name, cfg)
        seed()
        module = cls(cfg)
        net = getattr(module.model, "core_model", module.model)
        torch.testing.assert_close(net.state_dict(), ref.state_dict(), **EXACT)
        x, y = torch.randn(2, 2, *cfg.in_shape)
        constraints = getattr(module, "constraints", None)
        module.eval()
        ref.eval()
        with torch.no_grad():
            expected, _ = self.compute(name, ref, cfg, x, y, constraints)
            torch.testing.assert_close(module(x), expected, **EXACT)
        if name == "mim":
            # The reference caches MIMS memory across calls. Compare independent sequences.
            seed()
            ref = self.build_reference(name, cfg)
        module.train()
        ref.train()
        seed()
        _, expected_loss = self.compute(name, ref, cfg, x, y, constraints)
        seed()
        loss = module.training_step((x, y), 0)["loss"]
        torch.testing.assert_close(loss, expected_loss, **EXACT)
        loss.backward()
        expected_loss.backward()
        for key, param in ref.named_parameters():
            torch.testing.assert_close(net.get_parameter(key).grad, param.grad, **EXACT)

        source = dict(self.defaults, lr=cfg.learning_rate, sched=cfg.scheduler,
                      warmup_epoch=cfg.warmup_epoch, epoch=cfg.epoch, gpus=[0])
        opt, sched, by_epoch = get_optim_scheduler(SimpleNamespace(**source), cfg.epoch, ref, 3)
        module.trainer = SimpleNamespace(estimated_stepping_batches=cfg.epoch * 3, current_epoch=0)
        pack = module.configure_optimizers()
        local_opt = pack["optimizer"]
        local_sched = pack["lr_scheduler"]["scheduler"]
        self.assertIs(type(opt), type(local_opt))
        self.assertIs(type(sched), type(local_sched))
        self.assertEqual(pack["lr_scheduler"]["interval"], "epoch" if by_epoch else "step")
        opt.step()
        local_opt.step()
        torch.testing.assert_close(net.state_dict(), ref.state_dict(), **EXACT)
        for step in range(cfg.epoch if by_epoch else cfg.epoch * 3):
            self.assertEqual(opt.param_groups[0]["lr"], local_opt.param_groups[0]["lr"])
            if by_epoch:
                sched.step(epoch=step)
                module.trainer.current_epoch = step
            else:
                sched.step()
            module.lr_scheduler_step(local_sched, None)
        self.assertEqual(opt.param_groups[0]["lr"], local_opt.param_groups[0]["lr"])


if __name__ == "__main__":
    unittest.main()
