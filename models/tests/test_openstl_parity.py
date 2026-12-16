"""From Multi-STL: python -m pytest models/tests/ -q

Set OPENSTL_ROOT to override the sibling OpenSTL checkout for reference tests.
"""
import hashlib
import inspect
import os
from pathlib import Path
import runpy
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from lightning.pytorch.callbacks import ModelCheckpoint

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Instrument.models import Model_Instrument
SOURCE = Path(os.environ.get("OPENSTL_ROOT", ROOT.parents[1] / "OpenSTL")).resolve()
FILES = {
    "gsta": "SimVP_gSTA",
    "poolformer": "SimVP_Poolformer",
    "stpanet": "SimVP_Poolformer",
    "simvp_incepu": "SimVP_IncepU",
    "tau": "TAU",
}


def registered(name, **options):
    cfg = SimpleNamespace(
        load_model=name, total_seq=[12, 12], test_seq=12, img_size=[32, 64],
        in_category=["tp"], out_category=["tp"], label_idx=[0, 1], epoch=200,
        batch_size=1, metrics=["mse"], std_method=None, threshold=[[0.5]],
    )
    vars(cfg).update(options)
    return Model_Instrument(cfg, "train").model, cfg


def attach(module):
    checkpoint = ModelCheckpoint(monitor="val_mse", save_top_k=1)
    module.trainer = SimpleNamespace(
        estimated_stepping_batches=2000, current_epoch=0, checkpoint_callbacks=[checkpoint],
    )
    module.setup("fit")
    return checkpoint


class TrainingOptions(unittest.TestCase):
    def test_adahessian_backward(self):
        for name in FILES:
            with self.subTest(model=name):
                cls, cfg = registered(name)
                cfg.hid_T, cfg.hid_S, cfg.N_T, cfg.mlp_ratio = 32, 8, 2, 2
                cfg.optimizer, cfg.scheduler = "adahessian", None
                module = cls(cfg)
                opt = module.configure_optimizers()["optimizer"]
                x, y = torch.randn(2, 1, 12, 1, 8, 8)
                loss = module.training_step((x, y), 0)["loss"]
                try:
                    module.backward(loss)
                    self.assertTrue(any(p.grad is not None and p.grad.requires_grad
                                        for p in module.parameters()))
                    opt.step()
                finally:
                    opt.zero_grad(set_to_none=True)

    def test_mc_routing(self):
        for name in FILES:
            with self.subTest(model=name):
                _, default = registered(name, out_category=["w10"])
                _, tp = registered(name, out_category=["w10"], model_config="tp_5_625")
                self.assertEqual((default.learning_rate, default.scheduler),
                                 (tp.learning_rate, tp.scheduler))
                if name != "simvp_incepu":
                    self.assertEqual(default.drop_path, tp.drop_path)
                _, manual = registered(name, model_config="mv_4_s6_5_625")
                self.assertEqual(manual.warmup_epoch, 5)
                with self.assertRaises(ValueError):
                    registered(name, model_config="missing")
        _, high = registered("tau", model_config="t2m_1_40625")
        self.assertEqual((high.N_S, high.scheduler), (4, "cosine"))

    def test_configurable_training(self):
        for name in FILES:
            with self.subTest(model=name):
                cls, cfg = registered(name)
                cfg.hid_T, cfg.hid_S, cfg.N_T, cfg.mlp_ratio = 32, 8, 2, 2
                cfg.optimizer, cfg.opt_betas, cfg.opt_eps = "adamw", [0.85, 0.95], 1e-7
                cfg.filter_bias_and_bn, cfg.weight_decay = True, 0.02
                module = cls(cfg)
                self.assertEqual(attach(module).monitor, "val_mse")
                for kind in ("onecycle", "step", "multistep", "cosine", "tanh"):
                    cfg.scheduler = kind
                    cfg.decay_epoch = [2, 5] if kind == "multistep" else 2
                    pack = module.configure_optimizers()
                    opt, spec = pack["optimizer"], pack["lr_scheduler"]
                    self.assertIsInstance(opt, torch.optim.AdamW)
                    self.assertEqual(opt.defaults["betas"], (0.85, 0.95))
                    self.assertEqual(opt.defaults["eps"], 1e-7)
                    self.assertEqual({g["weight_decay"] for g in opt.param_groups}, {0., 0.02})
                    self.assertEqual(spec["interval"], "step" if kind == "onecycle" else "epoch")
                    self.assertTrue(type(spec["scheduler"]).__name__.lower().startswith(kind))
                    opt.step()
                    module.lr_scheduler_step(spec["scheduler"], None)
                cfg.optimizer, cfg.scheduler, cfg.opt_betas = "sgd", None, None
                pack = module.configure_optimizers()
                self.assertIsInstance(pack["optimizer"], torch.optim.SGD)
                self.assertNotIn("lr_scheduler", pack)
                cfg.scheduler = "invalid"
                with self.assertRaises(ValueError):
                    module.configure_optimizers()


    def test_unequal_horizon_three_tuple_and_channel_guard(self):
        for name in FILES:
            for total_seq, test_seq in (([4, 2], 5), ([2, 4], 7), ([4, 4], 2)):
                with self.subTest(model=name, total_seq=total_seq, test_seq=test_seq):
                    cls, cfg = registered(
                        name, total_seq=total_seq, test_seq=test_seq, img_size=[8, 8],
                    )
                    cfg.hid_T, cfg.hid_S, cfg.N_T, cfg.mlp_ratio = 16, 8, 2, 2
                    module = cls(cfg)
                    x = torch.randn(2, total_seq[0], 1, 8, 8)
                    y = torch.randn(2, total_seq[1], 1, 8, 8)
                    train_out = module.training_step((x, y, {"tag": "meta"}), 0)
                    self.assertTrue(torch.isfinite(train_out["loss"]))
                    train_out["loss"].backward()
                    module.eval()
                    with torch.no_grad():
                        val_out = module.validation_step((x, y, {"tag": "meta"}), 0)
                        self.assertEqual(val_out["output"].shape, y.shape)
                        self.assertEqual(module(x).shape, (2, test_seq, 1, 8, 8))

            with self.subTest(model=name, check="subset_channel_guard"):
                cls, cfg = registered(
                    name, total_seq=[4, 2], test_seq=5, img_size=[8, 8],
                    in_category=["u", "tp"], out_category=["tp"], label_idx=[1, 2],
                )
                cfg.hid_T, cfg.hid_S, cfg.N_T, cfg.mlp_ratio = 16, 8, 2, 2
                module = cls(cfg)
                x = torch.randn(2, 4, 2, 8, 8)
                y = torch.randn(2, 2, 2, 8, 8)
                self.assertTrue(torch.isfinite(module.training_step((x, y, {}), 0)["loss"]))
                with self.assertRaises(ValueError):
                    module(x)

    def test_weather_base_profiles_and_layer_parallel_slices(self):
        import json

        for name in ("gsta", "tau"):
            with self.subTest(model=name):
                cls, cfg = registered(name, model_config="weather")
                self.assertEqual((cfg.learning_rate, cfg.scheduler), (1e-3, "cosine"))
                self.assertEqual(cfg.N_T, 4 if name == "tau" else 8)
                module = cls(cfg)
                plan_path = Path(inspect.getfile(cls)).with_name("layer_p.json")
                plan = json.loads(plan_path.read_text(encoding="utf-8"))
                for rule in plan["1"]["rules"]:
                    self.assertTrue(module.layer_parallel._resolve_targets(module.model, rule["module"]))

    def test_msradar_dynamic_batch_unequal_horizon_and_mc(self):
        for total_seq, test_seq in (([6, 3], 7), ([3, 6], 7)):
            with self.subTest(total_seq=total_seq, test_seq=test_seq):
                cfg = SimpleNamespace(
                    load_model="msradar", model_config="default",
                    total_seq=total_seq, test_seq=test_seq, img_size=[16, 32],
                    in_category=["tp"], out_category=["tp"], label_idx=[0, 1],
                    epoch=2, batch_size=2, metrics=["mse"], std_method=None, threshold=[[0.5]],
                )
                cls = Model_Instrument(cfg, "train").model
                cfg.patch_size, cfg.model_patch_size, cfg.window_size = 1, [3, 2, 2], [2, 2, 2]
                cfg.embed_dim, cfg.num_heads, cfg.depths = 16, 4, 2
                module = cls(cfg)
                x2 = torch.randn(2, total_seq[0], 1, 16, 32)
                y2 = torch.randn(2, total_seq[1], 1, 16, 32)
                x1 = torch.randn(1, total_seq[0], 1, 16, 32)
                y1 = torch.randn(1, total_seq[1], 1, 16, 32)
                self.assertTrue(torch.isfinite(module.training_step((x2, y2, {}), 0)["loss"]))
                module.eval()
                with torch.no_grad():
                    self.assertEqual(module.validation_step((x1, y1, {}), 0)["output"].shape, y1.shape)
                    self.assertEqual(module(x1).shape, (1, test_seq, 1, 16, 32))
                # Legacy checkpoint compatibility when saved decoder.input had batch_size > 1
                legacy_sd = module.state_dict()
                legacy_sd["model.decoder.input"] = legacy_sd["model.decoder.input"].repeat(4, 1, 1, 1, 1)
                module.load_state_dict(legacy_sd, strict=True)
        with self.assertRaises(ValueError):
            Model_Instrument(SimpleNamespace(load_model="msradar", model_config="missing"), "train")


@unittest.skipUnless((SOURCE / "openstl").is_dir(), "OpenSTL checkout unavailable")
class OpenSTLParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(SOURCE))
        cls.addClassCleanup(sys.path.remove, str(SOURCE))
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        import openstl.models.simvp_model as reference
        from openstl.utils.parser import default_parser

        cls.reference = reference
        cls.defaults = default_parser()
        if SOURCE not in Path(reference.__file__).resolve().parents:
            raise RuntimeError("Reference was imported from a different OpenSTL checkout")

    def source_config(self, name, profile):
        path = SOURCE / "configs" / "weather" / profile / (FILES[name] + ".py")
        cfg = dict(self.defaults)
        cfg.update({k: v for k, v in runpy.run_path(str(path)).items() if not k.startswith("_")})
        cfg.update(in_shape=(12, 1, 32, 64), epoch=200, gpus=[0])
        return cfg

    def test_all_weather_profiles(self):
        for name in FILES:
            for profile in ("tp_5_625", "uv10_5_625", "t2m_5_625", "t2m_1_40625",
                            "r_5_625", "tcc_5_625", "mv_4_s6_5_625"):
                with self.subTest(model=name, profile=profile):
                    cfg = self.source_config(name, profile)
                    _, local = registered(name, model_config=profile)
                    keys = ["hid_S", "hid_T", "N_S", "N_T", "warmup_epoch",
                            "spatio_kernel_enc", "spatio_kernel_dec", "weight_decay"]
                    if name != "simvp_incepu":
                        keys.append("drop_path")
                    for key in keys:
                        self.assertEqual(getattr(local, key), cfg[key], key)
                    self.assertEqual(local.learning_rate, cfg["lr"])
                    self.assertEqual(local.optimizer, cfg["opt"])
                    self.assertEqual(local.scheduler, cfg["sched"])
                    self.assertEqual(local.lr_min, cfg["min_lr"])
                    self.assertEqual(local.warmup_lr_init, cfg["warmup_lr"])
                    self.assertNotIn("metric_for_bestckpt", vars(local))
                    if name == "tau":
                        self.assertEqual(local.alpha, cfg["alpha"])

    def reference_model(self, name, cfg):
        # The working tree uses the STPA variant. Restore just the original block
        # in memory when checking vanilla PoolFormer. No checkout files are touched.
        if name != "poolformer":
            return self.reference.SimVP_Model(**cfg)
        blob = subprocess.check_output([
            "git", "-C", str(SOURCE), "show", "bf2e07e:openstl/modules/layers/poolformer.py",
        ])
        self.assertEqual(hashlib.sha256(blob).hexdigest(),
                         "afc29b6365b9dfd98054727cce51fa356d5ce7890a226d1cc4cbe7d73fcb6f2a")
        scope = {}
        exec(blob, scope)
        exec(inspect.getsource(self.reference.PoolFormerSubBlock), scope)
        with patch.object(self.reference, "PoolFormerSubBlock", scope["PoolFormerSubBlock"]):
            return self.reference.SimVP_Model(**cfg)

    def test_equal_horizon_training(self):
        for name in FILES:
            with self.subTest(model=name), torch.random.fork_rng(devices=[]):
                self.check_model(name)

    def check_model(self, name):
        from openstl.core import get_optim_scheduler
        from openstl.methods.tau import TAU

        source = self.source_config(name, "tp_5_625")
        cls, cfg = registered(name)
        torch.manual_seed(29)
        ref = self.reference_model(name, source)
        torch.manual_seed(29)
        module = cls(cfg)
        attach(module)
        net = module.model
        exact = dict(rtol=0, atol=0)
        torch.testing.assert_close(net.state_dict(), ref.state_dict(), **exact)
        net.load_state_dict(ref.state_dict(), strict=True)
        x, y = torch.randn(2, 1, 12, 1, 32, 64)
        ref.eval()
        module.eval()
        with torch.no_grad():
            expected = ref(x)
            torch.testing.assert_close(module(x), expected, **exact)
            val = module.validation_step((x, y), 0)["val_loss"]
            torch.testing.assert_close(val, torch.nn.functional.mse_loss(expected, y), **exact)

        ref.train()
        module.train()
        torch.manual_seed(16)
        pred = ref(x)
        loss = torch.nn.functional.mse_loss(pred, y)
        if name == "tau":
            loss = loss + source["alpha"] * TAU.diff_div_reg(None, pred, y)
        loss.backward()
        torch.manual_seed(16)
        local_loss = module.training_step((x, y), 0)["loss"]
        torch.testing.assert_close(local_loss, loss, **exact)
        local_loss.backward()
        for key, param in ref.named_parameters():
            torch.testing.assert_close(net.get_parameter(key).grad, param.grad, **exact)

        opt, sched, by_epoch = get_optim_scheduler(SimpleNamespace(**source), 200, ref, 10)
        pack = module.configure_optimizers()
        local_opt = pack["optimizer"]
        local_sched = pack["lr_scheduler"]["scheduler"]
        self.assertEqual(type(opt), type(local_opt))
        self.assertEqual(type(sched), type(local_sched))
        self.assertEqual(pack["lr_scheduler"]["interval"], "epoch" if by_epoch else "step")
        opt.step()
        local_opt.step()
        torch.testing.assert_close(net.state_dict(), ref.state_dict(), **exact)
        for i in range(200 if by_epoch else 2000):
            self.assertEqual(opt.param_groups[0]["lr"], local_opt.param_groups[0]["lr"])
            if by_epoch:
                sched.step(epoch=i)
                module.trainer.current_epoch = i
            else:
                sched.step()
            module.lr_scheduler_step(local_sched, None)
        self.assertEqual(opt.param_groups[0]["lr"], local_opt.param_groups[0]["lr"])
