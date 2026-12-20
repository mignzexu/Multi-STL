"""CPU contract and upstream numerical parity tests for models/CEF.

Run from Multi-STL root:
    python -m pytest models/tests/test_cef_parity.py -q
"""

import importlib.util
import inspect
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Instrument.models import Model_Instrument
from models.CEF import CEF_Config, Model
from models.CEF.CEF_model import CEFNet
from models.CEF.config import CONFIGS, DEFAULT_CONFIG

SOURCE = Path(
    os.environ.get("CEF_ORIGIN_ROOT", ROOT / "origin" / "Continuous-Ensemble-Forecasting")
).resolve()


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_cfg(mc=None, *, workdir, **overrides):
    cfg = SimpleNamespace(
        load_model="cef",
        model_config=mc,
        dataset="weatherbench",
        total_seq=[2, 4],
        test_seq=4,
        img_size=[32, 64],
        in_category=["z500", "t850", "t2m", "u10", "v10", "orography", "lsm"],
        out_category=["z500", "t850", "t2m", "u10", "v10"],
        label_idx=[0, 5],
        epoch=10,
        batch_size=2,
        metrics=["mse"],
        std_method=None,
        threshold=[[0.0]] * 5,
        obj_dir=str(workdir),
        seed=42,
        layer_parallel="0",
    )
    cls = Model_Instrument(cfg, "train").model
    vars(cfg).update(overrides)
    return cls, cfg


class CEFLocalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)

    def test_configs_hardcoded_routing_and_weatherbench_dataset_adaptation(self):
        forbidden_framework_keys = {
            "batch_size", "epoch", "gpus", "metrics", "metric_for_bestckpt",
            "train_stage", "limit_train_batches", "limit_val_batches", "published_lr",
        }
        for name, profile in CONFIGS.items():
            with self.subTest(profile=name):
                self.assertFalse(forbidden_framework_keys & set(profile))
                loaded = CEF_Config(name).model_config
                self.assertEqual(loaded, profile)
                loaded["cef_static_variables"].append("__mutated__")
                self.assertNotIn("__mutated__", CONFIGS[name]["cef_static_variables"])

        with self.assertRaises(ValueError):
            CEF_Config("missing_profile")

        # Default weatherbench_auto dynamically adapts to diverse WeatherBench dataset configs
        wb_dir = ROOT / "dataset" / "WeatherBench" / "configs"
        expected_adapted = {
            "cef.json": (1, 2, 4, 4, 2),
            "test.json": (1, 7, 12, 12, 0),
            "t2m_single.json": (1, 7, 12, 12, 0),
            "tp_2s.json": (1, 7, 12, 12, 0),
        }
        for filename, (exp_dt, exp_hist, exp_dir, exp_iter, exp_static) in expected_adapted.items():
            data_cfg = json.loads((wb_dir / filename).read_text(encoding="utf-8"))
            n_out = len(data_cfg["out_category"])
            with self.subTest(dataset_config=filename), TemporaryDirectory(prefix="cef-wb-") as directory:
                cfg = SimpleNamespace(
                    load_model="cef",
                    model_config=None,
                    dataset="weatherbench",
                    epoch=2,
                    batch_size=1,
                    obj_dir=directory,
                    seed=7,
                    layer_parallel="0",
                    label_idx=[0, n_out],
                    std_params={
                        "metric": {
                            "mean": torch.zeros(1, 1, n_out, 1, 1).tolist(),
                            "std": torch.ones(1, 1, n_out, 1, 1).tolist(),
                        }
                    },
                    **data_cfg,
                )
                cls = Model_Instrument(cfg, "train").model
                self.assertIs(cls, Model)
                self.assertTrue(cfg.cef_adapt_to_dataset)
                self.assertEqual(cfg.cef_frame_hours, CONFIGS[DEFAULT_CONFIG]["cef_frame_hours"])
                cfg.cef_filters = 4
                cfg.img_size = [8, 8]
                module = cls(cfg)
                self.assertEqual(module.model.frame_hours, exp_dt)
                self.assertEqual(module.model.history_frames, exp_hist)
                self.assertEqual(module.model.direct_frames, exp_dir)
                self.assertEqual(module._iter_hours, exp_iter)
                self.assertEqual(module.model.static_channels, exp_static)
                self.assertIs(Model_Instrument(cfg, "test").model, Model)

        # Strict paper preset continuous_24_6h does NOT mutate schedule
        cef_data_cfg = json.loads((wb_dir / "cef.json").read_text(encoding="utf-8"))
        n_out = len(cef_data_cfg["out_category"])
        with TemporaryDirectory(prefix="cef-strict-") as directory:
            cfg = SimpleNamespace(
                load_model="cef",
                model_config="continuous_24_6h",
                dataset="weatherbench",
                epoch=2,
                batch_size=1,
                obj_dir=directory,
                seed=7,
                layer_parallel="0",
                label_idx=[0, n_out],
                std_params={
                    "metric": {
                        "mean": torch.zeros(1, 1, n_out, 1, 1).tolist(),
                        "std": torch.ones(1, 1, n_out, 1, 1).tolist(),
                    }
                },
                **cef_data_cfg,
            )
            cls = Model_Instrument(cfg, "train").model
            self.assertFalse(cfg.cef_adapt_to_dataset)
            cfg.cef_filters = 4
            module = cls(cfg)
            self.assertEqual(module.model.frame_hours, 6)
            self.assertEqual(module.model.history_frames, 2)
            self.assertEqual(module.model.direct_frames, 4)

        # Auxiliary dynamic channels (e.g. wind_1m: tcc, t2m -> w10) are still rejected cleanly
        wind_1m = json.loads((wb_dir / "wind_1m.json").read_text(encoding="utf-8"))
        with TemporaryDirectory(prefix="cef-wind1m-") as directory:
            cfg = SimpleNamespace(
                load_model="cef",
                model_config=None,
                dataset="weatherbench",
                epoch=2,
                batch_size=1,
                obj_dir=directory,
                seed=7,
                layer_parallel="0",
                label_idx=[2, 3],
                std_params={
                    "metric": {
                        "mean": torch.zeros(1, 1, 1, 1, 1).tolist(),
                        "std": torch.ones(1, 1, 1, 1, 1).tolist(),
                    }
                },
                **wind_1m,
            )
            cls = Model_Instrument(cfg, "train").model
            cfg.cef_filters = 4
            with self.assertRaises(ValueError):
                cls(cfg)

        # Non-WeatherBench datasets (e.g. SDweather) are rejected when cef_adapt_to_dataset=True
        with TemporaryDirectory(prefix="cef-sd-guard-") as directory:
            cls, cfg = _make_cfg(
                "weatherbench_auto",
                workdir=directory,
                dataset="SDweather",
                total_seq=[12, 12],
                test_seq=12,
                img_size=[8, 8],
                cef_filters=4,
                in_category=["CW"],
                out_category=["CW"],
                label_idx=[0, 1],
                threshold=[[0.0]],
            )
            with self.assertRaises(ValueError):
                cls(cfg)

    def test_auto_residual_std_switch_and_checkpoint_roundtrip(self):
        with TemporaryDirectory(prefix="cef-autostd-") as directory:
            cls, cfg = _make_cfg(
                "weatherbench_auto",
                workdir=directory,
                total_seq=[2, 3],
                test_seq=3,
                img_size=[8, 8],
                cef_filters=4,
                cef_attn_resolutions=[],
                cef_auto_residual_std=True,
                cef_residual_std_max_batches=2,
                in_category=["z500", "t2m", "orography"],
                out_category=["z500", "t2m"],
                label_idx=[0, 2],
                threshold=[[0.0], [0.0]],
            )
            module = cls(cfg)
            self.assertIsNone(module.residual_std)
            self.assertNotIn("residual_std", module.state_dict())

            torch.manual_seed(11)
            batches = [
                (torch.randn(2, 2, 3, 8, 8), torch.randn(2, 3, 3, 8, 8)),
                (torch.randn(2, 2, 3, 8, 8), torch.randn(2, 3, 3, 8, 8)),
                (torch.randn(2, 2, 3, 8, 8) * 100.0, torch.randn(2, 3, 3, 8, 8) * 100.0),
            ]
            module._trainer = SimpleNamespace(train_dataloader=batches)
            module.on_train_start()

            self.assertIsNotNone(module.residual_std)
            self.assertEqual(tuple(module.residual_std.shape), (3, 2))

            # Verify exact match against origin create_dataset.py formula on the first 2 batches only
            diffs = torch.cat(
                [y[:, :, :2].double() - x[:, -1:, :2].double() for x, y in batches[:2]],
                dim=0,
            )
            expected_std = diffs.std(dim=(0, 3, 4), unbiased=False).float()
            torch.testing.assert_close(module.residual_std, expected_std, rtol=1e-5, atol=1e-5)

            # Checkpoint roundtrip preserves residual_std without polluting state_dict keys
            checkpoint = {"state_dict": module.state_dict()}
            module.on_save_checkpoint(checkpoint)
            self.assertIn("cef_residual_std", checkpoint)
            self.assertNotIn("residual_std", checkpoint["state_dict"])

            restored = cls(cfg)
            restored.load_state_dict(checkpoint["state_dict"], strict=True)
            restored.on_load_checkpoint(checkpoint)
            torch.testing.assert_close(restored.residual_std, expected_std, rtol=0, atol=0)
            # Resuming does not overwrite restored residual_std
            restored._trainer = SimpleNamespace(train_dataloader=batches[2:])
            restored.on_train_start()
            torch.testing.assert_close(restored.residual_std, expected_std, rtol=0, atol=0)

            # When switch is False, on_train_start does NOT estimate residual_std
            cfg.cef_auto_residual_std = False
            disabled = cls(cfg)
            disabled._trainer = SimpleNamespace(train_dataloader=batches)
            disabled.on_train_start()
            self.assertIsNone(disabled.residual_std)

            # Manual cef_residual_std takes precedence over cef_auto_residual_std=True
            manual = torch.full((3, 2), 2.5)
            cfg.cef_auto_residual_std = True
            cfg.cef_residual_std = manual.tolist()
            manual_mod = cls(cfg)
            manual_mod._trainer = SimpleNamespace(train_dataloader=batches)
            manual_mod.on_train_start()
            torch.testing.assert_close(manual_mod.residual_std, manual, rtol=0, atol=0)

    def test_channel_reordering_metadata_and_no_validation_leakage(self):
        with TemporaryDirectory(prefix="cef-reorder-") as directory:
            cls, cfg = _make_cfg(
                "continuous_24_6h",
                workdir=directory,
                img_size=[8, 8],
                cef_filters=4,
                cef_attn_resolutions=[4],
                cef_auto_residual_std=False,
                cef_sampling_steps=2,
                cef_validation_steps=2,
                cef_members=2,
                cef_validation_members=2,
                in_category=["orography", "lsm", "z500", "t2m"],
                out_category=["z500", "t2m"],
                label_idx=[2, 4],
                threshold=[[0.0], [0.0]],
            )
            module = cls(cfg)
            self.assertEqual(module._channel_order, (2, 3, 0, 1))
            x = torch.randn(2, 2, 4, 8, 8)
            y = torch.randn(2, 4, 4, 8, 8)
            train_out = module.training_step((x, y, {"calendar": "unused"}), 0)
            self.assertEqual(set(train_out), {"loss", "train_loss", "batch_size"})
            self.assertTrue(torch.isfinite(train_out["loss"]))
            self.assertFalse(train_out["train_loss"].requires_grad)
            train_out["loss"].backward()
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.model.parameters()))

            module.eval()
            with torch.no_grad():
                val_a = module.validation_step((x, y, {"calendar": "unused"}), 0)
                val_b = module.validation_step((x, y + 1000.0, {"calendar": "unused"}), 0)
                self.assertEqual(set(val_a), {"val_loss", "batch_size", "output", "label"})
                self.assertFalse(val_a["output"].requires_grad)
                self.assertFalse(val_a["label"].requires_grad)
                torch.testing.assert_close(val_a["label"], y[:, :, 2:4], rtol=0, atol=0)
                torch.testing.assert_close(val_a["output"], val_b["output"], rtol=0, atol=0)
                self.assertEqual(module(x, calendar="unused", extra_meta=1).shape, (2, 4, 2, 8, 8))

        with TemporaryDirectory(prefix="cef-extra-ch-") as directory:
            cls, cfg = _make_cfg(
                "weather_12_1h",
                workdir=directory,
                total_seq=[7, 4],
                test_seq=4,
                img_size=[8, 8],
                cef_filters=4,
                in_category=["u10", "t2m"],
                out_category=["t2m"],
                label_idx=[1, 2],
                threshold=[[0.0]],
            )
            with self.assertRaises(ValueError):
                cls(cfg)

    def test_test_seq_three_states_iter_hours_and_samplers(self):
        for test_seq in (2, 4, 7):
            for sampler in ("heun", "edm"):
                with self.subTest(test_seq=test_seq, sampler=sampler):
                    with TemporaryDirectory(prefix="cef-roll-") as directory:
                        cls, cfg = _make_cfg(
                            "continuous_24_6h",
                            workdir=directory,
                            img_size=[8, 8],
                            test_seq=test_seq,
                            cef_filters=4,
                            cef_attn_resolutions=[],
                            cef_iter_hours=12,
                            cef_sampling_steps=2,
                            cef_members=2,
                            cef_sampler=sampler,
                            cef_s_churn=2.5,
                            in_category=["t2m", "orography"],
                            out_category=["t2m"],
                            cef_static_variables=["orography"],
                            label_idx=[0, 1],
                            threshold=[[0.0]],
                        )
                        module = cls(cfg).eval()
                        x = torch.randn(1, 2, 2, 8, 8)
                        with torch.no_grad():
                            ens = module.sample_ensemble(x, generator=torch.Generator().manual_seed(3))
                            out = module(x, generator=torch.Generator().manual_seed(3))
                        self.assertEqual(ens.shape, (1, 2, test_seq, 1, 8, 8))
                        self.assertEqual(out.shape, (1, test_seq, 1, 8, 8))
                        self.assertTrue(torch.isfinite(ens).all())
                        torch.testing.assert_close(out, ens.mean(dim=1), rtol=0, atol=0)

        with TemporaryDirectory(prefix="cef-det-") as directory:
            cls, cfg = _make_cfg(
                "deterministic_6h",
                workdir=directory,
                total_seq=[2, 1],
                test_seq=3,
                img_size=[8, 8],
                cef_filters=4,
                cef_attn_resolutions=[],
                cef_sampling_steps=1,
                in_category=["t2m"],
                out_category=["t2m"],
                cef_static_variables=[],
                label_idx=[0, 1],
                threshold=[[0.0]],
            )
            module = cls(cfg).eval()
            with torch.no_grad():
                out = module(torch.randn(1, 2, 1, 8, 8))
            self.assertEqual(out.shape, (1, 3, 1, 8, 8))
            self.assertTrue(torch.isfinite(out).all())

    def test_per_sample_lead_time_and_residual_std(self):
        with TemporaryDirectory(prefix="cef-res-std-") as directory:
            residual_std = torch.linspace(0.5, 2.0, 24 * 2).reshape(24, 2)
            cls, cfg = _make_cfg(
                "continuous_24_6h",
                workdir=directory,
                img_size=[8, 8],
                cef_filters=4,
                cef_attn_resolutions=[],
                cef_residual_std=residual_std.tolist(),
                in_category=["z500", "t2m"],
                out_category=["z500", "t2m"],
                cef_static_variables=[],
                label_idx=[0, 2],
                threshold=[[0.0], [0.0]],
            )
            module = cls(cfg)
            x = torch.randn(4, 2, 2, 8, 8)
            y = torch.randn(4, 4, 2, 8, 8)
            loss = module.training_step((x, y), 0)["loss"]
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.model.parameters()))

    def test_layer_parallel_rules_resolve_for_all_variants(self):
        plan_path = Path(inspect.getfile(Model)).with_name("layer_p.json")
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        for mc, total_seq in (
            ("weatherbench_auto", [2, 4]),
            ("continuous_24_6h", [2, 4]),
            ("iterative_6h", [2, 1]),
            ("deterministic_6h", [2, 1]),
        ):
            with self.subTest(mc=mc), TemporaryDirectory(prefix="cef-lp-") as directory:
                cls, cfg = _make_cfg(mc, workdir=directory, total_seq=total_seq, cef_filters=4)
                module = cls(cfg)
                for strategy_id in ("1", "2"):
                    for rule in plan[strategy_id]["rules"]:
                        targets = module.layer_parallel._resolve_targets(module.model, rule["module"])
                        self.assertEqual(len(targets), 1, f"{mc}:{strategy_id}:{rule['module']}")


@unittest.skipUnless((SOURCE / "diffusion_networks.py").is_file(), "origin/Continuous-Ensemble-Forecasting unavailable")
class CEFOriginParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)

        cls.diff_net = _load_module("_origin_cef_diffusion_networks", SOURCE / "diffusion_networks.py")
        prev = sys.modules.get("diffusion_networks")
        sys.modules["diffusion_networks"] = cls.diff_net
        try:
            cls.origin_loss = _load_module("_origin_cef_loss", SOURCE / "loss.py")
            cls.origin_sampler = _load_module("_origin_cef_sampler", SOURCE / "sampler.py")
        finally:
            if prev is None:
                sys.modules.pop("diffusion_networks", None)
            else:
                sys.modules["diffusion_networks"] = prev

    def test_published_train_configs_match_origin(self):
        mapping = {
            "continuous_24_6h": "continuous-24+6h.json",
            "continuous_24_1h": "continuous-24+1h-[0, -24].json",
            "iterative_6h": "iterative-6h.json",
            "iterative_1h": "iterative-1h.json",
            "iterative_24h": "iterative-24h.json",
            "deterministic_6h": "deterministic-iterative-6h.json",
        }
        for mc, filename in mapping.items():
            with self.subTest(mc=mc, origin=filename):
                ref = json.loads((SOURCE / "configs" / "train" / filename).read_text(encoding="utf-8"))
                local = CEF_Config(mc).model_config
                self.assertFalse(local["cef_adapt_to_dataset"])
                self.assertEqual(local["cef_variant"], ref["model"])
                self.assertEqual(local["cef_filters"], ref["filters"])
                self.assertEqual(local["learning_rate"], ref["learning_rate"])
                self.assertEqual(local["weight_decay"], ref["weight_decay"])
                self.assertEqual(local["cef_frame_hours"], ref["delta_t"])
                self.assertEqual(local["cef_history_hours"], -ref["conditioning_times"][1])
                self.assertEqual(local["cef_direct_hours"], ref["t_max"])
                self.assertEqual(local["lr_warmup_steps"], 1000)
                self.assertEqual(local["lr_warmup_start_factor"], 0.001)
                self.assertEqual(local["lr_min"], 0.0)

    def test_state_dict_and_forward_parity_all_variants(self):
        for variant, time_emb in (("continuous", 1), ("autoregressive", 0), ("deterministic", 0)):
            with self.subTest(variant=variant):
                channels, static_channels, filters = 5, 2, 8
                in_channels = (2 if variant == "deterministic" else 3) * channels + static_channels
                if variant == "deterministic":
                    ref = self.diff_net.DetPrecond(
                        img_resolution=64, img_channels=in_channels, out_channels=channels, filters=filters
                    ).eval()
                else:
                    ref = self.diff_net.EDMPrecond(
                        img_resolution=64, img_channels=in_channels, out_channels=channels,
                        filters=filters, time_emb=time_emb, sigma_data=1, sigma_min=0.02, sigma_max=88,
                    ).eval()
                local = CEFNet(
                    channels=channels, static_channels=static_channels, img_size=(32, 64),
                    filters=filters, frame_hours=6, history_hours=6,
                    direct_hours=24 if variant == "continuous" else 6, variant=variant,
                ).eval()
                local.load_state_dict(ref.state_dict(), strict=True)

                torch.manual_seed(19)
                cond = torch.randn(2, 2 * channels + static_channels, 32, 64)
                hours = torch.tensor([6.0, 24.0])
                with torch.no_grad():
                    if variant == "deterministic":
                        ref_out = ref(cond, hours / 240)
                        local_out = local.model(cond, hours / 240, None)
                    else:
                        noisy = torch.randn(2, channels, 32, 64)
                        sigma = torch.tensor([1.5, 12.0])
                        ref_out = ref(noisy, sigma, cond, hours / 240)
                        local_out = local.denoise(noisy, sigma, cond, hours)
                torch.testing.assert_close(local_out, ref_out, rtol=1e-5, atol=1e-5)

    def test_official_checkpoint_loads_and_matches_origin(self):
        ckpt = SOURCE / "models" / "continuous-24+6h" / "best_model.pth"
        if not ckpt.is_file():
            self.skipTest("Official continuous-24+6h checkpoint unavailable")
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        ref = self.diff_net.EDMPrecond(
            img_resolution=64, img_channels=17, out_channels=5,
            filters=32, time_emb=1, sigma_data=1, sigma_min=0.02, sigma_max=88,
        ).eval()
        ref.load_state_dict(state, strict=True)
        local = CEFNet(
            channels=5, static_channels=2, img_size=(32, 64),
            filters=32, frame_hours=6, history_hours=6, direct_hours=24, variant="continuous",
        ).eval()
        local.load_state_dict(state, strict=True)
        torch.manual_seed(23)
        noisy = torch.randn(1, 5, 32, 64)
        cond = torch.randn(1, 12, 32, 64)
        sigma = torch.tensor([2.5])
        hours = torch.tensor([18.0])
        with torch.no_grad():
            torch.testing.assert_close(
                local.denoise(noisy, sigma, cond, hours),
                ref(noisy, sigma, cond, hours / 240),
                rtol=1e-5, atol=1e-5,
            )

    def test_loss_and_gradient_parity_with_origin(self):
        lat = np.linspace(-90.0 + 180.0 / 64.0, 90.0 - 180.0 / 64.0, 32)
        lon = np.linspace(0.0, 360.0 - 360.0 / 64.0, 64)

        for variant, time_emb, direct_hours in (
            ("continuous", 1, 24),
            ("autoregressive", 0, 6),
            ("deterministic", 0, 6),
        ):
            with self.subTest(variant=variant):
                channels, static_channels, filters = 3, 2, 4
                in_channels = (2 if variant == "deterministic" else 3) * channels + static_channels
                if variant == "deterministic":
                    ref = self.diff_net.DetPrecond(
                        img_resolution=64, img_channels=in_channels, out_channels=channels, filters=filters
                    )
                    loss_fn = self.origin_loss.WMSELoss(lat, lon, "cpu", precomputed_std=None)
                else:
                    ref = self.diff_net.EDMPrecond(
                        img_resolution=64, img_channels=in_channels, out_channels=channels,
                        filters=filters, time_emb=time_emb, sigma_data=1, sigma_min=0.02, sigma_max=88,
                    )
                    loss_fn = self.origin_loss.WGCLoss(lat, lon, "cpu", precomputed_std=None)
                local = CEFNet(
                    channels=channels, static_channels=static_channels, img_size=(32, 64),
                    filters=filters, frame_hours=6, history_hours=6, direct_hours=direct_hours, variant=variant,
                )
                local.load_state_dict(ref.state_dict(), strict=True)
                ref.eval()
                local.eval()

                torch.manual_seed(31)
                direct_frames = direct_hours // 6
                history = torch.randn(2, 2, channels + static_channels, 32, 64)
                target = torch.randn(2, direct_frames, channels, 32, 64)
                cond = local.condition(history).float()

                torch.manual_seed(101)
                frames = torch.randint(direct_frames, (2,))
                truth = target[torch.arange(2), frames].float()
                hours = ((frames + 1) * 6).float()
                ref_loss = loss_fn(ref, truth, cond, hours / 240)
                ref_loss.backward()

                torch.manual_seed(101)
                local_loss = local.training_loss(history, target, lead_stride=1, residual_std=None)
                local_loss.backward()

                torch.testing.assert_close(local_loss, ref_loss, rtol=1e-4, atol=1e-4)
                for key, param in ref.named_parameters():
                    torch.testing.assert_close(
                        local.get_parameter(key).grad, param.grad, rtol=1e-4, atol=1e-4,
                    )

    def test_heun_and_edm_sampler_parity_with_origin(self):
        channels, static_channels, filters = 3, 2, 4
        ref = self.diff_net.EDMPrecond(
            img_resolution=64, img_channels=3 * channels + static_channels, out_channels=channels,
            filters=filters, time_emb=1, sigma_data=1, sigma_min=0.02, sigma_max=88,
        ).eval()
        local = CEFNet(
            channels=channels, static_channels=static_channels, img_size=(32, 64),
            filters=filters, frame_hours=6, history_hours=6, direct_hours=24, variant="continuous",
        ).eval()
        local.load_state_dict(ref.state_dict(), strict=True)

        torch.manual_seed(55)
        latents = torch.randn(2, channels, 32, 64)
        cond = torch.randn(2, 2 * channels + static_channels, 32, 64)
        hours = torch.tensor([6.0, 18.0])

        with torch.no_grad():
            ref_heun = self.origin_sampler.heun_sampler(
                ref, latents, cond, hours / 240, num_steps=4, sigma_min=0.03, sigma_max=80, rho=7,
            )
            local_heun = local._integrate(latents, cond, hours, steps=4, sampler="heun")
            torch.testing.assert_close(local_heun, ref_heun, rtol=1e-4, atol=1e-4)

            torch.manual_seed(77)
            ref_edm = self.origin_sampler.edm_sampler(
                ref, latents, cond, hours / 240, num_steps=4, sigma_min=0.03, sigma_max=80, rho=7,
                S_churn=2.5, S_min=0.75, S_max=80.0, S_noise=1.05,
            )
            torch.manual_seed(77)
            local_edm = local._integrate(
                latents, cond, hours, steps=4, sampler="edm",
                s_churn=2.5, s_min=0.75, s_max=80.0, s_noise=1.05,
            )
            torch.testing.assert_close(local_edm, ref_edm, rtol=1e-4, atol=1e-4)

    def test_lr_schedule_curve_parity_with_origin(self):
        with TemporaryDirectory(prefix="cef-lr-") as directory:
            cls, cfg = _make_cfg(
                "continuous_24_6h",
                workdir=directory,
                img_size=[8, 8],
                cef_filters=4,
                cef_attn_resolutions=[],
                epoch=5,
                lr_warmup_steps=10,
                in_category=["t2m"],
                out_category=["t2m"],
                cef_static_variables=[],
                label_idx=[0, 1],
                threshold=[[0.0]],
            )
            module = cls(cfg)
            optimizers, schedulers = module.configure_optimizers()
            local_opt = optimizers[0]
            warmup_spec, cosine_spec = schedulers
            self.assertEqual(warmup_spec["interval"], "step")
            self.assertEqual(cosine_spec["interval"], "epoch")
            self.assertIs(module._last_configured_optimizer, local_opt)

            ref_param = torch.nn.Parameter(torch.zeros(1))
            ref_opt = torch.optim.AdamW([ref_param], lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
            ref_cosine = torch.optim.lr_scheduler.CosineAnnealingLR(ref_opt, T_max=cfg.epoch)
            ref_warmup = torch.optim.lr_scheduler.LinearLR(
                ref_opt, start_factor=0.001, end_factor=1.0, total_iters=10,
            )

            self.assertEqual(local_opt.param_groups[0]["lr"], ref_opt.param_groups[0]["lr"])
            for _ in range(cfg.epoch):
                for _ in range(4):
                    local_opt.step()
                    ref_opt.step()
                    warmup_spec["scheduler"].step()
                    ref_warmup.step()
                    self.assertEqual(local_opt.param_groups[0]["lr"], ref_opt.param_groups[0]["lr"])
                cosine_spec["scheduler"].step()
                ref_cosine.step()
                self.assertEqual(local_opt.param_groups[0]["lr"], ref_opt.param_groups[0]["lr"])


if __name__ == "__main__":
    unittest.main()
