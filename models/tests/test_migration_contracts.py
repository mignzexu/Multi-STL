import importlib
import sys
import unittest
from argparse import Namespace
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


MIGRATED_MODELS = {
    "convlstm": ("models.ConvLSTM", "ConvLSTM_Config"),
    "e3dlstm": ("models.E3DLSTM", "E3DLSTM_Config"),
    "mau": ("models.MAU", "MAU_Config"),
    "mim": ("models.MIM", "MIM_Config"),
    "mmvp": ("models.MMVP", "MMVP_Config"),
    "predrnnpp": ("models.PerdRNNpp", "PredRNNpp_Config"),
    "phydnet": ("models.PhyDNet", "PhyDNet_Config"),
    "poolformer": ("models.PoolFormer", "Poolformer_Config"),
    "cef": ("models.CEF", "CEF_Config"),
    "diffcast": ("models.DiffCast", "DiffCast_Config"),
    "prediff": ("models.PreDiff", "PreDiff_Config"),
    "predrnn": ("models.PredRNN", "PredRNN_Config"),
    "predrnnv2": ("models.PredRNNv2", "PredRNNv2_Config"),
    "simvp_incepu": ("models.SimVP_IncepU", "IncepU_Config"),
    "swinlstm": ("models.SwinLSTM", "SwinLSTM_Config"),
    "tau": ("models.TAU", "TAU_Config"),
    "stpanet": ("models.STPANet", "STPANet_Config"),
    "gsta": ("models.SimVP_gSTA", "gSTA_Config"),
    "msradar": ("models.MSRadar", "MS_RadarFormer_Config"),
    "swinlstm_b": ("models.SwinLSTM_B", "SwinLSTM_B_Config"),
    "swinlstm_d": ("models.SwinLSTM", "SwinLSTM_Config"),
    "drift": ("models.Drift", "Drift_Config"),
    "gvbf": ("models.GVBF", "GVBF_Config"),
    "sbflow": ("models.SBFlow", "SBFlow_Config"),
    "wind": ("models.WIND", "WIND_Config"),
    "diffwind": ("models.DiffWind", "DiffWind_Config"),
}


class MigrationContractTests(unittest.TestCase):
    def test_packages_export_only_model_and_config(self):
        for _, (module_name, config_name) in MIGRATED_MODELS.items():
            with self.subTest(module=module_name):
                module = importlib.import_module(module_name)
                self.assertTrue(hasattr(module, "Model"))
                self.assertTrue(hasattr(module, config_name))
                self.assertEqual(set(module.__all__), {"Model", config_name})
                self.assertFalse(hasattr(module, "Main"))
                self.assertFalse(hasattr(module, "loss_fn"))

    def test_models_subclass_system_and_define_required_methods(self):
        system_module = importlib.import_module("models.Model_system")
        required_methods = {
            "get_model",
            "forward",
            "configure_optimizers",
            "training_step",
            "validation_step",
        }
        for _, (module_name, _) in MIGRATED_MODELS.items():
            with self.subTest(module=module_name):
                model_cls = importlib.import_module(module_name).Model
                self.assertTrue(issubclass(model_cls, system_module.System))
                for method_name in required_methods:
                    self.assertIn(method_name, model_cls.__dict__)

    def test_instrument_registry_resolves_each_alias(self):
        from Instrument.models import Model_Instrument

        # The framework registry is maintained separately from model packages.
        model_only = {"diffcast", "wind", "diffwind"}
        for alias in MIGRATED_MODELS.keys() - model_only:
            with self.subTest(alias=alias):
                instrument = Model_Instrument(Namespace(load_model=alias), mode="test")
                self.assertIs(instrument.model, importlib.import_module(MIGRATED_MODELS[alias][0]).Model)


    def test_cascast_routes_stage_classes(self):
        from models.CasCast import resolve_model
        from models.CasCast.Autoencoder import Model as Codec
        from models.CasCast.Model import Model as Cascade

        for stage, expected in (("Stage2", Codec), ("Stage3", Cascade)):
            self.assertIs(resolve_model(Namespace(train_stage=stage)), expected)


    def test_duocast_routes_stage_classes(self):
        from models.DuoCast import resolve_model
        from models.DuoCast.Model import HighStage, LowStage

        for stage, expected in (("Stage2", LowStage), ("Stage3", HighStage)):
            self.assertIs(resolve_model(Namespace(train_stage=stage)), expected)


    def test_ssldm_isi_routes_stage_classes(self):
        from models.SSLDM_ISI import resolve_model
        from models.SSLDM_ISI.Model import CodecStage, DiffusionStage

        for stage, expected in (("Stage1", CodecStage), ("Stage2", DiffusionStage)):
            self.assertIs(resolve_model(Namespace(train_stage=stage)), expected)


    def test_weather_rf_routes_stage_classes(self):
        from models.WeatherRF import resolve_model
        from models.WeatherRF.Model import CodecStage, ForecastStage

        for stage, expected in (("Stage1", CodecStage), ("Stage2", ForecastStage)):
            self.assertIs(resolve_model(Namespace(train_stage=stage)), expected)


    def test_archesweathergen_routes_stage_classes(self):
        from models.ArchesWeatherGen import resolve_model
        from models.ArchesWeatherGen.Model import ForecastStage, ResidualStage

        for stage, expected in (("Stage1", ForecastStage), ("Stage2", ResidualStage)):
            self.assertIs(resolve_model(Namespace(train_stage=stage)), expected)


    def test_ladcast_routes_stage_classes(self):
        from Instrument.models import Model_Instrument
        from models.LaDCast import LaDCast_Config, resolve_model
        from models.LaDCast.Model import CodecStage, DiffusionStage

        for stage, expected in (("Stage1", CodecStage), ("Stage2", DiffusionStage)):
            with self.subTest(stage=stage):
                self.assertIs(resolve_model(Namespace(train_stage=stage)), expected)
                instrument = Model_Instrument(Namespace(load_model="ladcast", train_stage=stage), mode="test")
                self.assertIs(instrument.model, expected)
                cfg = LaDCast_Config(None, stage).model_config
                self.assertNotIn("train_stage", cfg)
                self.assertNotIn("gradient_clip_val", cfg)
                self.assertNotIn("limit_train_batches", cfg)
                self.assertNotIn("limit_val_batches", cfg)
                with self.assertRaises(ValueError):
                    LaDCast_Config("nonexistent_preset", stage)


    def test_ladcast_spherical_convolution_backpropagates_through_poles(self):
        import torch
        from models.LaDCast.upstream.sphere_conv import SphereConv2d

        conv = SphereConv2d(1, 1, 3, 1, 1, bias=False)
        with torch.no_grad():
            conv.weight.fill_(1)
        before = conv.weight.detach().clone()
        field = torch.ones(1, 1, 8, 16, requires_grad=True)
        output = conv(field)
        output[:, :, [0, -1]].sum().backward()
        torch.testing.assert_close(conv.weight.detach(), before, rtol=0, atol=0)
        self.assertTrue((conv.weight.grad > 0).all())
        self.assertTrue((field.grad[:, :, [0, -1]] > 0).all())


    def test_tianxing_s2s_routes_stage_classes(self):
        from Instrument.models import Model_Instrument
        from models.TianXingS2S import TianXing_Config, resolve_model
        from models.TianXingS2S.Model import CodecStage, DiffusionStage

        for stage, expected in (("Stage1", CodecStage), ("Stage2", DiffusionStage)):
            with self.subTest(stage=stage):
                self.assertIs(resolve_model(Namespace(train_stage=stage)), expected)
                instrument = Model_Instrument(Namespace(load_model="tianxing_s2s", train_stage=stage), mode="test")
                self.assertIs(instrument.model, expected)
                cfg = TianXing_Config(None, stage).model_config
                self.assertNotIn("train_stage", cfg)
                with self.assertRaises(ValueError):
                    TianXing_Config("nonexistent_preset", stage)

    def test_flowcast_routes_stage_classes_and_validates_configs(self):
        from Instrument.models import Model_Instrument
        from models.FlowCast import FlowCast_Config, resolve_model
        from models.FlowCast.Stage1.Model import Model as Stage1Model
        from models.FlowCast.Stage2.Model import Model as Stage2Model

        for stage, expected in (("Stage1", Stage1Model), ("Stage2", Stage2Model)):
            with self.subTest(stage=stage):
                self.assertIs(resolve_model(Namespace(train_stage=stage)), expected)
                instrument = Model_Instrument(Namespace(load_model="flowcast", train_stage=stage), mode="test")
                self.assertIs(instrument.model, expected)
                cfg = FlowCast_Config(None, stage).model_config
                self.assertNotIn("train_stage", cfg)
                self.assertNotIn("gradient_clip_val", cfg)
                self.assertNotIn("limit_train_batches", cfg)
                self.assertNotIn("limit_val_batches", cfg)
                with self.assertRaises(ValueError):
                    FlowCast_Config("nonexistent_preset", stage)


    def test_tianxing_native_rectangular_positions_keep_projection_state(self):
        import torch
        from models.TianXingS2S.upstream.patch_embed import RectangularPatchEmbed

        embedding = RectangularPatchEmbed(height=30, width=60, patch_size=1,
                                          in_channels=48, embed_dim=16, interpolation_scale=1)
        self.assertEqual(tuple(embedding(torch.zeros(1, 48, 30, 60)).shape), (1, 1800, 16))
        self.assertEqual(set(embedding.state_dict()), {"proj.weight", "proj.bias"})


    def test_prediff_cpu_cuboid_backward(self):
        import torch
        from models.PreDiff.PreDiff_model import PreDiffModel

        configs = {
            "total_seq": [2, 2], "img_size": [8, 8], "in_category": ["tp"], "out_category": ["tp"],
            "label_idx": [0, 1], "prediff_base_units": 8, "prediff_num_heads": 1,
            "prediff_use_relative_pos": False, "prediff_timesteps": 8,
        }
        model = PreDiffModel(configs)
        frames = torch.randn(1, 2, 1, 8, 8)
        loss = model.training_loss(frames, frames, generator=torch.Generator().manual_seed(13))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters()))


    def test_prediff_frozen_vae_and_legacy_optimizer_restore(self):
        from tempfile import TemporaryDirectory

        import torch
        from diffusers import AutoencoderKL
        from models.PreDiff.Model import Model

        with TemporaryDirectory() as directory:
            vae = AutoencoderKL(in_channels=1, out_channels=1, block_out_channels=(32,),
                                layers_per_block=1, latent_channels=2, norm_num_groups=32)
            weight_path = Path(directory) / "vae.pt"
            torch.save(vae.state_dict(), weight_path)
            configs = Namespace(
                total_seq=[2, 2], test_seq=2, label_idx=[0, 1], in_category=["tp"], out_category=["tp"],
                img_size=[8, 8], batch_size=1, epoch=1, metrics=["mse"], threshold=[[]], obj_dir=directory,
                std_method="z_score", std_params={"metric": {"mean": [[[[[0.0]]]]], "std": [[[[[1.0]]]]]}},
                prediff_base_units=8, prediff_num_heads=1, prediff_use_relative_pos=False, prediff_timesteps=8,
                prediff_use_vae=True, prediff_vae_ckpt_path=str(weight_path), prediff_vae_block_out_channels=[32],
                prediff_vae_in_channels=None, prediff_vae_out_channels=None, prediff_vae_layers_per_block=1,
                prediff_vae_latent_channels=2,
            )
            model = Model(configs).train()
            self.assertFalse(model.model.first_stage_model.training)
            vae_parameter = next(model.model.first_stage_model.parameters())
            self.assertFalse(vae_parameter.requires_grad)
            active = next(p for p in model.model.parameters() if p.requires_grad)
            optimizer = model.configure_optimizers()["optimizer"]
            self.assertEqual({id(p) for group in optimizer.param_groups for p in group["params"]},
                             {id(p) for p in model.parameters() if p.requires_grad})

            legacy = torch.optim.AdamW(model.model.parameters())
            vae_parameter.grad = torch.ones_like(vae_parameter)
            active.grad = torch.ones_like(active)
            legacy.step()
            checkpoint = {"optimizer_states": [legacy.state_dict()]}
            model.on_load_checkpoint(checkpoint)
            optimizer.load_state_dict(checkpoint["optimizer_states"][0])
            self.assertIn(active, optimizer.state)
            self.assertNotIn(vae_parameter, optimizer.state)


    def test_tianxing_collates_weather_tensors_and_calendar_separately(self):
        import torch
        from torch.utils.data import DataLoader

        from models.Model_system import System

        samples = [(torch.zeros(2, 64, 4, 6), torch.zeros(1, 64, 4, 6), {"calendar": torch.zeros(3, 2)})] * 2
        batch = next(iter(DataLoader(samples, batch_size=2)))
        history, target, metadata = System.unpack_batch(batch)
        self.assertEqual(tuple(history.shape), (2, 2, 64, 4, 6))
        self.assertEqual(tuple(target.shape), (2, 1, 64, 4, 6))
        self.assertEqual(tuple(metadata["calendar"].shape), (2, 3, 2))
        self.assertEqual(System.unpack_batch((history, target))[2], {})
        with self.assertRaisesRegex(ValueError, r"history must be a"):
            System.unpack_batch(((history, metadata["calendar"]), target))
        with self.assertRaisesRegex(ValueError, r"target must be a"):
            System.unpack_batch((history, torch.zeros(2, 64, 4, 6)))

    def test_published_lr_is_measured_in_optimizer_steps(self):
        import torch
        import lightning as l

        from models.Model_system import System

        system = System.__new__(System)
        l.LightningModule.__init__(system)
        system.configs = Namespace()
        system._trainer = Namespace(estimated_stepping_batches=4)
        parameter = torch.nn.Parameter(torch.tensor(1.0))
        optimizer = torch.optim.SGD([parameter], lr=1.0)
        options = system.step_lr(optimizer, warmup_steps=2, start_factor=0.1, min_factor=0.01)
        self.assertEqual(options["interval"], "step")
        expected = [0.1, 0.55, 1.0, 0.505, 0.01]
        for value in expected:
            self.assertAlmostEqual(optimizer.param_groups[0]["lr"], value)
            optimizer.step()
            options["scheduler"].step()

    def test_gvbf_config_defaults_without_mc(self):
        from models.GVBF import GVBF_Config

        self.assertEqual(GVBF_Config(None).model_config["gvbf_mode"], "flow")


if __name__ == "__main__":
    unittest.main()
