import ast
from argparse import Namespace
from contextlib import contextmanager
import importlib
import json
from pathlib import Path
import sys

from diffusers.models import AutoencoderKL
import lightning as l
import numpy as np
import pytest
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR, SequentialLR
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

ORIGIN_FLOWCAST = REPO_ROOT / "origin" / "FlowCast"

from Instrument.models import Model_Instrument
from models.FlowCast import FlowCast_Config, resolve_model
from models.FlowCast.config import CONFIGS, stage_name
from models.FlowCast.Stage1.Model import Model as CodecTrainer
from models.FlowCast.Stage2.Model import Model as ForecastTrainer
from models.FlowCast.Stage2.verification import EnsembleVerification
from models.FlowCast.utils import build_step_lr
from models.Model_system import LayerParallel, System


@contextmanager
def _origin_flowcast_path():
    path_str = str(ORIGIN_FLOWCAST)
    added = path_str not in sys.path
    if added:
        sys.path.insert(0, path_str)
    try:
        yield
    finally:
        if added and path_str in sys.path:
            sys.path.remove(path_str)
        for mod_name in list(sys.modules):
            if mod_name == "common" or mod_name.startswith("common."):
                sys.modules.pop(mod_name, None)


def _make_base_cfg(tmp_path, *, stage="Stage1", mc="smoke"):
    return Namespace(
        load_model="flowcast",
        train_stage=stage,
        model_config=mc,
        in_category=["tcc", "t2m", "w10", "orography"],
        out_category=["w10"],
        label_idx=[2, 3],
        img_size=[32, 64],
        total_seq=[3, 2],
        test_seq=5,
        batch_size=2,
        epoch=1,
        seed=17,
        std_method="z_score",
        std_params={"metric": {"mean": [[[[[0.0]]]]], "std": [[[[[1.0]]]]]}},
        metrics=["mse"],
        threshold=[[]],
        work_dirs=str(tmp_path),
        obj_dir=str(tmp_path),
    )


@pytest.fixture
def forecast(tmp_path):
    torch.manual_seed(7)
    cfg = _make_base_cfg(tmp_path, stage="Stage1", mc="smoke")
    codec = Model_Instrument(cfg, "train").model(cfg)
    project = tmp_path / "flowcast_vae_smoke"
    (project / "model").mkdir(parents=True)
    (project / "obj_config.json").write_text(json.dumps(vars(cfg)), encoding="utf-8")
    torch.save({"state_dict": codec.state_dict()}, project / "model" / "epoch000.ckpt")
    cfg.train_stage = "Stage2"
    return Model_Instrument(cfg, "train").model(cfg)


# ---------------------------------------------------------------------------
# Functional & Multi-STL Contract Tests
# ---------------------------------------------------------------------------


def test_config_is_independent_hardcoded_and_framework_free():
    forbidden = {
        "train_stage",
        "limit_train_batches",
        "limit_val_batches",
        "limit_test_batches",
        "gradient_clip_val",
        "check_val_every_n_epoch",
    }
    for stage in ("Stage1", "Stage2"):
        assert set(CONFIGS[stage]) >= {"default", "smoke"}
        for preset in CONFIGS[stage]:
            first = FlowCast_Config(preset, stage).model_config
            second = FlowCast_Config(preset, stage).model_config
            assert forbidden.isdisjoint(first)
            assert first == second
            for key, value in first.items():
                if isinstance(value, list):
                    value.append(-999)
                    assert second[key] != value
        assert FlowCast_Config(None, stage).model_config == FlowCast_Config("default", stage).model_config
        with pytest.raises(ValueError, match="Unknown FlowCast"):
            FlowCast_Config("nonexistent.json", stage)
    with pytest.raises(ValueError, match="Stage1"):
        stage_name("Stage3")


def test_flowcast_package_is_completely_self_contained():
    flowcast_dir = REPO_ROOT / "models" / "FlowCast"
    for py_file in sorted(flowcast_dir.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("origin"), f"{py_file} imports origin: {alias.name}"
                    if alias.name.startswith("models."):
                        parts = alias.name.split(".")
                        assert parts[1] in {"FlowCast", "Model_system"}, f"{py_file} cross-imports {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                assert not module.startswith("origin"), f"{py_file} imports origin: {module}"
                if node.level == 0 and module.startswith("models."):
                    parts = module.split(".")
                    assert parts[1] in {"FlowCast", "Model_system"}, f"{py_file} cross-imports {module}"
                if node.level > 0:
                    rel_parts = py_file.relative_to(REPO_ROOT / "models").parts
                    if node.level >= len(rel_parts):
                        assert module == "Model_system", f"{py_file} relative cross-imports level={node.level} {module}"


def test_layer_parallel_configs_resolve_all_rules_without_raw_modulelist(forecast):
    stage1_cfg = forecast.model.codec.obj_configs
    stage1_system = Model_Instrument(stage1_cfg, "test").model(stage1_cfg)
    stage2_system = forecast

    for stage_dir, system in (
        (REPO_ROOT / "models" / "FlowCast" / "Stage1", stage1_system),
        (REPO_ROOT / "models" / "FlowCast" / "Stage2", stage2_system),
    ):
        lp_path = stage_dir / "layer_p.json"
        assert lp_path.is_file(), f"Missing {lp_path}"
        strategies = json.loads(lp_path.read_text(encoding="utf-8"))
        assert {"0", "1", "2"} <= set(strategies)
        assert strategies["0"]["mode"] == "single"
        lp = LayerParallel(system)
        for sid in ("1", "2"):
            rules = strategies[sid]["rules"]
            assert rules
            for rule in rules:
                targets = lp._resolve_targets(system.model, rule["module"])
                assert targets, f"{lp_path} strategy {sid} rule {rule['module']} matched nothing"
                for target in targets:
                    assert not isinstance(target, torch.nn.ModuleList), (
                        f"{lp_path} strategy {sid} rule {rule['module']} targets a raw ModuleList; use [:] slice syntax"
                    )

    # Also verify Stage2 layer_p.json resolves all 4 blocks per level when using default depth=[4, 4].
    stage2_default_depth_cfg = Namespace(**vars(stage2_system.configs))
    stage2_default_depth_cfg.flowcast_depth = [4, 4]
    stage2_deep = Model_Instrument(stage2_default_depth_cfg, "test").model(stage2_default_depth_cfg)
    lp2 = LayerParallel(stage2_deep)
    deep_strategies = json.loads((REPO_ROOT / "models" / "FlowCast" / "Stage2" / "layer_p.json").read_text(encoding="utf-8"))
    for sid in ("1", "2"):
        for rule in deep_strategies[sid]["rules"]:
            targets = lp2._resolve_targets(stage2_deep.model, rule["module"])
            if rule["module"].endswith("_self_blocks.1[:]") or rule["module"].endswith("_self_blocks.0[:]"):
                assert len(targets) == 4
            assert targets and all(not isinstance(t, torch.nn.ModuleList) for t in targets)


def test_stage2_grad_clip_hook_clips_velocity_field_only(forecast):
    for p in forecast.model.field.parameters():
        p.grad = torch.full_like(p, 10.0)
    forecast.configs.flowcast_grad_clip_norm = 0.5
    forecast.on_before_optimizer_step(optimizer=None)
    total_norm = torch.sqrt(sum(p.grad.float().pow(2).sum() for p in forecast.model.field.parameters()))
    assert total_norm.item() == pytest.approx(0.5, rel=1e-4, abs=1e-4)
    assert all(p.grad is None for p in forecast.model.codec.parameters())
    assert all(p.grad is None for p in forecast.model.ema.parameters())


def test_weatherbench_conditions_and_training_only_latent_statistics(forecast, monkeypatch):
    model = forecast.train().model
    x = torch.randn(2, 3, 4, 32, 64)
    y = torch.randn(2, 2, 4, 32, 64)
    model.fit_latent_stats([x[:1], x[1:]])
    z = model.codec.model.encode(x[:, :, 2:3])
    torch.testing.assert_close(model.latent_mean, z.mean())
    torch.testing.assert_close(model.latent_std, z.std(dim=(0, 3, 4), unbiased=False).mean())

    optimizer = torch.optim.AdamW(model.field.parameters(), lr=1e-3, weight_decay=0)
    for step in range(4):
        optimizer.zero_grad()
        loss = forecast.training_step((x, y, {}), step)["loss"]
        assert torch.isfinite(loss)
        loss.backward()
        optimizer.step()
    assert model.field.aux_projection.weight.grad.abs().sum() > 0
    assert not model.codec.training and not model.ema.training
    assert all(p.grad is None and not p.requires_grad for p in model.codec.parameters())

    forecast.eval()
    encode = model.codec.model.encode
    encoded_frames = []

    def track_encode(frames):
        encoded_frames.append(frames.shape[1])
        return encode(frames)

    monkeypatch.setattr(model.codec.model, "encode", track_encode)
    first = forecast.validation_step((x, y), 0)
    y[:, :, [0, 1, 3]] = float("nan")
    second = forecast.validation_step((x, y), 0)
    torch.testing.assert_close(first["val_loss"], second["val_loss"])
    torch.testing.assert_close(first["output"], second["output"])
    torch.testing.assert_close(second["label"], y[:, :, 2:3])
    assert encoded_frames == [3, 2, 3, 2]


def test_stage_classes_have_independent_optimizers(forecast, monkeypatch):
    cfg = forecast.model.codec.obj_configs
    codec = Model_Instrument(cfg, "test").model(cfg)
    assert type(codec) is CodecTrainer and type(forecast) is ForecastTrainer
    assert CodecTrainer.__bases__ == ForecastTrainer.__bases__ == (System,)

    for stage, expected_params in ((codec, codec.parameters()), (forecast, forecast.model.field.parameters())):
        monkeypatch.setattr(stage, "optimizer_steps", lambda: 10, raising=False)
        optimizer = stage.configure_optimizers()["optimizer"]
        actual = {id(p) for group in optimizer.param_groups for p in group["params"]}
        assert actual == {id(p) for p in expected_params if p.requires_grad}


def test_checkpoint_and_independent_rolling_forecasts(forecast):
    forecast.eval()
    x = torch.randn(2, 3, 4, 32, 64)
    forecast.model.fit_latent_stats([x])
    checkpoint = {"state_dict": forecast.state_dict()}
    forecast.on_save_checkpoint(checkpoint)
    assert not any(key.startswith(forecast.source_prefix) for key in checkpoint["state_dict"])
    restored = Model_Instrument(forecast.configs, "test").model(forecast.configs).eval()
    restored.on_load_checkpoint(checkpoint)
    restored.load_state_dict(checkpoint["state_dict"], strict=True)
    assert restored.model.stats_fitted

    def seeded():
        return torch.Generator().manual_seed(19)

    members = forecast.sample_ensemble(x, generator=seeded())
    assert members.shape == (2, 2, 5, 1, 32, 64) and not torch.equal(members[:, 0], members[:, 1])
    forecast_mean = restored(x, batch_y=torch.full_like(x, float("nan")), generator=seeded())
    torch.testing.assert_close(forecast_mean, members.mean(1))
    short = restored(x, frames=1, members=1, generator=seeded())
    torch.testing.assert_close(short, members[:, 0, :1])
    with pytest.raises(ValueError, match="original Stage1"):
        restored.on_load_checkpoint({**checkpoint, "flowcast_codec_signature": {}})


def test_stage2_test_scores_members_in_physical_units_and_saves_aligned_arrays(forecast, tmp_path, monkeypatch):
    forecast.standardizer.metric_mean.fill_(10)
    forecast.standardizer.metric_std.fill_(2)
    histories = torch.zeros(3, 3, 4, 32, 64)
    labels = torch.zeros(3, 5, 1, 32, 64)
    spread = torch.arange(1, 6).reshape(1, 5, 1, 1, 1)
    calls = []

    def members(history):
        calls.append(history.shape[0])
        values = spread.expand(history.shape[0], -1, 1, 32, 64)
        return torch.stack((values, -values), dim=1)

    monkeypatch.setattr(forecast, "sample_ensemble", members)
    forecast.configs.save_interval = 2
    data_idx = [(i, f"sample-{i}") for i in range(3)]
    forecast.test_prepare(data_idx, is_save=True)
    trainer = l.Trainer(
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.test(forecast, dataloaders=DataLoader(TensorDataset(histories, labels), batch_size=2))

    assert calls == [2, 1]
    baseline = json.loads((tmp_path / "result.json").read_text())
    assert baseline["w10"]["mse"] == 0
    result = json.loads((tmp_path / "ensemble_result.json").read_text())
    assert (result["samples"], result["members"], result["lead_steps"]) == (3, 2, [1, 2, 3, 4, 5])
    assert result["variables"]["w10"]["crps_by_lead"] == pytest.approx([1, 2, 3, 4, 5])
    assert result["variables"]["w10"]["mse_by_lead"] == [0] * 5

    output = tmp_path / "outputs"
    members = np.load(output / "out_ensemble.npy")
    assert members.shape == (2, 2, 5, 1, 32, 64)
    np.testing.assert_array_equal(members[:, :, 0, 0, 0, 0], [[12, 8], [12, 8]])
    np.testing.assert_array_equal(members.mean(axis=1), np.load(output / "out_data.npy"))
    assert json.loads((output / "out_label.json").read_text()) == [[0, "sample-0"], [2, "sample-2"]]


def test_spatial_scores_use_the_ensemble_mean_and_distinguish_no_event():
    cfg = Namespace(
        out_category=["tp"],
        metrics=["mse", "cvm"],
        threshold=[[1, 3]],
        test_seq=2,
        flowcast_members=2,
        img_size=[16, 16],
    )
    verification = EnsembleVerification(cfg, torch.device("cpu"))
    observed = torch.zeros(1, 2, 1, 16, 16)
    observed[:, :, :, 4, 4] = 2
    forecast = observed.clone()
    forecast[:, 0] = forecast[:, 0].roll(1, dims=-1)
    ensemble = torch.stack((forecast, forecast), dim=1)
    verification.update(ensemble, forecast, observed)
    scores = verification.result()["variables"]["tp"]

    assert scores["csi_by_lead"] == [[0, 0], [1, 0]]
    assert scores["csi_pooled_by_lead"] == [[1, 0], [1, 0]]
    assert scores["fss_by_lead"]["1"] == [[0, None], [1, None]]
    assert scores["fss_by_lead"]["4"][0][0] == pytest.approx(0.75)


def test_stage1_can_test_already_sliced_targets(forecast, tmp_path):
    cfg = forecast.model.codec.obj_configs
    codec = Model_Instrument(cfg, "test").model(cfg).eval()
    history = torch.zeros(2, 3, 4, 32, 64)
    target = torch.randn(2, 5, 1, 32, 64)
    with torch.no_grad():
        expected = (codec(target) - target).square().mean()
    trainer = l.Trainer(
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.test(codec, dataloaders=DataLoader(TensorDataset(history, target), batch_size=2))
    result = json.loads((tmp_path / "result.json").read_text())
    assert result["w10"]["mse"] == pytest.approx(expected.item())


def test_stage2_constrains_each_tp_member_before_the_mean(forecast, tmp_path, monkeypatch):
    forecast.configs.in_category = ["tcc", "t2m", "tp", "u10"]
    forecast.configs.out_category = ["tp", "u10"]
    forecast.configs.label_idx = [2, 4]
    forecast.configs.threshold = [[], []]
    forecast.tp_channel = 0
    forecast.recoder = type(forecast.recoder)(forecast.configs)
    forecast.standardizer.metric_mean = torch.tensor([1.0, 0.0]).reshape(1, 1, 2, 1, 1)
    forecast.standardizer.metric_std = torch.tensor([2.0, 1.0]).reshape(1, 1, 2, 1, 1)
    history = torch.zeros(1, 3, 4, 32, 64)
    target = torch.zeros(1, 5, 2, 32, 64)
    raw = torch.tensor([[-2.0, -4.0], [0.5, -2.0]]).reshape(1, 2, 1, 2, 1, 1)
    raw = raw.expand(1, 2, 5, 2, 32, 64)
    monkeypatch.setattr(forecast.model, "sample_ensemble", lambda *args, **kwargs: raw)

    decoded = forecast.standardizer.de_standardizing(forecast.sample_ensemble(history), "metric")
    assert decoded[0, :, 0, 0, 0, 0].tolist() == [0, 2]
    assert decoded[0, :, 0, 1, 0, 0].tolist() == [-4, -2]
    forecast.configs.save_interval = 1
    forecast.test_prepare([(0, "sample-0")], is_save=True)
    trainer = l.Trainer(
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.test(forecast, dataloaders=DataLoader(TensorDataset(history, target), batch_size=1))

    members = np.load(tmp_path / "outputs" / "out_ensemble.npy")
    np.testing.assert_array_equal(members, decoded.numpy())
    mean = np.load(tmp_path / "outputs" / "out_data.npy")
    assert mean[0, 0, :, 0, 0].tolist() == [1, -3]


def test_end_to_end_stage1_to_stage2_lightning_fit_and_test(tmp_path):
    torch.manual_seed(11)
    stage1_dir = tmp_path / "flowcast_vae_smoke"
    (stage1_dir / "model").mkdir(parents=True)
    cfg1 = _make_base_cfg(tmp_path, stage="Stage1", mc="smoke")
    cfg1.obj_dir = str(stage1_dir)
    stage1 = Model_Instrument(cfg1, "train").model(cfg1)
    (stage1_dir / "obj_config.json").write_text(json.dumps(vars(cfg1)), encoding="utf-8")

    train_loader = DataLoader(TensorDataset(torch.randn(2, 3, 4, 32, 64), torch.randn(2, 2, 4, 32, 64)), batch_size=2)
    val_loader = DataLoader(TensorDataset(torch.randn(2, 3, 4, 32, 64), torch.randn(2, 2, 4, 32, 64)), batch_size=2)
    trainer1 = l.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
    )
    trainer1.fit(stage1, train_dataloaders=train_loader, val_dataloaders=val_loader)
    torch.save({"state_dict": stage1.state_dict()}, stage1_dir / "model" / "epoch000.ckpt")

    stage2_dir = tmp_path / "flowcast_stage2_smoke"
    stage2_dir.mkdir(parents=True)
    cfg2 = _make_base_cfg(tmp_path, stage="Stage2", mc="smoke")
    cfg2.obj_dir = str(stage2_dir)
    stage2 = Model_Instrument(cfg2, "train").model(cfg2)
    trainer2 = l.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
    )
    trainer2.fit(stage2, train_dataloaders=train_loader, val_dataloaders=val_loader)
    assert bool(stage2.model.stats_fitted.item())

    stage2.configs.save_interval = 1
    stage2.test_prepare([(0, "s0"), (1, "s1")], is_save=True)
    test_loader = DataLoader(TensorDataset(torch.randn(2, 3, 4, 32, 64), torch.randn(2, 5, 1, 32, 64)), batch_size=1)
    trainer2.test(stage2, dataloaders=test_loader)
    assert (stage2_dir / "result.json").is_file()
    assert (stage2_dir / "ensemble_result.json").is_file()
    assert np.load(stage2_dir / "outputs" / "out_ensemble.npy").shape == (2, 2, 5, 1, 32, 64)


# ---------------------------------------------------------------------------
# Cross-Framework Parity Tests against origin/FlowCast@9ff3874
# ---------------------------------------------------------------------------

pytestmark_origin = pytest.mark.skipif(
    not ORIGIN_FLOWCAST.is_dir(),
    reason="origin/FlowCast baseline repository not present locally",
)


@pytestmark_origin
def test_origin_stage1_autoencoder_and_lpips_discriminator_parity():
    with _origin_flowcast_path():
        lpips_mod = importlib.import_module("common.autoencoder.losses.lpips")
        LPIPSWithDiscriminator = lpips_mod.LPIPSWithDiscriminator

    torch.manual_seed(23)
    cfg = Namespace(
        in_category=["tp"],
        out_category=["tp"],
        label_idx=[0, 1],
        img_size=[32, 32],
        total_seq=[2, 2],
        test_seq=2,
        batch_size=2,
        epoch=1,
        metrics=["mse"],
        threshold=[[]],
        std_method="z_score",
        std_params={"metric": {"mean": [[[[[0.0]]]]], "std": [[[[[1.0]]]]]}},
        obj_dir=".",
        flowcast_vae_widths=[8, 16, 16, 16],
        flowcast_vae_layers=1,
        flowcast_vae_groups=4,
        flowcast_latent_channels=4,
        flowcast_codec_batch=8,
        flowcast_kl_weight=1e-4,
        flowcast_disc_weight=0.5,
        flowcast_disc_warmup_epochs=0,
        flowcast_codec_clip_norm=1.0,
    )
    codec_system = CodecTrainer(cfg).train()
    origin_vae = AutoencoderKL(
        in_channels=1,
        out_channels=1,
        down_block_types=["DownEncoderBlock2D"] * 4,
        up_block_types=["UpDecoderBlock2D"] * 4,
        block_out_channels=[8, 16, 16, 16],
        act_fn="silu",
        latent_channels=4,
        norm_num_groups=4,
        layers_per_block=1,
    ).train()
    origin_vae.load_state_dict(codec_system.model.vae.state_dict(), strict=True)

    origin_crit = LPIPSWithDiscriminator(
        kl_weight=1e-4,
        disc_weight=0.5,
        disc_in_channels=1,
    ).train()
    origin_crit.activate_discriminator()
    codec_system.discriminator.load_state_dict(origin_crit.discriminator.main.state_dict(), strict=True)

    x = torch.randn(2, 1, 32, 32)

    recon_ms, nll_ms, rec_kl_ms = codec_system._reconstruction_loss(x)
    origin_out = origin_vae(x).sample
    origin_post = origin_vae.encode(x)
    torch.testing.assert_close(recon_ms, origin_out, rtol=1e-5, atol=1e-5)

    origin_crit.eval()
    codec_system.discriminator.eval()

    origin_g_loss, origin_g_log = origin_crit(
        x,
        origin_out,
        origin_post,
        optimizer_idx=0,
        last_layer=origin_vae.decoder.conv_out.weight,
        split="train",
    )
    origin_d_loss, _ = origin_crit(
        x,
        origin_out,
        origin_post,
        optimizer_idx=1,
        last_layer=origin_vae.decoder.conv_out.weight,
        split="train",
    )
    torch.testing.assert_close(nll_ms, origin_g_log["train/nll_loss"], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(
        rec_kl_ms,
        origin_g_log["train/nll_loss"] + 1e-4 * origin_g_log["train/kl_loss"],
        rtol=1e-5,
        atol=1e-5,
    )

    adv_ms = codec_system.discriminator.adversarial_loss(
        x,
        recon_ms,
        nll_ms,
        codec_system.model.vae.decoder.conv_out.weight,
        0.5,
        active=True,
    )
    total_ms = rec_kl_ms + adv_ms
    torch.testing.assert_close(total_ms, origin_g_loss + origin_d_loss, rtol=1e-4, atol=1e-4)

    total_ms.backward()
    g_grads_ms = [p.grad.clone() for p in codec_system.model.vae.parameters() if p.grad is not None]
    d_grads_ms = [p.grad.clone() for p in codec_system.discriminator.parameters() if p.grad is not None]

    origin_vae.zero_grad()
    origin_crit.zero_grad()
    origin_g_loss.backward()
    g_grads_orig = [p.grad.clone() for p in origin_vae.parameters() if p.grad is not None]

    origin_crit.zero_grad()
    origin_d_loss.backward()
    d_grads_orig = [p.grad.clone() for p in origin_crit.discriminator.parameters() if p.grad is not None]

    assert len(g_grads_ms) == len(g_grads_orig)
    assert len(d_grads_ms) == len(d_grads_orig)
    for gm, go in zip(g_grads_ms, g_grads_orig):
        torch.testing.assert_close(gm, go, rtol=1e-4, atol=1e-4)
    for dm, do in zip(d_grads_ms, d_grads_orig):
        torch.testing.assert_close(dm, do, rtol=1e-4, atol=1e-4)


@pytestmark_origin
def test_origin_stage2_unet_cfm_ema_stats_ode_and_lr_parity(tmp_path):
    with _origin_flowcast_path():
        unet_mod = importlib.import_module("common.models.flowcast.cuboid_transformer_unet")
        cfm_mod = importlib.import_module("common.cfm.cfm")
        utils_mod = importlib.import_module("common.utils.utils")
        OriginUNet = unet_mod.CuboidTransformerUNet
        ConditionalFlowMatcher = cfm_mod.ConditionalFlowMatcher
        origin_ema = utils_mod.ema
        origin_compute_mean_std = utils_mod.compute_mean_std
        origin_warmup_lambda = utils_mod.warmup_lambda

    from torchdiffeq import odeint

    torch.manual_seed(31)
    cfg1 = Namespace(
        load_model="flowcast",
        train_stage="Stage1",
        model_config="smoke",
        in_category=["tp"],
        out_category=["tp"],
        label_idx=[0, 1],
        img_size=[32, 32],
        total_seq=[3, 2],
        test_seq=2,
        batch_size=2,
        epoch=1,
        seed=31,
        std_method="z_score",
        std_params={"metric": {"mean": [[[[[0.0]]]]], "std": [[[[[1.0]]]]]}},
        metrics=["mse"],
        threshold=[[]],
        work_dirs=str(tmp_path),
        obj_dir=str(tmp_path / "flowcast_vae_smoke"),
    )
    codec_stage = Model_Instrument(cfg1, "train").model(cfg1)
    project = tmp_path / "flowcast_vae_smoke"
    (project / "model").mkdir(parents=True)
    (project / "obj_config.json").write_text(json.dumps(vars(cfg1)), encoding="utf-8")
    torch.save({"state_dict": codec_stage.state_dict()}, project / "model" / "epoch000.ckpt")

    cfg2 = Namespace(**vars(cfg1))
    cfg2.train_stage = "Stage2"
    cfg2.obj_dir = str(tmp_path / "stage2")
    stage2 = Model_Instrument(cfg2, "train").model(cfg2).eval()
    flow = stage2.model
    assert flow.field.aux_projection is None

    origin_unet = OriginUNet(
        input_shape=(3, 4, 4, 4),
        target_shape=(2, 4, 4, 4),
        base_units=cfg2.flowcast_base_units,
        block_units=None,
        scale_alpha=1.0,
        num_heads=cfg2.flowcast_heads,
        attn_drop=cfg2.flowcast_dropout,
        proj_drop=cfg2.flowcast_dropout,
        ffn_drop=cfg2.flowcast_dropout,
        downsample=2,
        downsample_type="patch_merge",
        upsample_type="upsample",
        upsample_kernel_size=3,
        depth=cfg2.flowcast_depth,
        block_attn_patterns=["axial"] * len(cfg2.flowcast_depth),
        num_global_vectors=0,
        use_global_vector_ffn=False,
        use_global_self_attn=True,
        separate_global_qkv=True,
        global_dim_ratio=1,
        ffn_activation="gelu",
        gated_ffn=False,
        norm_layer="layer_norm",
        padding_type="zeros",
        checkpoint_level=0,
        pos_embed_type="t+h+w",
        use_relative_pos=True,
        self_attn_use_final_proj=True,
        attn_linear_init_mode="0",
        ffn_linear_init_mode="0",
        ffn2_linear_init_mode="2",
        attn_proj_linear_init_mode="2",
        conv_init_mode="0",
        down_linear_init_mode="0",
        up_linear_init_mode="0",
        global_proj_linear_init_mode="2",
        norm_init_mode="0",
        time_embed_channels_mult=4,
        time_embed_use_scale_shift_norm=False,
        time_embed_dropout=0.0,
        unet_res_connect=True,
    ).eval()
    assert set(origin_unet.state_dict()) == set(flow.field.unet.state_dict())
    assert sum(p.numel() for p in origin_unet.parameters()) == sum(p.numel() for p in flow.field.unet.parameters())
    origin_unet.load_state_dict(flow.field.unet.state_dict(), strict=True)

    with torch.no_grad():
        torch.nn.init.normal_(flow.field.unet.final_proj.weight, std=0.1)
        torch.nn.init.normal_(flow.field.unet.final_proj.bias, std=0.1)
        origin_unet.load_state_dict(flow.field.unet.state_dict(), strict=True)
        flow.ema.load_state_dict(flow.field.state_dict(), strict=True)

    t = torch.rand(2)
    x_t = torch.randn(2, 2, 4, 4, 4)
    cond = torch.randn(2, 3, 4, 4, 4)
    torch.testing.assert_close(flow.field(x_t, t, cond), origin_unet(t, x_t, cond), rtol=1e-5, atol=1e-5)

    x_hist = torch.randn(2, 3, 1, 32, 32)
    x_fut = torch.randn(2, 2, 1, 32, 32)
    flow.fit_latent_stats([x_hist[:1], x_hist[1:]])

    gen = torch.Generator().manual_seed(99)
    loss_ms = flow.training_loss(x_hist, x_fut, generator=gen)

    gen_orig = torch.Generator().manual_seed(99)
    z_cond = flow.encode(x_hist)
    z_fut = flow.encode(x_fut)
    x0_noise = torch.randn(z_fut.shape, generator=gen_orig)
    t_orig = torch.rand(z_fut.shape[0], generator=gen_orig)
    eps = torch.randn(z_fut.shape, generator=gen_orig)
    cfm = ConditionalFlowMatcher(sigma=0.01)
    xt_orig = cfm.sample_xt(x0_noise, z_fut, t_orig, eps)
    ut_orig = cfm.compute_conditional_flow(x0_noise, z_fut, t_orig, xt_orig)
    vt_orig = origin_unet(t_orig, xt_orig, z_cond)
    loss_orig = torch.nn.functional.mse_loss(vt_orig.float(), ut_orig)
    torch.testing.assert_close(loss_ms, loss_orig, rtol=1e-5, atol=1e-5)

    z_all = flow.codec.model.encode(x_hist).movedim(2, -1)
    mean_orig, std_orig = origin_compute_mean_std([(z_all[:1],), (z_all[1:],)], channel_last=True)
    torch.testing.assert_close(flow.latent_mean, mean_orig.to(flow.latent_mean.dtype), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(flow.latent_std, std_orig.to(flow.latent_std.dtype), rtol=1e-5, atol=1e-5)

    origin_ema_model = OriginUNet(
        input_shape=(3, 4, 4, 4),
        target_shape=(2, 4, 4, 4),
        base_units=cfg2.flowcast_base_units,
        depth=cfg2.flowcast_depth,
        num_heads=cfg2.flowcast_heads,
        block_attn_patterns="axial",
        attn_drop=cfg2.flowcast_dropout,
        proj_drop=cfg2.flowcast_dropout,
        ffn_drop=cfg2.flowcast_dropout,
        ffn_activation="gelu",
        padding_type="zeros",
        checkpoint_level=0,
        num_global_vectors=0,
    ).eval()
    origin_ema_model.load_state_dict(flow.ema.unet.state_dict(), strict=True)
    with torch.no_grad():
        for p in flow.field.unet.parameters():
            p.add_(0.25)
        origin_unet.load_state_dict(flow.field.unet.state_dict(), strict=True)
    flow.update_ema()
    origin_ema(origin_unet, origin_ema_model, cfg2.flowcast_ema_decay)
    for k in origin_ema_model.state_dict():
        torch.testing.assert_close(flow.ema.unet.state_dict()[k], origin_ema_model.state_dict()[k], rtol=1e-6, atol=1e-6)

    steps = 10
    origin_ema_model.load_state_dict(flow.ema.unet.state_dict(), strict=True)
    z_obs = flow.encode(x_hist)
    gen_ms = torch.Generator().manual_seed(123)
    block_ms = flow._sample_block(z_obs, steps=steps, generator=gen_ms)

    gen_ode = torch.Generator().manual_seed(123)
    x0_ode = torch.randn((2, 2, 4, 4, 4), generator=gen_ode)
    x0_flat = x0_ode.view(4, 4, 4, 4)

    def dynamics(t_scalar, x_flat):
        x_cur = x_flat.view(2, 2, 4, 4, 4)
        t_batched = t_scalar * torch.ones(2)
        return origin_ema_model(t_batched, x_cur, z_obs).contiguous().view(4, 4, 4, 4)

    with torch.no_grad():
        sol = odeint(dynamics, x0_flat, torch.tensor([0.0, 1.0]), method="euler", options={"step_size": 1.0 / steps})
    block_orig = sol[-1].view(2, 2, 4, 4, 4)
    torch.testing.assert_close(block_ms, block_orig, rtol=1e-5, atol=1e-5)

    total_steps = 100
    for stage_key, lr, warmup_pct, min_ratio in (
        ("Stage1", 1e-4, 0.2, 1e-3),
        ("Stage2", 5e-4, 0.01, 0.01),
    ):
        warmup_iter = round(total_steps * warmup_pct)
        p_ms = torch.nn.Parameter(torch.tensor(1.0))
        opt_ms = torch.optim.AdamW([p_ms], lr=lr)
        dummy_stage = System.__new__(System)
        l.LightningModule.__init__(dummy_stage)
        dummy_stage.configs = Namespace(flowcast_lr_warmup=warmup_pct, flowcast_min_lr_ratio=min_ratio)
        dummy_stage._trainer = Namespace(estimated_stepping_batches=total_steps)
        sched_ms = build_step_lr(dummy_stage, opt_ms)["scheduler"]

        p_orig = torch.nn.Parameter(torch.tensor(1.0))
        opt_orig = torch.optim.AdamW([p_orig], lr=lr)
        sched_orig = SequentialLR(
            opt_orig,
            schedulers=[
                LambdaLR(opt_orig, lr_lambda=origin_warmup_lambda(warmup_iter, min_lr_ratio=0.1)),
                CosineAnnealingLR(opt_orig, T_max=total_steps - warmup_iter, eta_min=min_ratio * lr),
            ],
            milestones=[warmup_iter],
        )
        for step in range(total_steps):
            assert opt_ms.param_groups[0]["lr"] == pytest.approx(opt_orig.param_groups[0]["lr"], rel=1e-6, abs=1e-12), (
                f"{stage_key} LR mismatch at step {step}"
            )
            opt_ms.step()
            opt_orig.step()
            sched_ms.step()
            sched_orig.step()
