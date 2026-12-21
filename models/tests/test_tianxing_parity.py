import ast
from argparse import Namespace
from contextlib import contextmanager
import importlib
import inspect
import json
import math
from pathlib import Path
import sys

from diffusers import UniPCMultistepScheduler, VQModel
import lightning as l
import pytest
import torch
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

ORIGIN_TIANXING = REPO_ROOT / "origin" / "TianXing-S2S" / "code"

from Instrument.models import Model_Instrument
from models.Model_system import LayerParallel
from models.TianXingS2S import TianXing_Config
from models.TianXingS2S.config import CONFIGS, stage_name
from models.TianXingS2S.Model import CodecStage, DiffusionStage
from models.TianXingS2S.schema import (
    ATMOSPHERE_LATENTS,
    BOUNDARY_LATENTS,
    FIELD_NAMES,
    LATENT_NAMES,
    resolve_channel_schema,
)
from models.TianXingS2S.TianXing_model import CodecBank
from models.TianXingS2S.utils import compute_weighted_rmse


@contextmanager
def _origin_tianxing_env():
    """Temporarily expose origin/TianXing-S2S/code and shim diffusers 0.32 symbols on 0.30."""
    import diffusers.models.attention_processor as attn_proc
    import diffusers.models.embeddings as embeddings
    import diffusers.models.normalization as norm_mod
    from models.TianXingS2S.upstream.patch_embed import RectangularPatchEmbed
    from models.TianXingS2S.upstream.sana_attention import SanaLinearAttnProcessor2_0
    from models.TianXingS2S.utils import RMSNorm as ShimRMSNorm

    path_str = str(ORIGIN_TIANXING)
    added = path_str not in sys.path
    if added:
        sys.path.insert(0, path_str)

    had_sana = hasattr(attn_proc, "SanaLinearAttnProcessor2_0")
    orig_patch_embed = embeddings.PatchEmbed
    orig_rms_norm = norm_mod.RMSNorm
    orig_adaln_forward = norm_mod.AdaLayerNormSingle.forward
    if not had_sana:
        attn_proc.SanaLinearAttnProcessor2_0 = SanaLinearAttnProcessor2_0
    embeddings.PatchEmbed = RectangularPatchEmbed
    norm_mod.RMSNorm = ShimRMSNorm

    def _compat_adaln_forward(self, timestep, added_cond_kwargs=None, batch_size=None, hidden_dtype=None):
        if added_cond_kwargs is None:
            added_cond_kwargs = {"resolution": None, "aspect_ratio": None}
        return orig_adaln_forward(
            self,
            timestep,
            added_cond_kwargs=added_cond_kwargs,
            batch_size=batch_size,
            hidden_dtype=hidden_dtype,
        )

    norm_mod.AdaLayerNormSingle.forward = _compat_adaln_forward

    saved_modules = {}
    for name in ("config", "utils", "model", "model.diffusion_model"):
        if name in sys.modules:
            saved_modules[name] = sys.modules.pop(name)
    try:
        yield
    finally:
        if not had_sana and hasattr(attn_proc, "SanaLinearAttnProcessor2_0"):
            delattr(attn_proc, "SanaLinearAttnProcessor2_0")
        embeddings.PatchEmbed = orig_patch_embed
        norm_mod.RMSNorm = orig_rms_norm
        norm_mod.AdaLayerNormSingle.forward = orig_adaln_forward
        if added and path_str in sys.path:
            sys.path.remove(path_str)
        for name in list(sys.modules):
            if name in ("config", "utils", "model") or name.startswith("model."):
                sys.modules.pop(name, None)
        sys.modules.update(saved_modules)


def _build_cfg(
    tmp_path,
    *,
    stage="Stage1",
    mc="smoke",
    in_category,
    out_category,
    label_idx,
    img_size=(16, 24),
    total_seq=(4, 3),
    test_seq=3,
    obj_dir=None,
):
    n_in, n_out = len(in_category), len(out_category)
    mean_5d = [[[[[0.0]] for _ in range(n_out)]]]
    std_5d = [[[[[1.0]] for _ in range(n_out)]]]
    assert torch.tensor(mean_5d).shape == (1, 1, n_out, 1, 1)
    return Namespace(
        load_model="tianxing_s2s",
        train_stage=stage,
        model_config=mc,
        in_category=list(in_category),
        out_category=list(out_category),
        label_idx=list(label_idx),
        img_size=list(img_size),
        total_seq=list(total_seq),
        test_seq=test_seq,
        batch_size=2,
        epoch=2,
        seed=17,
        std_method="z_score",
        std_params={
            "dataset": {"mean": [0.0] * n_in, "std": [1.0] * n_in},
            "metric": {"mean": mean_5d, "std": std_5d},
        },
        metrics=["mse"],
        threshold=[[] for _ in range(n_out)],
        work_dirs=str(tmp_path),
        obj_dir=str(tmp_path if obj_dir is None else obj_dir),
    )


# ---------------------------------------------------------------------------
# Config, Self-Containment, Dynamic Schema & LayerParallel Contract Tests
# ---------------------------------------------------------------------------


def test_config_is_hardcoded_independent_and_matches_published_defaults():
    forbidden = {
        "train_stage",
        "limit_train_batches",
        "limit_val_batches",
        "limit_test_batches",
        "gradient_clip_val",
        "check_val_every_n_epoch",
    }
    assert set(CONFIGS["Stage1"]) >= {"default", "compact", "smoke"}
    assert set(CONFIGS["Stage2"]) >= {"default", "compact", "smoke"}

    s1 = TianXing_Config(None, "Stage1").model_config
    assert s1["tianxing_codec_widths"] == [256, 512, 512]
    assert s1["tianxing_codec_layers"] == 4
    assert s1["tianxing_codec_groups"] == 8
    assert s1["tianxing_codebook_size"] == int(1.5 * 2**20)
    assert s1["tianxing_lr_scheduler"] == "cosine"
    assert s1["tianxing_min_lr"] == 5e-6

    s2 = TianXing_Config(None, "Stage2").model_config
    assert s2["tianxing_heads"] == 8
    assert s2["tianxing_head_dim"] == 128
    assert s2["tianxing_interaction_layers"] == 20
    assert s2["tianxing_encoder_layers"] == 6
    assert s2["tianxing_decoder_layers"] == 10
    assert s2["tianxing_timesteps"] == 1000
    assert s2["tianxing_steps"] == 15
    assert s2["tianxing_lr_scheduler"] == "warmup_cosine"
    assert s2["tianxing_lr_warmup_steps"] == 1500
    assert s2["tianxing_min_lr_factor"] == 4e-6

    for stage in ("Stage1", "Stage2"):
        for preset in CONFIGS[stage]:
            first = TianXing_Config(preset, stage).model_config
            second = TianXing_Config(preset, stage).model_config
            assert forbidden.isdisjoint(first)
            assert first == second
            for key, value in first.items():
                if isinstance(value, list):
                    value.append(-999)
                    assert second[key] != value
        with pytest.raises(ValueError, match="Unknown TianXing-S2S"):
            TianXing_Config("does_not_exist", stage)
    with pytest.raises(ValueError, match="Stage1"):
        stage_name("Stage3")


def test_tianxing_package_is_completely_self_contained():
    pkg_dir = REPO_ROOT / "models" / "TianXingS2S"
    for py_file in sorted(pkg_dir.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("origin"), f"{py_file} imports origin: {alias.name}"
                    if alias.name.startswith("models."):
                        parts = alias.name.split(".")
                        assert parts[1] in {"TianXingS2S", "Model_system"}, f"{py_file} cross-imports {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                assert not module.startswith("origin"), f"{py_file} imports origin: {module}"
                if node.level == 0 and module.startswith("models."):
                    parts = module.split(".")
                    assert parts[1] in {"TianXingS2S", "Model_system"}, f"{py_file} cross-imports {module}"
                if node.level > 0:
                    rel_parts = py_file.relative_to(REPO_ROOT / "models").parts
                    if node.level >= len(rel_parts):
                        assert module == "Model_system", f"{py_file} relative cross-imports level={node.level} {module}"


def test_dynamic_channel_schema_adapts_across_native_weatherbench_and_sdweather():
    ns_s1 = Namespace(in_category=list(FIELD_NAMES), out_category=list(FIELD_NAMES), label_idx=[0, 81], total_seq=[2, 1])
    sc1 = resolve_channel_schema(ns_s1, stage="Stage1")
    assert sc1.mode == "native_fields" and len(sc1.groups) == 12
    assert (sc1.atm_latents, sc1.bound_latents, sc1.requires_calendar) == (48, 16, True)

    ns_s2 = Namespace(in_category=list(FIELD_NAMES), out_category=list(FIELD_NAMES[:71]), label_idx=[0, 71], total_seq=[2, 1])
    sc2 = resolve_channel_schema(ns_s2, stage="Stage2")
    assert sc2.mode == "native_fields" and sc2.out_channels == 71 and sc2.requires_calendar

    ns_lat = Namespace(in_category=list(LATENT_NAMES), out_category=list(LATENT_NAMES), label_idx=[0, 64], total_seq=[2, 1])
    sc_lat = resolve_channel_schema(ns_lat, stage="Stage2")
    assert sc_lat.mode == "native_latent" and sc_lat.groups == () and sc_lat.total_latents == 64

    ns_tp = Namespace(in_category=["tp"], out_category=["tp"], label_idx=[0, 1], total_seq=[12, 12])
    sc_tp = resolve_channel_schema(ns_tp, stage="Stage1")
    assert sc_tp.mode == "adaptive" and len(sc_tp.groups) == 1 and sc_tp.groups[0] == ("main", (0,), 8)
    assert (sc_tp.atm_latents, sc_tp.bound_latents, sc_tp.requires_calendar) == (6, 2, False)

    ns_wind = Namespace(in_category=["tcc", "t2m", "w10", "orography"], out_category=["w10"], label_idx=[2, 3], total_seq=[12, 12])
    sc_wind = resolve_channel_schema(ns_wind, stage="Stage2")
    assert sc_wind.mode == "adaptive"
    assert sc_wind.groups == (("atm", (0, 1, 2), 6), ("bound", (3,), 2))
    assert sc_wind.out_indices == (2,) and not sc_wind.requires_calendar

    ns_cef = Namespace(
        in_category=["z500", "t850", "t2m", "u10", "v10", "orography", "lsm"],
        out_category=["z500", "t850", "t2m", "u10", "v10"],
        label_idx=[0, 5],
        total_seq=[2, 4],
    )
    sc_cef = resolve_channel_schema(ns_cef, stage="Stage1")
    assert sc_cef.groups == (("atm", (0, 1, 2, 3, 4), 6), ("bound", (5, 6), 2))

    ns_sd = Namespace(in_category=["CW"], out_category=["CW"], label_idx=[0, 1], total_seq=[18, 18])
    sc_sd = resolve_channel_schema(ns_sd, stage="Stage1")
    assert sc_sd.mode == "adaptive" and sc_sd.groups == (("main", (0,), 8),)

    ns_strict = Namespace(in_category=["tp"], out_category=["tp"], label_idx=[0, 1], total_seq=[12, 12], tianxing_adapt_to_dataset=False)
    with pytest.raises(ValueError, match="native"):
        resolve_channel_schema(ns_strict, stage="Stage1")


def test_stage_directories_and_layer_parallel_configs_resolve_all_rules(tmp_path):
    s1_file = Path(inspect.getfile(CodecStage)).resolve()
    s2_file = Path(inspect.getfile(DiffusionStage)).resolve()
    assert s1_file.parent.name == "Stage1" and (s1_file.parent / "layer_p.json").is_file()
    assert s2_file.parent.name == "Stage2" and (s2_file.parent / "layer_p.json").is_file()

    s1_strategies = json.loads((s1_file.parent / "layer_p.json").read_text(encoding="utf-8"))
    assert s1_strategies["0"]["mode"] == "single"

    cfg_tp = _build_cfg(tmp_path, stage="Stage1", mc="smoke", in_category=["tp"], out_category=["tp"], label_idx=[0, 1])
    sys_tp = Model_Instrument(cfg_tp, "train").model(cfg_tp)
    lp_tp = LayerParallel(sys_tp)
    for rule in s1_strategies["1"]["rules"]:
        targets = lp_tp._resolve_targets(sys_tp.model, rule["module"])
        assert targets and all(not isinstance(t, torch.nn.ModuleList) for t in targets)

    cfg_wind = _build_cfg(
        tmp_path,
        stage="Stage1",
        mc="smoke",
        in_category=["tcc", "t2m", "w10", "orography"],
        out_category=["w10"],
        label_idx=[2, 3],
    )
    sys_wind = Model_Instrument(cfg_wind, "train").model(cfg_wind)
    lp_wind = LayerParallel(sys_wind)
    for rule in s1_strategies["2"]["rules"]:
        targets = lp_wind._resolve_targets(sys_wind.model, rule["module"])
        assert targets and all(not isinstance(t, torch.nn.ModuleList) for t in targets)

    cfg_nat = _build_cfg(
        tmp_path,
        stage="Stage1",
        mc="smoke",
        in_category=FIELD_NAMES,
        out_category=FIELD_NAMES,
        label_idx=[0, 81],
        total_seq=[2, 1],
        test_seq=1,
    )
    sys_nat = Model_Instrument(cfg_nat, "train").model(cfg_nat)
    lp_nat = LayerParallel(sys_nat)
    for sid in ("3", "4"):
        for rule in s1_strategies[sid]["rules"]:
            targets = lp_nat._resolve_targets(sys_nat.model, rule["module"])
            assert targets and all(not isinstance(t, torch.nn.ModuleList) for t in targets)

    s2_strategies = json.loads((s2_file.parent / "layer_p.json").read_text(encoding="utf-8"))
    assert s2_strategies["0"]["mode"] == "single"
    cfg_lat = _build_cfg(
        tmp_path,
        stage="Stage2",
        mc="smoke",
        in_category=LATENT_NAMES,
        out_category=LATENT_NAMES,
        label_idx=[0, 64],
        img_size=(4, 6),
        total_seq=[2, 1],
        test_seq=1,
    )
    sys_s2_smoke = Model_Instrument(cfg_lat, "train").model(cfg_lat)
    lp_s2 = LayerParallel(sys_s2_smoke)
    for sid in ("1", "2"):
        for rule in s2_strategies[sid]["rules"]:
            targets = lp_s2._resolve_targets(sys_s2_smoke.model, rule["module"])
            assert targets and all(not isinstance(t, torch.nn.ModuleList) for t in targets)

    cfg_deep = Namespace(**vars(sys_s2_smoke.configs))
    cfg_deep.tianxing_interaction_layers = 20
    sys_s2_deep = Model_Instrument(cfg_deep, "test").model(cfg_deep)
    lp_deep = LayerParallel(sys_s2_deep)
    for sid in ("1", "2", "3"):
        for rule in s2_strategies[sid]["rules"]:
            targets = lp_deep._resolve_targets(sys_s2_deep.model, rule["module"])
            assert targets and all(not isinstance(t, torch.nn.ModuleList) for t in targets)


# ---------------------------------------------------------------------------
# End-to-End Lightning Fit + Test (Adaptive WeatherBench & Native S2S)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case_name,in_cat,out_cat,label_idx",
    [
        ("wb_single_tp", ["tp"], ["tp"], [0, 1]),
        ("wb_multi_wind", ["tcc", "t2m", "w10", "orography"], ["w10"], [2, 3]),
    ],
)
def test_end_to_end_adaptive_weatherbench_stage1_to_stage2(tmp_path, case_name, in_cat, out_cat, label_idx):
    torch.manual_seed(13)
    stage1_dir = tmp_path / "tianxing_vq_smoke"
    (stage1_dir / "model").mkdir(parents=True)
    cfg1 = _build_cfg(
        tmp_path,
        stage="Stage1",
        mc="smoke",
        in_category=in_cat,
        out_category=out_cat,
        label_idx=label_idx,
        img_size=(16, 24),
        total_seq=(4, 3),
        test_seq=3,
        obj_dir=stage1_dir,
    )
    stage1 = Model_Instrument(cfg1, "train").model(cfg1)
    (stage1_dir / "obj_config.json").write_text(json.dumps(vars(cfg1)), encoding="utf-8")

    n_in = len(in_cat)
    train_loader = DataLoader(TensorDataset(torch.randn(2, 4, n_in, 16, 24), torch.randn(2, 3, n_in, 16, 24)), batch_size=2)
    val_loader = DataLoader(TensorDataset(torch.randn(2, 4, n_in, 16, 24), torch.randn(2, 3, n_in, 16, 24)), batch_size=2)
    trainer_kwargs = dict(
        accelerator="cpu",
        devices=1,
        max_epochs=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
    )
    l.Trainer(**trainer_kwargs).fit(stage1, train_dataloaders=train_loader, val_dataloaders=val_loader)
    torch.save({"state_dict": stage1.state_dict()}, stage1_dir / "model" / "epoch000.ckpt")

    l.Trainer(**trainer_kwargs).test(stage1, dataloaders=val_loader)
    assert (stage1_dir / "result.json").is_file()

    stage2_dir = tmp_path / f"stage2_{case_name}"
    stage2_dir.mkdir(parents=True)
    cfg2 = _build_cfg(
        tmp_path,
        stage="Stage2",
        mc="smoke",
        in_category=in_cat,
        out_category=out_cat,
        label_idx=label_idx,
        img_size=(16, 24),
        total_seq=(4, 3),
        test_seq=3,
        obj_dir=stage2_dir,
    )
    stage2 = Model_Instrument(cfg2, "train").model(cfg2)
    assert all(not p.requires_grad for p in stage2.model.codec.parameters())
    assert not stage2.model.codec.training

    l.Trainer(**trainer_kwargs).fit(stage2, train_dataloaders=train_loader, val_dataloaders=val_loader)
    l.Trainer(**trainer_kwargs).test(stage2, dataloaders=val_loader)
    assert (stage2_dir / "result.json").is_file()

    ckpt = {"state_dict": stage2.state_dict()}
    stage2.on_save_checkpoint(ckpt)
    assert not any(k.startswith(stage2.source_prefix) for k in ckpt["state_dict"])
    restored = Model_Instrument(stage2.configs, "test").model(stage2.configs).eval()
    restored.on_load_checkpoint(ckpt)
    restored.load_state_dict(ckpt["state_dict"], strict=True)
    with pytest.raises(ValueError, match="original input mode"):
        restored.on_load_checkpoint({**ckpt, "tianxing_codec_signature": {"bad": True}})


def test_native_64ch_mode_enforces_calendar_and_preserves_shapes(tmp_path):
    torch.manual_seed(19)
    cfg_lat = _build_cfg(
        tmp_path,
        stage="Stage2",
        mc="smoke",
        in_category=LATENT_NAMES,
        out_category=LATENT_NAMES,
        label_idx=[0, 64],
        img_size=(4, 6),
        total_seq=(2, 1),
        test_seq=2,
    )
    lat_stage = Model_Instrument(cfg_lat, "train").model(cfg_lat).eval()
    x_lat = torch.randn(2, 2, 64, 4, 6)
    y_lat = torch.randn(2, 1, 64, 4, 6)
    cal = torch.tensor([[[0.1, 0.0], [0.11, 0.0], [0.12, 0.0], [0.13, 0.0]]] * 2)
    with pytest.raises(ValueError, match="calendar"):
        lat_stage.training_step((x_lat, y_lat), 0)
    out = lat_stage(x_lat, calendar=cal)
    assert out.shape == (2, 2, 64, 4, 6) and torch.isfinite(out).all()


# ---------------------------------------------------------------------------
# Cross-Framework Parity Tests against origin/TianXing-S2S@5159a41
# ---------------------------------------------------------------------------

pytestmark_origin = pytest.mark.skipif(
    not ORIGIN_TIANXING.is_dir(),
    reason="origin/TianXing-S2S baseline repository not present locally",
)


@pytestmark_origin
def test_origin_stage1_vqmodel_weighted_rmse_and_lr_parity():
    with _origin_tianxing_env():
        origin_utils = importlib.import_module("utils")
        origin_weighted_rmse = origin_utils.compute_weighted_rmse

    torch.manual_seed(41)
    pred = torch.randn(2, 13, 16, 24)
    target = torch.randn(2, 13, 16, 24)
    torch.testing.assert_close(compute_weighted_rmse(pred, target), origin_weighted_rmse(pred, target), rtol=1e-6, atol=1e-6)

    cfg = Namespace(
        in_category=[f"t_{i}" for i in range(13)],
        out_category=[f"t_{i}" for i in range(13)],
        label_idx=[0, 13],
        img_size=[16, 24],
        total_seq=[2, 1],
        test_seq=1,
        tianxing_codec_widths=[8, 8, 8],
        tianxing_codec_layers=1,
        tianxing_codec_groups=4,
        tianxing_codebook_size=16,
        tianxing_codec_decode_chunk=8,
        tianxing_adapt_to_dataset=True,
        tianxing_adaptive_atm_latents=6,
        tianxing_adaptive_bound_latents=2,
    )
    bank = CodecBank(cfg).train()
    origin_vq = VQModel(
        in_channels=13,
        out_channels=13,
        down_block_types=("DownEncoderBlock2D", "AttnDownEncoderBlock2D", "AttnDownEncoderBlock2D"),
        up_block_types=("AttnUpDecoderBlock2D", "AttnUpDecoderBlock2D", "UpDecoderBlock2D"),
        block_out_channels=(8, 8, 8),
        latent_channels=8,
        num_vq_embeddings=16,
        norm_num_groups=4,
        vq_embed_dim=8,
        layers_per_block=1,
    ).train()
    origin_vq.load_state_dict(bank.codecs[0].state_dict(), strict=True)

    frames = torch.randn(2, 1, 13, 16, 24)
    loss_ms, recon_ms = bank.reconstruction_loss(frames)
    recon_orig, commit_orig = origin_vq(frames[:, 0], return_dict=False)
    loss_orig = origin_weighted_rmse(recon_orig, frames[:, 0]) + commit_orig
    torch.testing.assert_close(recon_ms[:, 0], recon_orig, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(loss_ms, loss_orig, rtol=1e-5, atol=1e-5)


@pytestmark_origin
def test_origin_stage2_diffusion_model_unipc_and_lr_parity(tmp_path):
    with _origin_tianxing_env():
        origin_dm_mod = importlib.import_module("model.diffusion_model")
        OriginDiffusionModel = origin_dm_mod.Diffusion_Model

        torch.manual_seed(53)
        cfg = _build_cfg(
            tmp_path,
            stage="Stage2",
            mc="smoke",
            in_category=LATENT_NAMES,
            out_category=LATENT_NAMES,
            label_idx=[0, 64],
            img_size=(4, 6),
            total_seq=(2, 1),
            test_seq=1,
        )
        stage2 = Model_Instrument(cfg, "train").model(cfg).eval()
        diff = stage2.model

        origin_denoiser = OriginDiffusionModel(
            in_channels_atm=3 * ATMOSPHERE_LATENTS,
            in_channels_bound=3 * BOUNDARY_LATENTS,
            out_channels=len(LATENT_NAMES),
            num_attention_heads=cfg.tianxing_heads,
            attention_head_dim=cfg.tianxing_head_dim,
            num_layers=cfg.tianxing_interaction_layers,
            num_layers_encoder=cfg.tianxing_encoder_layers,
            num_layers_decoder=cfg.tianxing_decoder_layers,
            sample_size=(4, 6),
            patch_size=(1, 1),
        ).eval()
        origin_denoiser.gradient_checkpointing = False

        assert set(origin_denoiser.state_dict()) == set(diff.denoiser.state_dict())
        assert sum(p.numel() for p in origin_denoiser.parameters()) == sum(p.numel() for p in diff.denoiser.parameters())
        origin_denoiser.load_state_dict(diff.denoiser.state_dict(), strict=True)

        states = torch.randn(2, 3 * 64, 4, 6, requires_grad=True)
        states_orig = states.detach().clone().requires_grad_(True)
        timecode = torch.tensor([36.5, 182.5])
        timestep = torch.tensor([1, 5], dtype=torch.long)

        out_ms = diff.denoiser(states, timecode, timestep, return_dict=False)[0]
        out_orig = origin_denoiser(states_orig, timecode, timestep, return_dict=False)[0]
        torch.testing.assert_close(out_ms, out_orig, rtol=1e-5, atol=1e-5)
        out_ms.pow(2).mean().backward()
        out_orig.pow(2).mean().backward()
        torch.testing.assert_close(states.grad, states_orig.grad, rtol=1e-5, atol=1e-5)

        diff.train_timecode_mode = "window_start"
        X = torch.randn(2, 3, 64, 4, 6)
        cal = torch.tensor([[[0.2, 0.0], [0.21, 0.0], [0.22, 0.0]], [[0.6, 0.0], [0.61, 0.0], [0.62, 0.0]]])

        gen_ms = torch.Generator().manual_seed(77)
        loss_ms = diff.training_loss(X[:, 0:2], cal, X[:, 2:3], generator=gen_ms)

        sched = UniPCMultistepScheduler(
            num_train_timesteps=cfg.tianxing_timesteps,
            beta_start=0.0001,
            beta_end=0.02,
            beta_schedule="linear",
            solver_order=2,
            solver_type="bh2",
            prediction_type="epsilon",
            thresholding=False,
            lower_order_final=True,
            predict_x0=True,
            use_karras_sigmas=False,
            timestep_spacing="linspace",
        )
        # Match upstream train_diffusion.py:88 (calls set_timesteps before add_noise).
        sched.set_timesteps(cfg.tianxing_timesteps)
        gen_orig = torch.Generator().manual_seed(77)
        x_in = (X[:, 0:2] / 0.18215).reshape(2, -1, 4, 6)
        y_lat = X[:, 2] / 0.18215
        tc_orig = cal[:, 0, 0] * 365.0
        t_orig = torch.randint(0, sched.config.num_train_timesteps, (2,), generator=gen_orig).long()
        noise_orig = torch.randn(y_lat.shape, generator=gen_orig)
        noisy_orig = sched.add_noise(y_lat, noise_orig, t_orig)
        scaled_orig = sched.scale_model_input(noisy_orig, t_orig)
        pred_orig = origin_denoiser(torch.cat([x_in, scaled_orig], dim=1), tc_orig, t_orig).sample
        loss_orig = torch.nn.functional.mse_loss(pred_orig, noise_orig)
        torch.testing.assert_close(loss_ms, loss_orig, rtol=1e-5, atol=1e-5)

        steps = 3
        gen_s_ms = torch.Generator().manual_seed(88)
        ens_ms = diff.sample_ensemble(X[:, 0:2], cal, frames=1, members=1, steps=steps, generator=gen_s_ms)

        sched.set_timesteps(steps)
        gen_s_orig = torch.Generator().manual_seed(88)
        sample = torch.randn((2, 64, 4, 6), generator=gen_s_orig) * sched.init_noise_sigma
        tc_test = cal[:, 2, 0] * 365.0
        with torch.no_grad():
            for ts in sched.timesteps:
                scaled = sched.scale_model_input(sample, ts.item())
                eps = origin_denoiser(torch.cat([x_in, scaled], dim=1), tc_test, ts.expand(2)).sample
                sample = sched.step(model_output=eps, timestep=ts, sample=sample).prev_sample
        sample_orig = sample.unsqueeze(1) * 0.18215
        torch.testing.assert_close(ens_ms[:, 0], sample_orig, rtol=1e-5, atol=1e-5)

        stage2.configs.tianxing_lr_warmup_steps = 15
        stage2._trainer = Namespace(estimated_stepping_batches=60)
        opt_cfg = stage2.configure_optimizers()
        opt_ms = opt_cfg["optimizer"]
        sched_ms = opt_cfg["lr_scheduler"]["scheduler"]
        assert opt_ms.param_groups[0]["weight_decay"] == 0.04
        assert opt_ms.param_groups[1]["weight_decay"] == 0.0
        assert all(p.ndim != 1 for p in opt_ms.param_groups[0]["params"])
        assert all(p.ndim == 1 for p in opt_ms.param_groups[1]["params"])

        p_ref = torch.nn.Parameter(torch.tensor(1.0))
        opt_ref = torch.optim.AdamW([p_ref], lr=1e-4, betas=(0.9, 0.95), eps=1e-8)

        def origin_lr_lambda(current_step: int):
            if current_step < 15:
                return float(current_step) / 15.0
            progress = float(current_step - 15) / float(60 - 15)
            return 4e-6 + 0.5 * (1.0 - 4e-6) * (1.0 + math.cos(math.pi * progress))

        sched_ref = LambdaLR(opt_ref, origin_lr_lambda)
        for step in range(60):
            assert opt_ms.param_groups[0]["lr"] == pytest.approx(opt_ref.param_groups[0]["lr"], rel=1e-6, abs=1e-12), (
                f"Stage2 LR mismatch at step {step}"
            )
            opt_ms.step()
            opt_ref.step()
            sched_ms.step()
            sched_ref.step()
