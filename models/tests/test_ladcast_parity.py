import ast
from argparse import Namespace
from contextlib import contextmanager
import importlib
import inspect
import json
from pathlib import Path
import sys

from diffusers import EDMDPMSolverMultistepScheduler
from diffusers.optimization import get_scheduler as diffusers_get_scheduler
from diffusers.training_utils import EMAModel
import lightning as l
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

ORIGIN_LADCAST = REPO_ROOT / "origin" / "ladcast"

from Instrument.models import Model_Instrument
from models.LaDCast import LaDCast_Config
from models.LaDCast.config import CONFIGS, stage_name
from models.LaDCast.LaDCast_model import LatentEDM, SphericalCodec
from models.LaDCast.Model import CodecStage, DiffusionStage
from models.LaDCast.utils import (
    compute_ema_decay,
    latitude_weights,
    relative_l2_loss,
    resolve_static_channels,
    sample_karras_sigma_indices,
    step_ema,
)
from models.Model_system import LayerParallel


@contextmanager
def _origin_ladcast_env():
    """Temporarily expose origin/ladcast and shim diffusers >= 0.32 symbols on 0.30."""
    import diffusers.models.attention as attn_mod
    import diffusers.models.attention_processor as attn_proc_mod
    import diffusers.models.autoencoders.vae as vae_mod
    import diffusers.models.embeddings as emb_mod
    import diffusers.models.normalization as norm_mod
    from models.LaDCast.upstream.compat import (
        EncoderOutput,
        SiluFeedForward,
        get_1d_rotary_pos_embed,
        get_normalization,
    )
    from models.LaDCast.utils import RMSNorm as ShimRMSNorm

    path_str = str(ORIGIN_LADCAST)
    added = path_str not in sys.path
    if added:
        sys.path.insert(0, path_str)

    had_enc_out = hasattr(vae_mod, "EncoderOutput")
    had_get_norm = hasattr(norm_mod, "get_normalization")
    orig_rms_norm = norm_mod.RMSNorm
    orig_rotary = getattr(emb_mod, "get_1d_rotary_pos_embed", None)
    orig_ff = attn_mod.FeedForward
    orig_attn_init = attn_proc_mod.Attention.__init__

    if not had_enc_out:
        vae_mod.EncoderOutput = EncoderOutput
    if not had_get_norm:
        norm_mod.get_normalization = get_normalization
    norm_mod.RMSNorm = ShimRMSNorm
    emb_mod.get_1d_rotary_pos_embed = get_1d_rotary_pos_embed

    def _compat_ff(dim, *args, mult=4, dropout=0.0, activation_fn="geglu", **kwargs):
        if activation_fn == "linear-silu":
            return SiluFeedForward(dim, mult=mult, dropout=dropout)
        return orig_ff(dim, *args, mult=mult, dropout=dropout, activation_fn=activation_fn, **kwargs)

    def _compat_attn_init(self, *args, **kwargs):
        orig_attn_init(self, *args, **kwargs)
        for attr in ("add_q_proj", "add_k_proj", "add_v_proj", "to_add_out"):
            if attr not in self._modules and attr not in self.__dict__:
                self._modules[attr] = None

    attn_mod.FeedForward = _compat_ff
    attn_proc_mod.Attention.__init__ = _compat_attn_init

    saved_modules = {k: sys.modules.pop(k) for k in list(sys.modules) if k == "ladcast" or k.startswith("ladcast.")}
    try:
        yield
    finally:
        if not had_enc_out and hasattr(vae_mod, "EncoderOutput"):
            delattr(vae_mod, "EncoderOutput")
        if not had_get_norm and hasattr(norm_mod, "get_normalization"):
            delattr(norm_mod, "get_normalization")
        norm_mod.RMSNorm = orig_rms_norm
        if orig_rotary is not None:
            emb_mod.get_1d_rotary_pos_embed = orig_rotary
        elif hasattr(emb_mod, "get_1d_rotary_pos_embed"):
            delattr(emb_mod, "get_1d_rotary_pos_embed")
        attn_mod.FeedForward = orig_ff
        attn_proc_mod.Attention.__init__ = orig_attn_init
        if added and path_str in sys.path:
            sys.path.remove(path_str)
        for name in list(sys.modules):
            if name == "ladcast" or name.startswith("ladcast."):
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
    img_size=(32, 64),
    total_seq=(2, 2),
    test_seq=2,
    obj_dir=None,
):
    n_in, n_out = len(in_category), len(out_category)
    mean_5d = [[[[[0.0]] for _ in range(n_out)]]]
    std_5d = [[[[[1.0]] for _ in range(n_out)]]]
    assert torch.tensor(mean_5d).shape == (1, 1, n_out, 1, 1)
    return Namespace(
        load_model="ladcast",
        train_stage=stage,
        model_config=mc,
        in_category=list(in_category),
        out_category=list(out_category),
        label_idx=list(label_idx),
        img_size=list(img_size),
        total_seq=list(total_seq),
        test_seq=test_seq,
        data_stride=1,
        batch_size=2,
        epoch=1,
        seed=23,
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


def _create_stage1_project(tmp_path, *, project_name="ladcast_dcae_smoke", mc="smoke", in_cat, out_cat, label_idx):
    stage1_dir = tmp_path / project_name
    (stage1_dir / "model").mkdir(parents=True, exist_ok=True)
    cfg1 = _build_cfg(
        tmp_path,
        stage="Stage1",
        mc=mc,
        in_category=in_cat,
        out_category=out_cat,
        label_idx=label_idx,
        obj_dir=stage1_dir,
    )
    stage1 = Model_Instrument(cfg1, "train").model(cfg1)
    (stage1_dir / "obj_config.json").write_text(json.dumps(vars(cfg1)), encoding="utf-8")
    torch.save({"state_dict": stage1.state_dict()}, stage1_dir / "model" / "epoch000.ckpt")
    return stage1_dir, cfg1, stage1


# ---------------------------------------------------------------------------
# Config, Self-Containment, Dynamic Channel Resolution & LayerParallel Tests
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

    # Stage1 default matches origin/ladcast/ladcast/configs/DC_AE_84_pretrain.yaml
    s1 = LaDCast_Config(None, "Stage1").model_config
    assert s1["ladcast_codec_widths"] == [252, 504, 504, 1008]
    assert s1["ladcast_codec_layers"] == [4, 4, 4, 4]
    assert s1["ladcast_codec_block_types"] == ["ResBlock", "ResBlock", "EfficientViTBlock", "EfficientViTBlock"]
    assert s1["ladcast_codec_qkv_multiscales"] == [[], [], [5], [5]]
    assert s1["ladcast_codec_head"] == 32
    assert s1["ladcast_latent_channels"] == 84
    assert s1["ladcast_codec_loss"] == "lp"
    assert s1["ladcast_lr_scheduler"] == "warmup_cosine"
    assert s1["ladcast_lr_warmup_steps"] == 1000
    assert s1["ladcast_grad_clip_norm"] == 1.0
    assert s1["ladcast_ema_decay"] == 0.9999
    assert s1["ladcast_ema_update_after_step"] == 1000

    # Stage2 default matches origin/ladcast/ladcast/configs/ladcast_375M.yaml
    s2 = LaDCast_Config(None, "Stage2").model_config
    assert s2["ladcast_heads"] == 12
    assert s2["ladcast_rope_dims"] == [16, 56, 56]
    assert s2["ladcast_rope_theta"] == 256.0
    assert (s2["ladcast_joint_layers"], s2["ladcast_single_layers"], s2["ladcast_refiner_layers"]) == (2, 4, 1)
    assert s2["ladcast_mlp_ratio"] == 4.0
    assert s2["ladcast_incl_time_elapsed"] is True
    assert s2["ladcast_auto_latent_norm"] is True
    assert s2["ladcast_sigma_data"] == 0.5
    assert s2["ladcast_sigma_min"] == 0.002
    assert s2["ladcast_sigma_max"] == 80.0
    assert (s2["ladcast_p_mean"], s2["ladcast_p_std"]) == (-1.2, 1.2)
    assert s2["ladcast_sampler"] == "edm"
    assert s2["ladcast_steps"] == 20
    assert s2["ladcast_ema_decay"] == 0.9999
    assert s2["ladcast_ema_update_after_step"] == 1000

    for stage in ("Stage1", "Stage2"):
        for preset in CONFIGS[stage]:
            first = LaDCast_Config(preset, stage).model_config
            second = LaDCast_Config(preset, stage).model_config
            assert forbidden.isdisjoint(first)
            assert first == second
            for key, value in first.items():
                if isinstance(value, list):
                    value.append(-999)
                    assert second[key] != value
        with pytest.raises(ValueError, match="Unknown LaDCast"):
            LaDCast_Config("does_not_exist", stage)
    with pytest.raises(ValueError, match="Stage1"):
        stage_name("Stage3")


def test_ladcast_package_is_completely_self_contained():
    pkg_dir = REPO_ROOT / "models" / "LaDCast"
    for py_file in sorted(pkg_dir.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("origin"), f"{py_file} imports origin: {alias.name}"
                    if alias.name.startswith("models."):
                        parts = alias.name.split(".")
                        assert parts[1] in {"LaDCast", "Model_system"}, f"{py_file} cross-imports {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                assert not module.startswith("origin"), f"{py_file} imports origin: {module}"
                if node.level == 0 and module.startswith("models."):
                    parts = module.split(".")
                    assert parts[1] in {"LaDCast", "Model_system"}, f"{py_file} cross-imports {module}"
                if node.level > 0:
                    rel_parts = py_file.relative_to(REPO_ROOT / "models").parts
                    if node.level >= len(rel_parts):
                        assert module == "Model_system", f"{py_file} relative cross-imports level={node.level} {module}"


def test_resolve_static_channels_and_zero_static_dcae_decode():
    ns_tp = Namespace(in_category=["tp"], out_category=["tp"], label_idx=[0, 1], total_seq=[12, 12])
    assert resolve_static_channels(ns_tp) == []

    ns_wind = Namespace(
        in_category=["tcc", "t2m", "w10", "orography"],
        out_category=["w10"],
        label_idx=[2, 3],
        total_seq=[12, 12],
    )
    assert resolve_static_channels(ns_wind) == ["orography"]

    ns_cef = Namespace(
        in_category=["z500", "t850", "t2m", "u10", "v10", "orography", "lsm"],
        out_category=["z500", "t850", "t2m", "u10", "v10"],
        label_idx=[0, 5],
        total_seq=[2, 4],
    )
    assert resolve_static_channels(ns_cef) == ["orography", "lsm"]

    ns_sd = Namespace(in_category=["CW", "terrain"], out_category=["CW"], label_idx=[0, 1], total_seq=[18, 18])
    assert resolve_static_channels(ns_sd) == ["terrain"]

    ns_override = Namespace(
        in_category=["tcc", "t2m", "w10", "orography"],
        out_category=["w10"],
        label_idx=[2, 3],
        total_seq=[12, 12],
        ladcast_static_variables=["tcc"],
    )
    assert resolve_static_channels(ns_override) == ["tcc"]

    ns_disable = Namespace(
        in_category=["tcc", "t2m", "w10", "orography"],
        out_category=["w10"],
        label_idx=[2, 3],
        total_seq=[12, 12],
        ladcast_static_variables=[],
    )
    assert resolve_static_channels(ns_disable) == []

    with pytest.raises(ValueError, match="label_idx"):
        resolve_static_channels(Namespace(in_category=["a", "b"], out_category=["a"], label_idx=[1, 2], total_seq=[2, 2]))

    # Verify static_channels=0 does not empty-slice channels when decode(..., return_static=False)
    codec_cfg = Namespace(
        **LaDCast_Config("smoke", "Stage1").model_config,
        img_size=[32, 64],
        in_category=["tp"],
        out_category=["tp"],
        label_idx=[0, 1],
        total_seq=[2, 2],
    )
    codec = SphericalCodec(codec_cfg).eval()
    assert codec.net.static_channels == 0
    z = codec.net.encode(torch.randn(1, 1, 32, 64), return_dict=False)[0]
    dec = codec.net.decode(z, return_static=False, return_dict=False)[0]
    assert dec.shape == (1, 1, 32, 64) and torch.isfinite(dec).all()


def test_stage_directories_and_layer_parallel_configs_resolve_all_rules(tmp_path):
    s1_file = Path(inspect.getfile(CodecStage)).resolve()
    s2_file = Path(inspect.getfile(DiffusionStage)).resolve()
    assert s1_file.parent.name == "Stage1" and (s1_file.parent / "layer_p.json").is_file()
    assert s2_file.parent.name == "Stage2" and (s2_file.parent / "layer_p.json").is_file()

    s1_strategies = json.loads((s1_file.parent / "layer_p.json").read_text(encoding="utf-8"))
    assert s1_strategies["0"]["mode"] == "single"
    for preset in ("smoke", "compact"):
        _, _, stage1 = _create_stage1_project(
            tmp_path,
            project_name=f"ladcast_dcae_{preset}",
            mc=preset,
            in_cat=["tp", "orography"],
            out_cat=["tp"],
            label_idx=[0, 1],
        )
        lp1 = LayerParallel(stage1)
        for sid in ("1", "2"):
            for rule in s1_strategies[sid]["rules"]:
                targets = lp1._resolve_targets(stage1.model, rule["module"])
                assert targets and all(not isinstance(t, torch.nn.ModuleList) for t in targets)

    s2_strategies = json.loads((s2_file.parent / "layer_p.json").read_text(encoding="utf-8"))
    assert s2_strategies["0"]["mode"] == "single"
    for preset in ("smoke", "compact"):
        cfg2 = _build_cfg(
            tmp_path,
            stage="Stage2",
            mc=preset,
            in_category=["tp", "orography"],
            out_category=["tp"],
            label_idx=[0, 1],
            obj_dir=tmp_path / f"stage2_{preset}",
        )
        stage2 = Model_Instrument(cfg2, "train").model(cfg2)
        lp2 = LayerParallel(stage2)
        for sid in ("1", "2"):
            for rule in s2_strategies[sid]["rules"]:
                targets = lp2._resolve_targets(stage2.model, rule["module"])
                assert targets and all(not isinstance(t, torch.nn.ModuleList) for t in targets)


def test_gradient_clipping_and_ema_hooks_stage1_and_stage2(tmp_path):
    torch.manual_seed(31)
    _, _, stage1 = _create_stage1_project(
        tmp_path,
        project_name="ladcast_dcae_smoke",
        mc="smoke",
        in_cat=["tp", "orography"],
        out_cat=["tp"],
        label_idx=[0, 1],
    )
    stage1.train()
    stage1._trainer = Namespace(estimated_stepping_batches=10)
    opt1 = stage1.configure_optimizers()["optimizer"]
    for p in stage1.model.net.parameters():
        p.grad = torch.full_like(p, 10.0)
    stage1.on_before_optimizer_step(opt1)
    norm1 = torch.sqrt(sum(p.grad.square().sum() for p in stage1.model.net.parameters()))
    assert norm1.item() == pytest.approx(stage1.configs.ladcast_grad_clip_norm, rel=1e-4)
    assert all(p.grad is None for p in stage1.model.ema.parameters())
    assert int(stage1.model.ema_step.item()) == 0
    opt1.step()
    assert int(stage1.model.ema_step.item()) == 1

    cfg2 = _build_cfg(
        tmp_path,
        stage="Stage2",
        mc="smoke",
        in_category=["tp", "orography"],
        out_category=["tp"],
        label_idx=[0, 1],
        obj_dir=tmp_path / "stage2_clip",
    )
    stage2 = Model_Instrument(cfg2, "train").model(cfg2).train()
    stage2._trainer = Namespace(estimated_stepping_batches=10)
    opt2 = stage2.configure_optimizers()["optimizer"]
    for p in stage2.model.denoiser.parameters():
        p.grad = torch.full_like(p, 10.0)
    stage2.on_before_optimizer_step(opt2)
    norm2 = torch.sqrt(sum(p.grad.square().sum() for p in stage2.model.denoiser.parameters()))
    assert norm2.item() == pytest.approx(stage2.configs.ladcast_grad_clip_norm, rel=1e-4)
    assert all(p.grad is None for p in stage2.model.ema.parameters())
    assert all(p.grad is None for p in stage2.model.codec.parameters())
    opt2.step()
    assert int(stage2.model.ema_step.item()) == 1


# ---------------------------------------------------------------------------
# End-to-End Lightning Fit + Test (Single-Var & Multi-Var WeatherBench)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case_name,in_cat,out_cat,label_idx",
    [
        ("wb_single_tp", ["tp"], ["tp"], [0, 1]),
        ("wb_multi_wind", ["tcc", "t2m", "w10", "orography"], ["w10"], [2, 3]),
    ],
)
def test_end_to_end_stage1_to_stage2_lightning_fit_and_test(tmp_path, case_name, in_cat, out_cat, label_idx):
    torch.manual_seed(43)
    stage1_dir = tmp_path / "ladcast_dcae_smoke"
    (stage1_dir / "model").mkdir(parents=True)
    cfg1 = _build_cfg(
        tmp_path,
        stage="Stage1",
        mc="smoke",
        in_category=in_cat,
        out_category=out_cat,
        label_idx=label_idx,
        img_size=(32, 64),
        total_seq=(2, 2),
        test_seq=2,
        obj_dir=stage1_dir,
    )
    stage1 = Model_Instrument(cfg1, "train").model(cfg1)
    (stage1_dir / "obj_config.json").write_text(json.dumps(vars(cfg1)), encoding="utf-8")

    n_in, n_out = len(in_cat), len(out_cat)
    train_x = torch.randn(4, 2, n_in, 32, 64)
    train_y = torch.randn(4, 2, n_in, 32, 64)
    val_x = torch.randn(2, 2, n_in, 32, 64)
    val_y = torch.randn(2, 2, n_in, 32, 64)
    train_loader = DataLoader(TensorDataset(train_x, train_y), batch_size=2)
    val_loader = DataLoader(TensorDataset(val_x, val_y), batch_size=2)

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
    assert int(stage1.model.ema_step.item()) == 2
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
        img_size=(32, 64),
        total_seq=(2, 2),
        test_seq=2,
        obj_dir=stage2_dir,
    )
    stage2 = Model_Instrument(cfg2, "train").model(cfg2)
    assert all(not p.requires_grad for p in stage2.model.codec.parameters())
    assert not stage2.model.codec.training
    assert not bool(stage2.model.stats_fitted.item())

    l.Trainer(**trainer_kwargs).fit(stage2, train_dataloaders=train_loader, val_dataloaders=val_loader)
    assert bool(stage2.model.stats_fitted.item())
    assert int(stage2.model.ema_step.item()) == 2
    assert (stage2.model.latent_std > 0).all()

    # Calibrated latent transform round-trip & target std ~= sigma_data (0.5)
    with torch.no_grad():
        raw_z = stage2.model.codec.model.encode(train_x).float()
        norm_z = stage2.model._to_edm_latent(raw_z)
        rec_z = stage2.model._from_edm_latent(norm_z)
        torch.testing.assert_close(rec_z, raw_z, rtol=1e-5, atol=1e-5)
        per_ch_std = norm_z.std(dim=(0, 1, 3, 4), unbiased=False)
        torch.testing.assert_close(per_ch_std, torch.full_like(per_ch_std, stage2.model.sigma_data), rtol=1e-4, atol=1e-4)

    # Both EDM (2nd-order Heun) and DPM samplers plus optional timestamps
    stage2.eval()
    ts = torch.tensor([2018010100, 2018071512], dtype=torch.long)
    ens_edm = stage2.sample_ensemble(val_x, frames=2, members=2, steps=2, generator=torch.Generator().manual_seed(9), sampler="edm")
    ens_dpm = stage2.sample_ensemble(val_x, frames=2, members=2, steps=2, generator=torch.Generator().manual_seed(9), sampler="dpm")
    ens_ts = stage2.sample_ensemble(
        val_x, frames=2, members=2, steps=2, generator=torch.Generator().manual_seed(9), timestamps=ts, sampler="edm"
    )
    for out in (ens_edm, ens_dpm, ens_ts):
        assert out.shape == (2, 2, 2, n_out, 32, 64) and torch.isfinite(out).all()
    assert not torch.allclose(ens_edm, ens_ts)

    # training_step accepts optional metadata["timestamps"]
    stage2.train()
    step_out = stage2.training_step((val_x, val_y, {"timestamps": ts}), 0)
    assert torch.isfinite(step_out["loss"])

    l.Trainer(**trainer_kwargs).test(stage2, dataloaders=val_loader)
    assert (stage2_dir / "result.json").is_file()

    # Checkpoint stripping + signature verification
    ckpt = {"state_dict": stage2.state_dict()}
    stage2.on_save_checkpoint(ckpt)
    assert not any(k.startswith(stage2.source_prefix) for k in ckpt["state_dict"])
    restored = Model_Instrument(stage2.configs, "test").model(stage2.configs).eval()
    restored.on_load_checkpoint(ckpt)
    restored.load_state_dict(ckpt["state_dict"], strict=True)
    with pytest.raises(ValueError, match="original Stage1 DCAE"):
        restored.on_load_checkpoint({**ckpt, "ladcast_codec_signature": {"bad": True}})


# ---------------------------------------------------------------------------
# Cross-Framework Parity Tests against origin/ladcast@112143f
# ---------------------------------------------------------------------------

pytestmark_origin = pytest.mark.skipif(
    not ORIGIN_LADCAST.is_dir(),
    reason="origin/ladcast baseline repository not present locally",
)


@pytestmark_origin
def test_origin_lploss_karras_sampler_ema_and_lr_parity(tmp_path):
    with _origin_ladcast_env():
        origin_loss_mod = importlib.import_module("ladcast.metric.loss")
        origin_utils_mod = importlib.import_module("ladcast.models.utils")
        OriginLpLoss = origin_loss_mod.LpLoss
        OriginKarrasSampler = origin_utils_mod.Karras_sigmas_lognormal

        # 1. LpLoss parity (unweighted & latitude-weighted + zero-field guard)
        torch.manual_seed(101)
        pred = torch.randn(3, 5, 16, 32)
        target = torch.randn(3, 5, 16, 32)
        lp_orig = OriginLpLoss(d=2, p=2, reduce_dims=[0, 1], reductions="mean")
        torch.testing.assert_close(
            relative_l2_loss(pred, target, lat_weighted=False),
            lp_orig(pred, target, weight=None),
            rtol=1e-6,
            atol=1e-6,
        )
        w = latitude_weights(target)
        torch.testing.assert_close(
            relative_l2_loss(pred, target, lat_weighted=True),
            lp_orig(pred, target, weight=w),
            rtol=1e-6,
            atol=1e-6,
        )
        zero_loss = relative_l2_loss(pred, torch.zeros_like(target), lat_weighted=True)
        assert torch.isfinite(zero_loss) and zero_loss.item() > 0

        # 2. Karras_sigmas_lognormal exact index parity
        sched = EDMDPMSolverMultistepScheduler(num_train_timesteps=1000, sigma_data=0.5, sigma_min=0.002, sigma_max=80.0)
        karras_orig = OriginKarrasSampler(
            sched.sigmas, P_mean_start=-1.2, P_std_start=1.2, P_mean_end=-1.2, P_std_end=1.2, num_max_steps=50000
        )
        idx_ms = sample_karras_sigma_indices(
            sched.sigmas, 16, p_mean=-1.2, p_std=1.2, generator=torch.Generator().manual_seed(202)
        )
        idx_orig = karras_orig(16, cur_step=0, generator=torch.Generator().manual_seed(202), device="cpu")
        assert torch.equal(idx_ms, idx_orig)

        # 3. PowerEMA parity against diffusers.training_utils.EMAModel(use_ema_warmup=True)
        src = torch.nn.Linear(8, 4)
        ema_ms = torch.nn.Linear(8, 4)
        ema_ms.load_state_dict(src.state_dict())
        ema_step = torch.tensor(0, dtype=torch.long)
        ema_diffusers = EMAModel(
            src.parameters(),
            decay=0.9999,
            use_ema_warmup=True,
            update_after_step=3,
            inv_gamma=1.0,
            power=0.66667,
        )
        for step_i in range(1, 13):
            with torch.no_grad():
                for p in src.parameters():
                    p.add_(torch.randn_like(p) * 0.1)
            decay_ms = step_ema(
                src, ema_ms, ema_step, max_decay=0.9999, inv_gamma=1.0, power=0.66667, update_after_step=3
            )
            ema_diffusers.step(src.parameters())
            assert decay_ms == pytest.approx(ema_diffusers.cur_decay_value, rel=1e-7, abs=1e-12), (
                f"EMA decay mismatch at step {step_i}"
            )
            for p_ms, p_ref in zip(ema_ms.parameters(), ema_diffusers.shadow_params):
                torch.testing.assert_close(p_ms, p_ref, rtol=1e-6, atol=1e-6)

        # 4. Warmup-cosine LR parity against diffusers.optimization.get_scheduler("cosine", ...)
        _, _, stage1 = _create_stage1_project(
            tmp_path, project_name="ladcast_dcae_smoke", mc="smoke", in_cat=["tp"], out_cat=["tp"], label_idx=[0, 1]
        )
        stage1.configs.ladcast_lr_warmup_steps = 10
        stage1._trainer = Namespace(estimated_stepping_batches=50)
        opt_cfg = stage1.configure_optimizers()
        opt_ms = opt_cfg["optimizer"]
        sched_ms = opt_cfg["lr_scheduler"]["scheduler"]

        p_ref = torch.nn.Parameter(torch.tensor(1.0))
        opt_ref = torch.optim.AdamW([p_ref], lr=stage1.configs.learning_rate, betas=(0.9, 0.999), eps=1e-8)
        sched_ref = diffusers_get_scheduler("cosine", optimizer=opt_ref, num_warmup_steps=10, num_training_steps=50)
        for step in range(50):
            assert opt_ms.param_groups[0]["lr"] == pytest.approx(opt_ref.param_groups[0]["lr"], rel=1e-6, abs=1e-12), (
                f"LR mismatch at step {step}"
            )
            opt_ms.step()
            opt_ref.step()
            sched_ms.step()
            sched_ref.step()


@pytestmark_origin
def test_origin_edm_sampler_and_training_loss_parity(tmp_path):
    with _origin_ladcast_env():
        origin_sampler_mod = importlib.import_module("ladcast.pipelines.edm_sampler")
        origin_utils_mod = importlib.import_module("ladcast.models.utils")
        origin_edm_sampler = origin_sampler_mod.edm_AR_sampler
        OriginKarrasSampler = origin_utils_mod.Karras_sigmas_lognormal

        torch.manual_seed(303)
        _, _, stage1 = _create_stage1_project(
            tmp_path,
            project_name="ladcast_dcae_smoke",
            mc="smoke",
            in_cat=["tp", "orography"],
            out_cat=["tp"],
            label_idx=[0, 1],
        )
        cfg2 = _build_cfg(
            tmp_path,
            stage="Stage2",
            mc="smoke",
            in_category=["tp", "orography"],
            out_category=["tp"],
            label_idx=[0, 1],
            total_seq=(1, 1),
            test_seq=1,
            obj_dir=tmp_path / "stage2_parity",
        )
        stage2 = Model_Instrument(cfg2, "train").model(cfg2).eval()
        edm = stage2.model

        # 1. EDM 2nd-order Heun sampler parity (T=1 so [B,T,C,H,W] and [B,C,T,H,W] consume identical randn)
        history_lat = torch.randn(2, 1, edm.codec.model.latent_channels, *edm.codec.model.latent_grid)
        for ts in (None, torch.tensor([2018011500, 2018071512], dtype=torch.long)):
            out_ms = edm._sample_block_edm(
                history_lat, steps=4, generator=torch.Generator().manual_seed(77), timestamps=ts, use_ema=False
            )
            sched_orig = EDMDPMSolverMultistepScheduler(**edm.scheduler_options)
            out_orig = origin_edm_sampler(
                net=edm.denoiser,
                noise_scheduler=sched_orig,
                batch_size=2,
                return_seq_len=1,
                num_inference_steps=4,
                deterministic=True,
                known_latents=history_lat.movedim(1, 2),
                timestamps=ts,
                generator=torch.Generator().manual_seed(77),
                device="cpu",
            ).movedim(1, 2)
            torch.testing.assert_close(out_ms, out_orig, rtol=1e-5, atol=1e-5)

        # 2. DPM sampler parity with standard Diffusers EDMDPMSolverMultistepScheduler loop
        out_dpm_ms = edm._sample_block_dpm(
            history_lat, steps=4, generator=torch.Generator().manual_seed(88), use_ema=False
        )
        sched_dpm = EDMDPMSolverMultistepScheduler(**edm.scheduler_options)
        sched_dpm.set_timesteps(4, device="cpu")
        noisy = torch.randn(history_lat.shape, generator=torch.Generator().manual_seed(88)) * sched_dpm.init_noise_sigma
        with torch.no_grad():
            for t in sched_dpm.timesteps:
                model_in = sched_dpm.scale_model_input(noisy, t)
                pred = edm.denoiser(
                    model_in.movedim(1, 2), t.expand(2), history_lat.movedim(1, 2), return_dict=False
                )[0].movedim(1, 2)
                noisy = sched_dpm.step(pred, t, noisy, return_dict=False)[0]
        torch.testing.assert_close(out_dpm_ms, noisy, rtol=1e-5, atol=1e-5)

        # 3. EDM training loss parity with origin/ladcast/ladcast/train_AR.py
        raw_hist = torch.randn(2, 1, 2, 32, 64)
        raw_tgt = torch.randn(2, 1, 2, 32, 64)
        ts = torch.tensor([2018030106, 2018090118], dtype=torch.long)
        loss_ms = edm.training_loss(raw_hist, raw_tgt, generator=torch.Generator().manual_seed(99), timestamps=ts)

        sched_tr = EDMDPMSolverMultistepScheduler(**edm.scheduler_options)
        karras = OriginKarrasSampler(sched_tr.sigmas, -1.2, 1.2, -1.2, 1.2, num_max_steps=50000)
        gen_ref = torch.Generator().manual_seed(99)
        with torch.no_grad():
            cond_ref = edm._to_edm_latent(edm.codec.model.encode(raw_hist).float())
            clean_ref = edm._to_edm_latent(edm.codec.model.encode(raw_tgt).float())
        indices = karras(2, cur_step=0, generator=gen_ref, device="cpu")
        timesteps = sched_tr.timesteps[indices]
        sigmas = sched_tr.sigmas[indices].view(2, 1, 1, 1, 1)
        noise = torch.randn(clean_ref.shape, generator=gen_ref)
        noisy_ref = clean_ref + sigmas * noise
        x_in = sched_tr.precondition_inputs(noisy_ref, sigmas)
        pred_ref = edm.denoiser(
            x_in.movedim(1, 2), timesteps, cond_ref.movedim(1, 2), time_elapsed=ts, return_dict=False
        )[0].movedim(1, 2).float()
        est_ref = sched_tr.precondition_outputs(noisy_ref, pred_ref, sigmas)
        weighting = (sigmas**2 + 0.5**2) / (sigmas * 0.5) ** 2
        loss_ref = (latitude_weights(clean_ref) * weighting * (est_ref - clean_ref) ** 2).mean()
        torch.testing.assert_close(loss_ms, loss_ref, rtol=1e-5, atol=1e-5)


@pytestmark_origin
def test_origin_dcae_and_transformer_architecture_parity(tmp_path):
    with _origin_ladcast_env():
        OriginDCAE = importlib.import_module("ladcast.models.DCAE").AutoencoderDC
        OriginTransformer = importlib.import_module("ladcast.models.LaDCast_3D_model").LaDCastTransformer3DModel

        torch.manual_seed(404)
        cfg1 = Namespace(
            **LaDCast_Config("smoke", "Stage1").model_config,
            img_size=[32, 64],
            in_category=["t2m", "u10", "orography"],
            out_category=["t2m", "u10"],
            label_idx=[0, 2],
            total_seq=[1, 1],
        )
        codec_ms = SphericalCodec(cfg1).eval()
        origin_dcae = OriginDCAE(
            in_channels=3,
            out_channels=3,
            latent_channels=4,
            attention_head_dim=8,
            encoder_block_types=("ResBlock", "ResBlock", "EfficientViTBlock", "EfficientViTBlock"),
            decoder_block_types=("ResBlock", "ResBlock", "EfficientViTBlock", "EfficientViTBlock"),
            encoder_block_out_channels=(8, 16, 16, 16),
            decoder_block_out_channels=(8, 16, 16, 16),
            encoder_layers_per_block=(1, 1, 1, 1),
            decoder_layers_per_block=(1, 1, 1, 1),
            encoder_qkv_multiscales=((), (), (5,), (5,)),
            decoder_qkv_multiscales=((), (), (5,), (5,)),
            static_channels=1,
        ).eval()
        assert set(origin_dcae.state_dict()) == set(codec_ms.net.state_dict())
        origin_dcae.load_state_dict(codec_ms.net.state_dict(), strict=True)

        x = torch.randn(2, 3, 32, 64)
        with torch.no_grad():
            z_ms = codec_ms.net.encode(x, return_dict=False)[0]
            z_orig = origin_dcae.encode(x, return_dict=False)[0]
            torch.testing.assert_close(z_ms, z_orig, rtol=1e-5, atol=1e-5)
            y_ms = codec_ms.net.decode(z_ms, return_static=True, return_dict=False)[0]
            y_orig = origin_dcae.decode(z_orig, return_static=True, return_dict=False)[0]
            torch.testing.assert_close(y_ms, y_orig, rtol=1e-5, atol=1e-5)

        # Transformer3D parity
        _, _, _ = _create_stage1_project(
            tmp_path,
            project_name="ladcast_dcae_smoke",
            mc="smoke",
            in_cat=["t2m", "u10", "orography"],
            out_cat=["t2m", "u10"],
            label_idx=[0, 2],
        )
        cfg2 = _build_cfg(
            tmp_path,
            stage="Stage2",
            mc="smoke",
            in_category=["t2m", "u10", "orography"],
            out_category=["t2m", "u10"],
            label_idx=[0, 2],
            total_seq=(1, 2),
            test_seq=2,
            obj_dir=tmp_path / "stage2_arch",
        )
        stage2 = Model_Instrument(cfg2, "train").model(cfg2).eval()
        denoiser_ms = stage2.model.denoiser
        lat, lon = stage2.model.codec.model.latent_grid
        origin_tr = OriginTransformer(
            in_channels=4,
            out_channels=4,
            num_attention_heads=2,
            attention_head_dim=16,
            num_layers=1,
            num_single_layers=1,
            num_refiner_layers=1,
            mlp_ratio=2.0,
            qk_norm="rms_norm",
            rope_theta=256.0,
            rope_axes_dim=(4, 6, 6),
            conditioning_tensor_in_channels=4,
            conditioning_tensor_rope_axes_dim=(4, 6, 6),
            rope_spatial_grid_start_pos=(-90.0 + 90.0 / lat, 180.0 / lon),
            rope_spatial_grid_end_pos=(90.0 - 90.0 / lat, 360.0 - 180.0 / lon),
            spatial_deg2rad=True,
            incl_time_elapsed=True,
        ).eval()
        assert set(origin_tr.state_dict()) == set(denoiser_ms.state_dict())
        origin_tr.load_state_dict(denoiser_ms.state_dict(), strict=True)

        noisy_in = torch.randn(2, 4, 2, lat, lon)
        cond_in = torch.randn(2, 4, 1, lat, lon)
        t_in = torch.tensor([0.25, -0.5])
        ts_in = torch.tensor([2018020100, 2018080112], dtype=torch.long)
        with torch.no_grad():
            o_ms = denoiser_ms(noisy_in, t_in, cond_in, time_elapsed=ts_in, return_dict=False)[0]
            o_orig = origin_tr(noisy_in, t_in, cond_in, time_elapsed=ts_in, return_dict=False)[0]
            torch.testing.assert_close(o_ms, o_orig, rtol=1e-5, atol=1e-5)
