import json
from argparse import Namespace

import lightning as l
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from Instrument.models import Model_Instrument
from models.FlowCast.Stage1.Model import Model as CodecTrainer
from models.FlowCast.Stage2.Model import Model as ForecastTrainer
from models.FlowCast.Stage2.verification import EnsembleVerification
from models.Model_system import System


@pytest.fixture
def forecast(tmp_path):
    torch.manual_seed(7)
    cfg = Namespace(load_model="flowcast", train_stage="Stage1", model_config="smoke",
                    in_category=["tcc", "t2m", "w10", "orography"], out_category=["w10"], label_idx=[2, 3],
                    img_size=[32, 64], total_seq=[3, 2], test_seq=5, batch_size=2, epoch=1, seed=17,
                    std_method="z_score", std_params={"metric": {"mean": [[[[[0.0]]]]], "std": [[[[[1.0]]]]]}},
                    metrics=["mse"], threshold=[[]], work_dirs=str(tmp_path), obj_dir=str(tmp_path))
    codec = Model_Instrument(cfg, "train").model(cfg)
    project = tmp_path / "flowcast_vae_smoke"
    (project / "model").mkdir(parents=True)
    (project / "obj_config.json").write_text(json.dumps(vars(cfg)), encoding="utf-8")
    torch.save({"state_dict": codec.state_dict()}, project / "model" / "epoch000.ckpt")
    cfg.train_stage = "Stage2"
    return Model_Instrument(cfg, "train").model(cfg)


def test_weatherbench_conditions_and_training_only_latent_statistics(forecast, monkeypatch):
    model = forecast.train().model
    x = torch.randn(2, 3, 4, 32, 64)
    y = torch.randn(2, 2, 4, 32, 64)
    model.fit_latent_stats([x[:1], x[1:]])
    z = model.codec.model.encode(x[:, :, 2:3])
    torch.testing.assert_close(model.latent_mean, z.mean())
    torch.testing.assert_close(model.latent_std, z.std(dim=(0, 3, 4), unbiased=False).mean())

    # The upstream output head and residual projections are zero-initialized.
    # Fit past that initialization before checking the gradient to the covariates.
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
    # The mean is always correct, but the spread and CRPS increase with lead time.
    forecast.standardizer.metric_mean.fill_(10)
    forecast.standardizer.metric_std.fill_(2)
    histories = torch.zeros(3, 3, 4, 32, 64)
    labels = torch.zeros(3, 5, 1, 32, 64)  # already sliced from nonzero label_idx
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
    trainer = l.Trainer(accelerator="cpu", devices=1, logger=False, enable_checkpointing=False,
                        enable_progress_bar=False, enable_model_summary=False)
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
    cfg = Namespace(out_category=["tp"], metrics=["mse", "cvm"], threshold=[[1, 3]],
                    test_seq=2, flowcast_members=2, img_size=[16, 16])
    verification = EnsembleVerification(cfg, torch.device("cpu"))
    observed = torch.zeros(1, 2, 1, 16, 16)
    observed[:, :, :, 4, 4] = 2
    forecast = observed.clone()
    forecast[:, 0] = forecast[:, 0].roll(1, dims=-1)
    ensemble = torch.stack((forecast, forecast), dim=1)
    verification.update(ensemble, forecast, observed)
    scores = verification.result(lambda values: values)["variables"]["tp"]

    assert scores["csi_by_lead"] == [[0, 0], [1, 0]]
    assert scores["csi_pooled_by_lead"] == [[1, 0], [1, 0]]
    assert scores["fss_by_lead"]["1"] == [[0, None], [1, None]]
    assert scores["fss_by_lead"]["4"][0][0] == pytest.approx(0.75)


def test_stage1_can_test_already_sliced_targets(forecast, tmp_path):
    cfg = forecast.model.codec.obj_configs
    codec = Model_Instrument(cfg, "test").model(cfg).eval()
    history = torch.zeros(2, 3, 4, 32, 64)
    target = torch.randn(2, 5, 1, 32, 64)  # w10 only; the original input channel is 2.
    with torch.no_grad():
        expected = (codec(target) - target).square().mean()
    trainer = l.Trainer(accelerator="cpu", devices=1, logger=False, enable_checkpointing=False,
                        enable_progress_bar=False, enable_model_summary=False)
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
    trainer = l.Trainer(accelerator="cpu", devices=1, logger=False, enable_checkpointing=False,
                        enable_progress_bar=False, enable_model_summary=False)
    trainer.test(forecast, dataloaders=DataLoader(TensorDataset(history, target), batch_size=1))

    members = np.load(tmp_path / "outputs" / "out_ensemble.npy")
    np.testing.assert_array_equal(members, decoded.numpy())
    # Clipping after taking the mean would incorrectly give 0 m rather than 1 m.
    mean = np.load(tmp_path / "outputs" / "out_data.npy")
    assert mean[0, 0, :, 0, 0].tolist() == [1, -3]
