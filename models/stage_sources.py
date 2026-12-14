"""Load and identify best-checkpoint sources for frozen multi-stage models."""

import hashlib
import json
from pathlib import Path

from .test2.Model_Loader import ModelLoader


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_source(configs, name, role, *, match_sequence):
    if not isinstance(name, str) or not name.strip() or name in (".", "..") or "/" in name or "\\" in name:
        raise ValueError(f"{role} must name a source project under work_dirs")
    root = Path(configs.work_dirs).resolve()
    project = (root / name).resolve()
    if project.parent != root:
        raise ValueError(f"{role} project resolves outside work_dirs")
    metadata = project / "obj_config.json"
    raw = metadata.read_bytes()
    source = json.loads(raw)
    fields = ["in_category", "out_category", "img_size", "std_method", "std_params"]
    if match_sequence:
        fields.append("total_seq")
    for field in fields:
        if source[field] != getattr(configs, field):
            raise ValueError(f"{role} source and current stage disagree on {field}")
    matches = sorted(path for path in (project / "model").glob("epoch*.ckpt") if path.is_file())
    if len(matches) != 1:
        raise ValueError(f"{role} source must contain exactly one best epoch checkpoint")
    checkpoint = matches[0]
    signature = {"config": hashlib.sha256(raw).hexdigest(), "checkpoint": _sha256(checkpoint)}
    return project, source, checkpoint, signature


def verify_source(project, checkpoint, signature, role):
    if (_sha256(checkpoint) != signature["checkpoint"]
            or _sha256(project / "obj_config.json") != signature["config"]):
        raise RuntimeError(f"{role} project changed while being loaded")


class FrozenStage(ModelLoader):
    def forward(self, x):
        return self.model(x)


def load_frozen_stage(configs, name, kind, family):
    role = f"{family} {kind}"
    project, source, checkpoint, signature = read_source(
        configs, name, role, match_sequence=kind == "backbone",
    )
    alias = source["load_model"].lower()
    if kind == "codec":
        from .CasCast.CasCast_model import FrameCodec
        from .CasCast.config import stage_name

        if alias != "cascast" or stage_name(source["train_stage"]) != "Stage2":
            raise ValueError(f"{role} source must be a CasCast Stage2 project")
        network = FrameCodec
    elif alias == "gsta":
        from .SimVP_gSTA.gSTA_model import gSTA_Model

        network = gSTA_Model
    elif alias == "simvp_incepu":
        from .SimVP_IncepU.IncepU_model import IncepU_Model

        def network(options):
            return IncepU_Model(vars(options))
    else:
        raise ValueError(f"{role} source must be gsta or simvp_incepu")
    stage = FrozenStage(project, network)
    verify_source(project, checkpoint, signature, role)
    stage.obj_configs.gpu_count = 0
    stage.obj_configs.devices = 1
    return stage, signature
