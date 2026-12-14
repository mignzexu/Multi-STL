"""Resolve and pin a Stage1 codec using Multi-STL's committed ModelLoader."""

import hashlib
import json
from pathlib import Path

from ...test2.Model_Loader import ModelLoader
from ..config import stage_name
from ..Stage1.Stage1_model import FrameCodec


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class FrozenCodec(ModelLoader):
    def __init__(self, configs):
        name = configs.flowcast_codec_project
        if not isinstance(name, str) or not name.strip() or name in {".", ".."} or "/" in name or "\\" in name:
            raise ValueError("FlowCast codec must name a Stage1 project under work_dirs")
        root = Path(configs.work_dirs).resolve()
        project = (root / name).resolve()
        if project.parent != root:
            raise ValueError("FlowCast Stage1 project resolves outside work_dirs")
        metadata = project / "obj_config.json"
        raw = metadata.read_bytes()
        source = json.loads(raw)
        if source["load_model"].lower() != "flowcast" or stage_name(source["train_stage"]) != "Stage1":
            raise ValueError("FlowCast forecasting needs a FlowCast Stage1 project")
        for field in ("in_category", "out_category", "img_size", "std_method", "std_params"):
            if source[field] != getattr(configs, field):
                raise ValueError(f"FlowCast Stage1 and Stage2 disagree on {field}")
        checkpoints = [path for path in (project / "model").glob("epoch*.ckpt") if path.is_file()]
        if len(checkpoints) != 1:
            raise ValueError("FlowCast Stage1 must contain exactly one best epoch checkpoint")
        checkpoint = checkpoints[0]
        signature = {"config": hashlib.sha256(raw).hexdigest(), "checkpoint": _sha256(checkpoint)}
        super().__init__(project, FrameCodec)
        if _sha256(metadata) != signature["config"] or _sha256(checkpoint) != signature["checkpoint"]:
            raise RuntimeError("FlowCast Stage1 project changed while being loaded")
        self.signature = signature

    def forward(self, frames):
        return self.model(frames)
