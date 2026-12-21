"""Native TianXing-S2S channel layout and dataset-config adaptive channel schema."""

from dataclasses import dataclass

GROUPS = (
    *((name, tuple(f"{name}_{index}" for index in range(13)), 8) for name in ("q", "t", "u", "v", "z")),
    ("sfc_atm", ("sfc_t2m", "sfc_u10", "sfc_v10", "sfc_mslp"), 4),
    ("sfc_olr", ("sfc_olr",), 2),
    ("sfc_tp", ("sfc_tp",), 2),
    ("sfc_ocean", ("sic", "sst"), 4),
    ("sfc_land_st", ("st1", "st2", "st3"), 4),
    ("sfc_land_sm", ("swl1", "swl2", "swl3"), 4),
    ("sfc_flux", ("lhf", "shf"), 4),
)
FIELD_NAMES = tuple(variable for _, fields, _ in GROUPS for variable in fields)
LATENT_NAMES = tuple(f"{group}_latent_{index}" for group, _, width in GROUPS for index in range(width))
ATMOSPHERE_LATENTS = sum(width for _, _, width in GROUPS[:8])
BOUNDARY_LATENTS = len(LATENT_NAMES) - ATMOSPHERE_LATENTS
PUBLISHED_FIELDS = sum(len(fields) for _, fields, _ in GROUPS[:8])

# Known surface/ocean/land/topography boundary forcing variable names in WeatherBench / ERA5 / SDweather.
BOUNDARY_VARIABLES = frozenset({
    "orography",
    "lsm",
    "slt",
    "terrain",
    "dem",
    "sst",
    "sic",
    "land_sea_mask",
    "soil_type",
    "st1",
    "st2",
    "st3",
    "st4",
    "swl1",
    "swl2",
    "swl3",
    "swl4",
    "lhf",
    "shf",
    "sshf",
    "slhf",
    "tisr",
})


@dataclass(frozen=True)
class ChannelSchema:
    """Resolved input/output and dual-stream latent schema for a TianXing-S2S run."""

    mode: str  # "native_fields" | "native_latent" | "adaptive"
    in_channels: int
    out_channels: int
    out_indices: tuple
    groups: tuple  # tuple of (group_name, input_channel_indices_tuple, latent_width)
    atm_latents: int
    bound_latents: int
    published_group_count: int
    requires_calendar: bool

    @property
    def total_latents(self):
        return self.atm_latents + self.bound_latents


def _native_field_groups():
    groups = []
    offset = 0
    for name, fields, width in GROUPS:
        count = len(fields)
        groups.append((name, tuple(range(offset, offset + count)), width))
        offset += count
    return tuple(groups)


def resolve_channel_schema(configs, *, stage):
    """Resolve either exact native TianXing-S2S channels or an adaptive multi-sphere schema from dataset config."""
    in_category = tuple(configs.in_category)
    out_category = tuple(configs.out_category)
    start, end = configs.label_idx
    if not 0 <= start < end <= len(in_category) or in_category[start:end] != out_category:
        raise ValueError("TianXing-S2S requires label_idx to select out_category from in_category in order")

    out_indices = tuple(range(start, end))

    # 1) Native 64-channel pre-encoded latent Stage2 mode.
    if stage == "Stage2" and in_category == LATENT_NAMES and out_category == LATENT_NAMES:
        if list(configs.total_seq) != [2, 1]:
            raise ValueError("TianXing-S2S native latent mode expects total_seq == [2, 1]")
        return ChannelSchema(
            mode="native_latent",
            in_channels=len(LATENT_NAMES),
            out_channels=len(LATENT_NAMES),
            out_indices=out_indices,
            groups=(),
            atm_latents=ATMOSPHERE_LATENTS,
            bound_latents=BOUNDARY_LATENTS,
            published_group_count=0,
            requires_calendar=True,
        )

    # 2) Native 81-channel physical field mode (Stage1: 81->81, Stage2: 81->71).
    native_stage1 = stage == "Stage1" and in_category == FIELD_NAMES and out_category == FIELD_NAMES
    native_stage2 = (
        stage == "Stage2"
        and in_category == FIELD_NAMES
        and out_category == FIELD_NAMES[:PUBLISHED_FIELDS]
    )
    if native_stage1 or native_stage2:
        if stage == "Stage2" and list(configs.total_seq) != [2, 1]:
            raise ValueError("TianXing-S2S native field mode expects total_seq == [2, 1]")
        return ChannelSchema(
            mode="native_fields",
            in_channels=len(FIELD_NAMES),
            out_channels=len(out_category),
            out_indices=out_indices,
            groups=_native_field_groups(),
            atm_latents=ATMOSPHERE_LATENTS,
            bound_latents=BOUNDARY_LATENTS,
            published_group_count=8,
            requires_calendar=True,
        )

    # 3) Adaptive dataset-config mode (WeatherBench, SDweather, or custom variables).
    if not getattr(configs, "tianxing_adapt_to_dataset", True):
        if stage == "Stage1":
            raise ValueError("TianXing-S2S VQ stage needs all native physical field channels in order")
        raise ValueError("TianXing-S2S expects the full native latent or physical field channel order")

    atm_latents = int(getattr(configs, "tianxing_adaptive_atm_latents", 6))
    bound_latents = int(getattr(configs, "tianxing_adaptive_bound_latents", 2))
    if atm_latents < 1 or bound_latents < 1:
        raise ValueError("TianXing-S2S adaptive latent widths for atmosphere and boundary streams must be >= 1")

    atm_indices = tuple(i for i, name in enumerate(in_category) if str(name).lower() not in BOUNDARY_VARIABLES)
    bound_indices = tuple(i for i, name in enumerate(in_category) if str(name).lower() in BOUNDARY_VARIABLES)

    if atm_indices and bound_indices:
        # Distinct atmosphere and boundary variables -> dedicated VQModel per physical sphere.
        groups = (
            ("atm", atm_indices, atm_latents),
            ("bound", bound_indices, bound_latents),
        )
    else:
        # Single-sphere / single-variable dataset -> one unified VQModel whose latents feed both streams.
        groups = (
            ("main", tuple(range(len(in_category))), atm_latents + bound_latents),
        )

    return ChannelSchema(
        mode="adaptive",
        in_channels=len(in_category),
        out_channels=len(out_category),
        out_indices=out_indices,
        groups=groups,
        atm_latents=atm_latents,
        bound_latents=bound_latents,
        published_group_count=len(groups),
        requires_calendar=False,
    )
