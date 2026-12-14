"""Channel order used by the published TianXing-S2S latent and field interfaces."""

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
