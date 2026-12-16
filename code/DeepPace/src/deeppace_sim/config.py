"""Simulator configuration: archetypes, pace components, and every generator constant.

Spec: docs/simulation-spec.md.

A change here **bumps the dataset version**, and `generator_hash` digests every constant so a
result can name the generator that produced it rather than a version label someone typed.

## The knobs that matter, and why they are these three

The v1 generator drew reservations from a Poisson process. That made two properties of the
dataset consequences of the party-size distribution rather than things anyone chose:
overdispersion was pinned near `E[S²]/E[S]` by the group party-size range, and booking increments
at different DTA were independent by construction, so there was no pace momentum to learn. See
`deeppace_sim_v1/README.md`.

Top-down, those become parameters with separate jobs:

- `shock_sigma` — how much a stay date's realised demand deviates from `lam_true`.
- `shock_corr_len` — over how many days of DTA that deviation is correlated. This is what decides
  how much of the deviation is *visible early*: a long correlation length means a date that runs
  hot at DTA 90 is still running hot at DTA 30 and will finish high, so the partial curve is
  informative beyond the level. A short one makes the deviation wash out.
- `increment_dispersion` — irreducible per-cell lumpiness, `var/mean` of the booking increment
  around its intensity. Stands in for batch arrivals (a group block landing on one day) without
  simulating batches.

The split is the point. The first two are demand-level and *partly forecastable* from context and
from early pace; the third is noise no model can recover. Piling dispersion into the third raises
every model's error floor equally and compresses the gap between architectures, which makes the
benchmark noisier without making it more discriminating.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, fields, is_dataclass
from datetime import date
from pathlib import Path


@dataclass(frozen=True)
class ArchetypeConfig:
    cap: tuple[int, int]
    base_demand: float
    """Gross demand as a multiple of capacity, before wash and before capacity rejection.

    Renamed from v1's `base_occ`, which was misleading: roughly a fifth of gross demand cancels
    and some is turned away, so a value near 1.0 here lands at ~0.58 realised occupancy. Naming it
    occupancy invited exactly the mistake of reading `lam / capacity` as expected fullness — see
    `GeneratorConstants.expected_wash`.
    """
    adr: tuple[float, float]
    dow: tuple[float, ...]  # Mon..Sun, mean 1.0
    month: tuple[float, ...]  # Jan..Dec, sums to 12.0
    yearly: dict[str, tuple[float, float]]  # {"a": (h1, h2), "b": (h1, h2)}
    hol: dict[str, float]
    events: tuple[int, int]
    event_mult: tuple[float, float]
    month_end_push: float


@dataclass(frozen=True)
class ComponentConfig:
    """One lead-time segment of the booking-pace mixture. `mu` is log-space median DTA."""

    mu: float
    sigma: float


ARCHETYPES: dict[str, ArchetypeConfig] = {
    "urban_business": ArchetypeConfig(
        cap=(120, 320), base_demand=0.936, adr=(180, 320),
        dow=(1.08, 1.22, 1.24, 1.10, 0.80, 0.72, 0.84),
        month=(0.82, 0.95, 1.08, 1.12, 1.10, 1.05, 0.90, 0.88, 1.15, 1.18, 1.02, 0.75),
        yearly=dict(a=(0.05, 0.02), b=(-0.03, 0.01)),
        hol=dict(thanksgiving=0.35, christmas=0.28, july4=0.55, nye=0.60,
                 memorial=0.70, labor=0.70, mlk=0.85),
        events=(1, 3), event_mult=(1.15, 1.45),
        month_end_push=0.04,
    ),
    "resort": ArchetypeConfig(
        cap=(180, 420), base_demand=0.884, adr=(260, 620),
        dow=(0.80, 0.78, 0.80, 0.92, 1.25, 1.38, 1.07),
        month=(0.78, 0.88, 1.05, 1.05, 1.02, 1.20, 1.32, 1.28, 0.88, 0.85, 0.82, 0.87),
        yearly=dict(a=(0.08, 0.03), b=(0.04, -0.02)),
        hol=dict(thanksgiving=1.35, christmas=1.50, july4=1.60, nye=1.70,
                 memorial=1.45, labor=1.40, mlk=1.15),
        events=(0, 2), event_mult=(1.10, 1.30),
        month_end_push=0.0,
    ),
    "airport": ArchetypeConfig(
        cap=(90, 200), base_demand=1.014, adr=(120, 190),
        dow=(1.10, 1.18, 1.18, 1.12, 0.88, 0.76, 0.78),
        month=(0.88, 0.95, 1.04, 1.06, 1.05, 1.08, 1.06, 1.04, 1.05, 1.06, 0.95, 0.78),
        yearly=dict(a=(0.03, 0.01), b=(-0.01, 0.00)),
        hol=dict(thanksgiving=0.80, christmas=0.65, july4=0.85, nye=0.90,
                 memorial=0.90, labor=0.90, mlk=0.95),
        events=(0, 1), event_mult=(1.05, 1.15),
        month_end_push=0.02,
    ),
    "convention": ArchetypeConfig(
        cap=(300, 650), base_demand=0.845, adr=(200, 380),
        dow=(1.05, 1.15, 1.18, 1.10, 0.90, 0.85, 0.77),
        month=(0.85, 1.02, 1.12, 1.10, 1.08, 1.00, 0.85, 0.85, 1.12, 1.20, 1.05, 0.76),
        yearly=dict(a=(0.06, 0.03), b=(-0.02, 0.02)),
        hol=dict(thanksgiving=0.40, christmas=0.30, july4=0.60, nye=0.75,
                 memorial=0.75, labor=0.75, mlk=0.90),
        events=(4, 8), event_mult=(1.45, 2.20),
        month_end_push=0.03,
    ),
    "suburban_select": ArchetypeConfig(
        cap=(80, 160), base_demand=0.910, adr=(110, 165),
        dow=(1.05, 1.12, 1.12, 1.05, 0.92, 0.88, 0.86),
        month=(0.88, 0.96, 1.05, 1.08, 1.08, 1.10, 1.05, 1.04, 1.06, 1.06, 0.92, 0.72),
        yearly=dict(a=(0.04, 0.01), b=(-0.02, 0.01)),
        hol=dict(thanksgiving=0.75, christmas=0.60, july4=0.90, nye=0.85,
                 memorial=0.95, labor=0.95, mlk=1.00),
        events=(0, 2), event_mult=(1.10, 1.25),
        month_end_push=0.02,
    ),
}

# Median DTA 292 / 82 / 12 days, as log-space mu.
#
# Longer than they look, and longer than the v1 generator's 110/32/4.5, for a reason that only
# shows up top-down. v1's BASE_MIX weighted *reservations*; because a group reservation carried
# ~20 rooms and a last-minute one carried ~1.2, group ended up roughly 60% of **rooms** despite
# being 8% of reservations, and the room-weighted curve came out far earlier than the weights
# suggested. Here the pace function allocates rooms directly, so the weights below are room
# shares and the medians have to carry the lead time on their own.
#
# Calibrated so the day-of-week-weighted median booking lead is **69 days**, matching Antonio
# et al. (119,390 real bookings): 64 days for a weekday arrival, 82 for a weekend one.
COMPONENTS: dict[str, ComponentConfig] = {
    "group": ComponentConfig(mu=5.675813, sigma=0.55),
    "leisure": ComponentConfig(mu=4.405103, sigma=0.80),
    "lastmin": ComponentConfig(mu=2.445009, sigma=0.95),
}

# Room shares by segment — (group, leisure, lastmin), rows sum to 1.
#
# **Portfolio-wide, deliberately not per archetype.** Two reasons, and the second is the one that
# matters. First, §3.2 of the spec says curve shape is a consequence of regime and never a knob;
# a hand-set mixture per archetype is exactly such a knob, and it let the archetype reach the
# curve without passing through any mechanism. Second, `w_group/leisure/lastmin` is the target of
# the §7.3 latent-recovery diagnostic — "does the model's learned segment mixture correlate with
# the true one". If `w` were a deterministic function of archetype, that correlation would be
# achievable by memorising archetype, and the diagnostic would prove nothing about whether the
# model reads the surface.
#
# Archetypes still book differently, but now *derivatively*: their demand patterns give them
# different `occ_expected`, which moves the mixture and the compression shift. Pace differences
# are earned through the regime rather than stipulated.
BASE_MIX: dict[str, tuple[float, float, float]] = {
    "weekday": (0.20, 0.48, 0.32),
    "weekend": (0.22, 0.59, 0.19),
}

# the 28-point bucketed DTA grid: daily out to two weeks, then widening
DTA_BUCKETS: tuple[int, ...] = tuple(
    [*range(15), 21, 28, 35, 45, 60, 75, 90, 120, 150, 180, 240, 300, 365]
)


@dataclass(frozen=True)
class GeneratorConstants:
    """Every non-archetype scalar, and every ablation switch.

    Defaults reproduce the shipped generator. An ablation is this dataclass with one field
    neutralised; neutralising one never changes how much randomness a property's stream consumes,
    so paired runs stay comparable.
    """

    # --- booking-pace shape ---
    kappa: float = 0.35  # compression strength; 0.0 ablates the location shift
    book_dow: tuple[float, ...] = (1.18, 1.22, 1.16, 1.08, 0.88, 0.55, 0.63)  # Mon..Sun
    mixture_response: bool = True  # False freezes the weights at BASE_MIX

    # --- the pace shock: demand-level dispersion, and how early it shows ---
    shock_sigma: float = 0.80
    """Stationary sd of the log pace-shock field. 0.0 removes date-level demand deviation."""
    shock_corr_len: float = 240.0
    """Correlation length of that field in days of DTA.

    The forecastability knob. Long means a date's deviation persists across its whole booking
    window, so early pace predicts the final number; short means it decorrelates and the partial
    curve says little beyond the level. Setting it near zero turns demand-level dispersion into
    noise without changing its magnitude, which is the cleanest test of whether a model is using
    pace structure at all.
    """

    # --- irreducible per-cell noise ---
    increment_dispersion: float = 4.0
    """var/mean of the booking increment around its intensity. 1.0 is Poisson counting."""

    # --- promo calendar ---
    n_promos: int = 18
    promo_mult: tuple[float, float] = (1.6, 2.6)
    promo_max_days: int = 3

    # --- demand intensity ---
    noise_sigma: float = 0.11
    mood_phi: float = 0.93
    mood_sigma: float = 0.09
    mood_burn_in: bool = True
    """Start the AR(1) at its stationary variance rather than at a single innovation.

    v1 left this off, so its first ~40 weeks were systematically less variable than the rest — an
    undocumented second trend on top of the recovery ramp. Fixed here.
    """

    # --- capacity ---
    capacity_enforced: bool = True

    # --- opt-in corrections (Dec 2026) ---
    # Left out of the snapshot and hash while False (OPT_IN_FIELDS), so default runs are unchanged.
    one_class_cancel_slots: bool = False
    """One-class walk: when a day is partly accepted, keep only cancellations of accepted bookings.

    The original rule keeps each one with probability take / want, so a day can lose more rooms
    than it booked. This uses the same slot rule as `apply_capacity_two_class`.
    """
    fixed_calendar: bool = False
    """Take trend, mood, events, promos and competitor paths from one fixed calendar, so a stay
    night does not depend on the window. See `calendar_frame.py`."""

    # --- room classes (opt-in) — low/high price tiers sharing one property ---
    # Every field from here down is in ROOM_CLASS_FIELDS: dropped from the hash and the
    # snapshot while `n_room_classes <= 1`, exactly like PRICE_FIELDS below. n_room_classes=1
    # reproduces the single-class generator byte-for-byte, including its hash.
    n_room_classes: int = 1
    """1 keeps the original single-class generator untouched. 2 adds a low/high split."""
    class_capacity_split: tuple[float, float] = (0.875, 0.125)
    """(low, high) fraction of a property's total capacity. Must sum to 1.0."""
    class_adr_mult: tuple[float, float] = (0.82, 1.30)
    """(low, high) multiplier on the property's sampled base_adr, giving each class its own rate."""
    class_base_demand_mult: tuple[float, float] = (1.0, 1.0)
    """(low, high) multiplier on archetype base_demand, applied per class via demand_intensity."""
    class_dow_low: tuple[float, ...] | None = None
    """Optional day-of-week curve override for the low class. None reuses the archetype's `dow`."""
    class_dow_high: tuple[float, ...] | None = None
    """Optional day-of-week curve override for the high class. None reuses the archetype's `dow`."""
    upgrade_enabled: bool = True
    """When True, low-class demand turned away spills into unsold high-class capacity."""
    upgrade_intensity: float = 0.5
    """Fraction of a date's rejected low-class demand that attempts to upgrade into high class."""
    upgrade_at_low_price: bool = True
    """Upgraded rooms are credited at the low class's price (the guest's original rate), not high's."""
    class_elasticity_mult: tuple[float, float] = (1.0, 1.0)
    """(low, high) multiplier on `reference_beta` when both two-class and elasticity are enabled."""
    cross_elasticity_low_from_high: float = 0.15
    """Gamma_LH >= 0: sensitivity of low-class demand to log price-spread deviation (buy-down/up)."""
    cross_elasticity_high_from_low: float = 0.45
    """Gamma_HL >= 0: sensitivity of high-class demand to log price-spread deviation (buy-up/down)."""
    cross_log_response_scale: float = 0.40
    """`b_cross > 0`: tanh saturation scale on log relative spread; cross response is bounded."""

    # --- cancellations ---
    expected_wash: float = 0.24
    """Planning-time wash assumption, used only to turn `lam` into expected *net* occupancy.

    `lam` is gross demand; roughly a quarter of it cancels. The compression shift and the mixture
    response are supposed to key on how full the date will actually end up, so they read
    `lam * (1 - expected_wash) / capacity` rather than `lam / capacity`. Without the correction,
    any portfolio calibrated to a realistic *net* occupancy sits at gross demand above capacity,
    every date reads as maximally busy, and the whole portfolio compresses — which silently
    breaks the lead-time calibration. Should track the realised wash rate; the band check on wash
    is what catches it drifting.
    """
    cancel_base: float = 0.06
    cancel_amp: float = 0.24
    cancel_tau: float = 70.0
    cancel_group_extra: float = 0.5
    """Extra wash per unit of group weight: p_can *= 1 + cancel_group_extra * w_group."""
    cancel_cap: float = 0.55
    cancel_timing_beta: tuple[float, float] = (1.2, 2.5)

    # --- rate ladder ---
    adr_ladder_base: float = 0.82
    adr_ladder_amp: float = 0.55
    adr_ladder_exp: float = 1.6
    adr_closein_amp: float = 0.10
    adr_closein_tau: float = 6.0

    # --- price-demand elasticity (opt-in) — docs/price-elasticity-design-v3.md ---
    # Every field from here down is in PRICE_FIELDS: dropped from the hash and the snapshot while
    # `elasticity_enabled` is False, so a disabled run hashes and serialises exactly as before.
    elasticity_enabled: bool = False
    price_position: tuple[float, float] = (0.90, 1.10)
    comp_position_noise: float = 0.05
    comp_position_range: tuple[float, float] = (0.80, 1.20)
    reference_dow_month_damp: float = 0.35
    """rho: how much of the archetype's demand calendar shows up as rate texture."""
    pricing_forecast_sigma: float = 0.0
    """Independent log-noise on the pricing forecast; by design no skill on the hidden residual."""
    price_elasticity_ref_far: float = 0.83
    """Own-price elasticity *at the public reference price*, far from arrival — not everywhere."""
    price_elasticity_ref_near: float = 0.90
    price_elasticity_ref_tau: float = 45.0
    purchase_shape: float = 2.0
    """`a` of the purchase-probability curve; high-price demand decays like P^-a."""
    price_elasticity_comp_far: float = 0.05
    price_elasticity_comp_near: float = 0.30
    price_elasticity_comp_tau: float = 45.0
    comp_log_response_scale: float = 0.60
    """`b_c`: competitor response saturates at exp(+-gamma * b_c)."""
    comp_market_phi: float = 0.90
    comp_market_sigma: float = 0.08
    comp_set_booking_phi: float = 0.65
    comp_set_booking_sigma: float = 0.07
    comp_stay_phi: float = 0.85
    comp_stay_sigma: float = 0.03
    """All three competitor sigmas at 0.0 is the explicit neutral-market override (index == 1)."""

    def __post_init__(self) -> None:
        if self.n_room_classes not in (1, 2):
            raise ValueError(
                f"invalid room-class constants: only n_room_classes in {{1, 2}} is supported, got {self.n_room_classes}"
            )
        if self.elasticity_enabled:
            _validate_price_constants(self)
        if self.n_room_classes > 1:
            _validate_room_class_constants(self)

    @classmethod
    def from_snapshot(cls, snapshot: dict) -> GeneratorConstants:
        """Rebuild from a written `config.json`.

        JSON has no tuple, so tuple fields come back as lists; passing those straight to the
        constructor yields an object that hashes differently from the original, which would defeat
        the point of `generator_hash`. Coerce them back.
        """
        types = {f.name: f.type for f in fields(cls)}
        coerced = {
            k: tuple(v) if isinstance(v, list) and "tuple" in str(types.get(k, "")) else v
            for k, v in snapshot.items()
            if k in types
        }
        return cls(**coerced)


# Fields that exist only for the elasticity path. Excluded from the legacy projection.
PRICE_FIELDS: tuple[str, ...] = (
    "elasticity_enabled", "price_position", "comp_position_noise", "comp_position_range",
    "reference_dow_month_damp", "pricing_forecast_sigma",
    "price_elasticity_ref_far", "price_elasticity_ref_near", "price_elasticity_ref_tau",
    "purchase_shape",
    "price_elasticity_comp_far", "price_elasticity_comp_near", "price_elasticity_comp_tau",
    "comp_log_response_scale",
    "comp_market_phi", "comp_market_sigma", "comp_set_booking_phi", "comp_set_booking_sigma",
    "comp_stay_phi", "comp_stay_sigma",
)

# Fields that exist only for the two-class path. Excluded from the legacy (n_room_classes<=1)
# snapshot/hash, exactly like PRICE_FIELDS above, so a single-class run is unaffected byte-for-byte.
ROOM_CLASS_FIELDS: tuple[str, ...] = (
    "n_room_classes", "class_capacity_split", "class_adr_mult", "class_base_demand_mult",
    "class_dow_low", "class_dow_high",
    "upgrade_enabled", "upgrade_intensity", "upgrade_at_low_price",
    "class_elasticity_mult",
    "cross_elasticity_low_from_high", "cross_elasticity_high_from_low",
    "cross_log_response_scale",
)

OPT_IN_FIELDS: tuple[str, ...] = ("one_class_cancel_slots", "fixed_calendar")

# Bumped on any change to stream purpose ids, key structure, or which draw uses which stream.
# Generator semantics that no GeneratorConstants field captures, so it goes into the enabled hash.
# The registry itself lives in `streams.py`; the version lives here so hashing needs no import.
STREAM_LAYOUT_VERSION = 1
PRICE_SCHEMA_VERSION = "price-v1"
ROOM_CLASS_SCHEMA_VERSION = "room-class-v3"
# Bumped on any change to the calendar in calendar_frame.py or streams.calendar_stream.
FIXED_CALENDAR_SCHEMA_VERSION = "calendar-v1"


def _validate_room_class_constants(c: GeneratorConstants) -> None:
    def need(ok: bool, what: str) -> None:
        if not ok:
            raise ValueError(f"invalid room-class constants: {what}")

    need(c.n_room_classes == 2, "only n_room_classes in {1, 2} is supported")
    need(len(c.class_capacity_split) == 2, "class_capacity_split must have length 2")
    lo, hi = c.class_capacity_split
    need(lo > 0.0 and hi > 0.0, "class_capacity_split entries must be > 0")
    need(abs(lo + hi - 1.0) < 1e-9, "class_capacity_split must sum to 1.0")
    need(
        len(c.class_adr_mult) == 2 and c.class_adr_mult[0] > 0.0 and c.class_adr_mult[1] > 0.0,
        "class_adr_mult must be two values > 0",
    )
    need(
        len(c.class_base_demand_mult) == 2
        and c.class_base_demand_mult[0] > 0.0
        and c.class_base_demand_mult[1] > 0.0,
        "class_base_demand_mult must be two values > 0",
    )
    for dow_name in ("class_dow_low", "class_dow_high"):
        dow = getattr(c, dow_name)
        if dow is not None:
            need(len(dow) == 7, f"{dow_name} must have length 7")
            need(all(x > 0.0 for x in dow), f"{dow_name} entries must be > 0")
    need(0.0 <= c.upgrade_intensity <= 1.0, "upgrade_intensity must be in [0, 1]")
    need(
        len(c.class_elasticity_mult) == 2
        and c.class_elasticity_mult[0] > 0.0
        and c.class_elasticity_mult[1] > 0.0,
        "class_elasticity_mult must be two values > 0",
    )
    need(c.cross_elasticity_low_from_high >= 0.0, "cross_elasticity_low_from_high must be >= 0")
    need(c.cross_elasticity_high_from_low >= 0.0, "cross_elasticity_high_from_low must be >= 0")
    need(c.cross_log_response_scale > 0.0, "cross_log_response_scale must be > 0")
    if c.elasticity_enabled:
        a = c.purchase_shape
        for mult in c.class_elasticity_mult:
            for name in ("price_elasticity_ref_far", "price_elasticity_ref_near"):
                b = getattr(c, name) * mult
                need(0.0 < b < a, f"{name} * class_elasticity_mult must lie in (0, purchase_shape)")


def _validate_price_constants(c: GeneratorConstants) -> None:
    def need(ok: bool, what: str) -> None:
        if not ok:
            raise ValueError(f"invalid elasticity constants: {what}")

    a = c.purchase_shape
    need(a > 1.0, "purchase_shape must be > 1")
    for name in ("price_elasticity_ref_far", "price_elasticity_ref_near"):
        b = getattr(c, name)
        need(0.0 < b < a, f"{name} must lie in (0, purchase_shape)")
    for name in ("price_elasticity_comp_far", "price_elasticity_comp_near"):
        need(getattr(c, name) >= 0.0, f"{name} must be >= 0")
    for name in ("price_elasticity_ref_tau", "price_elasticity_comp_tau",
                 "comp_log_response_scale"):
        need(getattr(c, name) > 0.0, f"{name} must be > 0")
    for name in ("comp_market", "comp_set_booking", "comp_stay"):
        need(abs(getattr(c, f"{name}_phi")) < 1.0, f"|{name}_phi| must be < 1")
        need(getattr(c, f"{name}_sigma") >= 0.0, f"{name}_sigma must be >= 0")
    need(c.pricing_forecast_sigma >= 0.0, "pricing_forecast_sigma must be >= 0")
    need(c.comp_position_noise >= 0.0, "comp_position_noise must be >= 0")
    for name in ("price_position", "comp_position_range"):
        lo, hi = getattr(c, name)
        need(0.0 < lo <= hi, f"{name} must be a positive (lo, hi)")
    need(0.0 <= c.reference_dow_month_damp, "reference_dow_month_damp must be >= 0")


def constants_snapshot(constants: GeneratorConstants) -> dict:
    """The serialisable view of the constants, projected to the legacy field set when disabled.

    A disabled run must write the same `config.json` and hash it did before the elasticity (or
    room-class) fields existed; adding defaulted dataclass fields would otherwise change both.
    """
    snap = {f.name: getattr(constants, f.name) for f in fields(constants)}
    if not constants.elasticity_enabled:
        for name in PRICE_FIELDS:
            snap.pop(name)
    if constants.n_room_classes <= 1:
        for name in ROOM_CLASS_FIELDS:
            snap.pop(name)
    for name in OPT_IN_FIELDS:
        if not getattr(constants, name):
            snap.pop(name)
    return snap


def _canonical(obj) -> object:
    """Deterministic, JSON-safe view of a config object — ordering fixed, floats exact."""
    if is_dataclass(obj):
        return {
            f.name: _canonical(getattr(obj, f.name))
            for f in sorted(fields(obj), key=lambda x: x.name)
        }
    if isinstance(obj, dict):
        return {str(k): _canonical(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (list, tuple)):
        return [_canonical(v) for v in obj]
    if isinstance(obj, float):
        return repr(obj)
    return obj


def generator_hash(constants: GeneratorConstants) -> str:
    """12-hex digest over ARCHETYPES + COMPONENTS + BASE_MIX + DTA_BUCKETS + constants.

    Disabled: the legacy constant set only, so pre-elasticity hashes are reproduced. Enabled: every
    price field plus the stream layout and output schema versions.
    """
    content = {
        "archetypes": ARCHETYPES,
        "components": COMPONENTS,
        "base_mix": BASE_MIX,
        "dta_buckets": DTA_BUCKETS,
        "constants": constants_snapshot(constants),
    }
    if constants.elasticity_enabled:
        content["stream_layout_version"] = STREAM_LAYOUT_VERSION
        content["price_schema_version"] = PRICE_SCHEMA_VERSION
    if constants.n_room_classes > 1:
        content["room_class_schema_version"] = ROOM_CLASS_SCHEMA_VERSION
    if constants.fixed_calendar:
        content["fixed_calendar_schema_version"] = FIXED_CALENDAR_SCHEMA_VERSION
    payload = json.dumps(_canonical(content), sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


@dataclass(frozen=True)
class SimConfig:
    seed: int = 20260909
    start: date = date(2023, 1, 1)
    end: date = date(2025, 12, 31)
    k_max: int = 365
    n_props: int = 60
    as_of: date = date(2026, 1, 1)
    dta_grid: tuple[int, ...] = DTA_BUCKETS
    output_dir: Path = Path("_data")
    dataset_version: str = "v3"
    constants: GeneratorConstants = GeneratorConstants()

    @property
    def generator_hash(self) -> str:
        return generator_hash(self.constants)
