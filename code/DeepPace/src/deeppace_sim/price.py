"""Offered prices, competitor prices, and the demand response to them.

Spec: docs/price-elasticity-design-v3.md.

Opt-in (`GeneratorConstants.elasticity_enabled`). Off, nothing here runs and the generator is the
legacy one. On, demand gains exactly one new term, applied once, before the booking draw:

    nu(k) = nu_base(k) * m_own(k) * m_comp(k)

Three things here are load-bearing:

- **The pricing information boundary.** `price_offer` is built from `public_demand_intensity` —
  calendar, capacity, event *occurrence* — never from `lam_true`, `eps`, `mood` or the sampled
  `event_mult`. The legacy `occ_expected` is computed from `lam_true` and would make the posted
  price an invertible readout of the hidden demand residual, so it never reaches this module.
- **Neutrality is exact.** `m_own` is a purchase-probability *ratio* normalised at the hotel's own
  ordinary price, and `m_comp` is a function of the competitor's deviation from its own ordinary
  price. With `policy_mult == 1` and `comp_index == 1` both are exactly 1, whatever the price
  levels, so the calibrated `lam_true` keeps meaning what it meant.
- **No demand floor.** Own-price demand follows `S(P) = 1 / (1 + (P/W)^a)` and decays like `P^-a`,
  so expected revenue goes to zero at both price extremes and a policy sweep has a finite optimum.
  A positive floor on the multiplier would make revenue unbounded in price; there is none.

`W` is anchored on the *public* reference rate, not on the hotel's own anchor, so a property priced
high relative to its calendar sits further up the curve and is more price-sensitive there.

Public surface:
    PricePolicy (type), RandomizedPolicy (dataclass)
    PropertyPricing (dataclass), sample_property_pricing(seed, property_id, constants)
    CompetitorPaths (dataclass), market_path(config), competitor_paths(config, property_id, market)
    price_reference(base_adr, archetype_cfg, d, rho) -> float
    price_default_at_dta(base_adr, occ_forecast, k_grid, constants) -> np.ndarray
    reference_beta(k_grid, constants), comp_gamma(k_grid, constants) -> np.ndarray
    purchase_threshold(p_ref, beta, a) -> np.ndarray
    log_survival(price, threshold, a) -> np.ndarray
    own_response(price_offer, own_anchor, threshold, a) -> np.ndarray
    competitor_response(comp_index, gamma, scale) -> np.ndarray
    StayDatePricing (dataclass), price_stay_date(...) -> StayDatePricing
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date

import numpy as np

from deeppace_sim.calendar_frame import calendar_anchor
from deeppace_sim.config import ArchetypeConfig, GeneratorConstants, SimConfig
from deeppace_sim.demand import public_demand_intensity
from deeppace_sim.streams import day_stream, keyed_stream

PricePolicy = Callable[[int, date, np.ndarray], np.ndarray]
"""(property_id, stay_date, k_grid) -> policy_mult per DTA. Finite and strictly positive.

Exogenous by contract: a policy may not read hidden demand. The generator only ever hands it the
three public arguments above.
"""

# DTA band edges for randomised policy cells — the same bands `pace.shock_bands` reports on.
POLICY_BAND_EDGES: tuple[int, ...] = (0, 8, 31, 91)


@dataclass(frozen=True)
class RandomizedPolicy:
    """Log-uniform price interventions per (property, stay date, DTA band), for recovery runs.

    Drawn from the keyed `policy` stream, so it is orthogonal to every hidden demand innovation and
    to the competitor shocks, and the same cell gets the same intervention in every run.
    """

    seed: int
    low: float = 0.85
    high: float = 1.15

    def __call__(self, property_id: int, d: date, k_grid: np.ndarray) -> np.ndarray:
        rng = day_stream(self.seed, "policy", property_id, d)
        per_band = np.exp(rng.uniform(np.log(self.low), np.log(self.high), len(POLICY_BAND_EDGES)))
        band = np.searchsorted(POLICY_BAND_EDGES, k_grid, side="right") - 1
        return per_band[band]

    def describe(self) -> dict:
        return {"policy": "randomized", "seed": self.seed, "low": self.low, "high": self.high,
                "band_edges": list(POLICY_BAND_EDGES)}


@dataclass(frozen=True)
class PropertyPricing:
    price_position: float
    """Stable own premium/discount. Shifts where the property sits on the response curve."""
    comp_position: float
    """Competitor set's level relative to the reference rate. A level, never an intervention."""


def sample_property_pricing(
    seed: int, property_id: int, constants: GeneratorConstants
) -> PropertyPricing:
    """Positions from their own keyed streams — never from the legacy property stream."""
    c = constants
    position = float(keyed_stream(seed, "price_position", property_id).uniform(*c.price_position))
    noise = float(keyed_stream(seed, "comp_position", property_id).normal())
    comp = float(np.clip(position + c.comp_position_noise * noise, *c.comp_position_range))
    return PropertyPricing(price_position=position, comp_position=comp)


def ar1_log_path(rng: np.random.Generator, n: int, phi: float, sigma: float) -> np.ndarray:
    """Stationary mean-zero AR(1), started from its stationary distribution.

    Always draws n standard normals and scales them, so `sigma = 0` gives an exact zero path
    without changing how much of the stream is consumed.
    """
    z = rng.normal(0.0, 1.0, size=n)
    out = np.empty(n)
    out[0] = z[0] * sigma / np.sqrt(1.0 - phi**2)
    for i in range(1, n):
        out[i] = phi * out[i - 1] + sigma * z[i]
    return out


def _stationary_var(phi: float, sigma: float) -> float:
    return sigma**2 / (1.0 - phi**2)


@dataclass(frozen=True)
class CompetitorPaths:
    """The three log-AR(1) components of one property's competitor index.

    `z_market` and `z_set` are indexed by **booking date** from `booking_origin`; `z_stay` by
    **stay date** from the simulation start. Booking dates reach back `k_max` days before the first
    stay date, so the booking-date paths are that much longer.
    """

    z_market: np.ndarray
    z_set: np.ndarray
    z_stay: np.ndarray
    v_total: float
    k_max: int

    def index(self, stay_offset: int, k_grid: np.ndarray) -> np.ndarray:
        """comp_index over the DTA grid for the stay date `stay_offset` days after the start.

        `exp(z - v/2)` with `v` the stationary variance of the summed log path, so the index has
        arithmetic mean one. Exactly 1.0 when every competitor sigma is zero.
        """
        t = stay_offset + self.k_max - k_grid  # booking date, as an offset from booking_origin
        z = self.z_market[t] + self.z_set[t] + self.z_stay[stay_offset]
        return np.exp(z - 0.5 * self.v_total)


def _path_lengths(config: SimConfig) -> tuple[int, int]:
    n_stay = (config.end - config.start).days + 1
    return n_stay + config.k_max, n_stay


def market_path(config: SimConfig) -> np.ndarray:
    """The portfolio-wide competitor market factor, by booking date. Shared by every property."""
    c = config.constants
    n_booking, _ = _path_lengths(config)
    rng = keyed_stream(config.seed, "comp_market")
    return ar1_log_path(rng, n_booking, c.comp_market_phi, c.comp_market_sigma)


def competitor_paths(config: SimConfig, property_id: int, z_market: np.ndarray) -> CompetitorPaths:
    c = config.constants
    n_booking, n_stay = _path_lengths(config)
    z_set = ar1_log_path(
        keyed_stream(config.seed, "comp_set_booking", property_id),
        n_booking, c.comp_set_booking_phi, c.comp_set_booking_sigma,
    )
    z_stay = ar1_log_path(
        keyed_stream(config.seed, "comp_stay", property_id),
        n_stay, c.comp_stay_phi, c.comp_stay_sigma,
    )
    v_total = (
        _stationary_var(c.comp_market_phi, c.comp_market_sigma)
        + _stationary_var(c.comp_set_booking_phi, c.comp_set_booking_sigma)
        + _stationary_var(c.comp_stay_phi, c.comp_stay_sigma)
    )
    return CompetitorPaths(z_market=z_market, z_set=z_set, z_stay=z_stay, v_total=v_total,
                           k_max=config.k_max)


def price_reference(base_adr: float, archetype_cfg: ArchetypeConfig, d: date, rho: float) -> float:
    """Public calendar-textured rack rate: the archetype's demand calendar, damped by `rho`.

    Shares calendar features with expected demand on purpose — it is public, not independent.
    """
    A = archetype_cfg
    return float(base_adr * A.dow[d.weekday()] ** rho * A.month[d.month - 1] ** rho)


def price_default_at_dta(
    base_adr: float, occ_forecast: float, k_grid: np.ndarray, constants: GeneratorConstants
) -> np.ndarray:
    """The ordinary RM price: the legacy ladder shape, evaluated at the *public* forecast.

    Same ladder and close-in premium as `curve.adr_at_dta`, but the occupancy input is the pricing
    forecast, never realised on-books and never `lam_true`.
    """
    c = constants
    ladder = c.adr_ladder_base + c.adr_ladder_amp * occ_forecast ** c.adr_ladder_exp
    close_in = 1.0 + c.adr_closein_amp * np.exp(-k_grid / c.adr_closein_tau)
    return base_adr * ladder * close_in


def _dta_curve(k_grid: np.ndarray, far: float, near: float, tau: float) -> np.ndarray:
    return far + (near - far) * np.exp(-k_grid / tau)


def reference_beta(k_grid: np.ndarray, constants: GeneratorConstants) -> np.ndarray:
    c = constants
    return _dta_curve(k_grid, c.price_elasticity_ref_far, c.price_elasticity_ref_near,
                      c.price_elasticity_ref_tau)


def comp_gamma(k_grid: np.ndarray, constants: GeneratorConstants) -> np.ndarray:
    c = constants
    return _dta_curve(k_grid, c.price_elasticity_comp_far, c.price_elasticity_comp_near,
                      c.price_elasticity_comp_tau)


def purchase_threshold(p_ref: float, beta: np.ndarray, a: float) -> np.ndarray:
    """`W` such that the own-price elasticity at `p_ref` is exactly `beta`."""
    return p_ref * ((a - beta) / beta) ** (1.0 / a)


def log_survival(price: np.ndarray, threshold: np.ndarray, a: float) -> np.ndarray:
    """log S(P) = -log(1 + (P/W)^a), stable at both extremes."""
    return -np.logaddexp(0.0, a * np.log(price / threshold))


def own_response(
    price_offer: np.ndarray, own_anchor: np.ndarray, threshold: np.ndarray, a: float
) -> np.ndarray:
    """S(offer) / S(anchor). Exactly 1 at the ordinary price; no positive floor at high prices."""
    return np.exp(log_survival(price_offer, threshold, a) - log_survival(own_anchor, threshold, a))


def competitor_response(comp_index: np.ndarray, gamma: np.ndarray, scale: float) -> np.ndarray:
    """exp(gamma * b * tanh(ln(r) / b)): slope gamma at neutrality, bounded by exp(+-gamma * b)."""
    return np.exp(gamma * scale * np.tanh(np.log(comp_index) / scale))


def cross_class_response(
    price_low: np.ndarray | float,
    price_high: np.ndarray | float,
    anchor_low: np.ndarray | float,
    anchor_high: np.ndarray | float,
    gamma_lh: float,
    gamma_hl: float,
    scale: float,
) -> tuple[np.ndarray | float, np.ndarray | float]:
    """Bounded log-spread cross-price multiplier between low and high room classes.

    Let `r = (price_high / price_low) / (anchor_high / anchor_low)` be the relative spread
    deviation and `u = scale * tanh(ln(r) / scale)`. Then:
        m_cross_low  = exp(+gamma_lh * u)
        m_cross_high = exp(-gamma_hl * u)

    Properties:
        - Exact neutrality: at anchor prices (`r == 1`), `u == 0` -> `(1.0, 1.0)`.
        - Buy-up (`r < 1`, narrowed spread): `m_cross_low < 1` and `m_cross_high > 1`.
        - Buy-down (`r > 1`, widened spread): `m_cross_low > 1` and `m_cross_high < 1`.
        - Bounded: `u in (-scale, +scale)`, so extreme prices cannot create unbounded demand.
        - Clean ablation: `gamma_lh == gamma_hl == 0` yields `(1.0, 1.0)`.
    """
    r_spread = (price_high / price_low) / (anchor_high / anchor_low)
    u = scale * np.tanh(np.log(r_spread) / scale)
    return np.exp(gamma_lh * u), np.exp(-gamma_hl * u)


@dataclass(frozen=True)
class StayDatePricing:
    """One stay date's prices and response, over the full DTA grid.

    Observable: `price_offer`, `comp_price`. Everything else is latent and belongs on the truth
    side — see `writer.py`.
    """

    occ_price_forecast: float
    own_anchor: np.ndarray
    policy_mult: np.ndarray
    price_offer: np.ndarray
    comp_anchor: float
    comp_index: np.ndarray
    comp_price: np.ndarray
    threshold: np.ndarray
    m_own: np.ndarray
    m_comp: np.ndarray

    @property
    def multiplier(self) -> np.ndarray:
        return self.m_own * self.m_comp


def price_stay_date(
    *,
    config: SimConfig,
    archetype_cfg: ArchetypeConfig,
    property_id: int,
    capacity: int,
    base_adr: float,
    pricing: PropertyPricing,
    d: date,
    is_event: bool,
    k_grid: np.ndarray,
    competitor: CompetitorPaths,
    policy: PricePolicy | None,
    elasticity_mult: float = 1.0,
) -> StayDatePricing:
    """Everything price-related for one stay date, computed before any booking is drawn.

    The argument list *is* the information boundary: nothing here can see `lam_true`, `eps`, `mood`,
    the pace shock or the sampled `event_mult`, because none of them is passed in.
    """
    c = config.constants
    a = c.purchase_shape
    anchor = calendar_anchor(config)  # config.start unless constants.fixed_calendar

    lam_public = public_demand_intensity(archetype_cfg, capacity, d, anchor, is_event)
    if c.pricing_forecast_sigma > 0.0:
        u = float(day_stream(config.seed, "pricing_forecast", property_id, d).normal())
        lam_public *= float(np.exp(c.pricing_forecast_sigma * u))
    occ_forecast = float(np.clip(lam_public * (1.0 - c.expected_wash) / capacity, 0.0, 1.3))

    own_anchor = price_default_at_dta(base_adr, occ_forecast, k_grid, c) * pricing.price_position
    policy_mult = np.ones(len(k_grid)) if policy is None else np.asarray(
        policy(property_id, d, k_grid), dtype=float
    )
    if policy_mult.shape != k_grid.shape or not np.all(np.isfinite(policy_mult)) or not np.all(
        policy_mult > 0.0
    ):
        raise ValueError("policy_mult must be finite and strictly positive on the DTA grid")
    price_offer = own_anchor * policy_mult

    p_ref = price_reference(base_adr, archetype_cfg, d, c.reference_dow_month_damp)
    comp_anchor = p_ref * pricing.comp_position
    comp_index = competitor.index((d - anchor).days, k_grid)

    threshold = purchase_threshold(p_ref, reference_beta(k_grid, c) * elasticity_mult, a)
    return StayDatePricing(
        occ_price_forecast=occ_forecast,
        own_anchor=own_anchor,
        policy_mult=policy_mult,
        price_offer=price_offer,
        comp_anchor=comp_anchor,
        comp_index=comp_index,
        comp_price=comp_anchor * comp_index,
        threshold=threshold,
        m_own=own_response(price_offer, own_anchor, threshold, a),
        m_comp=competitor_response(comp_index, comp_gamma(k_grid, c), c.comp_log_response_scale),
    )
