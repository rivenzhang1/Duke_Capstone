"""Portfolio driver: compose the demand function and the pace function into a surface.

Spec: docs/simulation-spec.md.

Per property, per stay date:

    demand.demand_intensity          -> lam            (level: seasonality, events, mood, trend)
    pace.mixture_weights             -> w              (segment mix — regime only, not archetype)
    pace.pace_shape                  -> shape(k)       (systematic curve: mixture, compression,
                                                        booking-DOW ripple, promo diagonals)
    pace.pace_shock                  -> shock(k)       (this date's own deviation)
    pace.booking_intensity           -> nu(k)          = lam * shape * shock
    curve.draw_increments            -> gross(k)       (integer rooms, irreducible noise)
    curve.draw_cancellations         -> wash
    curve.apply_capacity             -> otb, gross_cum, cancel_cum, turned_away

`lam` reaches the curve's *shape* through one channel only — `occ_expected`, the expected *net*
fullness — which feeds both the segment mix and the compression shift. That coupling is deliberate: without
it the fraction booked at a given DTA would say nothing about how full the date ends up, and the
classical pickup baselines, which assume curve shape is common across dates, would be
near-optimal by construction.

RNG layout: two portfolio-wide streams at **fixed indices 0 and 1** (property ids, shared promo
calendar), then one independent stream per property. The indices are fixed so that changing
`n_props` cannot shift them, and ids come from a truncated permutation rather than
`choice(size=n)`, whose first n outputs depend on n. Both were bugs in v1: growing the portfolio
silently regenerated the promo calendar and renamed every property, which made "adding a property
does not perturb the others" true of the draws and false of the dataset.

With `elasticity_enabled`, each stay date's draws (eps, pace shock, bookings, cancellations,
capacity tie-breaks) come instead from keyed per-(property, stay date) streams — `streams.py` —
so a price change on one date cannot reshuffle the hidden demand of every later one. Property-level
draws stay on the property stream. The disabled path routes every draw through the one property
stream in the legacy order and is unchanged.

Public surface:
    PropertyState, StayDateResult (dataclasses)
    portfolio_streams(config) -> (id_rng, promo_rng, per-property rngs)
    promo_calendar(config) -> dict[date, float]
    simulate_portfolio(config, policy=None) -> iterator of (PropertyState, list[StayDateResult])
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, replace as dc_replace
from datetime import date, timedelta

import numpy as np

from deeppace_sim.calendar_frame import calendar_anchor, events_and_mood, fixed_promos, frame_config
from deeppace_sim.calendars import build_promo_calendar, is_holiday
from deeppace_sim.config import ARCHETYPES, SimConfig
from deeppace_sim.curve import (
    RevenueLedger,
    UpgradeResult,
    adr_at_dta,
    apply_capacity,
    apply_capacity_two_class,
    draw_cancellations,
    draw_increments,
    revenue_ledger,
)
from deeppace_sim.demand import demand_intensity
from deeppace_sim.pace import (
    booking_calendar_factor,
    booking_intensity,
    mixture_weights,
    pace_shape,
    pace_shock,
    shock_bands,
)
from deeppace_sim.price import (
    PricePolicy,
    PropertyPricing,
    StayDatePricing,
    competitor_paths,
    cross_class_response,
    market_path,
    price_stay_date,
    sample_property_pricing,
)
from deeppace_sim.streams import DayStreams, room_class_stream

_ID_STREAM = 0
_PROMO_STREAM = 1
_N_SHARED_STREAMS = 2


@dataclass(frozen=True)
class PropertyState:
    property_id: int
    archetype: str
    capacity: int
    base_adr: float
    base_demand: float
    event_calendar: dict[date, float]
    mood: np.ndarray
    pricing: PropertyPricing | None = None  # elasticity path only
    # --- two-class path only (GeneratorConstants.n_room_classes == 2) ---
    capacity_low: int | None = None
    capacity_high: int | None = None
    base_adr_low: float | None = None
    base_adr_high: float | None = None
    """`capacity`/`base_adr` above stay the total property capacity and unscaled property base ADR;
    `base_adr_low` and `base_adr_high` carry the per-class scaled reference ADRs."""


@dataclass(frozen=True)
class ClassResult:
    """One room class's realised curve for one stay date — the two-class path's per-class detail.

    Upgraded rooms enter `high`'s books during the coupled DTA walk (`apply_capacity_two_class`),
    so `otb`, `rooms_sold`, `turned_away`, and `was_censored` are internally consistent for each
    class and sum cleanly into `StayDateResult`.
    """

    room_class: str  # "low" or "high"
    capacity: int
    base_adr: float
    otb: np.ndarray
    gross_cum: np.ndarray
    cancel_cum: np.ndarray
    rooms_sold: int
    unconstrained_demand: int
    turned_away: int
    sold_out: bool
    was_censored: bool
    gross_drawn: int
    lam_true: float
    weights: np.ndarray
    pricing: StayDatePricing | None = None
    ledger: RevenueLedger | None = None
    nu_base: np.ndarray | None = None
    m_cross: np.ndarray | None = None
    shock_bands: tuple[float, ...] | None = None
    gross_by_dta: np.ndarray | None = None


@dataclass(frozen=True)
class StayDateResult:
    property_id: int
    stay_date: date
    dow: int
    otb: np.ndarray
    gross_cum: np.ndarray
    cancel_cum: np.ndarray
    adr_by_k: np.ndarray | None  # legacy occupancy-ladder rate; None on the elasticity path
    rooms_sold: int
    unconstrained_demand: int
    turned_away: int
    sold_out: bool
    was_censored: bool
    lam_true: float
    is_event: bool
    is_holiday: bool
    weights: np.ndarray  # w_group, w_leisure, w_lastmin
    event_mult: float
    mood: float
    gross_drawn: int
    shock_total: float
    """Realised total demand as a multiple of `lam_true` — the date-level pace shock, summarised."""
    shock_bands: tuple[float, ...]
    """Mean shock over DTA bands (0-7, 8-30, 31-90, 91+). The recoverable form of the field."""
    # --- elasticity path only ---
    pricing: StayDatePricing | None = None
    ledger: RevenueLedger | None = None
    nu_base: np.ndarray | None = None
    """Booking intensity before the price response. Identical across paired policy variants."""
    # --- two-class path only (GeneratorConstants.n_room_classes == 2) ---
    classes: tuple[ClassResult, ClassResult] | None = None
    """(low, high) per-class detail. Top-level `otb`, `gross_cum`, `cancel_cum`, `rooms_sold`,
    `turned_away`, and `was_censored` reflect the coupled per-DTA walk including upgrades."""
    upgrade: UpgradeResult | None = None
    """Summary of low -> high upgrades applied during the per-DTA walk. None when single-class or
    upgrades are disabled."""


def portfolio_streams(config: SimConfig) -> tuple[np.random.Generator, np.random.Generator, list]:
    """(id_rng, promo_rng, per-property rngs) — the one place the stream layout is defined."""
    #children = np.random.default_rng(config.seed).spawn(config.n_props + _N_SHARED_STREAMS)
    # SeedSequence.spawn rather than Generator.spawn (numpy >= 1.25 only): identical streams
    seeds = np.random.SeedSequence(config.seed).spawn(config.n_props + _N_SHARED_STREAMS)                                                                                                           
    children = [np.random.default_rng(s) for s in seeds]
    return children[_ID_STREAM], children[_PROMO_STREAM], list(children[_N_SHARED_STREAMS:])


def promo_calendar(config: SimConfig) -> dict[date, float]:
    """The planted flash-sale booking dates — ground truth for the diagonal checks.

    Built through this one function by both the generator and the writer, so the persisted
    calendar cannot drift from the one the bookings were drawn against. With
    `constants.fixed_calendar`, the window's booking dates cut from the fixed calendar.
    """
    c = config.constants
    _, promo_rng, _ = portfolio_streams(config)
    if c.fixed_calendar:
        return fixed_promos(promo_rng, config)
    return build_promo_calendar(
        promo_rng,
        config.start - timedelta(days=config.k_max),
        config.end,
        c.n_promos,
        c.promo_mult,
        c.promo_max_days,
    )


def simulate_portfolio(
    config: SimConfig,
    policy: PricePolicy | tuple[PricePolicy | None, PricePolicy | None] | None = None,
) -> Iterator[tuple[PropertyState, list[StayDateResult]]]:
    """`policy` is the exogenous price lever (elasticity path only); None is the ordinary policy.

    In two-class mode, `policy` may be a single `PricePolicy` (applied to both classes) or a
    `(policy_low, policy_high)` tuple.
    """
    c = config.constants
    enabled = c.elasticity_enabled
    if policy is not None and not enabled:
        raise ValueError("a price policy needs constants.elasticity_enabled=True")
    two_class = c.n_room_classes > 1
    if isinstance(policy, tuple):
        if not two_class:
            raise ValueError("a (policy_low, policy_high) tuple requires n_room_classes == 2")
        policy_low, policy_high = policy
    else:
        policy_low = policy_high = policy
    id_rng, _, prop_rngs = portfolio_streams(config)
    promo = promo_calendar(config)
    z_market = market_path(frame_config(config)) if enabled else None
    anchor = calendar_anchor(config)  # config.start unless constants.fixed_calendar

    property_ids = id_rng.permutation(np.arange(10000, 100000))[: config.n_props]
    archetypes = list(ARCHETYPES.keys())
    n_days = (config.end - config.start).days + 1
    k_grid = np.arange(config.k_max + 1)

    for i in range(config.n_props):
        archetype = archetypes[i % len(archetypes)]
        rng = prop_rngs[i]
        A = ARCHETYPES[archetype]
        capacity = int(rng.integers(A.cap[0], A.cap[1] + 1))
        property_id = int(property_ids[i])
        base_adr = float(rng.uniform(*A.adr))

        # --- two-class setup: capacity/ADR split and a dedicated high-class RNG. ---
        # Drawn *after* the single `rng.integers`/`rng.uniform` calls above, which are shared by
        # both paths and therefore consume identical randomness from `rng` either way — switching
        # `n_room_classes` never perturbs the single-class draws that precede it.
        cap_low = cap_high = adr_low = adr_high = None
        rng_high = None
        A_low = A_high = None
        if two_class:
            split_low, _ = c.class_capacity_split
            cap_low = max(1, min(capacity - 1, int(round(capacity * split_low))))
            cap_high = capacity - cap_low
            adr_low = base_adr * c.class_adr_mult[0]
            adr_high = base_adr * c.class_adr_mult[1]
            A_low = dc_replace(
                A, dow=c.class_dow_low or A.dow,
                base_demand=A.base_demand * c.class_base_demand_mult[0],
            )
            A_high = dc_replace(
                A, dow=c.class_dow_high or A.dow,
                base_demand=A.base_demand * c.class_base_demand_mult[1],
            )
            # Independent of `rng`/`config.n_props`: the high class never perturbs the low
            # class's (= the original single-class) random draws.
            rng_high = room_class_stream(config.seed, property_id, class_id=1)

        events, mood = events_and_mood(rng, A, config, property_id)  # property stream, in order
        prop = PropertyState(
            property_id=property_id,
            archetype=archetype,
            capacity=capacity,
            base_adr=base_adr,
            base_demand=A.base_demand,
            event_calendar=events,
            mood=mood,
            pricing=sample_property_pricing(config.seed, property_id, c) if enabled else None,
            capacity_low=cap_low, capacity_high=cap_high,
            base_adr_low=adr_low, base_adr_high=adr_high,
        )
        competitor = (
            competitor_paths(frame_config(config), property_id, z_market) if enabled else None
        )

        results = []
        for offset in range(n_days):
            d = config.start + timedelta(days=offset)
            event_mult = prop.event_calendar.get(d, 1.0)
            is_event = d in prop.event_calendar

            if not two_class:
                # --- unchanged single-class path: byte-identical to the original generator. ---
                s = DayStreams.keyed(config.seed, property_id, d) if enabled else DayStreams.legacy(rng)

                lam = demand_intensity(
                    A, capacity, d, anchor, prop.mood, event_mult, s.eps, c.noise_sigma
                )
                # expected *net* fullness — see GeneratorConstants.expected_wash
                occ_expected = float(
                    np.clip(lam * (1.0 - c.expected_wash) / capacity, 0.0, 1.3)
                )

                w = mixture_weights(d, occ_expected, is_event, respond=c.mixture_response)
                calendar = booking_calendar_factor(d, k_grid, promo, c.book_dow)
                shape = pace_shape(k_grid, w, occ_expected, c.kappa, calendar)
                shock = pace_shock(s.shock, k_grid, c.shock_sigma, c.shock_corr_len)
                nu_base = booking_intensity(lam, shape, shock)

                pricing = None
                nu = nu_base
                if enabled:
                    # the one demand insertion point; nothing below sees prices except the ledger
                    pricing = price_stay_date(
                        config=config, archetype_cfg=A, property_id=property_id, capacity=capacity,
                        base_adr=prop.base_adr, pricing=prop.pricing, d=d, is_event=is_event,
                        k_grid=k_grid, competitor=competitor, policy=policy,
                    )
                    nu = nu_base * pricing.multiplier

                gross = draw_increments(s.book, nu, c.increment_dispersion)
                cancel_origin, cancel_target = draw_cancellations(s.cancel, gross, float(w[0]), c)
                curve = apply_capacity(
                    gross, cancel_origin, cancel_target, capacity, s.capacity, c.capacity_enforced,
                    price_offer=pricing.price_offer if pricing is not None else None,
                    cancel_slots=c.one_class_cancel_slots,
                )

                results.append(StayDateResult(
                    property_id=prop.property_id, stay_date=d, dow=d.weekday(),
                    otb=curve.otb, gross_cum=curve.gross_cum, cancel_cum=curve.cancel_cum,
                    adr_by_k=None if enabled else adr_at_dta(prop.base_adr, capacity, curve.otb, c),
                    rooms_sold=curve.rooms_sold,
                    unconstrained_demand=curve.unconstrained_demand,
                    turned_away=curve.turned_away,
                    sold_out=curve.rooms_sold >= capacity,
                    was_censored=curve.was_censored,
                    lam_true=lam, is_event=is_event, is_holiday=is_holiday(d), weights=w,
                    event_mult=event_mult, mood=float(prop.mood[(d - anchor).days]),
                    gross_drawn=curve.gross_drawn,
                    shock_total=float(curve.gross_drawn / lam) if lam > 0 else 1.0,
                    shock_bands=shock_bands(shock, k_grid),
                    pricing=pricing,
                    ledger=revenue_ledger(curve, pricing.price_offer) if pricing is not None else None,
                    nu_base=nu_base if enabled else None,
                ))
                continue

            # --- two-class path: per-class demand/pace/pricing + bounded log-spread cross-price
            # elasticity + coupled per-DTA capacity & upgrade walk. ---
            if enabled:
                s_low = DayStreams.keyed_class(config.seed, property_id, d, class_id=0)
                s_high = DayStreams.keyed_class(config.seed, property_id, d, class_id=1)
            else:
                s_low = DayStreams.legacy(rng)
                s_high = DayStreams.legacy(rng_high)
            calendar = booking_calendar_factor(d, k_grid, promo, c.book_dow)

            lam_low = demand_intensity(
                A_low, cap_low, d, anchor, prop.mood, event_mult, s_low.eps, c.noise_sigma
            )
            lam_high = demand_intensity(
                A_high, cap_high, d, anchor, prop.mood, event_mult, s_high.eps, c.noise_sigma
            )
            occ_expected_low = float(np.clip(lam_low * (1.0 - c.expected_wash) / cap_low, 0.0, 1.3))
            occ_expected_high = float(np.clip(lam_high * (1.0 - c.expected_wash) / cap_high, 0.0, 1.3))

            w_low = mixture_weights(d, occ_expected_low, is_event, respond=c.mixture_response)
            w_high = mixture_weights(d, occ_expected_high, is_event, respond=c.mixture_response)
            shape_low = pace_shape(k_grid, w_low, occ_expected_low, c.kappa, calendar)
            shape_high = pace_shape(k_grid, w_high, occ_expected_high, c.kappa, calendar)
            shock_low = pace_shock(s_low.shock, k_grid, c.shock_sigma, c.shock_corr_len)
            shock_high = pace_shock(s_high.shock, k_grid, c.shock_sigma, c.shock_corr_len)
            nu_base_low = booking_intensity(lam_low, shape_low, shock_low)
            nu_base_high = booking_intensity(lam_high, shape_high, shock_high)

            pricing_low = pricing_high = None
            m_cross_low = m_cross_high = None
            nu_low = nu_base_low
            nu_high = nu_base_high
            if enabled:
                pricing_low = price_stay_date(
                    config=config, archetype_cfg=A_low, property_id=property_id, capacity=cap_low,
                    base_adr=adr_low, pricing=prop.pricing, d=d, is_event=is_event,
                    k_grid=k_grid, competitor=competitor, policy=policy_low,
                    elasticity_mult=c.class_elasticity_mult[0],
                )
                pricing_high = price_stay_date(
                    config=config, archetype_cfg=A_high, property_id=property_id, capacity=cap_high,
                    base_adr=adr_high, pricing=prop.pricing, d=d, is_event=is_event,
                    k_grid=k_grid, competitor=competitor, policy=policy_high,
                    elasticity_mult=c.class_elasticity_mult[1],
                )
                m_cross_low, m_cross_high = cross_class_response(
                    pricing_low.price_offer, pricing_high.price_offer,
                    pricing_low.own_anchor, pricing_high.own_anchor,
                    c.cross_elasticity_low_from_high, c.cross_elasticity_high_from_low,
                    c.cross_log_response_scale,
                )
                nu_low = nu_base_low * pricing_low.multiplier * m_cross_low
                nu_high = nu_base_high * pricing_high.multiplier * m_cross_high

            gross_low = draw_increments(s_low.book, nu_low, c.increment_dispersion)
            gross_high = draw_increments(s_high.book, nu_high, c.increment_dispersion)
            cancel_origin_low, cancel_target_low = draw_cancellations(
                s_low.cancel, gross_low, float(w_low[0]), c
            )
            cancel_origin_high, cancel_target_high = draw_cancellations(
                s_high.cancel, gross_high, float(w_high[0]), c
            )

            curve_low, curve_high, upgrade = apply_capacity_two_class(
                gross_low, cancel_origin_low, cancel_target_low, cap_low, s_low.capacity,
                gross_high, cancel_origin_high, cancel_target_high, cap_high, s_high.capacity,
                enforced=c.capacity_enforced,
                upgrade_enabled=c.upgrade_enabled,
                upgrade_intensity=c.upgrade_intensity,
                upgrade_at_low_price=c.upgrade_at_low_price,
                price_offer_low=pricing_low.price_offer if pricing_low is not None else None,
                price_offer_high=pricing_high.price_offer if pricing_high is not None else None,
                static_price_low=adr_low,
                static_price_high=adr_high,
            )

            ledger_low = (
                revenue_ledger(curve_low, pricing_low.price_offer)
                if pricing_low is not None
                else None
            )
            ledger_high = (
                revenue_ledger(curve_high, pricing_high.price_offer)
                if pricing_high is not None
                else None
            )

            low_result = ClassResult(
                room_class="low", capacity=cap_low, base_adr=adr_low,
                otb=curve_low.otb, gross_cum=curve_low.gross_cum, cancel_cum=curve_low.cancel_cum,
                rooms_sold=curve_low.rooms_sold,
                unconstrained_demand=curve_low.unconstrained_demand,
                turned_away=curve_low.turned_away,
                sold_out=curve_low.rooms_sold >= cap_low,
                was_censored=curve_low.was_censored,
                gross_drawn=curve_low.gross_drawn, lam_true=lam_low, weights=w_low,
                pricing=pricing_low, ledger=ledger_low,
                nu_base=nu_base_low, m_cross=m_cross_low,
                shock_bands=shock_bands(shock_low, k_grid), gross_by_dta=gross_low,
            )
            high_result = ClassResult(
                room_class="high", capacity=cap_high, base_adr=adr_high,
                otb=curve_high.otb, gross_cum=curve_high.gross_cum, cancel_cum=curve_high.cancel_cum,
                rooms_sold=curve_high.rooms_sold,
                unconstrained_demand=curve_high.unconstrained_demand,
                turned_away=curve_high.turned_away,
                sold_out=curve_high.rooms_sold >= cap_high,
                was_censored=curve_high.was_censored,
                gross_drawn=curve_high.gross_drawn, lam_true=lam_high, weights=w_high,
                pricing=pricing_high, ledger=ledger_high,
                nu_base=nu_base_high, m_cross=m_cross_high,
                shock_bands=shock_bands(shock_high, k_grid), gross_by_dta=gross_high,
            )

            lam_total = lam_low + lam_high
            gross_drawn_total = curve_low.gross_drawn + curve_high.gross_drawn
            otb_total = curve_low.otb + curve_high.otb
            turned_away_total = curve_low.turned_away + curve_high.turned_away

            if lam_total > 0.0:
                w_total = (lam_low * w_low + lam_high * w_high) / lam_total
                bands_low = shock_bands(shock_low, k_grid)
                bands_high = shock_bands(shock_high, k_grid)
                bands_total = tuple(
                    (lam_low * bl + lam_high * bh) / lam_total
                    for bl, bh in zip(bands_low, bands_high)
                )
            else:
                w_total = w_low
                bands_total = shock_bands(shock_low, k_grid)

            if enabled:
                adr_by_k = None
            else:
                adr_low_k = adr_at_dta(adr_low, cap_low, curve_low.otb, c)
                adr_high_k = adr_at_dta(adr_high, cap_high, curve_high.otb, c)
                fallback_adr = (cap_low * adr_low_k + cap_high * adr_high_k) / capacity
                adr_by_k = np.where(
                    otb_total > 0,
                    (curve_low.otb * adr_low_k + curve_high.otb * adr_high_k)
                    / np.maximum(otb_total, 1),
                    fallback_adr,
                )

            results.append(StayDateResult(
                property_id=prop.property_id, stay_date=d, dow=d.weekday(),
                otb=otb_total,
                gross_cum=curve_low.gross_cum + curve_high.gross_cum,
                cancel_cum=curve_low.cancel_cum + curve_high.cancel_cum,
                adr_by_k=adr_by_k,
                rooms_sold=curve_low.rooms_sold + curve_high.rooms_sold,
                unconstrained_demand=curve_low.unconstrained_demand + curve_high.unconstrained_demand,
                turned_away=turned_away_total,
                sold_out=low_result.sold_out and high_result.sold_out,
                was_censored=turned_away_total > 0,
                lam_true=lam_total, is_event=is_event, is_holiday=is_holiday(d),
                weights=w_total,
                event_mult=event_mult, mood=float(prop.mood[(d - anchor).days]),
                gross_drawn=gross_drawn_total,
                shock_total=float(gross_drawn_total / lam_total) if lam_total > 0 else 1.0,
                shock_bands=bands_total,
                pricing=None, ledger=None, nu_base=None,
                classes=(low_result, high_result), upgrade=upgrade,
            ))

        yield prop, results
