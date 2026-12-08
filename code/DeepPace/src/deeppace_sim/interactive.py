"""Interactive single- and two-room-class DeepPace simulation, independent of Gymnasium."""
from dataclasses import dataclass, replace
from datetime import date, timedelta
import math

import numpy as np

from .calendars import build_event_calendar
from .config import ARCHETYPES, GeneratorConstants, SimConfig
from .curve import draw_increments
from .demand import demand_intensity, mood_path
from .generate import portfolio_streams, promo_calendar
from .pace import booking_calendar_factor, booking_intensity, mixture_weights, pace_shape, pace_shock
from .price import (
    competitor_paths,
    cross_class_response,
    market_path,
    own_response,
    price_stay_date,
    sample_property_pricing,
)
from .streams import DayStreams, keyed_stream


@dataclass(frozen=True)
class BookingStep:
    dta: int
    price: float
    demand: int
    accepted: int
    cancelled: int
    rejected: int
    on_books: int
    booked_revenue: float
    cancelled_revenue: float
    net_revenue: float

    @property
    def revenue(self):
        return self.booked_revenue - self.cancelled_revenue


@dataclass(frozen=True)
class TwoClassBookingStep:
    dta: int
    price_low: float
    price_high: float
    demand_low: int
    demand_high: int
    accepted_low: int
    accepted_high: int
    upgraded: int
    cancelled_low: int
    cancelled_high: int
    rejected_low: int
    rejected_high: int
    on_books_low: int
    on_books_high: int
    booked_revenue_low: float
    booked_revenue_high: float
    upgrade_revenue: float
    cancelled_revenue_low: float
    cancelled_revenue_high: float
    net_revenue_low: float
    net_revenue_high: float
    net_revenue: float
    m_cross_low: float
    m_cross_high: float

    @property
    def booked_revenue(self) -> float:
        return self.booked_revenue_low + self.booked_revenue_high + self.upgrade_revenue

    @property
    def cancelled_revenue(self) -> float:
        return self.cancelled_revenue_low + self.cancelled_revenue_high

    @property
    def revenue(self) -> float:
        return self.booked_revenue - self.cancelled_revenue

    @property
    def on_books(self) -> int:
        return self.on_books_low + self.on_books_high


class BookingEpisode:
    """One stay date; offers and bookings are made from far DTA through zero.

    Hidden demand arrays and future cancellations are never observations.
    Uses separate per-DTA random streams for fair paired policy comparisons.
    Supports both `n_room_classes == 1` (original single-class path, unchanged)
    and `n_room_classes == 2` (per-class own elasticity + bounded log-spread
    cross-price elasticity + per-DTA low -> high upgrades).
    """
    def __init__(self, config: SimConfig, property_index: int, stay_date: date):
        if not config.constants.elasticity_enabled:
            raise ValueError("Interactive pricing requires elasticity_enabled=True")
        if config.k_max < 1 or not config.start <= stay_date <= config.end:
            raise ValueError("Invalid booking horizon or stay date")
        if not 0 <= property_index < config.n_props:
            raise ValueError("Invalid property index")
        self.config = config
        self.c = c = config.constants
        self.two_class = c.n_room_classes > 1
        self.stay_date = stay_date
        self.archetype = list(ARCHETYPES)[property_index % len(ARCHETYPES)]
        A = ARCHETYPES[self.archetype]
        id_rng, _, prop_rngs = portfolio_streams(config)
        self.property_id = int(id_rng.permutation(np.arange(10000, 100000))[property_index])
        rng = prop_rngs[property_index]
        self.capacity = int(rng.integers(A.cap[0], A.cap[1] + 1))
        self.base_adr = float(rng.uniform(*A.adr))
        events = build_event_calendar(rng, A, config.start, config.end)
        self.is_event = stay_date in events
        n_days = (config.end - config.start).days + 1
        mood = mood_path(rng, n_days, c.mood_phi, c.mood_sigma, c.mood_burn_in)
        k = np.arange(config.k_max + 1)
        calendar = booking_calendar_factor(stay_date, k, promo_calendar(config), c.book_dow)
        prop_pricing = sample_property_pricing(config.seed, self.property_id, c)
        competitor = competitor_paths(config, self.property_id, market_path(config))
        event_mult = events.get(stay_date, 1.0)

        if not self.two_class:
            streams = DayStreams.keyed(config.seed, self.property_id, stay_date)
            lam = demand_intensity(A, self.capacity, stay_date, config.start, mood,
                                   event_mult, streams.eps, c.noise_sigma)
            occ = float(np.clip(lam * (1 - c.expected_wash) / self.capacity, 0, 1.3))
            weights = mixture_weights(stay_date, occ, self.is_event, respond=c.mixture_response)
            shape = pace_shape(k, weights, occ, c.kappa, calendar)
            shock = pace_shock(streams.shock, k, c.shock_sigma, c.shock_corr_len)
            self._nu_base = booking_intensity(lam, shape, shock)
            self._w_group = float(weights[0])
            self._pricing = price_stay_date(
                config=config, archetype_cfg=A, property_id=self.property_id,
                capacity=self.capacity, base_adr=self.base_adr,
                pricing=prop_pricing, d=stay_date, is_event=self.is_event,
                k_grid=k, competitor=competitor, policy=None,
            )
            self.dta = config.k_max
            self.on_books = 0
            self.net_revenue = 0.0
            self._pending_count = np.zeros(len(k), dtype=np.int64)
            self._pending_revenue = np.zeros(len(k))
            self.history = []
            return

        # --- two-class setup ---
        split_low, _ = c.class_capacity_split
        self.capacity_low = max(1, min(self.capacity - 1, int(round(self.capacity * split_low))))
        self.capacity_high = self.capacity - self.capacity_low
        self.base_adr_low = self.base_adr * c.class_adr_mult[0]
        self.base_adr_high = self.base_adr * c.class_adr_mult[1]
        A_low = replace(
            A, dow=c.class_dow_low or A.dow,
            base_demand=A.base_demand * c.class_base_demand_mult[0],
        )
        A_high = replace(
            A, dow=c.class_dow_high or A.dow,
            base_demand=A.base_demand * c.class_base_demand_mult[1],
        )

        s_low = DayStreams.keyed_class(config.seed, self.property_id, stay_date, class_id=0)
        s_high = DayStreams.keyed_class(config.seed, self.property_id, stay_date, class_id=1)

        lam_low = demand_intensity(
            A_low, self.capacity_low, stay_date, config.start, mood, event_mult, s_low.eps, c.noise_sigma
        )
        lam_high = demand_intensity(
            A_high, self.capacity_high, stay_date, config.start, mood, event_mult, s_high.eps, c.noise_sigma
        )
        occ_low = float(np.clip(lam_low * (1.0 - c.expected_wash) / self.capacity_low, 0.0, 1.3))
        occ_high = float(np.clip(lam_high * (1.0 - c.expected_wash) / self.capacity_high, 0.0, 1.3))
        w_low = mixture_weights(stay_date, occ_low, self.is_event, respond=c.mixture_response)
        w_high = mixture_weights(stay_date, occ_high, self.is_event, respond=c.mixture_response)
        shape_low = pace_shape(k, w_low, occ_low, c.kappa, calendar)
        shape_high = pace_shape(k, w_high, occ_high, c.kappa, calendar)
        shock_low = pace_shock(s_low.shock, k, c.shock_sigma, c.shock_corr_len)
        shock_high = pace_shock(s_high.shock, k, c.shock_sigma, c.shock_corr_len)

        self._nu_base_low = booking_intensity(lam_low, shape_low, shock_low)
        self._nu_base_high = booking_intensity(lam_high, shape_high, shock_high)
        self._w_group_low = float(w_low[0])
        self._w_group_high = float(w_high[0])

        self._pricing_low = price_stay_date(
            config=config, archetype_cfg=A_low, property_id=self.property_id,
            capacity=self.capacity_low, base_adr=self.base_adr_low,
            pricing=prop_pricing, d=stay_date, is_event=self.is_event,
            k_grid=k, competitor=competitor, policy=None,
            elasticity_mult=c.class_elasticity_mult[0],
        )
        self._pricing_high = price_stay_date(
            config=config, archetype_cfg=A_high, property_id=self.property_id,
            capacity=self.capacity_high, base_adr=self.base_adr_high,
            pricing=prop_pricing, d=stay_date, is_event=self.is_event,
            k_grid=k, competitor=competitor, policy=None,
            elasticity_mult=c.class_elasticity_mult[1],
        )

        self.dta = config.k_max
        self.on_books_low = 0
        self.on_books_high = 0
        self.on_books = 0
        self.net_revenue_low = 0.0
        self.net_revenue_high = 0.0
        self.net_revenue = 0.0
        self._pending_count_low = np.zeros(len(k), dtype=np.int64)
        self._pending_revenue_low = np.zeros(len(k))
        self._pending_count_high = np.zeros(len(k), dtype=np.int64)
        self._pending_revenue_high = np.zeros(len(k))
        self.history = []

    @property
    def done(self):
        return self.dta < 0

    @property
    def anchor(self):
        return float(self._pricing.own_anchor[max(0, self.dta)])

    @property
    def competitor_price(self):
        return float(self._pricing.comp_price[max(0, self.dta)])

    @property
    def anchor_low(self) -> float:
        return float(self._pricing_low.own_anchor[max(0, self.dta)])

    @property
    def anchor_high(self) -> float:
        return float(self._pricing_high.own_anchor[max(0, self.dta)])

    @property
    def competitor_price_low(self) -> float:
        return float(self._pricing_low.comp_price[max(0, self.dta)])

    @property
    def competitor_price_high(self) -> float:
        return float(self._pricing_high.comp_price[max(0, self.dta)])

    def _schedule_cancellations(
        self,
        cancel_rng: np.random.Generator,
        k: int,
        count_booked: int,
        w_group: float,
        booked_price: float,
        pending_count: np.ndarray,
        pending_revenue: np.ndarray,
    ) -> None:
        if count_booked <= 0:
            return
        c = self.c
        prob = min(
            (c.cancel_base + c.cancel_amp * (1.0 - np.exp(-k / c.cancel_tau)))
            * (1.0 + c.cancel_group_extra * w_group),
            c.cancel_cap,
        )
        n_can = cancel_rng.binomial(count_booked, prob)
        if n_can > 0:
            targets = np.floor(k * cancel_rng.beta(*c.cancel_timing_beta, size=n_can)).astype(int)
            np.add.at(pending_count, targets, 1)
            np.add.at(pending_revenue, targets, booked_price)

    def step(
        self,
        price: float | tuple[float, float],
        price_high: float | None = None,
        upgrade_intensity: float | None = None,
    ) -> BookingStep | TwoClassBookingStep:
        if self.done:
            raise RuntimeError("Episode complete; reset before stepping")
        if not self.two_class:
            if price_high is not None or isinstance(price, (tuple, list, np.ndarray)):
                raise ValueError("Single-class episode expects a single scalar price")
            if not np.isfinite(price) or price <= 0:
                raise ValueError("Price must be finite and positive")
            k = self.dta
            c = self.c
            p = self._pricing
            own = own_response(price, p.own_anchor[k], p.threshold[k], c.purchase_shape)
            intensity = self._nu_base[k] * own * p.m_comp[k]
            ids = (self.property_id, self.stay_date.toordinal(), k)
            book_rng = keyed_stream(self.config.seed, "book", *ids)
            demand = int(draw_increments(book_rng, np.array([intensity]), c.increment_dispersion)[0])
            accepted = min(demand, self.capacity - self.on_books) if c.capacity_enforced else demand
            # Only accepted rooms can cancel. Same probability and timing law as curve.py.
            cancel_rng = keyed_stream(self.config.seed, "cancel", *ids)
            prob = min((c.cancel_base + c.cancel_amp * (1 - np.exp(-k / c.cancel_tau))) *
                       (1 + c.cancel_group_extra * self._w_group), c.cancel_cap)
            count = cancel_rng.binomial(accepted, prob)
            targets = np.floor(k * cancel_rng.beta(*c.cancel_timing_beta, size=count)).astype(int)
            np.add.at(self._pending_count, targets, 1)
            np.add.at(self._pending_revenue, targets, price)
            # Preserve batch simulator's chronological convention: accept, then cancel.
            cancelled = int(self._pending_count[k])
            cancelled_revenue = float(self._pending_revenue[k])
            self.on_books += accepted - cancelled
            booked_revenue = accepted * price
            self.net_revenue += booked_revenue - cancelled_revenue
            result = BookingStep(k, price, demand, accepted, cancelled, demand - accepted,
                                 self.on_books, booked_revenue, cancelled_revenue, self.net_revenue)
            self.history.append(result)
            self.dta -= 1
            return result

        # --- two-class step ---
        if price_high is None:
            if isinstance(price, (tuple, list, np.ndarray)) and len(price) == 2:
                price_low, price_high = float(price[0]), float(price[1])
            else:
                raise ValueError("Two-class episode expects (price_low, price_high)")
        else:
            price_low = float(price)
            price_high = float(price_high)
        if not (np.isfinite(price_low) and price_low > 0 and np.isfinite(price_high) and price_high > 0):
            raise ValueError("Prices must be finite and positive")

        c = self.c
        u_int = c.upgrade_intensity if upgrade_intensity is None else float(upgrade_intensity)
        if not (np.isfinite(u_int) and 0.0 <= u_int <= 1.0):
            raise ValueError("upgrade_intensity must be in [0, 1]")

        k = self.dta
        p_lo = self._pricing_low
        p_hi = self._pricing_high

        own_lo = float(own_response(price_low, p_lo.own_anchor[k], p_lo.threshold[k], c.purchase_shape))
        own_hi = float(own_response(price_high, p_hi.own_anchor[k], p_hi.threshold[k], c.purchase_shape))
        m_cross_lo, m_cross_hi = cross_class_response(
            price_low, price_high,
            float(p_lo.own_anchor[k]), float(p_hi.own_anchor[k]),
            c.cross_elasticity_low_from_high, c.cross_elasticity_high_from_low,
            c.cross_log_response_scale,
        )
        m_cross_lo = float(m_cross_lo)
        m_cross_hi = float(m_cross_hi)

        intensity_lo = self._nu_base_low[k] * own_lo * float(p_lo.m_comp[k]) * m_cross_lo
        intensity_hi = self._nu_base_high[k] * own_hi * float(p_hi.m_comp[k]) * m_cross_hi

        ids_lo = (self.property_id, self.stay_date.toordinal(), k)
        ids_hi = (self.property_id, self.stay_date.toordinal(), k, 1)
        demand_lo = int(
            draw_increments(keyed_stream(self.config.seed, "book", *ids_lo),
                            np.array([intensity_lo]), c.increment_dispersion)[0]
        )
        demand_hi = int(
            draw_increments(keyed_stream(self.config.seed, "book", *ids_hi),
                            np.array([intensity_hi]), c.increment_dispersion)[0]
        )

        if c.capacity_enforced:
            accepted_lo = min(demand_lo, max(self.capacity_low - self.on_books_low, 0))
            accepted_hi = min(demand_hi, max(self.capacity_high - self.on_books_high, 0))
        else:
            accepted_lo = demand_lo
            accepted_hi = demand_hi

        raw_rejected_lo = demand_lo - accepted_lo
        rejected_hi = demand_hi - accepted_hi

        upgraded = 0
        if c.capacity_enforced and c.upgrade_enabled and raw_rejected_lo > 0 and u_int > 0.0:
            avail_hi = max(self.capacity_high - self.on_books_high - accepted_hi, 0)
            upgraded = min(int(math.floor(raw_rejected_lo * u_int)), avail_hi)
        rejected_lo = raw_rejected_lo - upgraded

        credit_price = price_low if c.upgrade_at_low_price else price_high
        cancel_rng_lo = keyed_stream(self.config.seed, "cancel", *ids_lo)
        cancel_rng_hi = keyed_stream(self.config.seed, "cancel", *ids_hi)
        self._schedule_cancellations(
            cancel_rng_lo, k, accepted_lo, self._w_group_low, price_low,
            self._pending_count_low, self._pending_revenue_low,
        )
        self._schedule_cancellations(
            cancel_rng_lo, k, upgraded, self._w_group_low, credit_price,
            self._pending_count_high, self._pending_revenue_high,
        )
        self._schedule_cancellations(
            cancel_rng_hi, k, accepted_hi, self._w_group_high, price_high,
            self._pending_count_high, self._pending_revenue_high,
        )

        cancelled_lo = int(self._pending_count_low[k])
        cancelled_hi = int(self._pending_count_high[k])
        cancelled_rev_lo = float(self._pending_revenue_low[k])
        cancelled_rev_hi = float(self._pending_revenue_high[k])

        self.on_books_low += accepted_lo - cancelled_lo
        self.on_books_high += accepted_hi + upgraded - cancelled_hi
        self.on_books = self.on_books_low + self.on_books_high

        booked_rev_lo = accepted_lo * price_low
        booked_rev_hi = accepted_hi * price_high
        upgrade_rev = upgraded * credit_price

        self.net_revenue_low += booked_rev_lo - cancelled_rev_lo
        self.net_revenue_high += booked_rev_hi + upgrade_rev - cancelled_rev_hi
        self.net_revenue = self.net_revenue_low + self.net_revenue_high

        result = TwoClassBookingStep(
            dta=k,
            price_low=price_low,
            price_high=price_high,
            demand_low=demand_lo,
            demand_high=demand_hi,
            accepted_low=accepted_lo,
            accepted_high=accepted_hi,
            upgraded=upgraded,
            cancelled_low=cancelled_lo,
            cancelled_high=cancelled_hi,
            rejected_low=rejected_lo,
            rejected_high=rejected_hi,
            on_books_low=self.on_books_low,
            on_books_high=self.on_books_high,
            booked_revenue_low=booked_rev_lo,
            booked_revenue_high=booked_rev_hi,
            upgrade_revenue=upgrade_rev,
            cancelled_revenue_low=cancelled_rev_lo,
            cancelled_revenue_high=cancelled_rev_hi,
            net_revenue_low=self.net_revenue_low,
            net_revenue_high=self.net_revenue_high,
            net_revenue=self.net_revenue,
            m_cross_low=m_cross_lo,
            m_cross_high=m_cross_hi,
        )
        self.history.append(result)
        self.dta -= 1
        return result


def default_config(**kwargs):
    return replace(SimConfig(constants=GeneratorConstants(elasticity_enabled=True), n_props=5), **kwargs)
