"""From booking intensity to the observed on-books curve: increments, cancellations, capacity.

Spec: docs/simulation-spec.md.

This is where the top-down generator stops being a formula and starts being a process. Three
steps, in order, and the order is the point:

1. **Increments.** Draw integer rooms booked at each DTA around the intensity, with `var/mean =
   increment_dispersion`. This is the irreducible noise — the part no model can recover — and it
   stands in for batch arrivals without simulating batches.
2. **Cancellations.** Each booking increment spawns cancellations at a rate that rises with its
   own lead time, landing later (closer to arrival) than the booking. Long-lead bookings wash
   hardest; group-heavy dates wash harder still.
3. **Capacity.** Walk the DTA axis from the far end inwards, accepting what fits. **Not** a clip
   on the final total.

## Why capacity is still walked

The v1 generator earned three things from enforcing capacity in time order, and none of them
survives clipping a finished curve: sell-out dates plateau early rather than climbing to the wall,
the observed final is genuinely right-censored, and `turned_away` is real rather than inferred.
Dropping reservation-level simulation does not require dropping the walk — it only changes what
the walk consumes, from individual bookings to per-DTA increments.

It also preserves the subtlety that a rejected booking is **never retried**. When capacity binds
at DTA k, the rooms turned away are gone; a cancellation at DTA k-20 frees space that nothing
reclaims. So a date can turn demand away and still finish below capacity — on the v1 dataset that
was 78% of all censored dates. `sold_out` is therefore not the censoring indicator, and
`was_censored = turned_away > 0` is what a censored likelihood must key on.

Public surface:
    draw_increments(rng, intensity, dispersion) -> np.ndarray
    draw_cancellations(rng, gross, w_group, constants) -> tuple[np.ndarray, np.ndarray]
    apply_capacity(gross, cancel_origin, cancel_target, capacity, rng, enforced, price_offer,
                   cancel_slots)
        -> CurveResult
    apply_capacity_two_class(...) -> (CurveResult, CurveResult, UpgradeResult | None)
        coupled per-DTA capacity walk for two room classes, with low -> high upgrades
    revenue_ledger(curve, price_offer) -> RevenueLedger
    adr_at_dta(...) — legacy disabled path only: an occupancy transform, not a booked price
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from deeppace_sim.config import GeneratorConstants


@dataclass(frozen=True)
class CurveResult:
    """One stay date's realised curve. Arrays are indexed by DTA, 0..k_max."""

    otb: np.ndarray  # net rooms on the books
    gross_cum: np.ndarray  # cumulative accepted bookings
    cancel_cum: np.ndarray  # cumulative realised cancellations
    rooms_sold: int
    unconstrained_demand: int  # net of cancellation, ignoring capacity
    turned_away: int
    gross_drawn: int  # rooms demanded before capacity, before cancellation
    # --- transaction accounting, populated only when `apply_capacity` is given prices ---
    accepted_by_origin: np.ndarray | None = None  # rooms admitted at each DTA
    valid_cancel_count_by_event: np.ndarray | None = None  # cancellations of accepted rooms, by DTA
    valid_cancel_revenue_by_event: np.ndarray | None = None  # their *original* booked price, summed
    accepted_revenue_by_origin: np.ndarray | None = None  # optional override when rooms at same DTA carry mixed prices (e.g. upgrades)

    @property
    def was_censored(self) -> bool:
        """Capacity actually bound. Not the same as `sold_out` — see the module docstring."""
        return self.turned_away > 0


@dataclass(frozen=True)
class RevenueLedger:
    """Net room revenue on the books, and the ADR it implies, by DTA (post-event snapshots).

    A cancellation removes the price its booking was *made* at, on the DTA it *happens*; a future
    cancellation never touches an earlier snapshot.
    """

    gross_booked_revenue_cum: np.ndarray  # accepted bookings x their offer price, before wash
    valid_cancelled_revenue_cum: np.ndarray
    net_room_revenue: np.ndarray
    booked_adr: np.ndarray  # NaN where on-books is zero

    @property
    def final_net_room_revenue(self) -> float:
        return float(self.net_room_revenue[0])

    @property
    def realized_adr(self) -> float:
        """Terminal booked ADR — stay-date ground truth, never an on-books feature."""
        return float(self.booked_adr[0])


def revenue_ledger(curve: CurveResult, price_offer: np.ndarray) -> RevenueLedger:
    if curve.accepted_by_origin is None or curve.valid_cancel_revenue_by_event is None:
        raise ValueError("curve has no transaction accounting: pass price_offer to apply_capacity")
    gross_origin = (
        curve.accepted_revenue_by_origin
        if curve.accepted_revenue_by_origin is not None
        else curve.accepted_by_origin * price_offer
    )
    gross = np.cumsum(gross_origin[::-1])[::-1]
    cancelled = np.cumsum(curve.valid_cancel_revenue_by_event[::-1])[::-1]
    net = gross - cancelled
    booked_adr = np.divide(
        net, curve.otb, out=np.full(len(net), np.nan), where=curve.otb > 0
    )
    return RevenueLedger(
        gross_booked_revenue_cum=gross,
        valid_cancelled_revenue_cum=cancelled,
        net_room_revenue=net,
        booked_adr=booked_adr,
    )


def draw_increments(
    rng: np.random.Generator, intensity: np.ndarray, dispersion: float
) -> np.ndarray:
    """Integer rooms booked at each DTA, with `var/mean = dispersion` around `intensity`.

    `dispersion = 1` is Poisson counting. Above that, a negative binomial: for mean `m` and
    variance ratio `phi`, `p = 1/phi` and `n = m/(phi-1)` give exactly that mean and ratio. The
    excess over Poisson is what a lumpy arrival — a group block landing on one day — would have
    produced, without the machinery of drawing party sizes.
    """
    mean = np.clip(intensity, 0.0, None)
    if dispersion <= 1.0:
        return rng.poisson(mean).astype(np.int64)

    p = 1.0 / dispersion
    n = mean / (dispersion - 1.0)
    out = np.zeros(len(mean), dtype=np.int64)
    live = n > 0
    if live.any():
        out[live] = rng.negative_binomial(n[live], p)
    return out


def draw_cancellations(
    rng: np.random.Generator,
    gross: np.ndarray,
    w_group: float,
    constants: GeneratorConstants,
) -> tuple[np.ndarray, np.ndarray]:
    """Which bookings cancel, and when.

    Returns two parallel arrays: the DTA each cancelled room was *booked* at, and the DTA it
    cancels at. Keeping the origin is what lets `apply_capacity` drop the cancellations belonging
    to bookings it rejected — a booking that never happened cannot wash.

    Wash probability rises with the booking's own lead time and with how group-heavy the date is;
    timing is a Beta fraction of the lead time, skewed towards cancelling late.
    """
    c = constants
    k_grid = np.arange(len(gross))
    p_can = c.cancel_base + c.cancel_amp * (1.0 - np.exp(-k_grid / c.cancel_tau))
    p_can = np.minimum(p_can * (1.0 + c.cancel_group_extra * w_group), c.cancel_cap)

    n_can = rng.binomial(gross, p_can)
    total = int(n_can.sum())
    if total == 0:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty

    origin = np.repeat(k_grid, n_can)
    frac = rng.beta(*c.cancel_timing_beta, size=total)
    target = np.floor(origin * frac).astype(np.int64)
    return origin, target


def apply_capacity(
    gross: np.ndarray,
    cancel_origin: np.ndarray,
    cancel_target: np.ndarray,
    capacity: int,
    rng: np.random.Generator,
    enforced: bool = True,
    price_offer: np.ndarray | None = None,
    cancel_slots: bool = False,
) -> CurveResult:
    """Walk DTA from the far end inwards, accepting bookings while they fit.

    The unconstrained path is computed first and the walk is skipped when it never reaches the
    wall, which is the common case and keeps generation fast. When it does bind, rooms are turned
    away and the cancellations belonging to the rejected share are dropped with them.

    With `price_offer`, the result also carries the transaction accounting `revenue_ledger` needs.
    That is pure bookkeeping on the same walk: no extra draws, no change to what is accepted.

    `cancel_slots`: see `GeneratorConstants.one_class_cancel_slots`.
    """
    k_max = len(gross) - 1
    cancel_all = np.bincount(cancel_target, minlength=k_max + 1)[: k_max + 1]
    net = gross - cancel_all
    # on-books at DTA k is everything that happened at DTA >= k
    unconstrained_path = np.cumsum(net[::-1])[::-1]
    unconstrained_final = int(gross.sum() - len(cancel_target))

    if not enforced or unconstrained_path.max(initial=0) <= capacity:
        accounting = {}
        if price_offer is not None:
            accounting = dict(
                accepted_by_origin=gross.copy(),
                valid_cancel_count_by_event=cancel_all,
                valid_cancel_revenue_by_event=np.bincount(
                    cancel_target, weights=price_offer[cancel_origin], minlength=k_max + 1
                )[: k_max + 1],
            )
        return CurveResult(
            otb=unconstrained_path,
            gross_cum=np.cumsum(gross[::-1])[::-1],
            cancel_cum=np.cumsum(cancel_all[::-1])[::-1],
            rooms_sold=int(unconstrained_path[0]),
            unconstrained_demand=unconstrained_final,
            turned_away=0,
            gross_drawn=int(gross.sum()),
            **accounting,
        )

    by_origin = [np.zeros(0, dtype=np.int64)] * (k_max + 1)
    if len(cancel_origin):
        order = np.argsort(cancel_origin, kind="stable")
        origins_sorted = cancel_origin[order]
        targets_sorted = cancel_target[order]
        bounds = np.searchsorted(origins_sorted, np.arange(k_max + 2))
        for k in range(k_max + 1):
            by_origin[k] = targets_sorted[bounds[k]:bounds[k + 1]]

    accepted = np.zeros(k_max + 1, dtype=np.int64)
    cancelled = np.zeros(k_max + 1, dtype=np.int64)
    pending = np.zeros(k_max + 1, dtype=np.int64)
    pending_revenue = np.zeros(k_max + 1) if price_offer is not None else None
    on_books = 0
    turned_away = 0

    for k in range(k_max, -1, -1):
        want = int(gross[k])
        if want:
            take = min(want, capacity - on_books)
            accepted[k] = take
            turned_away += want - take
            on_books += take
            targets = by_origin[k]
            if len(targets):
                # a rejected booking never happened, so it cannot wash: keep its cancellations
                # with the same probability that its booking was accepted
                if take == want:
                    keep = targets
                elif cancel_slots:
                    # same slot rule as apply_capacity_two_class
                    keep = targets[rng.choice(want, size=len(targets), replace=False) < take]
                else:
                    keep = targets[rng.random(len(targets)) < take / want]
                if len(keep):
                    np.add.at(pending, keep, 1)
                    if pending_revenue is not None:
                        # the room leaves at its event DTA carrying the price it was booked at
                        np.add.at(pending_revenue, keep, price_offer[k])
        if pending[k]:
            cancelled[k] = pending[k]
            on_books -= int(pending[k])

    accounting = {}
    if pending_revenue is not None:
        accounting = dict(
            accepted_by_origin=accepted,
            valid_cancel_count_by_event=cancelled,
            valid_cancel_revenue_by_event=pending_revenue,
        )
    return CurveResult(
        otb=np.cumsum((accepted - cancelled)[::-1])[::-1],
        gross_cum=np.cumsum(accepted[::-1])[::-1],
        cancel_cum=np.cumsum(cancelled[::-1])[::-1],
        rooms_sold=int((accepted - cancelled).sum()),
        unconstrained_demand=unconstrained_final,
        turned_away=int(turned_away),
        gross_drawn=int(gross.sum()),
        **accounting,
    )


def adr_at_dta(
    base_adr: float,
    capacity: int,
    otb: np.ndarray,
    constants: GeneratorConstants,
) -> np.ndarray:
    """Rate from realised on-books: a BAR ladder plus a close-in premium.

    Causally *downstream* of demand, deliberately. A naive regression learns "high rate implies
    high demand"; the dataset is built to punish exactly that. Elasticity is zero, so this tests
    endogeneity resistance, not pricing.

    Written only by the disabled (legacy) path. It is an occupancy transform, not a price anyone
    paid: elasticity-enabled datasets carry `price_offer` and transaction-based `booked_adr`.
    """
    c = constants
    k = np.arange(len(otb))
    ladder = c.adr_ladder_base + c.adr_ladder_amp * (otb / capacity) ** c.adr_ladder_exp
    close_in = 1.0 + c.adr_closein_amp * np.exp(-k / c.adr_closein_tau)
    return base_adr * ladder * close_in


@dataclass(frozen=True)
class UpgradeResult:
    """Summary of low -> high room-class upgrades applied during a coupled per-DTA capacity walk.

    Populated by `apply_capacity_two_class`, which upgrades rejected low-class demand into unsold
    high-class capacity *at the DTA it is rejected*, so upgraded rooms participate in high's own
    OTB curve and can cancel like any other high-class booking.
    """

    upgraded_rooms: int
    """Total room-nights moved from low's turned_away into high's rooms_sold, summed over DTA."""
    upgrade_revenue: float
    """upgraded_rooms * the price they are credited at (low price, unless configured otherwise)."""
    high_rooms_sold: int
    by_dta: np.ndarray | None = None
    revenue_by_dta: np.ndarray | None = None
    cancelled_by_dta: np.ndarray | None = None
    cancelled_revenue_by_dta: np.ndarray | None = None
    """high.rooms_sold including upgrades, capped at high capacity."""


def _group_cancellations_by_origin(
    cancel_origin: np.ndarray, cancel_target: np.ndarray, k_max: int
) -> list[np.ndarray]:
    by_origin = [np.zeros(0, dtype=np.int64)] * (k_max + 1)
    if len(cancel_origin):
        order = np.argsort(cancel_origin, kind="stable")
        origins_sorted = cancel_origin[order]
        targets_sorted = cancel_target[order]
        bounds = np.searchsorted(origins_sorted, np.arange(k_max + 2))
        for k in range(k_max + 1):
            by_origin[k] = targets_sorted[bounds[k] : bounds[k + 1]]
    return by_origin


def apply_capacity_two_class(
    gross_low: np.ndarray,
    cancel_origin_low: np.ndarray,
    cancel_target_low: np.ndarray,
    capacity_low: int,
    rng_low: np.random.Generator,
    gross_high: np.ndarray,
    cancel_origin_high: np.ndarray,
    cancel_target_high: np.ndarray,
    capacity_high: int,
    rng_high: np.random.Generator,
    enforced: bool = True,
    upgrade_enabled: bool = True,
    upgrade_intensity: float = 0.5,
    upgrade_at_low_price: bool = True,
    price_offer_low: np.ndarray | None = None,
    price_offer_high: np.ndarray | None = None,
    static_price_low: float = 0.0,
    static_price_high: float = 0.0,
) -> tuple[CurveResult, CurveResult, UpgradeResult | None]:
    """Coupled per-DTA capacity walk for two room classes with per-DTA low -> high upgrades.

    Walking both classes together keeps every accounting identity exact:
      - Upgraded rooms enter `high`'s OTB at the DTA `k` they are booked and can cancel along
        with regular bookings, so `otb_low[0] + otb_high[0] == rooms_sold` always holds.
      - `curve_low.turned_away` is the *net* rejected low demand (after upgrades), so
        `was_censored == (turned_away > 0)` always holds.
      - When `price_offer_low`/`price_offer_high` are provided, `curve_high.accepted_revenue_by_origin`
        and `valid_cancel_revenue_by_event` credit/refund upgraded rooms at their credit price.
    """
    k_max = len(gross_low) - 1
    unconstrained_low = int(gross_low.sum() - len(cancel_target_low))
    unconstrained_high = int(gross_high.sum() - len(cancel_target_high))

    if not enforced:
        curve_low = apply_capacity(
            gross_low, cancel_origin_low, cancel_target_low, capacity_low, rng_low,
            enforced=False, price_offer=price_offer_low,
        )
        curve_high = apply_capacity(
            gross_high, cancel_origin_high, cancel_target_high, capacity_high, rng_high,
            enforced=False, price_offer=price_offer_high,
        )
        upgrade = (
            UpgradeResult(upgraded_rooms=0, upgrade_revenue=0.0, high_rooms_sold=curve_high.rooms_sold)
            if upgrade_enabled
            else None
        )
        return curve_low, curve_high, upgrade

    by_origin_low = _group_cancellations_by_origin(cancel_origin_low, cancel_target_low, k_max)
    by_origin_high = _group_cancellations_by_origin(cancel_origin_high, cancel_target_high, k_max)

    has_prices = price_offer_low is not None and price_offer_high is not None
    acc_low = np.zeros(k_max + 1, dtype=np.int64)
    can_low = np.zeros(k_max + 1, dtype=np.int64)
    pend_low = np.zeros(k_max + 1, dtype=np.int64)
    pend_rev_low = np.zeros(k_max + 1) if has_prices else None

    acc_high = np.zeros(k_max + 1, dtype=np.int64)
    can_high = np.zeros(k_max + 1, dtype=np.int64)
    pend_high = np.zeros(k_max + 1, dtype=np.int64)
    acc_rev_high = np.zeros(k_max + 1) if has_prices else None
    pend_rev_high = np.zeros(k_max + 1) if has_prices else None

    on_books_low = 0
    on_books_high = 0
    turned_away_low = 0
    turned_away_high = 0
    total_upgraded = 0
    total_upgrade_rev = 0.0
    upgrades = np.zeros(k_max + 1, dtype=np.int64)
    upgrade_rev = np.zeros(k_max + 1)
    upgrade_can = np.zeros(k_max + 1, dtype=np.int64)
    upgrade_can_rev = np.zeros(k_max + 1)

    for k in range(k_max, -1, -1):
        want_low = int(gross_low[k])
        want_high = int(gross_high[k])

        take_low = min(want_low, max(capacity_low - on_books_low, 0)) if want_low else 0
        rejected_low = want_low - take_low

        take_high = min(want_high, max(capacity_high - on_books_high, 0)) if want_high else 0
        turned_away_high += want_high - take_high

        upgraded = 0
        if upgrade_enabled and rejected_low > 0 and upgrade_intensity > 0.0:
            avail_high = max(capacity_high - on_books_high - take_high, 0)
            candidates = int(math.floor(rejected_low * upgrade_intensity))
            upgraded = min(candidates, avail_high)

        turned_away_low += rejected_low - upgraded
        total_upgraded += upgraded
        upgrades[k] = upgraded

        acc_low[k] = take_low
        on_books_low += take_low

        acc_high[k] = take_high + upgraded
        on_books_high += take_high + upgraded

        if has_prices:
            p_lo = float(price_offer_low[k])
            p_hi = float(price_offer_high[k])
            credit_p = p_lo if upgrade_at_low_price else p_hi
            acc_rev_high[k] = take_high * p_hi + upgraded * credit_p
            total_upgrade_rev += upgraded * credit_p
        else:
            credit_p = static_price_low if upgrade_at_low_price else static_price_high
            total_upgrade_rev += upgraded * credit_p

        upgrade_rev[k] = upgraded * credit_p
        if want_low:
            targets_low = by_origin_low[k]
            if len(targets_low):
                if take_low == want_low:
                    keep_low = targets_low
                    keep_upg = np.zeros(0, dtype=np.int64)
                else:
                    # Assign cancelled guests to distinct booking slots without replacement.
                    slots = rng_low.choice(want_low, size=len(targets_low), replace=False)
                    keep_low = targets_low[slots < take_low]
                    keep_upg = targets_low[(slots >= take_low) & (slots < take_low + upgraded)]
                if len(keep_low):
                    np.add.at(pend_low, keep_low, 1)
                    if pend_rev_low is not None:
                        np.add.at(pend_rev_low, keep_low, float(price_offer_low[k]))
                if len(keep_upg):
                    np.add.at(pend_high, keep_upg, 1)
                    np.add.at(upgrade_can, keep_upg, 1)
                    np.add.at(upgrade_can_rev, keep_upg, credit_p)
                    if pend_rev_high is not None:
                        np.add.at(pend_rev_high, keep_upg, credit_p)

        if want_high:
            targets_high = by_origin_high[k]
            if len(targets_high):
                keep_high = (
                    targets_high
                    if take_high == want_high
                    else targets_high[rng_high.choice(want_high, size=len(targets_high), replace=False) < take_high]
                )
                if len(keep_high):
                    np.add.at(pend_high, keep_high, 1)
                    if pend_rev_high is not None:
                        np.add.at(pend_rev_high, keep_high, float(price_offer_high[k]))

        if pend_low[k]:
            can_low[k] = pend_low[k]
            on_books_low -= int(pend_low[k])
        if pend_high[k]:
            can_high[k] = pend_high[k]
            on_books_high -= int(pend_high[k])

    acct_low = {}
    acct_high = {}
    if has_prices:
        acct_low = dict(
            accepted_by_origin=acc_low,
            valid_cancel_count_by_event=can_low,
            valid_cancel_revenue_by_event=pend_rev_low,
        )
        acct_high = dict(
            accepted_by_origin=acc_high,
            valid_cancel_count_by_event=can_high,
            valid_cancel_revenue_by_event=pend_rev_high,
            accepted_revenue_by_origin=acc_rev_high,
        )

    curve_low = CurveResult(
        otb=np.cumsum((acc_low - can_low)[::-1])[::-1],
        gross_cum=np.cumsum(acc_low[::-1])[::-1],
        cancel_cum=np.cumsum(can_low[::-1])[::-1],
        rooms_sold=int((acc_low - can_low).sum()),
        unconstrained_demand=unconstrained_low,
        turned_away=int(turned_away_low),
        gross_drawn=int(gross_low.sum()),
        **acct_low,
    )
    curve_high = CurveResult(
        otb=np.cumsum((acc_high - can_high)[::-1])[::-1],
        gross_cum=np.cumsum(acc_high[::-1])[::-1],
        cancel_cum=np.cumsum(can_high[::-1])[::-1],
        rooms_sold=int((acc_high - can_high).sum()),
        unconstrained_demand=unconstrained_high,
        turned_away=int(turned_away_high),
        gross_drawn=int(gross_high.sum()),
        **acct_high,
    )
    upgrade = (
        UpgradeResult(
            upgraded_rooms=int(total_upgraded),
            upgrade_revenue=float(total_upgrade_rev),
            high_rooms_sold=curve_high.rooms_sold,
            by_dta=upgrades, revenue_by_dta=upgrade_rev,
            cancelled_by_dta=upgrade_can, cancelled_revenue_by_dta=upgrade_can_rev,
        )
        if upgrade_enabled
        else None
    )
    return curve_low, curve_high, upgrade

