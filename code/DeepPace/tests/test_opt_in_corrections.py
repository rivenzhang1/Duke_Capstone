"""Tests for the two opt-in switches: one_class_cancel_slots and fixed_calendar."""
from __future__ import annotations

import hashlib
from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import pytest

from deeppace_sim.calendar_frame import CAL_END, CAL_START
from deeppace_sim.config import GeneratorConstants, SimConfig, constants_snapshot
from deeppace_sim.curve import apply_capacity
from deeppace_sim.dataset import LoadedDataset
from deeppace_sim.generate import promo_calendar, simulate_portfolio
from deeppace_sim.interactive import BookingEpisode
from deeppace_sim.recovery import recover_lam
from deeppace_sim.writer import write_dataset

DEFAULT = SimConfig()
Y2025 = dict(start=date(2025, 1, 1), end=date(2025, 12, 31))


def _cfg(n_props=2, **constants) -> SimConfig:
    return SimConfig(n_props=n_props, constants=GeneratorConstants(**constants))


def _digest(portfolio) -> str:
    h = hashlib.sha256()
    for prop, results in portfolio:
        h.update(repr((prop.property_id, sorted(prop.event_calendar.items()))).encode())
        for r in results:
            for part in r.classes or (r,):
                h.update(np.ascontiguousarray(part.otb).tobytes())
                h.update(np.ascontiguousarray(part.gross_cum).tobytes())
                if part.pricing is not None:
                    h.update(np.ascontiguousarray(part.pricing.price_offer).tobytes())
            h.update(repr((r.stay_date, r.rooms_sold, r.lam_true, r.mood, r.event_mult)).encode())
    return h.hexdigest()


def _nights(cfg: SimConfig, year: int) -> dict:
    out = {}
    for prop, results in simulate_portfolio(cfg):
        for r in results:
            if r.stay_date.year == year:
                parts = r.classes or (r,)
                out[(prop.property_id, r.stay_date)] = (
                    r.lam_true, r.mood, r.event_mult, r.rooms_sold,
                    tuple(p.otb.tobytes() for p in parts),
                    tuple(p.pricing.price_offer.tobytes() for p in parts if p.pricing is not None),
                    tuple(p.pricing.comp_index.tobytes() for p in parts if p.pricing is not None),
                )
    return out


# --------------------------------------------------------------------------- off = unchanged
def test_off_keeps_snapshot_and_hash():
    snap = constants_snapshot(GeneratorConstants())
    assert "one_class_cancel_slots" not in snap and "fixed_calendar" not in snap
    # pinned: the generator hashes before these fields existed
    off = GeneratorConstants(one_class_cancel_slots=False, fixed_calendar=False)
    assert GeneratorConstants() == off
    assert SimConfig().generator_hash == "b5b5ea63a970"
    assert _cfg(elasticity_enabled=True).generator_hash == "ac7456427429"


@pytest.mark.parametrize("field", ["one_class_cancel_slots", "fixed_calendar"])
def test_on_is_recorded_in_snapshot_and_hash(field):
    on = GeneratorConstants(**{field: True})
    assert constants_snapshot(on)[field] is True
    assert replace(DEFAULT, constants=on).generator_hash != DEFAULT.generator_hash


# --------------------------------------------------------------------------- cancel slots
def _one_origin(take: int, want: int, n_cancel: int, seed: int, slots: bool):
    """One booking day (DTA 5) that wants `want` rooms, `take` of which fit, with `n_cancel` of its
    bookings planned to cancel at DTA 2."""
    gross = np.zeros(11, dtype=np.int64)
    gross[5] = want
    origin = np.full(n_cancel, 5)
    target = np.full(n_cancel, 2)
    return apply_capacity(gross, origin, target, take, np.random.default_rng(seed),
                          cancel_slots=slots)


def test_cancel_slots_never_cancel_more_than_were_booked():
    for seed in range(300):
        assert _one_origin(take=2, want=10, n_cancel=8, seed=seed, slots=True).rooms_sold >= 0


def test_original_rule_can_cancel_rooms_that_were_never_booked():
    sold = [_one_origin(2, 10, 8, seed=s, slots=False).rooms_sold for s in range(300)]
    assert min(sold) < 0  # the defect the switch fixes


def test_cancel_slots_keep_the_same_expected_count():
    # both rules keep each planned cancellation with probability take / want = 0.2
    for slots in (False, True):
        kept = [2 - _one_origin(2, 10, 8, s, slots).rooms_sold for s in range(4000)]
        assert abs(np.mean(kept) - 8 * 0.2) < 0.05


def test_cancel_slots_do_not_touch_unconstrained_days():
    # priced path: keyed per-night streams, so only nights that hit capacity can change. (In the
    # unpriced path one changed draw shifts every later night of that property's sequential stream.)
    cfg = _cfg(n_props=2, elasticity_enabled=True)
    on = replace(cfg, constants=replace(cfg.constants, one_class_cancel_slots=True))
    n_changed = 0
    for (_, a), (_, b) in zip(simulate_portfolio(cfg), simulate_portfolio(on), strict=True):
        for ra, rb in zip(a, b, strict=True):
            if ra.turned_away == 0:
                assert np.array_equal(ra.otb, rb.otb)
            n_changed += not np.array_equal(ra.otb, rb.otb)
    assert n_changed > 0  # the default portfolio does sell out


# --------------------------------------------------------------------------- fixed calendar
@pytest.mark.parametrize("constants", [
    {}, {"elasticity_enabled": True}, {"n_room_classes": 2},
    {"elasticity_enabled": True, "n_room_classes": 2},
])
def test_fixed_calendar_reproduces_the_default_window(constants):
    off = _cfg(**constants)
    on = _cfg(fixed_calendar=True, **constants)
    assert _digest(simulate_portfolio(off)) == _digest(simulate_portfolio(on))
    assert promo_calendar(off) == promo_calendar(on)


@pytest.mark.parametrize("n_room_classes", [1, 2])
def test_fixed_calendar_makes_a_night_independent_of_the_window(n_room_classes):
    long = _cfg(elasticity_enabled=True, n_room_classes=n_room_classes, fixed_calendar=True)
    short = replace(long, **Y2025)
    a, b = _nights(long, 2025), _nights(short, 2025)
    assert a.keys() == b.keys() and a == b


def test_without_fixed_calendar_a_night_depends_on_the_window():
    long = _cfg(elasticity_enabled=True)
    a, b = _nights(long, 2025), _nights(replace(long, **Y2025), 2025)
    assert sum(a[k][0] != b[k][0] for k in a) > 0.9 * len(a)  # lam_true moves on almost every night


@pytest.mark.parametrize("n_room_classes", [1, 2])
def test_fixed_calendar_episode_is_window_independent(n_room_classes):
    long = _cfg(elasticity_enabled=True, n_room_classes=n_room_classes, fixed_calendar=True)
    short = replace(long, **Y2025)

    def trace(cfg):
        e, out = BookingEpisode(cfg, 1, date(2025, 8, 15)), []
        while not e.done:
            s = e.step(e.anchor_low, e.anchor_high) if e.two_class else e.step(e.anchor)
            out.append(repr(s))
        return out

    assert trace(long) == trace(short)


def test_fixed_calendar_extends_past_the_default_window():
    cfg = replace(_cfg(elasticity_enabled=True, fixed_calendar=True),
                  start=date(2030, 1, 1), end=date(2030, 3, 31))
    results = [r for _, rs in simulate_portfolio(cfg) for r in rs]
    assert len(results) == 2 * 90 and all(np.isfinite(r.lam_true) for r in results)
    lo = cfg.start - timedelta(days=cfg.k_max)
    promo = promo_calendar(cfg)
    assert promo and all(lo <= d <= cfg.end for d in promo)


def test_fixed_calendar_rejects_a_window_outside_the_calendar():
    cfg = _cfg(fixed_calendar=True)
    with pytest.raises(ValueError):
        list(simulate_portfolio(replace(cfg, start=date(2022, 6, 1))))
    with pytest.raises(ValueError):
        list(simulate_portfolio(replace(cfg, end=CAL_END.replace(year=CAL_END.year + 1))))
    assert CAL_START == DEFAULT.start


def test_fixed_calendar_dataset_passes_lam_recovery(tmp_path):
    # recovery divides the trend back out; it must count from the calendar, not the window
    cfg = replace(_cfg(n_props=3, elasticity_enabled=True, fixed_calendar=True), **Y2025)
    write_dataset(list(simulate_portfolio(cfg)), cfg, tmp_path)
    report = recover_lam(LoadedDataset.load(tmp_path))
    assert report.passed
    assert abs(report.measurements["R1_resid_mean"]) < 0.02
