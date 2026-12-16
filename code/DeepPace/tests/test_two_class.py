"""Regression tests for the room-class data contract (run explicitly with pytest)."""
from datetime import date

import numpy as np
import pytest

from deeppace_sim.config import GeneratorConstants, SimConfig
from deeppace_sim.curve import apply_capacity_two_class
from deeppace_sim.dataset import LoadedDataset
from deeppace_sim.generate import simulate_portfolio
from deeppace_sim.recovery import recover_shape
from deeppace_sim.validate import validate_dataset, validate_prices
from deeppace_sim.writer import write_dataset


@pytest.mark.parametrize("priced", [False, True])
@pytest.mark.parametrize("bucketed_only", [False, True])
def test_two_class_roundtrip(tmp_path, priced, bucketed_only):
    c = GeneratorConstants(n_room_classes=2, elasticity_enabled=priced)
    cfg = SimConfig(start=date(2024, 1, 1), end=date(2024, 1, 7), n_props=2, constants=c)
    def low_policy(pid, d, k):
        return np.full(len(k), .8)
    def high_policy(pid, d, k):
        return np.full(len(k), 1.2)
    policy = (low_policy, high_policy) if priced else None
    write_dataset(list(simulate_portfolio(cfg, policy)), cfg, tmp_path, bucketed_only)
    ds = LoadedDataset.load(tmp_path)
    assert ds.is_two_class
    assert ds.full_grid != bucketed_only
    assert validate_dataset(ds).passed
    assert validate_prices(ds).passed
    report = recover_shape(ds)
    assert report.checks["low_R2_class_shape_reconstructs_shock_bands"]
    assert report.checks["high_R2_class_shape_reconstructs_shock_bands"]
    assert ds.for_class("low").capacity.sum() + ds.for_class("high").capacity.sum() == ds.capacity.sum()
    assert not ds.on_books.duplicated(["property_id", "stay_date", "dta"]).any()
    if priced:
        assert "price_offer" not in ds.on_books
        assert "price_offer" in ds.for_class("low").on_books
        assert not np.allclose(ds.price_truth_by_class.m_cross, 1.0)


def test_capacity_binding_cancellations_without_replacement():
    for seed in range(30):
        rng = np.random.default_rng(seed)
        lo, hi, upgrades = apply_capacity_two_class(
            np.array([0, 10]), np.ones(10, dtype=int), np.zeros(10, dtype=int),
            2, rng, np.array([0, 0]), np.array([], dtype=int),
            np.array([], dtype=int), 3, rng, upgrade_intensity=1.0,
            price_offer_low=np.array([100., 100.]), price_offer_high=np.array([200., 200.]))
        assert lo.otb[0] == hi.otb[0] == 0
        assert lo.otb[1] == 2 and hi.otb[1] == 3
        assert upgrades.upgraded_rooms == 3
        assert upgrades.cancelled_by_dta.sum() == 3
        assert upgrades.cancelled_revenue_by_dta.sum() == 300.
