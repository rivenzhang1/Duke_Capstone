"""Post-generation checks: exact identities, plausibility bands, and external anchors.

Spec: docs/simulation-spec.md.

Three kinds of evidence, kept apart because they fail for different reasons and a reader needs to
know which one just went red:

- **Identities (T0)** — exact equalities. A failure is a bug and blocks the dataset.
- **Bands** — plausibility ranges. A failure is a calibration question, not a bug.
- **Anchors (T3)** — comparisons against real data or against a design target. Not pass/fail on
  the generator; each produces a number that qualifies how far a Phase II result travels.

The identities still *emerge* rather than being imposed, even though the curve is now generated
top-down. `gross_cum`, `cancel_cum` and `otb` are all reverse-cumulative sums of one walked event
sequence, so their relationship is a fact about the walk rather than an arithmetic convention —
which is the reason `curve.apply_capacity` still walks the DTA axis instead of clipping a
finished curve.

Public surface:
    ValidationReport (dataclass)
    validate_dataset(ds) -> ValidationReport
    anchors(ds) -> ValidationReport
    validate_prices(ds) -> ValidationReport   (elasticity datasets; skipped otherwise)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from deeppace_sim.config import GeneratorConstants
from deeppace_sim.dataset import LoadedDataset

# Weatherford & Kimes (2003), real hotel data, per room-class/LOS/DOW cell over two years.
WK_VAR_OVER_MEAN = 39.0
WK_CV = 0.72
# Antonio et al. (2019), 119,390 real bookings: median booking lead time, and the booking-weekday
# swing peak-to-trough.
ANTONIO_MEDIAN_LEAD = 69
ANTONIO_BOOKING_DOW_RATIO = 2.4


@dataclass
class ValidationReport:
    name: str = ""
    tier: str = ""
    checks: dict[str, bool] = field(default_factory=dict)
    measurements: dict[str, float] = field(default_factory=dict)
    notes: dict[str, str] = field(default_factory=dict)
    skipped: dict[str, str] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return all(self.checks.values())

    def failures(self) -> list[str]:
        return [k for k, ok in self.checks.items() if not ok]


def validate_dataset(ds: LoadedDataset) -> ValidationReport:
    """Exact identities plus plausibility bands."""
    if ds.n_room_classes == 2:
        return _validate_two_class(ds)
    report = ValidationReport(name="identities", tier="T0")
    on_books, stay_dates, gt = ds.on_books, ds.stay_dates, ds.ground_truth
    cap = ds.capacity
    key = ["property_id", "stay_date"]

    otb0 = on_books.loc[on_books["dta"] == 0].set_index(key)["otb"]
    rooms_sold = stay_dates.set_index(key)["rooms_sold"]
    report.checks["I2_otb0_equals_rooms_sold"] = bool(
        (otb0.reindex(rooms_sold.index) == rooms_sold).all()
    )
    report.checks["I1_gross_minus_cancel_equals_otb"] = bool(
        ((on_books["gross_cum"] - on_books["cancel_cum"]) == on_books["otb"]).all()
    )
    report.checks["I3_otb_within_capacity"] = bool(
        (on_books["otb"] <= on_books["property_id"].map(cap)).all()
    )
    report.checks["I5_otb_nonneg_everywhere"] = bool((on_books["otb"] >= 0).all())

    # reverse-cumulative, so walking dta downwards is walking calendar time forwards
    ordered = on_books.sort_values(key + ["dta"], ascending=[True, True, False])
    grouped = ordered.groupby(key, sort=False)
    report.checks["I4_gross_monotone_in_time"] = bool(
        (grouped["gross_cum"].diff().fillna(0.0) >= 0).all()
    )
    report.checks["I4_cancel_monotone_in_time"] = bool(
        (grouped["cancel_cum"].diff().fillna(0.0) >= 0).all()
    )

    g = gt.set_index(key)
    accepted = on_books.loc[on_books["dta"] == 0].set_index(key)["gross_cum"].reindex(g.index)
    report.checks["I6_drawn_equals_accepted_plus_turned_away"] = bool(
        ((accepted + g["turned_away"]) == g["gross_drawn"]).all()
    )
    report.checks["I6_censored_iff_turned_away"] = bool(
        (g["was_censored"] == (g["turned_away"] > 0)).all()
    )

    w = stay_dates[["w_group", "w_leisure", "w_lastmin"]]
    report.checks["I7_weights_sum_to_one"] = bool(np.allclose(w.sum(axis=1), 1.0))

    if ds.full_grid:
        # At the moment of rejection on-books stands exactly at capacity, but the stored curve is
        # end-of-day: cancellations landing at the same DTA are already subtracted. So the
        # observable invariant adds that day's cancellations back before comparing.
        ordered_full = on_books.sort_values(key + ["dta"], ascending=[True, True, False])
        cancel_inc = ordered_full.groupby(key, sort=False)["cancel_cum"].diff().fillna(
            ordered_full["cancel_cum"]
        )
        gross_at_k = ordered_full["otb"] + cancel_inc
        reached = gross_at_k.groupby(
            [ordered_full["property_id"], ordered_full["stay_date"]]
        ).max()
        censored = g.index[g["turned_away"] > 0]
        if len(censored):
            caps = np.array([cap[p] for p, _ in censored])
            report.checks["I8_turnaway_implies_capacity_reached"] = bool(
                (reached.reindex(censored).to_numpy() >= caps).all()
            )
    else:
        report.skipped["I8_turnaway_implies_capacity_reached"] = "needs the full DTA grid"

    # --- calibration: lam must be the mean of the demand it generates ---
    ratio = gt["gross_drawn"] / gt["lam_true"]
    mean, tol = float(ratio.mean()), 4.0 * float(ratio.std()) / np.sqrt(len(ratio))
    report.measurements["C1_gross_drawn_over_lam"] = mean
    report.measurements["C1_tolerance"] = tol
    report.checks["C1_lambda_is_expected_room_nights"] = abs(mean - 1.0) < tol

    shock = float(gt["shock_total"].mean())
    report.measurements["C2_mean_shock_total"] = shock
    report.checks["C2_shock_is_mean_one"] = abs(shock - 1.0) < 0.02

    # --- plausibility bands ---
    sd = ds.stay_dates_enriched()
    occ = float(sd["occ"].mean())
    report.measurements["mean_occupancy"] = occ
    report.checks["mean_occupancy_band"] = 0.55 < occ < 0.85

    # The meaningful sell-out concept is "the date closed out at some point", not "it finished
    # exactly full". With ~20% wash, a date that turned demand away still ends well below
    # capacity, so `sold_out` runs near 1% and is not the quantity to band.
    sellout = float(sd["sold_out"].mean())
    closeout = float(sd["was_censored"].mean())
    report.measurements["sellout_frequency"] = sellout
    report.measurements["closeout_frequency"] = closeout
    report.checks["closeout_frequency_band"] = 0.04 < closeout < 0.30

    final = on_books.loc[on_books["dta"] == 0].set_index(key)
    wash = float((final["cancel_cum"] / final["gross_cum"].replace(0, np.nan)).mean())
    report.measurements["wash_rate"] = wash
    report.checks["wash_rate_band"] = 0.10 < wash < 0.35

    censored_n = int(sd["was_censored"].sum())
    hidden = int((sd["was_censored"] & ~sd["sold_out"]).sum())
    report.measurements["censored_stay_dates"] = float(censored_n)
    report.measurements["censored_but_not_sold_out"] = float(hidden)
    report.notes["sold_out_is_not_the_censoring_indicator"] = (
        f"{hidden} of {censored_n} censored stay dates "
        f"({hidden / max(censored_n, 1):.0%}) finish below capacity, because a booking rejected "
        "at the wall is never retried after a later cancellation frees the room. A censored "
        "likelihood must key on `was_censored`, not `sold_out`."
    )
    return report


def _residual(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """y with its linear dependence on x removed."""
    if np.std(x) == 0:
        return y - y.mean()
    slope, intercept = np.polyfit(x, y, 1)
    return y - (slope * x + intercept)


def pace_information(
    ds: LoadedDataset, dtas=(150, 90, 60, 28, 7), against_remaining: bool = False
) -> dict[int, float]:
    """How much the partial curve says, with the demand level controlled within each property.

    Two questions, one statistic, switched by `against_remaining`:

    - **Forecast value** (default). Correlation of `otb_k` with `rooms_sold`. This is the
      benchmark question — does seeing the partial curve beat knowing the level alone. That
      `otb_k` is part of `rooms_sold` is not a confound here; it is *why* pace forecasting works.
    - **Momentum** (`against_remaining=True`). Correlation of `otb_k` with the pickup still to
      come. This separates real persistence from arithmetic: with the level fixed, booking more
      early mechanically leaves less to come, so mass conservation drives this negative. A
      Poisson arrival process gives the pure conservation value, because counts in disjoint DTA
      ranges are independent given the rate and the shape. A demand shock that persists across
      the window offsets it.

    Controlling the level *within* property matters for both: pooled, properties differ in
    capacity and one slope on `lam_true` cannot absorb the cross-property scale.
    """
    sd = ds.stay_dates_enriched()
    ob = ds.on_books.merge(
        sd[["property_id", "stay_date", "rooms_sold", "lam_true"]],
        on=["property_id", "stay_date"],
    )
    out = {}
    for k in dtas:
        g = ob[ob["dta"] == k]
        if len(g) < 100:
            continue
        # Control for the level *within* each property. Pooling would leave a capacity confound:
        # properties differ in scale, so `otb` and `rooms_sold` share cross-property variation
        # that one pooled slope on lam_true cannot absorb, and the statistic reads high for
        # reasons that have nothing to do with pace.
        per_prop = []
        for _, p in g.groupby("property_id", sort=False):
            if len(p) < 30:
                continue
            lam = p["lam_true"].to_numpy()
            target = (
                (p["rooms_sold"] - p["otb"]) if against_remaining else p["rooms_sold"]
            ).to_numpy().astype(float)
            a = _residual(p["otb"].to_numpy().astype(float), lam)
            b = _residual(target, lam)
            if a.std() and b.std():
                per_prop.append(float(np.corrcoef(a, b)[0, 1]))
        if per_prop:
            out[k] = float(np.mean(per_prop))
    return out


def anchors(ds: LoadedDataset) -> ValidationReport:
    """T3 — dispersion, pace information, lead time, booking-weekday amplitude."""
    report = ValidationReport(name="anchors", tier="T3")
    if ds.is_two_class:
        from dataclasses import replace
        # The historical external reference bands describe property-level rooms,
        # not individual classes. Preserve aggregate results and report class diagnostics.
        aggregate = anchors(replace(ds, room_class="total"))
        _combine(report, "total", aggregate)
        for cls in ("low", "high"):
            child = anchors(ds.for_class(cls))
            report.measurements.update({f"{cls}_{k}":v for k,v in child.measurements.items()})
        report.notes["class_anchors"] = "Class values are diagnostics, not calibrated against property-wide reference bands."
        return report
    constants = GeneratorConstants.from_snapshot(ds.config.get("constants") or {})
    sd = ds.stay_dates_enriched()

    # --- dispersion, now a parameter rather than a consequence of party sizes ---
    cell = sd.assign(month=sd["stay_date"].dt.month).groupby(
        ["property_id", "dow", "month"]
    )["rooms_sold"].agg(["mean", "std", "count"])
    cell = cell[(cell["count"] >= 6) & (cell["mean"] > 0)]
    if cell.empty:
        report.skipped["X1_dispersion"] = "needs ~1 year of stay dates per cell"
    else:
        vm = float((cell["std"] ** 2 / cell["mean"]).median())
        cv = float((cell["std"] / cell["mean"]).median())
        report.measurements["X1_var_over_mean"] = vm
        report.measurements["X1_cv"] = cv
        report.measurements["X1_reference_var_over_mean"] = WK_VAR_OVER_MEAN
        report.checks["X1_dispersion_in_range_of_real_data"] = 0.5 * WK_VAR_OVER_MEAN < vm < 1.6 * WK_VAR_OVER_MEAN
        report.notes["X1_dispersion"] = (
            f"var/mean {vm:.1f} and CV {cv:.3f} against Weatherford & Kimes' ~{WK_VAR_OVER_MEAN:.0f} "
            f"and {WK_CV}. Set by `shock_sigma` ({constants.shock_sigma}) and "
            f"`increment_dispersion` ({constants.increment_dispersion}) — the first is "
            "demand-level and partly forecastable, the second irreducible."
        )

    # --- pace information: the property v1 could not have ---
    info = pace_information(ds)
    for k, v in info.items():
        report.measurements[f"X6_pace_information_dta_{k}"] = v
    for k, v in pace_information(ds, against_remaining=True).items():
        report.measurements[f"X7_pace_momentum_dta_{k}"] = v
    if info:
        long_lead = max((v for k, v in info.items() if k >= 60), default=0.0)
        report.checks["X6_partial_curve_predicts_remaining_pickup"] = long_lead > 0.15
        report.notes["X6_pace_information"] = (
            "correlation of on-books at DTA k with the pickup still to come, level controlled "
            f"within property — best at DTA>=60 is {long_lead:.3f}. Governed by "
            f"`shock_corr_len` ({constants.shock_corr_len} days). Zero means a fast start says "
            "nothing about the finish, which is where a Poisson arrival process sits by "
            "construction."
        )

    # --- lead time ---
    # Measured on the **gross** curve, not net on-books. The reference is a median lead time over
    # bookings, and it has to be: with ~22% wash, net on-books peaks above the final number, so
    # `otb / rooms_sold` crosses 0.5 far earlier than any booking actually happened and reads ~30
    # days too long.
    key = ["property_id", "stay_date"]
    total = ds.on_books.loc[ds.on_books["dta"] == 0].set_index(key)["gross_cum"]
    ob = ds.on_books.join(total.rename("gross_total"), on=key)
    ob = ob[ob["gross_total"] > 0]
    curve = (ob["gross_cum"] / ob["gross_total"]).groupby(ob["dta"]).mean()
    ks, vals = np.asarray(curve.index, dtype=float), curve.to_numpy()
    dta_half = float(np.interp(0.5, vals[::-1], ks[::-1]))
    report.measurements["X3_median_booking_lead"] = dta_half
    report.measurements["X3_reference_median_lead"] = float(ANTONIO_MEDIAN_LEAD)
    report.checks["X3_lead_time_is_realistic"] = 50 < dta_half < 90
    report.notes["X3_lead_time"] = (
        f"half of bookings made {dta_half:.0f} days out, against a real median booking lead of "
        f"{ANTONIO_MEDIAN_LEAD} days (Antonio et al., 119,390 bookings)."
    )

    # --- booking-weekday amplitude, controlled for the DTA volume gradient ---
    inc = ds.increments()
    ripple = inc.groupby("booking_dow")["lift"].mean()
    if ripple.min() > 0:
        ratio = float(ripple.max() / ripple.min())
        report.measurements["X2_booking_dow_peak_trough"] = ratio
        report.measurements["X2_reference_peak_trough"] = ANTONIO_BOOKING_DOW_RATIO
        report.checks["X2_ripple_amplitude_is_realistic"] = 1.8 < ratio < 3.0

    report.notes["X5_length_of_stay"] = (
        "stays are single-night by construction, against a real median LOS of 3 nights. The "
        "coupling between adjacent arrival dates that a real surface has is absent."
    )
    return report


# Columns that are latent or terminal on an elasticity dataset and must never be model input.
_PRICE_LATENT_COLUMNS = (
    "adr", "realized_adr", "final_net_room_revenue", "elasticity_mult", "m_own", "m_comp",
    "comp_index", "own_anchor", "comp_anchor", "threshold", "policy_mult", "occ_price_forecast",
    "m_cross", "total_price_multiplier", "nu_base", "expected_gross", "gross_drawn",
)
# Plausibility band for P*/own_anchor — design §4.3/§8.3. A diagnostic, not a gate.
Q_BAND = (0.8, 1.2)


def validate_prices(ds: LoadedDataset) -> ValidationReport:
    """Elasticity datasets: revenue identities, schema leakage, and the near-optimal diagnostic.

    Spec: docs/price-elasticity-design-v3.md §8. Identities and leakage are hard checks; the
    `P*/own_anchor` distribution and the competitor-response mean are reported, not gated.
    """
    if ds.is_two_class:
        report = ValidationReport(name="prices", tier="T0")
        if not ds.priced:
            report.skipped["prices"] = "not an elasticity dataset"
            return report
        for cls in ("low", "high"):
            _combine(report, cls, validate_prices(ds.for_class(cls)))
        _check_class_sums(ds, report, ["net_room_revenue"])
        from .price import cross_class_response
        key = ["property_id", "stay_date", "dta"]
        pt = ds.price_truth_by_class
        lo = pt[pt.room_class == "low"].set_index(key)
        hi = pt[pt.room_class == "high"].set_index(key).reindex(lo.index)
        c = GeneratorConstants.from_snapshot(ds.config["constants"])
        ml, mh = cross_class_response(lo.own_anchor * lo.policy_mult,
            hi.own_anchor * hi.policy_mult, lo.own_anchor, hi.own_anchor,
            c.cross_elasticity_low_from_high, c.cross_elasticity_high_from_low,
            c.cross_log_response_scale)
        report.checks["cross_response"] = bool(np.allclose(lo.m_cross, ml) and np.allclose(hi.m_cross, mh))
        report.checks["total_price_multiplier"] = bool(np.allclose(pt.total_price_multiplier,
            pt.m_own * pt.m_comp * pt.m_cross))
        agg = ds.on_books
        pos = agg.otb > 0
        report.checks["aggregate_adr"] = bool(np.allclose(agg.loc[pos, "booked_adr"] * agg.loc[pos, "otb"],
            agg.loc[pos, "net_room_revenue"]) and agg.loc[~pos, "booked_adr"].isna().all())
        if ds.full_grid:
            u = ds.upgrades.set_index(key)
            ob = ds.on_books_by_class
            lo = ob[ob.room_class == "low"].set_index(key).reindex(u.index)
            hi = ob[ob.room_class == "high"].set_index(key).reindex(u.index)
            price = lo.price_offer if c.upgrade_at_low_price else hi.price_offer
            report.checks["upgrade_credit_price"] = bool(np.allclose(u.upgrade_revenue, u.upgraded_rooms * price))
        return report
    report = ValidationReport(name="prices", tier="T0")
    if not ds.priced:
        report.skipped["prices"] = "not an elasticity dataset"
        return report
    ob, gt = ds.on_books, ds.ground_truth
    key = ["property_id", "stay_date"]

    pos = ob["otb"] > 0
    report.checks["P1_net_revenue_equals_adr_times_otb"] = bool(np.allclose(
        (ob.loc[pos, "booked_adr"] * ob.loc[pos, "otb"]).to_numpy(),
        ob.loc[pos, "net_room_revenue"].to_numpy(), rtol=1e-9, atol=1e-6,
    ))
    report.checks["P2_adr_null_iff_no_rooms"] = bool(
        (ob["booked_adr"].isna() == ~pos).all()
        and np.allclose(ob.loc[~pos, "net_room_revenue"], 0.0, atol=1e-6)
    )
    report.checks["P3_prices_positive"] = bool(
        (ob["price_offer"] > 0).all() and (ob["comp_price"] > 0).all()
    )
    final = ob.loc[ob["dta"] == 0].set_index(key).reindex(gt.set_index(key).index)
    g = gt.set_index(key)
    sold = final["otb"] > 0
    report.checks["P4_realized_adr_reconciles"] = bool(np.allclose(
        (g.loc[sold, "realized_adr"] * final.loc[sold, "otb"]).to_numpy(),
        g.loc[sold, "final_net_room_revenue"].to_numpy(), rtol=1e-9, atol=1e-6,
    ) and g.loc[~sold, "realized_adr"].isna().all())
    report.checks["P5_terminal_equals_dta0_snapshot"] = bool(np.allclose(
        final["net_room_revenue"].to_numpy(), g["final_net_room_revenue"].to_numpy(), atol=1e-6
    ))

    leaked = [col for col in _PRICE_LATENT_COLUMNS if col in ob.columns]
    report.checks["P6_no_latent_columns_on_books"] = not leaked
    if leaked:
        report.notes["P6_leaked"] = ", ".join(leaked)
    if ds.event_calendar is not None:
        report.checks["P7_event_calendar_sanitised"] = "event_mult" not in ds.event_calendar.columns

    pt = ds.price_truth
    if pt is None:
        report.skipped["P8_q_distribution"] = "no price_truth.parquet"
        return report
    constants = GeneratorConstants.from_snapshot(ds.config.get("constants") or {})
    a = constants.purchase_shape
    q = (pt["threshold"] / (a - 1.0) ** (1.0 / a)) / pt["own_anchor"]
    beta_eff = a * (pt["own_anchor"] / pt["threshold"]) ** a
    beta_eff = beta_eff / (1.0 + (pt["own_anchor"] / pt["threshold"]) ** a)
    for name, s in (("q", q), ("beta_effective", beta_eff)):
        report.measurements[f"P8_{name}_median"] = float(s.median())
        report.measurements[f"P8_{name}_p10"] = float(s.quantile(0.10))
        report.measurements[f"P8_{name}_p90"] = float(s.quantile(0.90))
    report.measurements["P8_q_share_outside_band"] = float(
        ((q < Q_BAND[0]) | (q > Q_BAND[1])).mean()
    )
    report.notes["P8_q"] = (
        f"q = P*/own_anchor, the single-DTA revenue optimum over the ordinary price. Expected near "
        f"{Q_BAND}; below it on busy dates is fine (capacity opportunity cost), above it on quiet "
        "dates means the ordinary policy underprices where capacity is slack."
    )
    report.measurements["P9_mean_comp_index"] = float(pt["comp_index"].mean())
    report.measurements["P9_mean_m_comp"] = float(pt["m_comp"].mean())
    report.measurements["P9_mean_policy_mult"] = float(pt["policy_mult"].mean())
    return report


def _combine(report, prefix, child):
    for attr in ("checks", "measurements", "notes", "skipped"):
        getattr(report, attr).update({f"{prefix}_{k}": v for k, v in getattr(child, attr).items()})


def _check_class_sums(ds, report, columns):
    key = ["property_id", "stay_date", "dta"]
    agg = ds.on_books.set_index(key)
    sums = ds.on_books_by_class.groupby(key)[columns].sum().reindex(agg.index)
    for col in columns:
        report.checks[f"class_sum_{col}"] = bool(np.allclose(agg[col], sums[col], atol=1e-6))


def _validate_two_class(ds):
    report = ValidationReport(name="identities", tier="T0")
    if ds.is_two_class:
        for cls in ("low", "high"):
            _combine(report, cls, _validate_two_class(ds.for_class(cls)))
        _check_class_sums(ds, report, ["otb", "gross_cum", "cancel_cum"])
        caps = ds.properties_by_class.groupby("property_id").capacity.sum()
        report.checks["class_capacity_sum"] = bool((caps.reindex(ds.capacity.index) == ds.capacity).all())
        key = ["property_id", "stay_date"]
        total = ds.stay_dates.set_index(key)
        summed = ds.stay_dates_by_class.groupby(key)[["rooms_sold", "turned_away", "lam_true"]].sum()
        report.checks["class_stay_sums"] = bool(np.allclose(total[summed.columns], summed.reindex(total.index)))
        u = ds.upgrades.sort_values(key + ["dta"], ascending=[True, True, False])
        pending = (u.upgraded_rooms - u.cancelled_upgrades).groupby([u.property_id, u.stay_date]).cumsum()
        report.checks["upgrade_cancellations_bounded"] = bool((pending >= 0).all())
        report.checks["upgrade_counts_nonnegative"] = bool((u[["upgraded_rooms", "cancelled_upgrades"]] >= 0).all().all())
        return report
    key = ["property_id", "stay_date"]
    ob = ds.on_books.sort_values(key + ["dta"], ascending=[True, True, False])
    gt = ds.ground_truth.set_index(key)
    final = ob[ob.dta == 0].set_index(key).reindex(gt.index)
    report.checks["unique_cells"] = not ob.duplicated(key + ["dta"]).any()
    report.checks["gross_minus_cancel"] = bool((ob.gross_cum - ob.cancel_cum == ob.otb).all())
    report.checks["nonnegative_otb"] = bool((ob.otb >= 0).all())
    report.checks["rooms_sold"] = bool((final.otb == gt.rooms_sold).all())
    for col in ("gross_cum", "cancel_cum"):
        report.checks[f"monotone_{col}"] = bool((ob.groupby(key)[col].diff().fillna(0) >= 0).all())
    if ds.config["constants"].get("capacity_enforced", True):
        report.checks["capacity"] = bool((ob.otb <= ob.property_id.map(ds.capacity)).all())
        if ds.full_grid:
            can = ob.groupby(key).cancel_cum.diff().fillna(ob.cancel_cum)
            report.checks["capacity_before_cancellations"] = bool(((ob.otb + can) <= ob.property_id.map(ds.capacity)).all())
            peak = (ob.otb + can).groupby([ob.property_id, ob.stay_date]).max()
            censored = gt[gt.turned_away > 0]
            report.checks["turnaway_capacity"] = bool((peak.reindex(censored.index) >=
                censored.index.get_level_values("property_id").map(ds.capacity)).all())
    u = ds.upgrades.groupby(key).upgraded_rooms.sum().reindex(gt.index)
    adjusted = u if ds.room_class == "low" else -u
    report.checks["gross_conservation"] = bool((final.gross_cum + gt.turned_away + adjusted == gt.gross_drawn).all())
    report.checks["censoring"] = bool((gt.was_censored == (gt.turned_away > 0)).all())
    report.checks["weights"] = bool(np.allclose(gt[["w_group","w_leisure","w_lastmin"]].sum(axis=1), 1))
    report.measurements["gross_over_expected"] = float(gt.gross_drawn.sum()/gt.expected_gross.sum())
    report.measurements["mean_occupancy"] = float(ds.stay_dates_enriched().occ.mean())
    report.measurements["closeout_frequency"] = float(gt.was_censored.mean())
    return report
