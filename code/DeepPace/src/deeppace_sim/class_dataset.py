"""Two-class serialization. Property-level prices are deliberately not synthesized."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from .config import ROOM_CLASS_SCHEMA_VERSION
from .curve import adr_at_dta
from .generate import promo_calendar
from .writer import DatasetPaths, SHOCK_BAND_NAMES, _config_to_json, bucket_on_books


def write_two_class(portfolio, config, out_dir, bucketed_only=False, scenario=None):
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    c = config.constants
    priced = c.elasticity_enabled
    tables = {name: [] for name in (
        "properties", "stay_dates", "ground_truth", "on_books",
        "properties_by_class", "stay_dates_by_class", "ground_truth_by_class",
        "on_books_by_class", "price_truth_by_class", "demand_truth_by_class",
        "upgrades", "event_calendar",
    )}
    def add(name, row):
        tables[name].append(row)

    for prop, results in portfolio:
        pid = prop.property_id
        common = dict(property_id=pid, archetype=prop.archetype)
        add("properties", dict(common, capacity=prop.capacity, base_adr=prop.base_adr,
                               base_demand=prop.base_demand))
        for i, cls in enumerate(("low", "high")):
            add("properties_by_class", dict(common, room_class=cls,
                capacity=getattr(prop, "capacity_" + cls),
                base_adr=getattr(prop, "base_adr_" + cls),
                base_demand=prop.base_demand * c.class_base_demand_mult[i]))
        for d, v in sorted(prop.event_calendar.items()):
            row = dict(property_id=pid, stay_date=d)
            if not priced:
                row["event_mult"] = v
            add("event_calendar", row)
        for r in results:
            key = dict(property_id=pid, stay_date=pd.Timestamp(r.stay_date))
            k = np.arange(len(r.otb), dtype=np.int16)
            cell = dict(key, dta=k, booking_date=key["stay_date"] - pd.to_timedelta(k, unit="D"))
            calendar = dict(dow=r.dow, is_event=r.is_event, is_holiday=r.is_holiday)
            def stay(x):
                return dict(calendar, rooms_sold=x.rooms_sold,
                    unconstrained_demand=x.unconstrained_demand, turned_away=x.turned_away,
                    sold_out=x.sold_out, was_censored=x.was_censored, lam_true=x.lam_true,
                    **dict(zip(("w_group", "w_leisure", "w_lastmin"), x.weights, strict=True)))
            def truth(x, bands):
                return dict(stay(x), event_mult=r.event_mult, mood=r.mood,
                    gross_drawn=x.gross_drawn, shock_total=x.gross_drawn/x.lam_true if x.lam_true else 1.,
                    **dict(zip(SHOCK_BAND_NAMES, bands, strict=True)))
            def curve(x, capacity):
                return dict(otb=x.otb, gross_cum=x.gross_cum, cancel_cum=x.cancel_cum,
                            occ=x.otb/capacity)
            ag = truth(r, r.shock_bands)
            aggregate = curve(r, prop.capacity)
            expected_total = 0.
            if priced:
                net = sum(x.ledger.net_room_revenue for x in r.classes)
                adr = np.divide(net, r.otb, out=np.full(len(k), np.nan), where=r.otb > 0)
                aggregate.update(booked_adr=adr, net_room_revenue=net)
                ag.update(realized_adr=adr[0], final_net_room_revenue=net[0])
            else:
                aggregate["adr"] = r.adr_by_k
            add("stay_dates", dict(key, **stay(r)))
            add("on_books", pd.DataFrame(dict(cell, **aggregate)))
            for x in r.classes:
                ck = dict(key, room_class=x.room_class)
                cc = dict(cell, room_class=x.room_class)
                gt = truth(x, x.shock_bands)
                ob = curve(x, x.capacity)
                nu = x.nu_base
                multiplier = np.ones(len(k))
                if priced:
                    q, led = x.pricing, x.ledger
                    multiplier = q.multiplier * x.m_cross
                    ob.update(price_offer=q.price_offer, comp_price=q.comp_price,
                              booked_adr=led.booked_adr, net_room_revenue=led.net_room_revenue)
                    gt.update(realized_adr=led.realized_adr, final_net_room_revenue=led.final_net_room_revenue,
                              occ_price_forecast=q.occ_price_forecast, comp_anchor=q.comp_anchor,
                              price_position=prop.pricing.price_position, comp_position=prop.pricing.comp_position)
                    pt = pd.DataFrame(dict(cc, policy_mult=q.policy_mult, own_anchor=q.own_anchor,
                        comp_index=q.comp_index, threshold=q.threshold, m_own=q.m_own, m_comp=q.m_comp,
                        elasticity_mult=q.multiplier, m_cross=x.m_cross, total_price_multiplier=multiplier,
                        nu_base=nu))
                    add("price_truth_by_class", bucket_on_books(pt, config.dta_grid))
                else:
                    ob["adr"] = adr_at_dta(x.base_adr, x.capacity, x.otb, c)
                expected = nu * multiplier
                gt["expected_gross"] = float(expected.sum())
                expected_total += gt["expected_gross"]
                add("stay_dates_by_class", dict(ck, **stay(x)))
                add("ground_truth_by_class", dict(ck, **gt))
                add("on_books_by_class", pd.DataFrame(dict(cc, **ob)))
                add("demand_truth_by_class", pd.DataFrame(dict(cc, nu_base=nu,
                    expected_gross=expected, gross_drawn=x.gross_by_dta)))
            ag["expected_gross"] = expected_total
            add("ground_truth", dict(key, **ag))
            u = r.upgrade
            zeros = np.zeros(len(k), dtype=int)
            def arr(name):
                value = getattr(u, name, None)
                return zeros if value is None else value
            add("upgrades", pd.DataFrame(dict(cell, upgraded_rooms=arr("by_dta"),
                upgrade_revenue=arr("revenue_by_dta"), cancelled_upgrades=arr("cancelled_by_dta"),
                cancelled_upgrade_revenue=arr("cancelled_revenue_by_dta"))))
    paths = {}
    def save(name, df):
        path = root / (name + ".parquet")
        df.to_parquet(path, index=False)
        paths[name] = path
    for name, rows in tables.items():
        if name == "price_truth_by_class" and not priced:
            continue
        if name == "event_calendar":
            df = pd.DataFrame(rows, columns=["property_id", "stay_date"] + ([] if priced else ["event_mult"]))
        elif name in ("on_books", "on_books_by_class", "price_truth_by_class", "demand_truth_by_class", "upgrades"):
            df = pd.concat(rows, ignore_index=True)
        else:
            df = pd.DataFrame(rows)
        if "stay_date" in df:
            df["stay_date"] = pd.to_datetime(df["stay_date"])
        if name in ("on_books", "on_books_by_class"):
            bucket_name = "on_books_bucketed" + ("_by_class" if name.endswith("_by_class") else "")
            save(bucket_name, bucket_on_books(df, config.dta_grid))
            if bucketed_only:
                continue
        save(name, df)
    promo = promo_calendar(config)
    save("promo_calendar", pd.DataFrame(dict(booking_date=pd.to_datetime(sorted(promo)),
                                             promo_mult=[promo[d] for d in sorted(promo)])))
    snapshot = _config_to_json(config, scenario)
    snapshot["room_class_schema_version"] = ROOM_CLASS_SCHEMA_VERSION
    paths["config"] = root / "config.json"
    paths["config"].write_text(json.dumps(snapshot, indent=2))
    return DatasetPaths(**paths)
