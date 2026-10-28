"""Keyed random streams for the elasticity path — the one registry of what draws from where.

Spec: docs/price-elasticity-design-v3.md §6.1.

The legacy generator draws every per-day quantity from one per-property stream, in sequence across
stay dates. That is fine while nothing upstream of the samplers varies, but a price policy changes
`nu`, the negative-binomial sampler consumes a data-dependent number of draws, and every later stay
date of that property then sees a different `eps`, a different pace shock and different bookings.
A paired "+10% price" run would be comparing two different worlds.

The enabled path instead derives each stay date's randomness from a stateless key —
`(purpose, property_id, stay_date.toordinal())` — so what is drawn for one date cannot depend on
what happened on any other. Property-level draws (capacity, base_adr, events, mood) stay on the
legacy property stream: they happen before the day loop, no policy can touch them, and they remain
identical to the disabled dataset.

Rules:
    - purpose ids are frozen; never renumber or reuse one. Any change to an id, a key's structure or
      which draw uses which stream bumps `config.STREAM_LAYOUT_VERSION`.
    - keys are `SeedSequence` spawn keys, never Python's process-randomised `hash()`.
    - every new key has length >= 2 except the portfolio-wide `comp_market`, so none can collide
      with the legacy `SeedSequence(seed).spawn(n)` children, whose keys are `(i,)`.

Public surface:
    PURPOSE
    keyed_stream(seed, purpose, *ids) -> np.random.Generator
    day_stream(seed, purpose, property_id, d) -> np.random.Generator
    DayStreams (dataclass) .legacy(rng) / .keyed(seed, property_id, d)
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np

PURPOSE: dict[str, int] = {
    # per (property, stay date) -- DayStreams, keys (pid, d.toordinal())
    "eps": 1, "shock": 2, "book": 3, "cancel": 4, "capacity": 5,
    # per property, keys (pid,)
    "price_position": 10, "comp_position": 11,
    # per (property, stay date), keys (pid, d.toordinal())
    "pricing_forecast": 12,
    # competitor log-AR(1) paths: sequential, so window-dependent by design
    "comp_market": 20,  # portfolio-wide, keys ()
    "comp_set_booking": 21,  # keys (pid,)
    "comp_stay": 22,  # keys (pid,)
    # randomised policy experiments, keys (pid, d.toordinal())
    "policy": 30,
}

_DAY_PURPOSES = ("eps", "shock", "book", "cancel", "capacity")


def keyed_stream(seed: int, purpose: str, *ids: int) -> np.random.Generator:
    ss = np.random.SeedSequence(entropy=seed, spawn_key=(PURPOSE[purpose], *ids))
    return np.random.default_rng(ss)


def day_stream(seed: int, purpose: str, property_id: int, d: date) -> np.random.Generator:
    return keyed_stream(seed, purpose, property_id, d.toordinal())


@dataclass(frozen=True)
class DayStreams:
    """The generators one stay date's draws come from, one per purpose."""

    eps: np.random.Generator
    shock: np.random.Generator
    book: np.random.Generator
    cancel: np.random.Generator
    capacity: np.random.Generator

    @classmethod
    def legacy(cls, rng: np.random.Generator) -> DayStreams:
        """Every field is the SAME generator, called in the legacy order: identical legacy draws."""
        return cls(rng, rng, rng, rng, rng)

    @classmethod
    def keyed(cls, seed: int, property_id: int, d: date) -> DayStreams:
        return cls(*(day_stream(seed, p, property_id, d) for p in _DAY_PURPOSES))
