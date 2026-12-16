"""Fixed calendar for `GeneratorConstants.fixed_calendar`.

Without it, the trend and mood count days from `config.start`, events and promos are spread over
the requested window, and the competitor paths start at the window. So the same stay night comes
out different in a 2023-2025 run and a 2025-only run.

With it, these all come from one calendar (CAL_START to CAL_END) and the window is cut out of it.
The first block (2023-2025, the default window) is drawn exactly as before, so the default window
gives the same output. Later blocks use the same functions, with draws from
`streams.calendar_stream`. In the unpriced path the per-night draws still depend on the window,
because they come from one stream in order.

    calendar_anchor(config) -> date
    frame_config(config) -> SimConfig
    events_and_mood(rng, archetype_cfg, config, property_id) -> (events, mood)
    fixed_promos(promo_rng, config) -> dict[date, float]
"""

from __future__ import annotations

from dataclasses import replace
from datetime import date, timedelta

import numpy as np

from deeppace_sim.calendars import build_event_calendar, build_promo_calendar
from deeppace_sim.config import ArchetypeConfig, SimConfig
from deeppace_sim.demand import mood_path
from deeppace_sim.streams import calendar_stream

CAL_START, DEFAULT_END, CAL_END = date(2023, 1, 1), date(2025, 12, 31), date(2031, 12, 31)
EVENT_BLOCKS: tuple[tuple[date, date], ...] = (
    (CAL_START, DEFAULT_END),
    (date(2026, 1, 1), date(2028, 12, 31)),
    (date(2029, 1, 1), CAL_END),
)
# Changing these or the key in streams.calendar_stream bumps config.FIXED_CALENDAR_SCHEMA_VERSION.


def _check_window(config: SimConfig) -> None:
    default = SimConfig()
    if (default.start, default.end) != EVENT_BLOCKS[0]:
        raise RuntimeError(
            f"fixed_calendar's first block is the default SimConfig window {EVENT_BLOCKS[0]}, but "
            f"SimConfig now defaults to {default.start}..{default.end}: update calendar_frame.py"
        )
    if not (CAL_START <= config.start and config.end <= CAL_END):
        raise ValueError(
            f"fixed_calendar covers {CAL_START}..{CAL_END}; the window "
            f"{config.start}..{config.end} is outside it"
        )


def calendar_anchor(config: SimConfig) -> date:
    """Day 0 for the trend, mood and competitor paths."""
    if not config.constants.fixed_calendar:
        return config.start
    _check_window(config)
    return CAL_START


def frame_config(config: SimConfig) -> SimConfig:
    """The config the competitor paths are built on."""
    if not config.constants.fixed_calendar:
        return config
    _check_window(config)
    return replace(config, start=CAL_START, end=CAL_END)


def _fixed_mood(rng: np.random.Generator, ext: np.random.Generator, c) -> np.ndarray:
    """The default-window mood path, continued to CAL_END with innovations from `ext`."""
    n0 = (DEFAULT_END - CAL_START).days + 1
    n_cal = (CAL_END - CAL_START).days + 1
    mood0 = mood_path(rng, n0, c.mood_phi, c.mood_sigma, c.mood_burn_in)
    week = (n0 - 1) // 7  # the last week that shows in the default path
    weekly = [mood0[7 * week]]
    for z in ext.normal(0.0, 1.0, size=n_cal // 7 + 1 - week) * c.mood_sigma:  # mood_path's form
        weekly.append(c.mood_phi * weekly[-1] + z)
    return np.concatenate([mood0[: 7 * week], np.repeat(weekly, 7)])[:n_cal]


def events_and_mood(
    rng: np.random.Generator,
    archetype_cfg: ArchetypeConfig,
    config: SimConfig,
    property_id: int,
) -> tuple[dict[date, float], np.ndarray]:
    """Events in the window, and the mood path indexed from `calendar_anchor(config)`."""
    c = config.constants
    if not c.fixed_calendar:
        n_days = (config.end - config.start).days + 1
        events = build_event_calendar(rng, archetype_cfg, config.start, config.end)
        return events, mood_path(rng, n_days, c.mood_phi, c.mood_sigma, c.mood_burn_in)
    _check_window(config)
    events = build_event_calendar(rng, archetype_cfg, *EVENT_BLOCKS[0])  # same as the default run
    ext = calendar_stream(config.seed, property_id)
    mood = _fixed_mood(rng, ext, c)
    for block in EVENT_BLOCKS[1:]:
        for d, m in build_event_calendar(ext, archetype_cfg, *block).items():
            events[d] = max(events.get(d, 1.0), m)
    window = {d: m for d, m in events.items() if config.start <= d <= config.end}
    return window, mood


def fixed_promos(promo_rng: np.random.Generator, config: SimConfig) -> dict[date, float]:
    """Promos on the fixed calendar, cut to the window's booking dates (start - k_max to end)."""
    c = config.constants
    _check_window(config)
    start, end = CAL_START - timedelta(days=config.k_max), DEFAULT_END
    span, promo = end - start, {}
    while True:
        for d, m in build_promo_calendar(
            promo_rng, start, end, c.n_promos, c.promo_mult, c.promo_max_days
        ).items():
            promo[d] = max(promo.get(d, 1.0), m)
        if end >= CAL_END:
            break
        start = end + timedelta(days=1)
        end = start + span
    lo = config.start - timedelta(days=config.k_max)
    return {d: m for d, m in promo.items() if lo <= d <= config.end}
