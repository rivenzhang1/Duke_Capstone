# DeepPace simulator engineering notes

This document records the simulator changes published in this checkout.
The pricing contract is in [price-elasticity-design-v3.md](price-elasticity-design-v3.md)
and the dataset contract is in [simulation-spec.md](simulation-spec.md).

## Optional pricing architecture

Pricing is gated by `GeneratorConstants.elasticity_enabled`, default false.
`price.py` constructs public-information price anchors, competitor paths and
response multipliers. `streams.py` isolates per-property/stay-date random streams
so changing a price policy does not change the underlying demand innovations.
`generate.py` applies the response exactly once before booking increments are drawn.
Capacity admission and cancellations determine final occupancy; `curve.py` tracks
revenue using the prices of admitted bookings and their original cancellation values.
`writer.py` separates observed prices/revenue from pricing ground truth.

## Opt-in corrections

Two switches in `GeneratorConstants`, both off by default. When off they are not in the snapshot
or the hash, so default runs give the same output and hash as before.

- `one_class_cancel_slots`: in the one-class walk, a partly accepted day keeps only cancellations
  of bookings it accepted (the two-class slot rule). Before, a day could lose more rooms than it
  booked.
- `fixed_calendar`: trend, mood, events, promos and competitor paths come from one calendar,
  2023-2031 (`calendar_frame.py`), and the window is cut out of it. Before, these depended on
  `config.start`. The default window gives the same output either way. The episode, writer and
  recovery checks all follow the switch.

Details: [validation-2026-12.md](validation-2026-12.md).

## 12. Decisions

### 2026-10-28: publish the optional price-demand simulator

- Preserve disabled-mode constants serialization and the legacy generator hash.
- Construct offered prices from public demand forecasts rather than hidden demand.
- Normalize the own-price response at each property's ordinary offered price.
- Keep competitor deviations and price interventions in independent keyed streams.
- Validate pricing neutrality, pairing, information boundaries, schema and accounting
  with the simulator test suite.
- Publish simulator code and documentation only; evaluation code remains local
  (simulator tests ship in `tests/` since 2026-12-16).

### 2026-12-16: add two opt-in corrections

- Add `one_class_cancel_slots` and `fixed_calendar`, off by default, out of the hash when off.
- Checked: with both off, output and hashes match the previous version.
- Move `test_two_class.py` to `tests/`; add tests for the switches.
- Add the `rl` extra (gymnasium).
- Modeling questions are listed in [validation-2026-12.md](validation-2026-12.md), not changed in code.
