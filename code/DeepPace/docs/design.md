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

## 12. Decisions

### 2026-10-28: publish the optional price-demand simulator

- Preserve disabled-mode constants serialization and the legacy generator hash.
- Construct offered prices from public demand forecasts rather than hidden demand.
- Normalize the own-price response at each property's ordinary offered price.
- Keep competitor deviations and price interventions in independent keyed streams.
- Validate pricing neutrality, pairing, information boundaries, schema and accounting
  with the simulator test suite.
- Publish simulator code and documentation only; evaluation code and tests remain local.
