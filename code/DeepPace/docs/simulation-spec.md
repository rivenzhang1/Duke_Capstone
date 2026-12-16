# DeepPace-Sim: optional pricing dataset contract

This specification covers the opt-in pricing extension to the existing simulator.

## Default behavior

`elasticity_enabled=False` retains the legacy generator, config projection and
output schema. Its constants hash remains `b5b5ea63a970`.

## Price-enabled behavior

For every property, stay date and DTA, compute public offered and competitor
prices before drawing bookings. Multiply the pre-price booking intensity by the
own-price and competitor response once. Keep the existing chronological capacity
admission and cancellation mechanics. Rejected bookings cannot contribute valid
cancellations or revenue.

Observed outputs include `price_offer`, `comp_price`, transaction-based
`booked_adr` and room-revenue accounting. Latent anchors, thresholds, intervention
multipliers and response factors are written separately in `price_truth.parquet`.
The enabled config records its pricing schema, stream layout and scenario.
Enabled and disabled datasets must not be treated as the same output schema.

The pricing formulas and information boundary are specified in
[price-elasticity-design-v3.md](price-elasticity-design-v3.md).

## Opt-in corrections

Both off by default; when off they are not written to `config.json`.

`one_class_cancel_slots`: when a day accepts `take` of `want` requests, its cancellations are
given distinct booking slots and only those on accepted slots are kept.

`fixed_calendar`: trend and mood count from 2023-01-01; events, promos and competitor paths are
drawn on 2023-01-01 to 2031-12-31. The window must be inside that range. The written event and
promo calendars only hold dates in the window.
