# DeepPace

**Deep Learning for 2D Hotel Booking-Pace Forecasting.**

Forecast hotel demand by modelling booking history as a 2D booking-pace surface
(`arrival_date` × `DTA`) instead of collapsing it into 1D time-series features.

**Phase I — DeepPace-Sim.** A controlled synthetic hospitality dataset with realistic 2D
booking curves: DOW and seasonality, events, customer-mixture effects, compression,
cancellations, and endogenous ADR. Generated bottom-up from individual reservations with
every latent persisted, so it works as a benchmark and not just as data.

**Phase II — DeepPace-Net.** A deep forecasting architecture that consumes the pace surface
directly, evaluated against 1D baselines that see the same numbers with the geometry removed.

> simulate the booking process → learn its 2D structure → forecast future demand

## Docs


| file                      | what it is                                           |
| ------------------------- | ---------------------------------------------------- |
| `docs/design.md`          | Live engineering spec and decision log — start here |
| `docs/simulation-spec.md` | Normative Phase I dataset spec                       |
| `docs/validation-2026-12.md` | Dec 2026 checks and open questions |
| `CLAUDE.md`               | Working conventions for this repo                    |

## Setup

```bash
uv sync                    # base: simulator only, no torch
uv sync --extra net        # + torch and Chronos-2, for Phase II
uv sync --extra eval       # + lightgbm/sklearn baselines
uv sync --extra rl         # + gymnasium, for rl_env.py / rl_env_ruzhan.py
uv run pytest              # simulator tests in tests/
```

## Optional price-demand response

From `code/DeepPace`, generate the price-enabled dataset with:

```bash
uv run python -m scripts.generate_dataset --elasticity --limit 5 --bucketed-only --validate --out _data/priced
```

Add `--policy-seed 7` for randomized offered-price interventions. Without
`--elasticity`, the legacy generator and output schema remain the default.
Enabled runs include offered and competitor prices, transaction-based room
revenue, and separate pricing ground truth. See
[the pricing design](docs/price-elasticity-design-v3.md) for formulas and output contracts.
