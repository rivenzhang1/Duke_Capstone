# Optional price-demand mechanism

## Information boundary and interventions

`price_stay_date` receives calendar features, event occurrence, property capacity,
base ADR and public pricing inputs. It does not receive hidden demand innovations,
pace shocks, realized on-books or sampled event strength. The ordinary price
anchor uses the public occupancy forecast and a stable property price position.
The public reference price uses base ADR and damped day-of-week/month effects.

A `PricePolicy` maps property ID, stay date and DTA grid to finite positive
offered-price multipliers. `RandomizedPolicy` draws log-uniform interventions per
property/stay-date/DTA band (0-7, 8-30, 31-90, 91+). Keyed purpose-specific streams
keep price interventions independent of the underlying demand innovations.

## Own-price response

With purchase shape `a`, reference elasticity `beta_ref(k)` and public reference
price `P_ref`, set:

```
W(k) = P_ref * ((a - beta_ref(k)) / beta_ref(k)) ** (1/a)
S(P) = 1 / (1 + (P/W)**a)
P_offer = P_anchor * policy_mult
m_own = S(P_offer) / S(P_anchor)
```

At the ordinary price, `m_own=1` exactly. Reference elasticity is configured at
the public reference price, not every property's price. At actual price `P`, its
point elasticity magnitude is `a*x/(1+x)`, where `x=(P/W)**a`.
There is no positive demand floor at high prices.

## Competitor response and intensity

The competitor index combines stationary booking-date market and property-set
log-AR(1) paths with a property/stay-date path. The lognormal mean correction
centers its arithmetic mean at one. For competitor index `r`, slope `gamma(k)`
and response scale `b`:

```
m_comp = exp(gamma(k) * b * tanh(log(r)/b))
nu(k) = nu_base(k) * m_own(k) * m_comp(k)
```

`m_comp=1` at a neutral competitor index. Competitor prices are observed; their
ordinary anchors and deviations belong to ground truth.

## Transaction accounting and outputs

Booking requests are drawn from `nu`, then admitted in time order subject to
capacity. Revenue uses each admitted booking's offered price. Cancellations
reverse revenue at that booking's original price. Final room revenue is net of
valid cancellations. Offered price is distinct from transaction-based booked ADR.

`writer.py` persists observed price/revenue columns separately from pricing truth
and records the enabled schema and stream layout in config metadata.

## Validation

The local simulator test suite checks response math, legacy hash/config safety,
neutrality, paired demand, intervention locality, window stability, hidden-demand
information boundaries, accounting and output schemas. All 19 checks passed before
preparing this change. The test suite is maintained in the local development checkout.
