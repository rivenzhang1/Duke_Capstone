# Validation notes, December 2026

Checks on commit `f0de1bc` by the Duke capstone simulation team. Numbers are from 30 hotels,
2023-2024 (21,930 nights), seed 20260909. A second seed gave the same results.

## 1. Added as switches

**`one_class_cancel_slots`.** In the one-class walk, a partly accepted day could lose more rooms
than it booked: 801 days on 629 nights (2.9%); seed 2: 603 days. With the switch on: 0.
Revenue changes by +0.003%.

**`fixed_calendar`.** We ran every 2025 night twice: inside 2023-2025 and as 2025 only
(two classes, 10,950 nights).

| Same in both runs | Off | On |
|---|---|---|
| Expected demand | 0% | 100% |
| Revenue | 0% | 100% |
| Event nights (2025) | 18 vs 128, none shared | 18 in both |

With the switch on, the default window gives the same output as with it off.

## 2. Ready for a later change

- Binomial upgrade attempts. Now attempts = floor(0.5 x rejected), so one rejected guest is never
  upgraded. A binomial draw gives 3.2% more upgrades.
- Separate random streams per DTA. This makes paired price tests about 10x less noisy, but our
  version is 10x slower.

## 3. Questions for the model owner

1. Cross-class effect: if it means guests switching class, total guests should stay the same.
   Right now pricing premium x1.5 adds 3.3% to total requests.
2. Should standard and premium demand shocks be correlated? They are independent now.
3. Class price multipliers (0.82, 1.30) average 0.88 of the base rate. Is that intended?
4. Upgrades: 61% happen 30+ days before arrival, and upgraded guests never move back. Is that
   how it should work?
5. Should premium rooms sell like standard rooms?
6. RL: a discount of 0.97 per day values a booking 30 days out at 0.40. Use 0.999 or 1, and use
   the same value for shaping.
