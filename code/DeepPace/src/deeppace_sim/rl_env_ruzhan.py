"""Gymnasium adapter for sequential DeepPace hotel pricing -- _ruzhan variant.

Copy of `rl_env.py` with two additive training-signal improvements (discussed in the
RL-improvement analysis):

1. **Potential-based reward shaping.** Each step's shaped reward is
   `r' = r + gamma * Phi(s') - Phi(s)`, where `Phi(s)` estimates the expected *remaining*
   revenue achievable from the current (dta, remaining capacity) state at anchor/neutral
   pricing, using the same deterministic demand components (`nu_base`, `m_comp`, `threshold`)
   the myopic oracle reads. By the Ng/Harada/Russell (1999) potential-based shaping theorem,
   adding `gamma*Phi(s') - Phi(s)` to every step's reward does not change the optimal policy
   (it telescopes to a per-episode constant), but gives the critic dense, step-by-step signal
   instead of waiting for cancellations/demand noise to resolve many steps later.
2. **Configurable shaping discount** (`shaping_gamma`, default 0.97) used only inside the
   `Phi` potential/shaping term -- independent of the SAC agent's own `gamma` (set via
   `TrainConfig`/CLI in `train_sac_ruzhan.py`), though in practice they should normally match.

`info["revenue"]` and all other info/metrics are **unchanged** from `rl_env.py` -- only the
second ("reward") element returned by `step()` is shaped, so `eval.py`'s revenue-based
reporting and the baseline/oracle comparisons remain apples-to-apples with the unshaped env.
"""
from dataclasses import asdict, replace
from datetime import date, timedelta

import gymnasium as gym
import numpy as np

from .interactive import BookingEpisode, default_config
from .price import cross_class_response, own_response


class DeepPaceRevenueEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        config=None,
        price_low=0.5,
        price_high=2.0,
        upgrade_action: bool = False,
        enforce_price_order: bool = True,
        shaping_gamma: float = 0.97,
        reward_shaping: bool = True,
    ):
        super().__init__()
        self.config = config or default_config()
        if not 0 < price_low < 1 < price_high:
            raise ValueError("Price bounds must straddle the neutral multiplier")
        self.price_low, self.price_high = price_low, price_high
        self.two_class = self.config.constants.n_room_classes > 1
        self.upgrade_action = bool(upgrade_action) and self.two_class
        self.enforce_price_order = bool(enforce_price_order)
        self.shaping_gamma = float(shaping_gamma)
        self.reward_shaping = bool(reward_shaping)

        if not self.two_class:
            self.action_space = gym.spaces.Box(-1, 1, shape=(1,), dtype=np.float32)
            # Observed information only; clip no values by using unbounded price/pickup ratios.
            self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(15,), dtype=np.float32)
        else:
            act_dim = 3 if self.upgrade_action else 2
            self.action_space = gym.spaces.Box(-1, 1, shape=(act_dim,), dtype=np.float32)
            self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(25,), dtype=np.float32)
        self.episode = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        scenario_seed = int(self.np_random.integers(0, 2**32))
        p = int(options.get("property_index", self.np_random.integers(self.config.n_props)))
        offset = int(self.np_random.integers((self.config.end - self.config.start).days + 1))
        d = options.get("occupancy_date", self.config.start + timedelta(days=offset))
        if isinstance(d, str):
            d = date.fromisoformat(d)
        self.episode = BookingEpisode(replace(self.config, seed=scenario_seed), p, d)
        return self._obs(), self._info()

    def _obs(self):
        e = self.episode
        h = e.history
        last = h[-1] if h else None
        dow = 2 * np.pi * e.stay_date.weekday() / 7
        season = 2 * np.pi * (e.stay_date.timetuple().tm_yday - 1) / 365.25
        if not self.two_class:
            return np.asarray([
                max(e.dta, 0) / e.config.k_max, e.on_books / e.capacity,
                (e.capacity - e.on_books) / e.capacity, e.anchor / e.base_adr,
                e.competitor_price / e.base_adr, last.price / e.base_adr if last else 1.0,
                last.accepted / e.capacity if last else 0.0,
                last.cancelled / e.capacity if last else 0.0,
                e.net_revenue / (e.on_books * e.base_adr) if e.on_books else 0.0,
                np.sin(dow), np.cos(dow), np.sin(season), np.cos(season), float(e.is_event),
                sum(x.accepted - x.cancelled for x in h[-7:]) / e.capacity,
            ], dtype=np.float32)

        return np.asarray([
            max(e.dta, 0) / e.config.k_max,
            np.sin(dow), np.cos(dow), np.sin(season), np.cos(season), float(e.is_event),
            # low class (9)
            e.on_books_low / e.capacity_low,
            (e.capacity_low - e.on_books_low) / e.capacity_low,
            e.anchor_low / e.base_adr_low,
            e.competitor_price_low / e.base_adr_low,
            last.price_low / e.base_adr_low if last else 1.0,
            last.accepted_low / e.capacity_low if last else 0.0,
            last.cancelled_low / e.capacity_low if last else 0.0,
            e.net_revenue_low / (e.on_books_low * e.base_adr_low) if e.on_books_low else 0.0,
            sum(x.accepted_low - x.cancelled_low for x in h[-7:]) / e.capacity_low,
            # high class (9)
            e.on_books_high / e.capacity_high,
            (e.capacity_high - e.on_books_high) / e.capacity_high,
            e.anchor_high / e.base_adr_high,
            e.competitor_price_high / e.base_adr_high,
            last.price_high / e.base_adr_high if last else 1.0,
            last.accepted_high / e.capacity_high if last else 0.0,
            last.cancelled_high / e.capacity_high if last else 0.0,
            e.net_revenue_high / (e.on_books_high * e.base_adr_high) if e.on_books_high else 0.0,
            sum(x.accepted_high + x.upgraded - x.cancelled_high for x in h[-7:]) / e.capacity_high,
            # upgrade spillover (1)
            last.upgraded / e.capacity_high if last else 0.0,
        ], dtype=np.float32)

    def _info(self):
        e = self.episode
        base = {
            "property_id": e.property_id, "archetype": e.archetype,
            "occ_date": e.stay_date.isoformat(),
            "capacity": e.capacity, "base_adr": e.base_adr,
            "total_revenue": e.net_revenue, "on_books": e.on_books,
            "lead_time": max(e.dta, 0),
        }
        if not self.two_class:
            return base
        return base | {
            "capacity_low": e.capacity_low, "capacity_high": e.capacity_high,
            "base_adr_low": e.base_adr_low, "base_adr_high": e.base_adr_high,
            "on_books_low": e.on_books_low, "on_books_high": e.on_books_high,
            "total_revenue_low": e.net_revenue_low, "total_revenue_high": e.net_revenue_high,
        }

    def _action_to_mult(self, val: float) -> float:
        return self.price_low + (self.price_high - self.price_low) * (float(np.clip(val, -1, 1)) + 1) / 2

    # ------------------------------------------------------------------
    # Potential-based reward shaping
    # ------------------------------------------------------------------
    def _potential_single(self) -> float:
        """Rough expected-revenue-to-go at the current (dta, remaining capacity) state.

        Sums `min(nu_base[k], remaining) * anchor_price[k]` over every DTA from the current
        one down to 0, at neutral (anchor) pricing and competitor conditions. `remaining` is
        held fixed at its *current* value for every future k (an approximation -- true
        remaining capacity would shrink as hypothetical future bookings land -- but potential
        functions need not be exact to be valid for shaping; only that they are a deterministic
        function of state). Normalised by the same denominator as the environment's own reward
        so the shaping term is on a comparable scale.
        """
        e = self.episode
        k = e.dta
        if k <= 0:
            return 0.0
        remaining = max(e.capacity - e.on_books, 0)
        if remaining <= 0:
            return 0.0
        k_grid = np.arange(0, k + 1)
        nu_base = e._nu_base[k_grid]
        anchor = e._pricing.own_anchor[k_grid]
        expected_booked = np.minimum(nu_base, remaining)
        revenue_to_go = float(np.sum(expected_booked * anchor))
        return revenue_to_go / (e.capacity * e.base_adr)

    def _potential_two_class(self) -> float:
        """Two-class analogue of `_potential_single`; upgrade spillover is ignored for
        simplicity (a deliberate approximation -- see the module/class docstring)."""
        e = self.episode
        k = e.dta
        if k <= 0:
            return 0.0
        remaining_lo = max(e.capacity_low - e.on_books_low, 0)
        remaining_hi = max(e.capacity_high - e.on_books_high, 0)
        if remaining_lo <= 0 and remaining_hi <= 0:
            return 0.0
        k_grid = np.arange(0, k + 1)
        nu_lo = e._nu_base_low[k_grid]
        nu_hi = e._nu_base_high[k_grid]
        anchor_lo = e._pricing_low.own_anchor[k_grid]
        anchor_hi = e._pricing_high.own_anchor[k_grid]
        revenue_lo = float(np.sum(np.minimum(nu_lo, remaining_lo) * anchor_lo))
        revenue_hi = float(np.sum(np.minimum(nu_hi, remaining_hi) * anchor_hi))
        denom = e.capacity_low * e.base_adr_low + e.capacity_high * e.base_adr_high
        return (revenue_lo + revenue_hi) / denom

    def _potential(self) -> float:
        return self._potential_two_class() if self.two_class else self._potential_single()

    def step(self, action):
        a = np.asarray(action, dtype=float)
        e = self.episode
        phi_before = self._potential() if self.reward_shaping else 0.0

        if not self.two_class:
            if a.shape != (1,) or not np.all(np.isfinite(a)):
                raise ValueError("Expected one finite pricing action")
            multiplier = self._action_to_mult(a[0])
            result = e.step(e.anchor * multiplier)
            reward = result.revenue / (e.capacity * e.base_adr)
            info = self._info() | asdict(result) | {"revenue": result.revenue, "price_multiplier": multiplier}
            done = e.done
            phi_after = self._potential() if (self.reward_shaping and not done) else 0.0
            shaped_reward = reward + (self.shaping_gamma * phi_after - phi_before if self.reward_shaping else 0.0)
            return self._obs(), float(shaped_reward), done, False, info

        expected_dim = 3 if self.upgrade_action else 2
        if a.shape != (expected_dim,) or not np.all(np.isfinite(a)):
            raise ValueError(f"Expected {expected_dim} finite actions")
        mult_low = self._action_to_mult(a[0])
        mult_high = self._action_to_mult(a[1])
        price_low = e.anchor_low * mult_low
        price_high = e.anchor_high * mult_high
        if self.enforce_price_order and price_high < price_low:
            price_high = price_low
        u_int = (float(np.clip(a[2], -1, 1)) + 1.0) / 2.0 if self.upgrade_action else None

        result = e.step(price_low, price_high, upgrade_intensity=u_int)
        denom = e.capacity_low * e.base_adr_low + e.capacity_high * e.base_adr_high
        reward = result.revenue / denom
        info = self._info() | asdict(result) | {
            "revenue": result.revenue,
            "price_multiplier_low": mult_low,
            "price_multiplier_high": price_high / e.anchor_high,
        }
        done = e.done
        phi_after = self._potential() if (self.reward_shaping and not done) else 0.0
        shaped_reward = reward + (self.shaping_gamma * phi_after - phi_before if self.reward_shaping else 0.0)
        return self._obs(), float(shaped_reward), done, False, info

    @property
    def neutral_action(self):
        neutral_p = 2 * (1 - self.price_low) / (self.price_high - self.price_low) - 1
        if not self.two_class:
            return np.array([neutral_p], dtype=np.float32)
        if self.upgrade_action:
            neutral_u = 2 * self.config.constants.upgrade_intensity - 1
            return np.array([neutral_p, neutral_p, neutral_u], dtype=np.float32)
        return np.array([neutral_p, neutral_p], dtype=np.float32)

    def _mult_to_action(self, mult: float) -> float:
        """Inverse of `_action_to_mult`: the action value that prices at `mult` * anchor."""
        return float(np.clip(2 * (mult - self.price_low) / (self.price_high - self.price_low) - 1, -1, 1))

    def get_baseline_action(self, obs=None):
        """Static "rack rate" baseline: always price at the calibrated own anchor (mult=1.0).

        This is a no-dynamic-pricing reference: unlike SAC/oracle it never reacts to pickup,
        pace, or competitor moves, which is exactly `neutral_action` (mult=1.0 on every class).
        """
        return self.neutral_action.copy()

    # Number of grid points per price dimension for the oracle's one-step revenue search.
    _ORACLE_GRID_1D = 41
    _ORACLE_GRID_2D = 21

    def _oracle_mult_single(self) -> float:
        """Multiplier maximising this step's expected revenue, using the true deterministic
        demand components (nu_base, m_comp, threshold) the policy itself cannot observe.

        Myopic (one step at a time, no forward-looking capacity shadow price) and uses the
        *expected* demand curve rather than the realised stochastic draw, so it is an
        approximate upper reference, not a guaranteed optimum -- same caveat as the
        closed_form MLAgentRetrospectiveOracle.
        """
        e = self.episode
        remaining = e.capacity - e.on_books
        if remaining <= 0:
            return 1.0
        k = e.dta
        anchor = float(e.anchor)
        threshold = float(e._pricing.threshold[k])
        m_comp = float(e._pricing.m_comp[k])
        nu_base = float(e._nu_base[k])
        a = e.c.purchase_shape

        grid = np.linspace(self.price_low, self.price_high, self._ORACLE_GRID_1D)
        prices = grid * anchor
        own = own_response(prices, anchor, threshold, a)
        expected_accepted = np.minimum(nu_base * own * m_comp, remaining)
        revenue = prices * expected_accepted
        return float(grid[int(np.argmax(revenue))])

    def _oracle_mult_two_class(self) -> tuple[float, float]:
        """Joint (low, high) multipliers maximising this step's expected revenue.

        Grid search over both classes' price multipliers (own + bounded cross-price response),
        including expected low->high upgrade revenue from demand the low class cannot accept.
        Same myopic/expected-demand caveat as `_oracle_mult_single`.
        """
        e = self.episode
        c = e.c
        remaining_lo = max(e.capacity_low - e.on_books_low, 0)
        remaining_hi = max(e.capacity_high - e.on_books_high, 0)
        if remaining_lo <= 0 and remaining_hi <= 0:
            return 1.0, 1.0
        k = e.dta
        anchor_lo, anchor_hi = float(e.anchor_low), float(e.anchor_high)
        threshold_lo = float(e._pricing_low.threshold[k])
        threshold_hi = float(e._pricing_high.threshold[k])
        m_comp_lo = float(e._pricing_low.m_comp[k])
        m_comp_hi = float(e._pricing_high.m_comp[k])
        nu_base_lo = float(e._nu_base_low[k])
        nu_base_hi = float(e._nu_base_high[k])
        a = c.purchase_shape

        grid = np.linspace(self.price_low, self.price_high, self._ORACLE_GRID_2D)
        mult_lo, mult_hi = np.meshgrid(grid, grid, indexing="ij")
        price_lo = mult_lo * anchor_lo
        price_hi = mult_hi * anchor_hi

        own_lo = own_response(price_lo, anchor_lo, threshold_lo, a)
        own_hi = own_response(price_hi, anchor_hi, threshold_hi, a)
        m_cross_lo, m_cross_hi = cross_class_response(
            price_lo, price_hi, anchor_lo, anchor_hi,
            c.cross_elasticity_low_from_high, c.cross_elasticity_high_from_low,
            c.cross_log_response_scale,
        )
        intensity_lo = nu_base_lo * own_lo * m_comp_lo * m_cross_lo
        intensity_hi = nu_base_hi * own_hi * m_comp_hi * m_cross_hi

        accepted_lo = np.minimum(intensity_lo, remaining_lo)
        accepted_hi = np.minimum(intensity_hi, remaining_hi)
        revenue = price_lo * accepted_lo + price_hi * accepted_hi

        if c.upgrade_enabled:
            u_int = c.upgrade_intensity
            rejected_lo = np.maximum(intensity_lo - remaining_lo, 0.0)
            avail_hi = np.maximum(remaining_hi - accepted_hi, 0.0)
            upgraded = np.minimum(np.floor(rejected_lo * u_int), avail_hi)
            credit_price = price_lo if c.upgrade_at_low_price else price_hi
            revenue = revenue + credit_price * upgraded

        best_lo, best_hi = np.unravel_index(np.argmax(revenue), revenue.shape)
        mult_lo_best = float(grid[best_lo]) if remaining_lo > 0 else 1.0
        mult_hi_best = float(grid[best_hi]) if remaining_hi > 0 else 1.0
        return mult_lo_best, mult_hi_best

    def get_oracle_action(self, obs=None):
        """Retrospective-style oracle: greedy one-step revenue maximiser using the true
        (deterministic) demand response the policy cannot observe. See `_oracle_mult_single`/
        `_oracle_mult_two_class` for the myopic/expected-demand caveats.
        """
        if not self.two_class:
            return np.array([self._mult_to_action(self._oracle_mult_single())], dtype=np.float32)
        mult_lo, mult_hi = self._oracle_mult_two_class()
        a_lo, a_hi = self._mult_to_action(mult_lo), self._mult_to_action(mult_hi)
        if self.upgrade_action:
            neutral_u = 2 * self.config.constants.upgrade_intensity - 1
            return np.array([a_lo, a_hi, neutral_u], dtype=np.float32)
        return np.array([a_lo, a_hi], dtype=np.float32)
