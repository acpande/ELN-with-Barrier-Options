import numpy as np

class ReverseKnockInPayoff:
    def __init__(self, params, observation_dates):
        # Payoff and barrier parameters
        self.coupon_rate = params['payoff']['coupon_rate']
        self.participation = params['payoff']['participation']
        self.assets = params['basket']['assets']
        self.weights = np.array([a['weight'] for a in self.assets])
        self.barrier_levels = np.array([a['barrier_level'] for a in self.assets])
        self.barrier_dirs = [a['barrier_direction'] for a in self.assets]
        # Averaging periods
        self.initial_days = params['averaging_periods']['initial_days']
        self.final_days = params['averaging_periods']['final_days']
        # Observation dates in year fractions
        self.obs_dates = observation_dates
        self.tenor = params['simulation']['tenor_years']
        self.steps_per_year = params['simulation']['steps_per_year']
        self.n_steps = int(np.ceil(self.tenor * self.steps_per_year))
        #Notional
        self.notional    = params["notional"]

        #print(f"[ReverseKnockInPayoff] Initialized with coupon_rate={self.coupon_rate}, participation={self.participation}")
        #print(f"[ReverseKnockInPayoff] Averaging periods: initial_days={self.initial_days}, final_days={self.final_days}")
        #print(f"[ReverseKnockInPayoff] Observation dates (fractions): {self.obs_dates}")

    def _compute_initial_final_avg(self, paths):
        # paths: (n_paths, n_steps+1, n_assets)
        # initial avg over first initial_days\        
        g = paths[:, :self.initial_days, :].mean(axis=1)  # shape (n_paths, n_assets)
        # final avg over last final_days
        n = paths[:, -self.final_days:, :].mean(axis=1)
        #print(f"[ReverseKnockInPayoff] Computed initial avg g shape {g.shape}, final avg n shape {n.shape}")
        return g, n

    def _compute_barrier_flags(self, paths):
        # Compute barrier hit flags per path and asset
        # Determine indices corresponding to obs_dates
        obs_indices = [min(self.n_steps, int(d * self.steps_per_year)) for d in self.obs_dates]
        # Extract prices at obs points: shape (n_paths, n_obs, n_assets)
        obs_prices = paths[:, obs_indices, :]
        n_paths, n_obs, n_assets = obs_prices.shape
        flags = np.zeros((n_paths, n_assets), dtype=bool)
        for i in range(n_assets):
            level = self.barrier_levels[i] * self.assets[i]['spot']
            if self.barrier_dirs[i] == 'StrictlyDown':
                hit = (obs_prices[:, :, i] <= level).any(axis=1)
            else:
                hit = (obs_prices[:, :, i] >= level).any(axis=1)
            flags[:, i] = hit
        #print(f"[ReverseKnockInPayoff] Barrier flags shape: {flags.shape}")
        return flags

    def compute_payoff(self, paths):
        # Compute averages
        g, n = self._compute_initial_final_avg(paths)
        # Performance ratios per asset
        m = n / g
        # Weighted basket performance ratio
        basket_ratio = np.dot(m, self.weights)
        # Barrier flags per asset
        barrier_flags = self._compute_barrier_flags(paths)
        # Overall knock-in if any asset barrier hit
        path_knockin = barrier_flags.any(axis=1)
        # Payoff per path
        # If knock-in: fixed coupon; else equity participation payoff = max(0, basket_ratio -1)*participation
        payoff = np.where(path_knockin,
                          self.coupon_rate,
                          np.maximum(0, basket_ratio - 1) * self.participation)
        #print(f"[ReverseKnockInPayoff] Computed payoffs shape: {payoff.shape}")
        return payoff * self.notional 
