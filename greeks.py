# greeks.py

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from utils import ParameterLoader, generate_observation_dates
from mc import MonteCarloSimulator
from reverse_knockin_P1 import ReverseKnockInPayoff

class GreeksCalculator:
    """Vectorised Delta/Gamma calculator with coarse & fine bump grids and CSV/image output."""

    def __init__(self, param_file):
        # Load + validate parameters
        loader = ParameterLoader(param_file)
        self.params = loader.load()

        # Extract inputs
        self.assets   = self.params['basket']['assets']
        self.baseline = np.array([a['spot'] for a in self.assets])
        self.vols     = np.array([a['volatility'] for a in self.assets])
        self.divs     = np.array([a['dividend_yield'] for a in self.assets])
        self.corr     = self.params['market']['correlation_matrix']
        self.r        = self.params['market']['risk_free_rate']
        self.T        = self.params['simulation']['tenor_years']
        self.steps    = self.params['simulation']['steps_per_year']
        self.n_paths  = self.params['simulation']['n_paths']
        self.seed     = self.params['simulation'].get('seed')

        # Observation dates (barrier monitoring)
        obs_cfg = self.params['barrier_observation']
        freq    = obs_cfg.get('observation_frequency', 'monthly')
        custom  = obs_cfg.get('custom_observation_dates', [])
        self.obs_dates = generate_observation_dates(self.T, freq, custom)

        # One MC simulation & cache log-paths
        self.mc = MonteCarloSimulator(
            self.baseline, self.vols, self.corr,
            self.r, self.divs, self.T,
            self.steps, self.n_paths, self.seed
        )
        self.mc.simulate_paths()

        # Payoff engine
        self.payoff_calc = ReverseKnockInPayoff(self.params, self.obs_dates)

    def _price_from_paths(self, paths):
        payoffs = self.payoff_calc.compute_payoff(paths)
        discount = np.exp(-self.r * self.T)
        return discount * payoffs.mean()

    def greek_surface_for_asset(
        self, asset_idx,
        coarse_window=0.05, coarse_pts=7,
        barrier_window=0.01, barrier_pts=5
    ):
        # Base spot & barrier price
        base_spot     = self.baseline[asset_idx]
        barrier_frac  = self.assets[asset_idx]['barrier_level']
        barrier_price = base_spot * barrier_frac

        # Coarse ±5% around base spot
        coarse = base_spot * (1 + np.linspace(-coarse_window, coarse_window, coarse_pts))
        # Fine ±1% around barrier
        fine   = barrier_price * (1 + np.linspace(-barrier_window, barrier_window, barrier_pts))

        # Merge & sort unique grid points
        grid = np.unique(np.concatenate([coarse, fine]))

        # Build matrix of bumped baskets
        spot_matrix = np.tile(self.baseline, (len(grid), 1))
        spot_matrix[:, asset_idx] = grid

        # Price each bumped basket
        prices = np.array([
            self._price_from_paths(self.mc.generate_paths_for_spots(spots))
            for spots in spot_matrix
        ])

        # Finite differences
        delta = np.gradient(prices, grid)
        gamma = np.gradient(delta,  grid)
        return grid, prices, delta, gamma

    def compute_greeks(self, coarse_window=0.05, coarse_pts=7,
                       barrier_window=0.01, barrier_pts=5):
        surfaces = []
        for idx, asset in enumerate(self.assets):
            print(f"[Greeks] Computing for {asset['name']}")
            surf = self.greek_surface_for_asset(
                idx, coarse_window, coarse_pts,
                barrier_window, barrier_pts
            )
            surfaces.append(surf)
        return surfaces

    def plot_and_save_greek_surfaces(self, surfaces, output_dir="output/greeks"):
        os.makedirs(output_dir, exist_ok=True)

        # Per-asset plots + CSV
        for idx, (grid, prices, delta, gamma) in enumerate(surfaces):
            name = self.assets[idx]['name']

            # Plot
            fig, axes = plt.subplots(1, 2, figsize=(12, 4))
            axes[0].plot(grid, delta)
            axes[0].set_title(f"{name} Delta vs Spot")
            axes[0].set_xlabel("Spot"); axes[0].set_ylabel("Delta"); axes[0].grid(True)

            axes[1].plot(grid, gamma)
            axes[1].set_title(f"{name} Gamma vs Spot")
            axes[1].set_xlabel("Spot"); axes[1].set_ylabel("Gamma"); axes[1].grid(True)

            plt.tight_layout()
            img_path = os.path.join(output_dir, f"{name}_greeks.png")
            fig.savefig(img_path); plt.close(fig)
            print(f"[Greeks] Saved image → {img_path}")

            # CSV dump
            df = pd.DataFrame({'spot': grid, 'delta': delta, 'gamma': gamma})
            csv_path = os.path.join(output_dir, f"{name}_greeks.csv")
            df.to_csv(csv_path, index=False)
            print(f"[Greeks] Wrote CSV → {csv_path}")

        # Portfolio Greeks
        weights = np.array([a['weight'] for a in self.assets])
        grid    = surfaces[0][0]
        deltas  = np.vstack([s[2] for s in surfaces])
        gammas  = np.vstack([s[3] for s in surfaces])
        port_delta = weights.dot(deltas)
        port_gamma = weights.dot(gammas)

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        axes[0].plot(grid, port_delta)
        axes[0].set_title("Portfolio Delta vs Spot")
        axes[0].set_xlabel("Spot"); axes[0].set_ylabel("Delta"); axes[0].grid(True)

        axes[1].plot(grid, port_gamma)
        axes[1].set_title("Portfolio Gamma vs Spot")
        axes[1].set_xlabel("Spot"); axes[1].set_ylabel("Gamma"); axes[1].grid(True)

        plt.tight_layout()
        img_path = os.path.join(output_dir, "Portfolio_greeks.png")
        fig.savefig(img_path); plt.close(fig)
        print(f"[Greeks] Saved image → {img_path}")

        dfp = pd.DataFrame({'spot': grid, 'delta': port_delta, 'gamma': port_gamma})
        csv_path = os.path.join(output_dir, "Portfolio_greeks.csv")
        dfp.to_csv(csv_path, index=False)
        print(f"[Greeks] Wrote CSV → {csv_path}")


# if __name__ == "__main__":
#     gc = GreeksCalculator('inputs/param.yaml')
#     surfs = gc.compute_greeks()
#     gc.plot_and_save_greek_surfaces(surfs)
def greek_surface_for_portfolio(
    self,
    coarse_window=0.05, coarse_pts=7,
    barrier_window=0.01, barrier_pts=5,
    output_dir="output/greeks"
):
    """
    Computes and saves Delta/Gamma for the portfolio by bumping total basket spot.
    Output: PNG and CSV under output_dir.
    """

    import os
    import matplotlib.pyplot as plt
    import pandas as pd

    os.makedirs(output_dir, exist_ok=True)

    # ---- Portfolio info ----
    weights = np.array([a['weight'] for a in self.assets])
    baseline_spots = self.baseline
    portfolio_spot = np.dot(weights, baseline_spots)
    portfolio_barrier = 0.8 * portfolio_spot  # 80% of base

    # ---- Grid ----
    coarse = portfolio_spot * (1 + np.linspace(-coarse_window, coarse_window, coarse_pts))
    fine   = portfolio_barrier * (1 + np.linspace(-barrier_window, barrier_window, barrier_pts))
    grid   = np.unique(np.concatenate([coarse, fine]))  # 1D grid

    # ---- Build bumped portfolios ----
    spot_matrix = np.outer(grid / portfolio_spot, baseline_spots)  # (n_grid, n_assets)

    # ---- Price paths for each bump ----
    prices = np.array([
        self._price_from_paths(self.mc.generate_paths_for_spots(spots))
        for spots in spot_matrix
    ])

    # ---- Greeks ----
    delta = np.gradient(prices, grid)
    gamma = np.gradient(delta,  grid)

    # ---- Plot ----
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(grid, delta)
    axes[0].set_title("Portfolio Delta vs Spot")
    axes[0].set_xlabel("Portfolio Spot"); axes[0].set_ylabel("Delta"); axes[0].grid(True)

    axes[1].plot(grid, gamma)
    axes[1].set_title("Portfolio Gamma vs Spot")
    axes[1].set_xlabel("Portfolio Spot"); axes[1].set_ylabel("Gamma"); axes[1].grid(True)

    plt.tight_layout()
    png_path = os.path.join(output_dir, "Portfolio_greeks_bumped.png")
    fig.savefig(png_path); plt.close(fig)
    print(f"[Greeks] Saved portfolio bumped image → {png_path}")

    # ---- Save CSV ----
    df = pd.DataFrame({
        "portfolio_spot": grid,
        "delta": delta,
        "gamma": gamma
    })
    csv_path = os.path.join(output_dir, "Portfolio_greeks_bumped.csv")
    df.to_csv(csv_path, index=False)
    print(f"[Greeks] Wrote portfolio bumped CSV → {csv_path}")

    return grid, prices, delta, gamma
