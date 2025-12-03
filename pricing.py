import numpy as np
from utils import ParameterLoader, generate_observation_dates
from mc import MonteCarloSimulator
from reverse_knockin_P1 import ReverseKnockInPayoff

class PricingEngine:
    def __init__(self, param_file_path):
        # Load and validate parameters
        loader = ParameterLoader(param_file_path)
        self.params = loader.load()

        # Generate observation dates
        tenor = self.params['simulation']['tenor_years']
        obs_cfg = self.params['barrier_observation']
        freq = obs_cfg.get('observation_frequency', 'monthly')
        custom = obs_cfg.get('custom_observation_dates', [])
        self.obs_dates = generate_observation_dates(tenor, freq, custom)

        # Extract simulation inputs
        basket = self.params['basket']['assets']
        spots = [a['spot'] for a in basket]
        vols = [a['volatility'] for a in basket]
        divs = [a['dividend_yield'] for a in basket]
        corr = self.params['market']['correlation_matrix']
        r = self.params['market']['risk_free_rate']
        maturity = tenor
        steps_per_year = self.params['simulation']['steps_per_year']
        n_paths = self.params['simulation']['n_paths']
        seed = self.params['simulation'].get('seed')

        # Initialize Monte Carlo simulator
        self.mc_simulator = MonteCarloSimulator(
            spots, vols, corr, r, divs,
            maturity, steps_per_year,
            n_paths, seed
        )

        # Initialize payoff calculator
        self.payoff_calc = ReverseKnockInPayoff(self.params, self.obs_dates)

    def price(self):
        # Simulate paths
        paths = self.mc_simulator.simulate_paths()

        # Compute pathwise payoffs
        payoffs = self.payoff_calc.compute_payoff(paths)
        print(f"[PricingEngine] Sample payoffs (first 5 paths): {payoffs[:5]}")
        
        # compute per-path barrier-hit flags
        flags = self.payoff_calc._compute_barrier_flags(paths)  
        path_knockin = flags.any(axis=1)
        p_hit = path_knockin.mean()
        r = self.params['market']['risk_free_rate']
        T = self.params['simulation']['tenor_years']
        pv = np.exp(-r * T)
        notional = self.params['notional']
        avg_coupon = self.payoff_calc.coupon_rate * notional * pv
        avg_equity = payoffs[~path_knockin].mean()
        print(f"P(barrier hit) ≈ {p_hit:.2%}")
        print(f"Avg coupon-leg PV ≈ ${avg_coupon:,.0f}")
        print(f"Avg equity-leg PV ≈ ${avg_equity:,.0f}")
        
        # Discount payoffs
        r = self.params['market']['risk_free_rate']
        T = self.params['simulation']['tenor_years']
        discount_factor = np.exp(-r * T)
        discounted = payoffs * discount_factor
        print(f"[PricingEngine] Sample discounted payoffs (first 5): {discounted[:5]}")

        # Compute price as average
        price = discounted.mean()
        print(f"[PricingEngine] Estimated price (fee-free): ${price:,.2f}")
        return price



