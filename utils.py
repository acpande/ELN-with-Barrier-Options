
import yaml
import numpy as np
from typing import List, Optional  


# validators
# ------------------------------------------------------------------ #
from exception_handling import (
    validate_corr_matrix,
    validate_volatilities,
    validate_barrier_dirs,
)


class ParameterLoader:
    """
    Loads YAML parameters, validates them and returns a dictionary ready for the pricing.
    """

    def __init__(self, filepath: str):
        self.filepath = filepath
        self.params = None

    # ------------- public ------------------------------------------ #
    def load(self):
        with open(self.filepath, "r") as fh:
            self.params = yaml.safe_load(fh)
        print(f"[ParameterLoader] Loaded {self.filepath}")
        self._validate()
        print("[ParameterLoader] Validation successful\n")
        return self.params

    # ------------- private ----------------------------------------- #
    def _validate(self):
        basket = self.params["basket"]["assets"]
        n_assets = len(basket)

        # (1) correlation matrix
        corr = np.array(self.params["market"]["correlation_matrix"], dtype=float)
        validate_corr_matrix(corr, n_assets)

        # (2) volatilities
        vols = np.array([a["volatility"] for a in basket], dtype=float)
        names = [a["name"] for a in basket]
        validate_volatilities(vols, names)

        # (3) barrier directions
        barrier_dirs = [a["barrier_direction"] for a in basket]
        validate_barrier_dirs(barrier_dirs)


# ------------------------------------------------------------------ #
def generate_observation_dates(
    tenor_years: float,
    frequency: str = "monthly",
    custom_dates: Optional[List[float]] = None,
) -> List[float]:
    """
    Build a list of observation times (fractions of a year).
    
    Returns
    -------
    list[float] – strictly increasing observation 
    """
    print(
        f"[generate_observation_dates] tenor={tenor_years}, "
        f"frequency='{frequency}', custom_dates={custom_dates}"
    )

    if frequency == "monthly":
        n_obs = int(12 * tenor_years)
        dates = [(i + 1) / 12 for i in range(n_obs)]

    elif frequency == "quarterly":
        n_obs = int(4 * tenor_years)
        dates = [(i + 1) / 4 for i in range(n_obs)]

    elif frequency == "custom":
        if not custom_dates:
            raise ValueError(
                "For 'custom' frequency you must supply custom_dates as a list."
            )
        dates = list(custom_dates)

    else:
        raise ValueError(f"Unsupported observation frequency '{frequency}'")

    # Ensure no date exceeds tenor (rounding protection)
    dates = [min(d, tenor_years) for d in dates]

    #print(f"[generate_observation_dates] Generated {len(dates)} dates -> {dates[:5]} ...\n")
    return dates
