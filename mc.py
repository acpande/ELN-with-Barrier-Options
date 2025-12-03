import numpy as np

class MonteCarloSimulator:
    """
    Vectorised multi-asset GBM simulator
    
    """

    # ------------------------------------------------------------------
    def __init__(
        self,
        spots,
        volatilities,
        corr_matrix,
        risk_free_rate,
        dividend_yields,
        maturity,
        steps_per_year,
        n_paths,
        seed=None
    ):
        # --- core params -------------------------------------------------
        self.spots = np.asarray(spots, dtype=float)
        self.vols  = np.asarray(volatilities, dtype=float)
        self.divs  = np.asarray(dividend_yields, dtype=float)
        self.corr  = np.asarray(corr_matrix, dtype=float)

        self.r       = float(risk_free_rate)
        self.T       = float(maturity)
        self.steps_y = int(steps_per_year)
        self.n_steps = int(np.ceil(self.T * self.steps_y))
        self.n_paths = int(n_paths)
        self.n_assets = self.spots.size

        if seed is not None:
            np.random.seed(seed)

        # --- Cholesky for correlation ---------------------------------------
        self.chol = np.linalg.cholesky(self.corr)

        # --- drift & diffusion factors --------------------------
        dt = self.T / self.n_steps
        self._drifts       = (self.r - self.divs - 0.5 * self.vols**2) * dt       # (n_assets,)
        self._vol_sqrt_dt  = self.vols * np.sqrt(dt)                              # (n_assets,)

        # --- caches ----------------------------------------------------------
        self.log_paths     = None   # shape (n_paths, n_steps, n_assets)
        self.exp_log_paths = None   # exp(log_paths)

        print(f"[MC] init: {self.n_assets} assets, {self.n_paths} paths, "
              f"{self.n_steps} steps, T={self.T} yr")

    # ------------------------------------------------------------------
    def _generate_correlated_normals(self):
        Z = np.random.standard_normal((self.n_paths, self.n_steps, self.n_assets))
        # einsum: (chol_ij)(paths,steps,j) -> (paths,steps,i),took ths from internet to improve over loop based matrix calculation
        return np.einsum('ij,psj->psi', self.chol, Z)

    # ------------------------------------------------------------------
    def simulate_paths(self):
        """
        Simulate once and cache log-paths / exp(log-paths).
        Returns full price tensor of shape (n_paths, n_steps+1, n_assets).
        """
        corr_normals = self._generate_correlated_normals()                         # (paths,steps,assets)
        self.log_paths = np.cumsum(
            self._drifts + self._vol_sqrt_dt * corr_normals,
            axis=1
        )                                                                          # cumulative over time
        self.exp_log_paths = np.exp(self.log_paths)

        paths = np.empty((self.n_paths, self.n_steps + 1, self.n_assets))
        paths[:, 0, :]  = self.spots
        paths[:, 1:, :] = self.spots * self.exp_log_paths

        print(f"[MC] simulation complete → paths {paths.shape}")
        return paths

    # ------------------------------------------------------------------
    def generate_paths_for_spots(self, new_spots):
        """
        Returns:
            paths ndarray shape (n_paths, n_steps+1, n_assets)
        """
        if self.exp_log_paths is None:
            raise RuntimeError("simulate_paths() must be run once before re-using log paths.")

        new_spots = np.asarray(new_spots, dtype=float)
        paths = np.empty((self.n_paths, self.n_steps + 1, self.n_assets))
        paths[:, 0, :]  = new_spots
        paths[:, 1:, :] = new_spots * self.exp_log_paths
        return paths
