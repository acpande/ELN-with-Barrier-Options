import numpy as np


# Exceptions
# ---------------------------------------------------------------------
class ParameterError(Exception):
    """A general-purpose error for when something's off with the input parameters."""

class CorrelationShapeError(ParameterError):
    """Specifically for when the correlation matrix is the wrong size for our basket."""

class CorrelationPSDWarning(RuntimeWarning):
    """Just a heads-up that the correlation matrix wasn't perfectly positive semi-definite, so we fixed it."""

class VolatilityError(ParameterError):
    """For when we get a zero or negative volatility, which doesn't make sense financially."""

class BarrierDirectionError(ParameterError):
    """Raised if the barrier direction isn't one of the approved terms, like 'StrictlyUp' or 'StrictlyDown'."""


# Validators
# ---------------------------------------------------------------------

def validate_corr_matrix(corr: np.ndarray, n_assets: int):
    """Checks if the correlation matrix looks right, both in size and mathematical properties."""
    # does the matrix shape match the number of stocks?
    if corr.shape != (n_assets, n_assets):
        raise CorrelationShapeError(
            f"Correlation matrix shape {corr.shape} mismatches asset count {n_assets}")
    
    # valid correlation matrix can't have negative eigenvalues.
    eigvals = np.linalg.eigvals(corr)
    # We'll allow for tiny numerical errors, but if any eigenvalue is truly negative, we need to fix it.
    if (eigvals < -1e-8).any():
        import warnings
        # we're making a small adjustment.
        warnings.warn("Correlation matrix is not positive semidefinite; clipping eigenvalues.",
                      CorrelationPSDWarning)
        
        corr[:] = _make_psd(corr)
    print("[Validation] Correlation matrix validated (shape & PSD)")


def _make_psd(matrix):
    """A little helper to find the closest valid (PSD) matrix if the input isn't quite right."""
    # We break the matrix down into its core components (eigenvalues and eigenvectors).
    eigvals, eigvecs = np.linalg.eigh(matrix)
    # We snip off any negative values, setting them to zero.
    eigvals_clipped = np.clip(eigvals, 0, None)
    # Then we rebuild the matrix. It's now guaranteed to be positive semi-definite.
    return eigvecs @ np.diag(eigvals_clipped) @ eigvecs.T


def validate_volatilities(vols: np.ndarray, asset_names=None):
    """Makes sure all volatilities are positive, because a negative volatility is meaningless."""
    if (vols <= 0).any():
        # If we find a problem, let's be helpful and point out which stock has the bad value.
        bad = np.where(vols <= 0)[0]
        names = [asset_names[i] if asset_names is not None else str(i) for i in bad]
        raise VolatilityError(f"Non-positive vol(s) detected for asset(s): {names}")
    print("[Validation] All volatilities > 0")


def validate_barrier_dirs(barrier_dirs, valid_dirs={"StrictlyDown", "StrictlyUp"}):
    """Checks to make sure the barrier direction strings are ones we actually recognize."""
    # Find any directions in our list that aren't in the set of approved directions.
    bad = [bd for bd in barrier_dirs if bd not in valid_dirs]
    if bad:
        # If we found any bad ones, raise an error and tell the user what went wrong.
        raise BarrierDirectionError(f"Invalid barrier_direction(s): {bad}. Must be one of {valid_dirs}")
    print("[Validation] Barrier directions OK ->", barrier_dirs)
