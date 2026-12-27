import numpy as np
from scipy.stats import norm, binom

def confidence_interval(X, p, method="normal", alpha=0.05):
    n = len(X)
    X = np.sort(X)

    if method == "asymptotic":
        z = norm.ppf(1 - alpha / 2)
        k1 = int(np.floor(n * p - z * np.sqrt(n * p * (1 - p))))
        k2 = int(np.ceil(n * p + z * np.sqrt(n * p * (1 - p))))

    elif method == "exact":
        k1 = int(binom.ppf(alpha / 2, n, p))
        k2 = int(binom.ppf(1 - alpha / 2, n, p))

    else:
        raise ValueError("Must be either 'asymptotic' or 'exact'")

    k1 = max(1, k1)
    k2 = min(n, k2)

    return X[k1 - 1], X[k2 - 1]
