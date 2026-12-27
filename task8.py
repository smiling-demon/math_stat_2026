import numpy as np
from scipy.stats import chi2

def confidence_interval(X, variable="var", method="chi2", alpha=0.05, B=1000):
    n = len(X)

    if method == "chi2":
        var = np.var(X, ddof=1)
        l = var * (n - 1) / chi2.ppf(1 - alpha / 2, n - 1)
        r = var * (n - 1) / chi2.ppf(alpha / 2, n - 1)

    elif method == "bootstrep":
        estimates = [np.var(np.random.choice(X, n, replace=True), ddof=1) for _ in range(B)]
        l, r = np.quantile(estimates, [alpha / 2, 1 - alpha / 2])

    else:
        raise ValueError("method must be one of 'chi2' or 'bootstrep'")

    if variable == "var":
        return l, r
    elif variable == "std":
        return np.sqrt(l), np.sqrt(r)
    else:
        raise ValueError("method must be one of 'var' or 'std'")
