import numpy as np
from scipy.stats import norm, t

def confidence_interval(X, method="normal", alpha=0.05, sigma=None, a=None, b=None):
    n = len(X)
    mean = np.mean(X)

    if method == "normal":
        z = norm.ppf(1 - alpha / 2)
        return mean - z * sigma / np.sqrt(n), mean + z * sigma / np.sqrt(n)

    elif method == "student":
        s = np.std(X, ddof=1)
        t0 = t.ppf(1 - alpha / 2, df=n - 1)
        return mean - t0 * s / np.sqrt(n), mean + t0 * s / np.sqrt(n)

    elif "hora-hora":
        D = np.sqrt(-np.log(1 - alpha / 2) / (2 * n)) - 1 / (6 * n)
        return mean - (b - a) * D, mean + (b - a) * D

    else:
        raise ValueError("method must be one of 'normal', 'student', or 'hora-hora'")
