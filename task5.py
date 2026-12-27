import numpy as np

def bootci(est, x, B=1000, alpha=0.05):
    estimates = [est(np.random.choice(x, len(x), replace=True)) for _ in range(B)]
    return np.quantile(estimates, [alpha / 2, 1 - alpha / 2])
