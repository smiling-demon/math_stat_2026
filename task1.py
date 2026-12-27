import numpy as np

def find_cdf_and_quantile(X, p):
    X = np.sort(X)
    F = lambda t: np.mean(X <= t)
    q = X[int(np.ceil(len(X) * p)) - 1]
    return F, q
