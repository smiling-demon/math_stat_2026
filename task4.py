import numpy as np

def find_mean_and_median(X):
    return np.mean(X), np.median(X)

def find_variance_and_std(X, ddof=0):
    return np.var(X, ddof), np.std(X, ddof)

def find_asymmetry_and_excess(X):
    n = len(X)
    M = (X - np.mean(X)) / np.std(X, ddof=1)
    A = n / ((n - 1) * (n - 2)) * np.sum(M ** 3)
    E = n * (n + 1) / ((n - 1) * (n - 2) * (n - 3)) * np.sum(M ** 4) - 3 * (n - 1) ** 2 / ((n - 2) * (n - 3))
    return A, E
