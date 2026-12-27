import numpy as np

def kde(X, h=1):
    return lambda t: np.mean(np.exp(-((t - X) / h) ** 2 / 2)) / (h * np.sqrt(2 * np.pi))
