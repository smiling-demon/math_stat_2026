import numpy as np
from scipy.optimize import minimize

def MLE(pdf, x, p0):
    return minimize(lambda p: -np.sum(np.log(pdf(x, p))), p0).x
