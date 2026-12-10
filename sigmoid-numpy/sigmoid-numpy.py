import numpy as np

def sigmoid(x: list | float) -> np.ndarray | float:
    """
    Returns the sigmoid value for a scalar or each element of a list.
    """
    # Write code here
    arr = np.asarray(x, dtype = float)
    e = np.exp(-np.abs(arr))
    out =  np.where(arr>=0, 1.0/(1.0+e), e /(1.0+e))
    return out