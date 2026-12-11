import numpy as np

def matrix_transpose(A: list) -> np.ndarray:
    """
    Returns the transposed matrix as a NumPy array.
    """
    A = np.asarray(A)
    N, M = A.shape

    flat = A.ravel()  

    idx = np.arange(M)[:, None] + np.arange(N)[None, :] * M

    return flat[idx]