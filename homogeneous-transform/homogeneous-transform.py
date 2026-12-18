import numpy as np

def apply_homogeneous_transform(T: list, points: list) -> np.ndarray:
    """
    Returns transformed points with shape (3,) or (N, 3).
    """
    T = np.asarray(T, dtype=float)
    P = np.asarray(points, dtype=float)
    single = P.ndim == 1                      

    P = np.atleast_2d(P)                      
    R = T[:3, :3]
    t = T[:3, 3]

    out = P @ R.T + t                        

    return out[0] if single else out