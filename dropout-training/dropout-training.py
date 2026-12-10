import numpy as np

def dropout(
    x: list,
    p: float = 0.5,
    rng: np.random.Generator = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns (output, dropout_pattern) as NumPy arrays matching the shape of x.
    """
    # Write code here
    x = np.asarray(x, dtype = float)

    u = rng.random(x.shape) if rng is not None else np.random.random(x.shape)

    keep = u < (1.0 - p)

    dropout_pattern = keep.astype(float) / (1.0 - p)

    output = x * dropout_pattern

    return output, dropout_pattern