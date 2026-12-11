import numpy as np

def positional_encoding(seq_len: int, d_model: int, base: float = 10000.0) -> np.ndarray:
    """
    Returns a NumPy array of shape (seq_len, d_model).
    """
    pos = np.arange(seq_len, dtype=float)[:, None]                         
    inv_freq = base ** (-np.arange(0, d_model, 2, dtype=float) / d_model)  

    angles = pos * inv_freq                                                

    pe = np.empty((seq_len, d_model), dtype=float)
    np.sin(angles, out=pe[:, 0::2])                      
    np.cos(angles[:, : d_model // 2], out=pe[:, 1::2])   
    return pe