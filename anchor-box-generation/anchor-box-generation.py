import numpy as np

def generate_anchors(feature_size: int, image_size: float, scales: list[float], aspect_ratios: list[float]) -> list[list[float]]:
    """
    Returns a list of [x1, y1, x2, y2] anchor boxes.
    """
    stride = image_size / feature_size

    idx = (np.arange(feature_size, dtype=float) + 0.5) * stride
    cy, cx = np.meshgrid(idx, idx, indexing="ij")
    cx = cx.ravel()[:, None]                     
    cy = cy.ravel()[:, None]                      

    s = np.repeat(np.asarray(scales, dtype=float), len(aspect_ratios))   
    r = np.tile(np.asarray(aspect_ratios, dtype=float), len(scales))     
    w = s * np.sqrt(r)
    h = s / np.sqrt(r)

    boxes = np.stack(
        [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=-1
    )                                             # (F*F, K, 4)

    return boxes.reshape(-1, 4).tolist()