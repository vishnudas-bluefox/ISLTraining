"""
Enhanced feature extraction for ISL hand landmark classification.

Shared by both train_model.py (training) and isl_translation.py (inference).
Converts 21 MediaPipe hand landmarks into a rich feature vector (~96 dims)
that captures finger geometry far better than raw coordinates alone.
"""

import numpy as np

# MediaPipe hand landmark indices
_WRIST = 0
_THUMB  = (1, 2, 3, 4)     # CMC, MCP, IP, TIP
_INDEX  = (5, 6, 7, 8)     # MCP, PIP, DIP, TIP
_MIDDLE = (9, 10, 11, 12)
_RING   = (13, 14, 15, 16)
_PINKY  = (17, 18, 19, 20)

_FINGERS = [_THUMB, _INDEX, _MIDDLE, _RING, _PINKY]
_TIPS = [4, 8, 12, 16, 20]
_MCPS = [1, 5, 9, 13, 17]   # thumb CMC acts as its "MCP" for direction


def landmarks_to_numpy(hand_landmarks):
    """Convert MediaPipe landmark list (with .x/.y/.z) to (21, 3) array."""
    return np.array([(lm.x, lm.y, lm.z) for lm in hand_landmarks],
                    dtype=np.float32)


def _angle_between(v1, v2):
    """Angle in radians between two vectors (clamped for numerical safety)."""
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 < 1e-8 or n2 < 1e-8:
        return 0.0
    cos = np.dot(v1, v2) / (n1 * n2)
    return float(np.arccos(np.clip(cos, -1.0, 1.0)))


def extract_features(lms: np.ndarray) -> np.ndarray:
    """
    Build a feature vector from a (21, 3) landmark array.

    Features (total ~96):
      - 63  normalized landmark coords (wrist-relative, scale-invariant)
      - 10  pairwise fingertip distances
      -  5  finger curl angles (at PIP / IP joint)
      -  5  finger DIP curl angles
      -  4  finger spread angles (adjacent finger directions)
      -  4  thumb-to-fingertip distances
      -  5  finger extension ratios
    """
    wrist = lms[_WRIST]
    scale = np.linalg.norm(lms[9] - wrist) + 1e-6
    normed = (lms - wrist) / scale

    # 1) Flattened normalized landmarks (63)
    flat = normed.flatten()

    # 2) Pairwise fingertip distances (10 = C(5,2))
    tips = normed[_TIPS]
    tip_dists = []
    for i in range(5):
        for j in range(i + 1, 5):
            tip_dists.append(np.linalg.norm(tips[i] - tips[j]))
    tip_dists = np.array(tip_dists, dtype=np.float32)

    # 3) Finger curl angles at PIP/IP joint (5)
    #    Angle formed by MCP->PIP and DIP->PIP vectors
    curl_angles = []
    for mcp_i, pip_i, dip_i, _ in _FINGERS:
        v1 = normed[mcp_i] - normed[pip_i]
        v2 = normed[dip_i] - normed[pip_i]
        curl_angles.append(_angle_between(v1, v2))
    curl_angles = np.array(curl_angles, dtype=np.float32)

    # 4) DIP curl angles (5)
    #    Angle formed by PIP->DIP and TIP->DIP vectors
    dip_angles = []
    for _, pip_i, dip_i, tip_i in _FINGERS:
        v1 = normed[pip_i] - normed[dip_i]
        v2 = normed[tip_i] - normed[dip_i]
        dip_angles.append(_angle_between(v1, v2))
    dip_angles = np.array(dip_angles, dtype=np.float32)

    # 5) Finger spread angles (4 adjacent pairs)
    #    Angle between direction vectors of adjacent fingers (MCP->TIP)
    spread_angles = []
    for k in range(4):
        dir_a = normed[_TIPS[k]] - normed[_MCPS[k]]
        dir_b = normed[_TIPS[k + 1]] - normed[_MCPS[k + 1]]
        spread_angles.append(_angle_between(dir_a, dir_b))
    spread_angles = np.array(spread_angles, dtype=np.float32)

    # 6) Thumb-tip to other fingertip distances (4)
    thumb_tip = normed[4]
    thumb_dists = np.array([
        np.linalg.norm(thumb_tip - normed[t]) for t in [8, 12, 16, 20]
    ], dtype=np.float32)

    # 7) Finger extension ratios (5)
    #    tip-to-wrist distance / MCP-to-wrist distance
    ext_ratios = []
    for mcp_i, _, _, tip_i in _FINGERS:
        d_tip = np.linalg.norm(normed[tip_i])
        d_mcp = np.linalg.norm(normed[mcp_i]) + 1e-6
        ext_ratios.append(d_tip / d_mcp)
    ext_ratios = np.array(ext_ratios, dtype=np.float32)

    return np.concatenate([
        flat,           # 63
        tip_dists,      # 10
        curl_angles,    #  5
        dip_angles,     #  5
        spread_angles,  #  4
        thumb_dists,    #  4
        ext_ratios,     #  5
    ])  # total = 96


FEATURE_DIM = 96
