
import numpy as np
from dataclasses import dataclass
from typing import List, Tuple

MU0 = 4e-7 * np.pi  # H/m

@dataclass
class CoilParams:
    geometry: str = "V"         # "V" or "W" or "poly"
    arm_length: float = 200e-6  # meters
    opening_angle_deg: float = 60.0  # for V and W
    turns: int = 1
    turn_spacing: float = 20e-6  # spacing between parallel turns (offset)
    current_A: float = 100e-3     # peak current (A)
    freq_Hz: float = 5e3          # drive frequency (Hz)
    segment_ds: float = 2e-6      # discretization step along wire (m)
    polyline: List[Tuple[float, float]] = None  # for custom "poly"
    z_height: float = 50e-6       # distance from coil plane to eval plane (m), z>0 into tissue

@dataclass
class GridParams:
    x_span: float = 600e-6  # total width (m)
    y_span: float = 600e-6  # total height (m)
    nx: int = 121
    ny: int = 121
