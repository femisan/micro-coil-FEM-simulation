
import numpy as np
from .physics import MU0, CoilParams, GridParams
from .geometry import make_V_polyline, make_W_polyline, generate_multiturn, discretize_polyline

def biot_savart_B(r_eval: np.ndarray, r_wire: np.ndarray, dl: np.ndarray, I: float) -> np.ndarray:
    M = r_eval.shape[0]
    B = np.zeros((M,3), dtype=float)
    for i in range(r_wire.shape[0]):
        R = r_eval - r_wire[i]
        R2 = np.sum(R**2, axis=1)
        R3 = np.power(R2, 1.5) + 1e-30
        cross = np.cross(dl[i], R)
        B += MU0*I/(4*np.pi) * (cross / R3[:,None])
    return B

def vector_potential_A(r_eval: np.ndarray, r_wire: np.ndarray, dl: np.ndarray, I: float) -> np.ndarray:
    M = r_eval.shape[0]
    A = np.zeros((M,3), dtype=float)
    for i in range(r_wire.shape[0]):
        R = r_eval - r_wire[i]
        Rmag = np.linalg.norm(R, axis=1) + 1e-30
        A += MU0*I/(4*np.pi) * (dl[i] / Rmag[:,None])
    return A

def build_coil_segments(params: CoilParams):
    if params.geometry == "V":
        base = make_V_polyline(params.arm_length, params.opening_angle_deg)
    elif params.geometry == "W":
        base = make_W_polyline(params.arm_length, params.opening_angle_deg)
    elif params.geometry == "poly":
        if not params.polyline or len(params.polyline) < 2:
            raise ValueError("For 'poly' geometry, provide at least 2 points in params.polyline")
        base = params.polyline
    else:
        raise ValueError("Unknown geometry")
    polys = generate_multiturn([base], params.turns, params.turn_spacing)
    segments = []
    for poly in polys:
        r_wire, dl = discretize_polyline(poly, params.segment_ds, z=0.0)
        segments.append((r_wire, dl))
    return segments

def compute_fields(params: CoilParams, grid: GridParams):
    x = np.linspace(-grid.x_span/2, grid.x_span/2, grid.nx)
    y = np.linspace(-grid.y_span/2, grid.y_span/2, grid.ny)
    X, Y = np.meshgrid(x, y, indexing='xy')
    Z = np.full_like(X, params.z_height)
    r_eval = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)

    segments = build_coil_segments(params)

    B_total = np.zeros((r_eval.shape[0], 3))
    A_total = np.zeros((r_eval.shape[0], 3))
    for (r_wire, dl) in segments:
        B_total += biot_savart_B(r_eval, r_wire, dl, I=1.0)
        A_total += vector_potential_A(r_eval, r_wire, dl, I=1.0)

    B = B_total.reshape(grid.ny, grid.nx, 3)
    A = A_total.reshape(grid.ny, grid.nx, 3)

    omega = 2*np.pi*params.freq_Hz
    A_mag = np.linalg.norm(A, axis=2)
    E_peak = omega * params.current_A * A_mag

    return {"x": x, "y": y, "B": B, "A": A, "A_mag": A_mag, "E_peak": E_peak, "params": params, "grid": grid}

def compute_E_at_points(params: CoilParams, points_xyz: np.ndarray) -> np.ndarray:
    segments = build_coil_segments(params)
    A_total = np.zeros_like(points_xyz, dtype=float)
    for (r_wire, dl) in segments:
        A_total += vector_potential_A(points_xyz, r_wire, dl, I=1.0)
    omega = 2*np.pi*params.freq_Hz
    E_vec = omega * params.current_A * A_total
    return E_vec
