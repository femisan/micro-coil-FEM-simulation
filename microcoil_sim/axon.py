
import numpy as np
import matplotlib.pyplot as plt
from .physics import CoilParams
from .geometry import make_V_polyline, make_W_polyline
from .fields import compute_E_at_points

def evaluate_axons_vertical(params: CoilParams, x_positions: np.ndarray,
                            y0: float = 0.0, z_start: float = 10e-6, z_end: float = 600e-6, nz: int = 241,
                            af_threshold_mode: str = "fraction_of_global_max", af_threshold_value: float = 0.35):
    z = np.linspace(z_start, z_end, nz)
    ZZ = np.tile(z[None, :], (len(x_positions), 1))
    XX = np.tile(x_positions[:, None], (1, nz))
    YY = np.full_like(XX, y0)

    pts = np.stack([XX.ravel(), YY.ravel(), ZZ.ravel()], axis=1)
    E = compute_E_at_points(params, pts).reshape(len(x_positions), nz, 3)
    Epar = E[..., 2]  # z-direction

    dz = (z_end - z_start) / (nz - 1)
    AF = np.gradient(Epar, dz, axis=1)
    AFabs = np.abs(AF)
    AFmax = AFabs.max(axis=1)

    if af_threshold_mode == "fraction_of_global_max":
        thr = af_threshold_value * AFabs.max()
    elif af_threshold_mode == "absolute":
        thr = af_threshold_value
    else:
        raise ValueError("af_threshold_mode must be 'fraction_of_global_max' or 'absolute'")

    activated_mask = AFmax >= thr
    return z, Epar, AF, AFmax, activated_mask, thr

def evaluate_axons_in_plane(params: CoilParams, x_positions: np.ndarray,
                            z_fixed: float = 50e-6, y_span: float = 600e-6, ny: int = 241,
                            af_threshold_mode: str = "fraction_of_global_max", af_threshold_value: float = 0.35):
    y = np.linspace(-y_span/2, y_span/2, ny)
    Y = np.tile(y[None, :], (len(x_positions), 1))
    X = np.tile(x_positions[:, None], (1, ny))
    Z = np.full_like(X, z_fixed)

    pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    E = compute_E_at_points(params, pts).reshape(len(x_positions), ny, 3)
    Ey = E[..., 1]

    dy = y[1] - y[0]
    AF = np.gradient(Ey, dy, axis=1)
    AFabs = np.abs(AF)
    AFmax = AFabs.max(axis=1)

    if af_threshold_mode == "fraction_of_global_max":
        thr = af_threshold_value * AFabs.max()
    elif af_threshold_mode == "absolute":
        thr = af_threshold_value
    else:
        raise ValueError("af_threshold_mode must be 'fraction_of_global_max' or 'absolute'")

    activated_mask = AFmax >= thr
    return y, Ey, AF, AFmax, activated_mask, thr

def plot_axons_activation(x_positions, z, activated_mask, coil_params: CoilParams, title, fname):
    if coil_params.geometry == "V":
        poly = make_V_polyline(coil_params.arm_length, coil_params.opening_angle_deg)
    elif coil_params.geometry == "W":
        poly = make_W_polyline(coil_params.arm_length, coil_params.opening_angle_deg)
    else:
        poly = coil_params.polyline

    import matplotlib.pyplot as plt
    plt.figure(figsize=(6,2), dpi=160)
    for xi, act in zip(x_positions, activated_mask):
        plt.plot([xi*1e6, xi*1e6], [z[0]*1e6, z[-1]*1e6], linewidth=1.5)
    poly_um = np.array(poly) * 1e6
    plt.plot(poly_um[:,0], np.zeros_like(poly_um[:,0]), linewidth=2.0)
    plt.gca().invert_yaxis()
    plt.xlabel("x (µm)")
    plt.ylabel("depth z (µm)")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(fname, bbox_inches='tight')
    plt.close()

def plot_axons_activation_in_plane(x_positions, y, activated_mask, coil_params: CoilParams, title, fname):
    if coil_params.geometry == "V":
        poly = make_V_polyline(coil_params.arm_length, coil_params.opening_angle_deg)
    elif coil_params.geometry == "W":
        poly = make_W_polyline(coil_params.arm_length, coil_params.opening_angle_deg)
    else:
        poly = coil_params.polyline

    plt.figure(figsize=(6,2), dpi=160)
    for xi, act in zip(x_positions, activated_mask):
        plt.plot([xi*1e6, xi*1e6], [y[0]*1e6, y[-1]*1e6], linewidth=2.0)
    poly_um = np.array(poly) * 1e6
    plt.plot(poly_um[:,0], poly_um[:,1], linewidth=2.0)
    plt.xlabel("x (µm)")
    plt.ylabel("y (µm)")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(fname, bbox_inches='tight')
    plt.close()

def plot_af_heatmap(x_positions, z, AF, fname):
    X, Z = np.meshgrid(x_positions*1e6, z*1e6, indexing='xy')
    plt.figure(figsize=(6,3), dpi=160)
    plt.pcolormesh(X, Z, np.abs(AF).T, shading='auto')
    plt.gca().invert_yaxis()
    plt.xlabel("x (µm)")
    plt.ylabel("depth z (µm)")
    plt.title("|Activating function| across axon array")
    plt.colorbar(label="|AF| (a.u.)")
    plt.tight_layout()
    plt.savefig(fname, bbox_inches='tight')
    plt.close()

def plot_af_heatmap_in_plane(x_positions, y, AF, fname):
    X, Y = np.meshgrid(x_positions*1e6, y*1e6, indexing='xy')
    plt.figure(figsize=(6,3), dpi=160)
    plt.pcolormesh(X, Y, np.abs(AF).T, shading='auto')
    plt.xlabel("x (µm)")
    plt.ylabel("y (µm)")
    plt.title("|Activating function| in plane (z = const)")
    plt.colorbar(label="|AF| (a.u.)")
    plt.tight_layout()
    plt.savefig(fname, bbox_inches='tight')
    plt.close()
