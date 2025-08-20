
import numpy as np
from microcoil_sim.physics import CoilParams, GridParams
from microcoil_sim.fields import compute_fields
from microcoil_sim.plotting import plot_field

def main():
    grid = GridParams(x_span=800e-6, y_span=800e-6, nx=161, ny=161)
    cp = CoilParams(geometry="V", arm_length=200e-6, opening_angle_deg=60.0,
                    turns=1, turn_spacing=20e-6,
                    current_A=0.1, freq_Hz=5000.0,
                    segment_ds=2e-6, z_height=50e-6)

    res = compute_fields(cp, grid)
    X, Y = np.meshgrid(res["x"], res["y"], indexing='xy')
    plot_field(X, Y, np.linalg.norm(res["B"], axis=2), f"V-coil |B| at z={cp.z_height*1e6:.0f} µm", "V_B.png")
    plot_field(X, Y, res["E_peak"], f"V-coil |E|_peak (I0={cp.current_A} A, f={cp.freq_Hz/1e3:.1f} kHz)", "V_E.png")

if __name__ == "__main__":
    main()
