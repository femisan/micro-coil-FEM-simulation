
import numpy as np
import matplotlib.pyplot as plt
from microcoil_sim.physics import CoilParams
from microcoil_sim.axon import evaluate_axons_in_plane

def main():
    # Coil parameters
    cp = CoilParams(geometry="V", arm_length=200e-6, opening_angle_deg=60.0,
                    turns=1, turn_spacing=20e-6,
                    current_A=0.015,  # 15 mA
                    freq_Hz=5000.0, segment_ds=2e-6, z_height=50e-6)

    # Axon positions
    n_ax = 61
    dx = 20e-6
    x_positions = (np.arange(n_ax) - (n_ax-1)/2.0) * dx

    # Evaluate
    y, Ey, AF, AFmax, activated_mask, thr = evaluate_axons_in_plane(
        cp, x_positions, z_fixed=50e-6, y_span=600e-6, ny=401,
        af_threshold_mode="absolute", af_threshold_value=1.1e4  # 11 kV/m^2
    )

    # Plot mask of suprathreshold region
    mask = np.abs(AF) > 1.1e4
    X, Y = np.meshgrid(x_positions*1e6, y*1e6, indexing='xy')
    plt.figure(figsize=(6,4), dpi=160)
    plt.pcolormesh(X, Y, mask.T, shading='auto')
    plt.xlabel("x (µm)")
    plt.ylabel("y (µm)")
    plt.title("Regions where |∂Ey/∂y| > 11 kV/m² (I0=15 mA, f=5 kHz)")
    plt.colorbar(label="Above threshold (bool)")
    plt.tight_layout()
    plt.savefig("AF_suprathreshold_mask.png", bbox_inches='tight')
    plt.show()

if __name__ == "__main__":
    main()
