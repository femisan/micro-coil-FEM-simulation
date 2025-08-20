
import json
import numpy as np
from microcoil_sim.physics import CoilParams
from microcoil_sim.axon import evaluate_axons_in_plane, plot_axons_activation_in_plane, plot_af_heatmap_in_plane

def main():
    cp = CoilParams(geometry="V", arm_length=200e-6, opening_angle_deg=60.0,
                    turns=1, turn_spacing=20e-6,
                    current_A=0.1, freq_Hz=5000.0, segment_ds=2e-6, z_height=50e-6)

    n_ax = 15
    dx = 80e-6
    x_positions = (np.arange(n_ax) - (n_ax-1)/2.0) * dx

    y, Ey, AF, AFmax, activated_mask, thr = evaluate_axons_in_plane(
        cp, x_positions, z_fixed=50e-6, y_span=600e-6, ny=241,
        af_threshold_mode="fraction_of_global_max", af_threshold_value=0.35
    )

    metrics = {
        "x_positions_um": (x_positions*1e6).tolist(),
        "AFmax_per_axon": AFmax.tolist(),
        "threshold_used": float(thr),
        "activated_flags": [bool(v) for v in activated_mask]
    }
    with open("axon_activation_inplane_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    plot_axons_activation_in_plane(x_positions, y, activated_mask, cp,
                                   title="In-plane axon array under V-coil (AF threshold)",
                                   fname="axon_activation_inplane_sketch.png")
    plot_af_heatmap_in_plane(x_positions, y, AF, "axon_AF_inplane_heatmap.png")

if __name__ == "__main__":
    main()
