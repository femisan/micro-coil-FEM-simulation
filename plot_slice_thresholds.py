
# plot_slice_thresholds.py
import numpy as np, matplotlib.pyplot as plt, argparse

ap = argparse.ArgumentParser()
ap.add_argument("--npz", required=True)
ap.add_argument("--thr_kVpm2", type=float, default=11.0)
args = ap.parse_args()

d = np.load(args.npz)
x,y = d["x"]*1e3, d["y"]*1e3
X,Y = np.meshgrid(x,y, indexing="xy")
dExdx, dEydy = d["dExdx"], d["dEydy"]
thr = args.thr_kVpm2*1e3

plt.figure(figsize=(6,5), dpi=140)
cs1 = plt.contour(X, Y, dEydy, levels=[thr], linewidths=2)
cs2 = plt.contour(X, Y, dExdx, levels=[thr], linestyles="--", linewidths=2)
plt.xlabel("x (mm)"); plt.ylabel("y (mm)")
plt.title(f"Contours: dEy/dy (solid) and dEx/dx (dashed) > {args.thr_kVpm2:.0f} kV/m²")
plt.tight_layout(); plt.savefig("contours.png", bbox_inches="tight"); plt.show()

print("Peaks |dEx/dx|, |dEy/dy| (V/m²):", float(np.abs(dExdx).max()), float(np.abs(dEydy).max()))
