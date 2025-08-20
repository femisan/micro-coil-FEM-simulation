
# Extended FEM (5 kHz sine) with multiple coil paths

## Files
- `graymatter_box.geo` — 4×4×4 mm gray-matter cube
- `fem_graymatter_phi.py` — FEM solver with coil shapes: `rect_single`, `v_single`, `w_single`, `v_double`, `w_double`
- `plot_slice_thresholds.py` — quick plot of >11 kV/m² contours and peak metrics

## Steps
```bash
# 1) Mesh
gmsh -3 graymatter_box.geo -o graymatter_box.msh

# 2) Solve (examples, 5 kHz sine)
python fem_graymatter_phi.py --mesh graymatter_box.msh --shape v_single --I_mA 1 --freq_kHz 5 --out_prefix v_single_1mA
python fem_graymatter_phi.py --mesh graymatter_box.msh --shape w_single --I_mA 1 --freq_kHz 5 --out_prefix w_single_1mA
python fem_graymatter_phi.py --mesh graymatter_box.msh --shape rect_single --I_mA 1 --freq_kHz 5 --out_prefix rect_single_1mA
python fem_graymatter_phi.py --mesh graymatter_box.msh --shape v_double --I_mA 1 --freq_kHz 5 --double_gap_um 40 --out_prefix v_double_1mA
python fem_graymatter_phi.py --mesh graymatter_box.msh --shape w_double --I_mA 1 --freq_kHz 5 --double_gap_um 40 --out_prefix w_double_1mA

# 3) Contours at z=15 µm
python plot_slice_thresholds.py --npz v_single_1mA_slice_z15um.npz --thr_kVpm2 11
```

## Notes
- Coil polylines live in the solver and feed the impressed `-dA/dt` term.
- Cross-section (10×2 µm) is negligible in filament-A for field *shape*；若需考虑电阻/集肤或厚度耦合，可转为实体线圈并用矢量位A-φ耦合的频域公式。
- 参数默认匹配论文注释（V/W 顶宽 70 µm，高 140 µm；矩形 90×820 µm；双回路中心距默认 40 µm）。
