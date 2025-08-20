
from .physics import MU0, CoilParams, GridParams
from .geometry import make_V_polyline, make_W_polyline, offset_polyline, generate_multiturn, discretize_polyline
from .fields import build_coil_segments, biot_savart_B, vector_potential_A, compute_fields, compute_E_at_points
from .axon import evaluate_axons_vertical, evaluate_axons_in_plane, plot_axons_activation, plot_axons_activation_in_plane, plot_af_heatmap, plot_af_heatmap_in_plane
from .plotting import plot_field, contour_extent
