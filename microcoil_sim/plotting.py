
import numpy as np
import matplotlib.pyplot as plt

def plot_field(X: np.ndarray, Y: np.ndarray, F: np.ndarray, title: str, fname: str):
    plt.figure(figsize=(6,5), dpi=150)
    plt.pcolormesh(X*1e6, Y*1e6, F, shading='auto')
    plt.xlabel('x (µm)')
    plt.ylabel('y (µm)')
    plt.title(title)
    cbar = plt.colorbar()
    cbar.set_label('Field amplitude (SI)')
    plt.tight_layout()
    plt.savefig(fname, bbox_inches='tight')
    plt.close()

def contour_extent(X: np.ndarray, Y: np.ndarray, F: np.ndarray, level: float, title: str, fname: str):
    plt.figure(figsize=(6,5), dpi=150)
    plt.contour(X*1e6, Y*1e6, F, levels=[level])
    plt.xlabel('x (µm)')
    plt.ylabel('y (µm)')
    plt.title(title + f" (level={level:.2e})")
    plt.tight_layout()
    plt.savefig(fname, bbox_inches='tight')
    plt.close()
