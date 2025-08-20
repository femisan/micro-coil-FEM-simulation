
import numpy as np
from typing import List, Tuple

def make_V_polyline(arm_length: float, opening_angle_deg: float) -> List[Tuple[float,float]]:
    theta = np.deg2rad(opening_angle_deg/2.0)
    p0 = (0.0, 0.0)
    p1 = ( arm_length*np.sin(theta),  arm_length*np.cos(theta))
    p2 = (-arm_length*np.sin(theta),  arm_length*np.cos(theta))
    return [p2, p0, p1]

def make_W_polyline(arm_length: float, opening_angle_deg: float) -> List[Tuple[float,float]]:
    theta = np.deg2rad(opening_angle_deg/2.0)
    L = arm_length
    p0 = (-L*np.sin(theta),  L*np.cos(theta))
    p1 = ( 0.0, 0.0)
    p2 = ( L*np.sin(theta),  L*np.cos(theta))
    p3 = ( 2*L*np.sin(theta), 0.0)
    return [p0, p1, p2, p3]

def offset_polyline(poly: List[Tuple[float,float]], dx: float, dy: float) -> List[Tuple[float,float]]:
    return [(x+dx, y+dy) for (x,y) in poly]

def generate_multiturn(polylines: List[List[Tuple[float,float]]], turns: int, spacing: float) -> List[List[Tuple[float,float]]]:
    if turns == 1:
        return polylines
    out = []
    for k in range(turns):
        dx = (k - (turns-1)/2.0) * spacing
        out.append(offset_polyline(polylines[0], dx, 0.0))
    return out

def discretize_polyline(poly: List[Tuple[float,float]], ds: float, z: float):
    import numpy as np
    pts = np.array(poly, dtype=float)
    segs = []
    dls = []
    for i in range(len(pts)-1):
        p1 = pts[i]
        p2 = pts[i+1]
        v = p2 - p1
        L = np.linalg.norm(v)
        if L == 0:
            continue
        nsteps = max(1, int(np.ceil(L/ds)))
        ts = np.linspace(0, 1, nsteps+1)
        p = (1-ts)[:,None]*p1 + ts[:,None]*p2
        dl = (v / nsteps)
        dl3 = np.array([dl[0], dl[1], 0.0])
        for j in range(nsteps):
            segs.append([p[j,0], p[j,1], z])
            dls.append(dl3)
    return np.array(segs), np.array(dls)
