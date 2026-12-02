"""Minimal reader for 2D g2o pose-graph files (VERTEX_SE2 / EDGE_SE2)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .geometry import compose
from .graph_slam import FactorGraph


def load_g2o(path: str | Path, init: str = "file") -> FactorGraph:
    """Parse a 2D g2o file into a :class:`FactorGraph`.

    EDGE_SE2 lines carry the upper triangle of the 3x3 information matrix
    (I11 I12 I13 I22 I23 I33). If the file has no vertices, the initial guess is obtained by
    chaining the odometry edges (i, i+1). ``init="odometry"`` forces that initial guess even
    when the file has vertices (useful when the stored vertices are already optimised).
    """
    verts: dict[int, np.ndarray] = {}
    edges: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    with open(path) as f:
        for line in f:
            tok = line.split()
            if not tok:
                continue
            if tok[0] == "VERTEX_SE2":
                verts[int(tok[1])] = np.array([float(v) for v in tok[2:5]])
            elif tok[0] == "EDGE_SE2":
                i, j = int(tok[1]), int(tok[2])
                z = np.array([float(v) for v in tok[3:6]])
                a11, a12, a13, a22, a23, a33 = (float(v) for v in tok[6:12])
                info = np.array([[a11, a12, a13], [a12, a22, a23], [a13, a23, a33]])
                edges.append((i, j, z, info))
    ids = sorted(verts) if verts else sorted({e[0] for e in edges} | {e[1] for e in edges})
    index = {v: k for k, v in enumerate(ids)}
    n = len(ids)
    if verts and init == "file":
        poses = np.array([verts[v] for v in ids])
    else:
        poses = np.zeros((n, 3))
        odo = {(index[i], index[j]): z for i, j, z, _ in edges if index[j] == index[i] + 1}
        for k in range(1, n):
            poses[k] = compose(poses[k - 1], odo[(k - 1, k)])
    g = FactorGraph(poses=poses)
    g.prior = poses[0].copy()
    for i, j, z, info in edges:
        g.add_between(index[i], index[j], z, info=info)
    return g
