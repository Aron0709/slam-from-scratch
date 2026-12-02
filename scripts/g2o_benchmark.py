"""Run the sparse pose-graph back end on public g2o datasets (Intel Research Lab, Manhattan M3500).

Download first with ``bash scripts/download_datasets.sh``. Initial guess = chained odometry edges.
Writes results/g2o.md and media/g2o_datasets.png.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from slam2d.g2o import load_g2o
from slam2d.viz import COLORS, style_axes

ROOT = Path(__file__).resolve().parents[1]
DATASETS = {"intel": "Intel Research Lab", "manhattan": "Manhattan (M3500)"}


def main() -> None:
    lines = [
        "| Dataset | Poses | Edges | Method | Initial χ² | Final χ² | Iterations | Time [s] |",
        "|---|---|---|---|---|---|---|---|",
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    for col, (key, title) in enumerate(DATASETS.items()):
        path = ROOT / "data" / f"{key}.g2o"
        if not path.exists():
            print(f"missing {path}; run scripts/download_datasets.sh")
            return
        for method in ["gn", "lm"]:
            g = load_g2o(path, init="odometry")
            init = g.poses.copy()
            c0 = g.cost()
            res = g.optimize(method=method, max_iter=100)
            lines.append(
                f"| {title} | {g.n_poses} | {len(g.b_i)} | {method.upper()} | {2 * c0:.4g} | "
                f"{2 * res.cost_history[-1]:.4g} | {res.iterations} | {res.seconds:.2f} |"
            )
        for row, (poses, label) in enumerate([(init, "initial guess (odometry)"), (g.poses, "optimised (LM)")]):
            ax = axes[row, col]
            color = COLORS["Dead reckoning"] if row == 0 else COLORS["Graph-SLAM"]
            ax.plot(poses[:, 0], poses[:, 1], color=color, lw=0.6)
            ax.set_aspect("equal")
            ax.set_title(f"{title}: {label}", fontsize=10, loc="left")
            style_axes(ax)
    fig.tight_layout()
    fig.savefig(ROOT / "media/g2o_datasets.png", dpi=130)
    text = "\n".join(lines)
    (ROOT / "results/g2o.md").write_text(
        text + "\n\nχ² = Σ eᵀΩe (g2o error convention, information matrices from the files).\n"
    )
    print(text)


if __name__ == "__main__":
    main()
