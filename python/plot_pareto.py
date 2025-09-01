import json
import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

# ---------------------------
# Chargement & utilitaires
# ---------------------------
def load_data(path):
    data = json.loads(Path(path).read_text())
    F = np.asarray(data.get("objectives", []), dtype=float)  # (N, M)
    X = np.asarray(data.get("decisions", []), dtype=float)   # (N, D)
    CV = data.get("cv", None)
    feasible = data.get("feasible", None)
    if CV is not None:
        CV = np.asarray(CV, dtype=float).reshape(-1)
    if feasible is not None:
        feasible = np.asarray(feasible, dtype=int).reshape(-1)
    meta = data.get("meta", {})
    return F, X, CV, feasible, meta


def ensure_outdir(d):
    Path(d).mkdir(parents=True, exist_ok=True)


def save_csv(F, X, outdir, prefix=""):
    prefix = (prefix + "_") if prefix else ""
    if F.size > 0:
        np.savetxt(Path(outdir) / f"{prefix}F_objectives.csv",
                   F, delimiter=",", header="f1,f2,f3", comments="")
    if X.size > 0:
        np.savetxt(Path(outdir) / f"{prefix}X_decisions.csv",
                   X, delimiter=",", comments="")


def normalize(F):
    fmin = F.min(axis=0)
    fmax = F.max(axis=0)
    denom = (fmax - fmin)
    denom[denom == 0] = 1.0
    Fn = (F - fmin) / denom
    return Fn, fmin, fmax


def non_dominated_mask(F):
    """Retourne un mask booléen (True = non dominé) pour minimisation."""
    N = F.shape[0]
    nd = np.ones(N, dtype=bool)
    for i in range(N):
        if not nd[i]:
            continue
        # tout j qui domine i => i est dominé
        # domination stricte ou égale (<=) et strictement (<) pour au moins un objectif
        dom = np.all(F <= F[i] + 1e-12, axis=1) & np.any(F < F[i] - 1e-12, axis=1)
        # un i ne peut pas se dominer lui-même
        dom[i] = False
        if np.any(dom):
            nd[i] = False
    # Deuxième passe: retirer les points dominés par d'autres
    for i in range(N):
        if not nd[i]:
            continue
        for j in range(N):
            if i == j:
                continue
            # si j domine i → i n'est pas non-dominé
            if np.all(F[j] <= F[i] + 1e-12) and np.any(F[j] < F[i] - 1e-12):
                nd[i] = False
                break
    return nd


def knee_index(Fn):
    """Indice du point le plus proche de l'origine en espace normalisé (approx knee)."""
    d = np.linalg.norm(Fn, axis=1)
    return int(np.argmin(d))


# ---------------------------
# Traces
# ---------------------------
def plot_3d(F, mask_nd, knee_idx, feasible, outdir, fname, title):
    if F.shape[1] < 3:
        return
    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")

    if feasible is not None:
        feas = feasible == 1
        infeas = ~feas
        if infeas.any():
            ax.scatter(F[infeas, 0], F[infeas, 1], F[infeas, 2], marker="x", label="infeasible")
        if feas.any():
            ax.scatter(F[feas, 0], F[feas, 1], F[feas, 2], marker="o", label="feasible")
    else:
        ax.scatter(F[:, 0], F[:, 1], F[:, 2], marker="o", label="solutions")

    if mask_nd is not None and np.any(mask_nd):
        ax.scatter(F[mask_nd, 0], F[mask_nd, 1], F[mask_nd, 2],
                   marker="^", s=60, label="non-dominated")

    if knee_idx is not None:
        ax.scatter(F[knee_idx, 0], F[knee_idx, 1], F[knee_idx, 2],
                   marker="s", s=80, label="knee")

    ax.set_xlabel("Latency")
    ax.set_ylabel("Energy")
    ax.set_zlabel("Migration cost")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(Path(outdir) / fname, dpi=200)
    plt.close(fig)


def plot_2d_pairs(F, mask_nd, knee_idx, feasible, outdir, prefix, title_prefix):
    labels = [("Latency", 0), ("Energy", 1), ("Migration cost", 2)]
    pairs = [((0, 1), f"{prefix}f1_f2.png"),
             ((0, 2), f"{prefix}f1_f3.png"),
             ((1, 2), f"{prefix}f2_f3.png")]
    for (i, j), fname in pairs:
        if F.shape[1] <= max(i, j):
            continue
        fig = plt.figure()
        ax = fig.add_subplot(111)

        if feasible is not None:
            feas = feasible == 1
            infeas = ~feas
            if infeas.any():
                ax.scatter(F[infeas, i], F[infeas, j], marker="x", label="infeasible")
            if feas.any():
                ax.scatter(F[feas, i], F[feas, j], marker="o", label="feasible")
        else:
            ax.scatter(F[:, i], F[:, j], marker="o", label="solutions")

        if mask_nd is not None and np.any(mask_nd):
            ax.scatter(F[mask_nd, i], F[mask_nd, j],
                       marker="^", s=60, label="non-dominated")

        if knee_idx is not None:
            ax.scatter(F[knee_idx, i], F[knee_idx, j],
                       marker="s", s=80, label="knee")

        ax.set_xlabel(labels[i][0])
        ax.set_ylabel(labels[j][0])
        ax.set_title(f"{title_prefix} ({labels[i][0]} vs {labels[j][0]})")
        ax.legend()
        fig.tight_layout()
        fig.savefig(Path(outdir) / fname, dpi=200)
        plt.close(fig)


def plot_cv_hist(CV, outdir, fname="cv_hist.png", title="Constraint Violations (CV)"):
    if CV is None:
        return
    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.hist(CV, bins=20)
    ax.set_xlabel("CV")
    ax.set_ylabel("Count")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(Path(outdir) / fname, dpi=200)
    plt.close(fig)


# ---------------------------
# Main
# ---------------------------
def main():
    ap = argparse.ArgumentParser(description="Plot Pareto/Population from pareto_solutions.json")
    ap.add_argument("--pareto", required=True, help="Path to pareto_solutions.json (from optimizer --dump_pareto)")
    ap.add_argument("--outdir", default="plots", help="Output directory for figures/CSVs")
    ap.add_argument("--no3d", action="store_true", help="Disable 3D plot")
    ap.add_argument("--no2d", action="store_true", help="Disable 2D projections")
    ap.add_argument("--annotate_front", action="store_true", help="Highlight non-dominated set")
    ap.add_argument("--annotate_knee", action="store_true", help="Highlight knee point in normalized space")
    ap.add_argument("--save_csv_norm", action="store_true", help="Export normalized F and decisions")
    ap.add_argument("--plot_cv", action="store_true", help="Plot histogram of constraint violations (CV)")
    args = ap.parse_args()

    F, X, CV, feasible, meta = load_data(args.pareto)
    if F.size == 0:
        print("[ERR] No objectives found in JSON. Nothing to plot.")
        return

    ensure_outdir(args.outdir)

    # CSV bruts
    save_csv(F, X, args.outdir, prefix="raw")

    # Non-dominé (sur F brut)
    mask_nd = non_dominated_mask(F) if args.annotate_front else None

    # Normalisation & knee
    Fn, fmin, fmax = normalize(F)
    kidx = knee_index(Fn) if args.annotate_knee else None

    # CSV normalisés
    if args.save_csv_norm:
        save_csv(Fn, X, args.outdir, prefix="norm")

    # Traces brutes
    title = "Objectives (raw)"
    if not args.no3d:
        plot_3d(F, mask_nd, kidx, feasible, args.outdir, "pareto_3d_raw.png", title)
    if not args.no2d:
        plot_2d_pairs(F, mask_nd, kidx, feasible, args.outdir, prefix="pareto_raw_", title_prefix=title)

    # Traces normalisées
    title_n = "Objectives (normalized 0-1)"
    if not args.no3d:
        plot_3d(Fn, mask_nd, kidx, feasible, args.outdir, "pareto_3d_norm.png", title_n)
    if not args.no2d:
        plot_2d_pairs(Fn, mask_nd, kidx, feasible, args.outdir, prefix="pareto_norm_", title_prefix=title_n)

    # Histogramme CV
    if args.plot_cv:
        plot_cv_hist(CV, args.outdir, fname="cv_hist.png")

    print(f"[OK] Saved figures/CSVs in {args.outdir}")
    if args.annotate_knee:
        print(f"[INFO] Knee index (normalized space): {kidx}")


if __name__ == "__main__":
    main()
