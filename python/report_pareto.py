import json
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

def load_data(pareto_path, mapping_path=None):
    data = json.loads(Path(pareto_path).read_text())
    F = np.asarray(data.get("objectives", []), dtype=float)  # (N,M)
    X = np.asarray(data.get("decisions", []), dtype=float)   # (N,D)
    CV = data.get("cv", None)
    feasible = data.get("feasible", None)
    meta = data.get("meta", {})
    if CV is not None:
        CV = np.asarray(CV, dtype=float).reshape(-1)
    if feasible is not None:
        feasible = np.asarray(feasible, dtype=int).reshape(-1)

    mapping = None
    if mapping_path and Path(mapping_path).exists():
        try:
            mapping = json.loads(Path(mapping_path).read_text())
        except Exception:
            mapping = None
    return F, X, CV, feasible, meta, mapping

def normalize(F):
    fmin = F.min(axis=0)
    fmax = F.max(axis=0)
    denom = (fmax - fmin)
    denom[denom == 0] = 1.0
    Fn = (F - fmin) / denom
    return Fn, fmin, fmax

def non_dominated_mask(F):
    N = F.shape[0]
    nd = np.ones(N, dtype=bool)
    for i in range(N):
        if not nd[i]: 
            continue
        dom = np.all(F <= F[i] + 1e-12, axis=1) & np.any(F < F[i] - 1e-12, axis=1)
        dom[i] = False
        if np.any(dom):
            nd[i] = False
    for i in range(N):
        if not nd[i]: 
            continue
        for j in range(N):
            if i == j: continue
            if np.all(F[j] <= F[i] + 1e-12) and np.any(F[j] < F[i] - 1e-12):
                nd[i] = False
                break
    return nd

def knee_index(Fn):
    d = np.linalg.norm(Fn, axis=1)
    return int(np.argmin(d))

def text_page(pdf, title, lines):
    fig = plt.figure(figsize=(8.27, 11.69))  # A4 portrait
    fig.suptitle(title, fontsize=16, y=0.98)
    ax = fig.add_subplot(111)
    ax.axis("off")
    y = 0.95
    for line in lines:
        ax.text(0.05, y, line, transform=ax.transAxes, va="top", ha="left", fontsize=10)
        y -= 0.035
    fig.tight_layout(rect=[0.03, 0.03, 0.97, 0.95])
    pdf.savefig(fig)
    plt.close(fig)

def plot_3d(pdf, F, mask_nd=None, knee_idx=None, feasible=None, title="Objectives 3D", labels=("Latency","Energy","Migration cost")):
    if F.shape[1] < 3:
        return
    fig = plt.figure(figsize=(11.69, 8.27))  # A4 landscape
    ax = fig.add_subplot(111, projection="3d")
    if feasible is not None:
        feas = feasible == 1
        infeas = ~feas
        if infeas.any():
            ax.scatter(F[infeas,0], F[infeas,1], F[infeas,2], marker="x", label="infeasible")
        if feas.any():
            ax.scatter(F[feas,0], F[feas,1], F[feas,2], marker="o", label="feasible")
    else:
        ax.scatter(F[:,0], F[:,1], F[:,2], marker="o", label="solutions")
    if mask_nd is not None and np.any(mask_nd):
        ax.scatter(F[mask_nd,0], F[mask_nd,1], F[mask_nd,2], marker="^", s=60, label="non-dominated")
    if knee_idx is not None:
        ax.scatter(F[knee_idx,0], F[knee_idx,1], F[knee_idx,2], marker="s", s=80, label="knee")
    ax.set_xlabel(labels[0]); ax.set_ylabel(labels[1]); ax.set_zlabel(labels[2])
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)

def plot_2d_pairs(pdf, F, mask_nd=None, knee_idx=None, feasible=None, title_prefix="Objectives", labels=("Latency","Energy","Migration cost")):
    pairs = [((0,1), f"{labels[0]} vs {labels[1]}"),
             ((0,2), f"{labels[0]} vs {labels[2]}"),
             ((1,2), f"{labels[1]} vs {labels[2]}")]
    for (i,j), t in pairs:
        if F.shape[1] <= max(i,j):
            continue
        fig = plt.figure(figsize=(11.69, 8.27))
        ax = fig.add_subplot(111)
        if feasible is not None:
            feas = feasible == 1
            infeas = ~feas
            if infeas.any():
                ax.scatter(F[infeas,i], F[infeas,j], marker="x", label="infeasible")
            if feas.any():
                ax.scatter(F[feas,i], F[feas,j], marker="o", label="feasible")
        else:
            ax.scatter(F[:,i], F[:,j], marker="o", label="solutions")
        if mask_nd is not None and np.any(mask_nd):
            ax.scatter(F[mask_nd,i], F[mask_nd,j], marker="^", s=60, label="non-dominated")
        if knee_idx is not None:
            ax.scatter(F[knee_idx,i], F[knee_idx,j], marker="s", s=80, label="knee")
        ax.set_xlabel(labels[i]); ax.set_ylabel(labels[j])
        ax.set_title(f"{title_prefix} — {t}")
        ax.legend()
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

def plot_cv_hist(pdf, CV, title="Constraint Violations (CV)"):
    if CV is None:
        return
    fig = plt.figure(figsize=(11.69, 8.27))
    ax = fig.add_subplot(111)
    ax.hist(CV, bins=20)
    ax.set_xlabel("CV"); ax.set_ylabel("Count"); ax.set_title(title)
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)

def main():
    ap = argparse.ArgumentParser(description="Generate a multi-page PDF report from pareto_solutions.json")
    ap.add_argument("--pareto", required=True, help="Path to pareto_solutions.json (from optimizer --dump_pareto)")
    ap.add_argument("--out", default="report.pdf", help="Output PDF file path")
    ap.add_argument("--mapping", default=None, help="Optional mapping.json to summarize")
    ap.add_argument("--annotate_front", action="store_true", help="Highlight non-dominated solutions")
    ap.add_argument("--annotate_knee", action="store_true", help="Highlight knee point (normalized)")
    ap.add_argument("--include_norm", action="store_true", help="Include normalized figures")
    ap.add_argument("--include_cv", action="store_true", help="Include CV histogram if present")
    args = ap.parse_args()

    F, X, CV, feasible, meta, mapping = load_data(args.pareto, args.mapping)
    if F.size == 0:
        raise SystemExit("[ERR] No objectives found in pareto JSON")

    with PdfPages(args.out) as pdf:
        # Cover / Summary page
        N, M = F.shape
        I = int(meta.get("I", -1)); J = int(meta.get("J", -1)); n_constr = int(meta.get("n_constr", -1))
        n_feas = int(np.sum(feasible==1)) if feasible is not None else None
        lines = [
            "NSGA-III Pareto Report",
            "",
            f"Points evaluated: {N} ; #objectives: {M} ; n_constr: {n_constr}",
            f"I (services): {I} ; J (nodes): {J}",
        ]
        if feasible is not None:
            lines.append(f"Feasible solutions: {n_feas} / {N}")
        if mapping is not None:
            p = mapping.get("placements", []); m = mapping.get("migrations", [])
            lines += [
                "",
                "Selected mapping (summary):",
                f"- placements: {len(p)} entries",
                f"- migrations: {len(m)} entries"
            ]
        # objective stats
        fstats = []
        for k in range(M):
            fstats.append(f"f{k+1}: min={F[:,k].min():.4g}  mean={F[:,k].mean():.4g}  max={F[:,k].max():.4g}")
        lines += ["", "Objective statistics (raw):"] + fstats
        text_page(pdf, "Summary", lines)

        # Non-dominated / knee
        mask_nd = non_dominated_mask(F) if args.annotate_front else None
        Fn, fmin, fmax = normalize(F)
        kidx = knee_index(Fn) if args.annotate_knee else None

        # Raw plots
        plot_3d(pdf, F, mask_nd, kidx, feasible, title="Objectives 3D (raw)")
        plot_2d_pairs(pdf, F, mask_nd, kidx, feasible, title_prefix="Objectives (raw)")

        # Normalized plots
        if args.include_norm:
            plot_3d(pdf, Fn, mask_nd, kidx, feasible, title="Objectives 3D (normalized)")
            plot_2d_pairs(pdf, Fn, mask_nd, kidx, feasible, title_prefix="Objectives (normalized)")

        # CV histogram
        if args.include_cv:
            plot_cv_hist(pdf, CV)

        # Knee details page
        if kidx is not None:
            klines = [
                "Knee point (closest to origin in normalized space)",
                f"Index: {kidx}",
                f"F (raw): {F[knee_index(Fn)].tolist()}",
                f"F (norm): {Fn[knee_index(Fn)].tolist()}"
            ]
            text_page(pdf, "Knee Details", klines)

    print(f"[OK] Report saved to {args.out}")

if __name__ == "__main__":
    main()
