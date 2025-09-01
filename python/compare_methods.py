import json
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# ---------------------------
# Chargement & utilitaires
# ---------------------------
def load_json(p):
    return json.loads(Path(p).read_text())

def ensure_outdir(d):
    Path(d).mkdir(parents=True, exist_ok=True)

def normalize(F):
    F = np.asarray(F, dtype=float)
    fmin = F.min(axis=0)
    fmax = F.max(axis=0)
    denom = (fmax - fmin)
    denom[denom == 0] = 1.0
    Fn = (F - fmin) / denom
    return Fn, fmin, fmax

def knee_index(Fn):
    d = np.linalg.norm(Fn, axis=1)
    return int(np.argmin(d))

# ---------------------------
# Évaluation des objectifs (comme problem.py)
# ---------------------------
def precompute(state):
    I = len(state["services"])
    J = len(state["nodes"])
    dist = np.zeros((I, J))
    for i, svc in enumerate(state["services"]):
        ux, uy = svc["user"]["x"], svc["user"]["y"]
        for j, node in enumerate(state["nodes"]):
            nx, ny = node["x"], node["y"]
            dist[i, j] = ((ux - nx)**2 + (uy - ny)**2)**0.5
    bw = np.zeros((J, J))
    for link in state["links"]:
        a, b, cap = link["a"], link["b"], link["bandwidth_mbps"]
        bw[a][b] = bw[b][a] = cap
    return dist, bw

def evaluate_mapping(state, mapping, dist, bw):
    """Calcule (f_latency, f_energy, f_cost) et CV total pour un mapping."""
    nodes = state["nodes"]
    svcs = state["services"]
    I, J = len(svcs), len(nodes)

    # positions et migrations
    pos = np.zeros(I, dtype=int)
    for p in mapping.get("placements", []):
        pos[int(p["service_id"])] = int(p["node"])
    mig = np.full(I, -1, dtype=int)
    for m in mapping.get("migrations", []):
        mig[int(m["service_id"])] = int(m["target_node"])

    # agrégats de ressources
    cpu_load = np.zeros(J)
    mem_load = np.zeros(J)
    bw_load  = np.zeros(J)
    for i in range(I):
        j = int(pos[i])
        req = svcs[i]["req"]
        cpu_load[j] += req["cpu"]
        mem_load[j] += req["mem"]
        bw_load[j]  += req["bw"]

    # constantes
    v = state.get("net_speed_km_per_ms", 0.2)
    alpha = state.get("alpha_energy", 0.001)
    delta = state.get("delta_downtime", 1.0)
    t_down = state.get("t_down_ms", 10.0)

    # objectifs
    f_latency = 0.0
    for i in range(I):
        j = int(pos[i])
        cpu_ratio = svcs[i]["req"]["cpu"] / max(nodes[j]["cap"]["cpu"], 1e-9)
        net_delay = dist[i, j] / v
        f_latency += cpu_ratio + net_delay

    f_energy = 0.0
    for j in range(J):
        idle = nodes[j]["power"]["idle"]
        dyn  = alpha * (cpu_load[j])**3
        f_energy += idle + dyn

    f_cost = 0.0
    for i in range(I):
        src = svcs[i].get("current_node", int(pos[i]))
        tgt = int(mig[i])
        if tgt >= 0 and tgt != src:
            size = svcs[i]["migration"]["state_mb"]
            link_bw = max(bw[src, tgt], 1e-9)
            f_cost += (size / link_bw) + delta * t_down

    # contraintes → CV (somme des violations positives)
    viol = []

    # capacités
    for j in range(J):
        viol.append(max(0.0, cpu_load[j] - nodes[j]["cap"]["cpu"]))
        viol.append(max(0.0, mem_load[j] - nodes[j]["cap"]["mem"]))
        viol.append(max(0.0, bw_load[j]  - nodes[j]["cap"]["bw"]))

    # QoS latence
    for i in range(I):
        j = int(pos[i])
        cpu_ratio = svcs[i]["req"]["cpu"] / max(nodes[j]["cap"]["cpu"], 1e-9)
        net_delay = dist[i, j] / v
        max_lat   = svcs[i]["qos"]["max_latency"]
        viol.append(max(0.0, (cpu_ratio + net_delay) - max_lat))

    # nœuds bannis
    for i in range(I):
        banned = set(svcs[i].get("banned_nodes", []))
        viol.append(1.0 if int(pos[i]) in banned else 0.0)

    CV = float(np.sum(viol))
    return np.array([f_latency, f_energy, f_cost], dtype=float), CV

# ---------------------------
# Traces
# ---------------------------
def plot_3d(F_nsga, point_greedy, point_random, outdir, fname, title):
    if F_nsga.shape[1] < 3:
        return
    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    if len(F_nsga) > 0:
        ax.scatter(F_nsga[:,0], F_nsga[:,1], F_nsga[:,2], marker="o", label="NSGA-III")
    if point_greedy is not None:
        ax.scatter(point_greedy[0], point_greedy[1], point_greedy[2], marker="*", s=120, label="Greedy")
    if point_random is not None:
        ax.scatter(point_random[0], point_random[1], point_random[2], marker="D", s=70, label="Random")
    ax.set_xlabel("Latency"); ax.set_ylabel("Energy"); ax.set_zlabel("Migration cost")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(Path(outdir) / fname, dpi=200)
    plt.close(fig)

def plot_2d(F_nsga, point_greedy, point_random, outdir, prefix, title_prefix):
    labels = [("Latency",0), ("Energy",1), ("Migration cost",2)]
    pairs = [((0,1),"f1_f2.png"), ((0,2),"f1_f3.png"), ((1,2),"f2_f3.png")]
    for (i,j), fn in pairs:
        if F_nsga.shape[1] <= max(i,j):
            continue
        fig = plt.figure()
        ax = fig.add_subplot(111)
        if len(F_nsga) > 0:
            ax.scatter(F_nsga[:,i], F_nsga[:,j], marker="o", label="NSGA-III")
        if point_greedy is not None:
            ax.scatter(point_greedy[i], point_greedy[j], marker="*", s=120, label="Greedy")
        if point_random is not None:
            ax.scatter(point_random[i], point_random[j], marker="D", s=70, label="Random")
        ax.set_xlabel(labels[i][0]); ax.set_ylabel(labels[j][0]); ax.set_title(f"{title_prefix} ({labels[i][0]} vs {labels[j][0]})")
        ax.legend()
        fig.tight_layout()
        fig.savefig(Path(outdir) / f"{prefix}{fn}", dpi=200)
        plt.close(fig)

# ---------------------------
# Main
# ---------------------------
def main():
    ap = argparse.ArgumentParser(description="Compare NSGA-III vs Greedy vs Random")
    ap.add_argument("--state", required=True, help="Path to state.json")
    ap.add_argument("--pareto", required=True, help="Path to pareto_solutions.json (from optimizer --dump_pareto)")
    ap.add_argument("--greedy", required=False, default=None, help="mapping_greedy.json")
    ap.add_argument("--random", required=False, default=None, help="mapping_random.json")
    ap.add_argument("--outdir", default="compare_plots", help="Output directory")
    ap.add_argument("--normalize", action="store_true", help="Plot normalized objectives too")
    args = ap.parse_args()

    ensure_outdir(args.outdir)

    # charger données
    state = load_json(args.state)
    dist, bw = precompute(state)

    pareto = load_json(args.pareto)
    F_nsga = np.asarray(pareto.get("objectives", []), dtype=float)

    F_greedy = None; CV_g = None
    if args.greedy and Path(args.greedy).exists():
        mg = load_json(args.greedy)
        F_greedy, CV_g = evaluate_mapping(state, mg, dist, bw)

    F_random = None; CV_r = None
    if args.random and Path(args.random).exists():
        mr = load_json(args.random)
        F_random, CV_r = evaluate_mapping(state, mr, dist, bw)

    # sauvegarder un petit résumé CSV
    summary_lines = ["method,f1_latency,f2_energy,f3_cost,cv"]
    summary_lines.append("NSGA-III(best_knee),,,,")

    # knee sur NSGA (si dispo)
    knee_idx = None
    if len(F_nsga) > 0:
        Fn, _, _ = normalize(F_nsga)
        knee_idx = knee_index(Fn)
        knee = F_nsga[knee_idx]
        summary_lines[-1] = f"NSGA-III(best_knee),{knee[0]},{knee[1]},{knee[2]},"
    if F_greedy is not None:
        summary_lines.append(f"Greedy,{F_greedy[0]},{F_greedy[1]},{F_greedy[2]},{CV_g}")
    if F_random is not None:
        summary_lines.append(f"Random,{F_random[0]},{F_random[1]},{F_random[2]},{CV_r}")
    Path(args.outdir, "comparison_summary.csv").write_text("\n".join(summary_lines), encoding="utf-8")

    # Traces RAW
    plot_3d(F_nsga, F_greedy, F_random, args.outdir, "compare_3d_raw.png", "Comparison (raw)")
    plot_2d(F_nsga, F_greedy, F_random, args.outdir, "raw_", "Comparison (raw)")

    # Traces NORMALISÉES (option)
    if args.normalize and len(F_nsga) > 0:
        Fn, _, _ = normalize(F_nsga)
        Gn = None if F_greedy is None else normalize(np.vstack([F_greedy, F_nsga]))[0][0]  # normaliser vs nuage
        Rn = None if F_random is None else normalize(np.vstack([F_random, F_nsga]))[0][0]
        # NOTE: pour normaliser Greedy/Random dans le même repère que NSGA, on recalcule min/max sur F_nsga uniquement :
        fmin = F_nsga.min(axis=0); fmax = F_nsga.max(axis=0); denom = (fmax - fmin); denom[denom==0]=1.0
        if F_greedy is not None:
            Gn = (F_greedy - fmin) / denom
        if F_random is not None:
            Rn = (F_random - fmin) / denom

        plot_3d(Fn, Gn, Rn, args.outdir, "compare_3d_norm.png", "Comparison (normalized)")
        plot_2d(Fn, Gn, Rn, args.outdir, "norm_", "Comparison (normalized)")

    print(f"[OK] Figures et CSV écrits dans {args.outdir}")

if __name__ == "__main__":
    main()
