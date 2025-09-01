import json
import random
import argparse
from pathlib import Path

def run_random(state_path, out_path):
    """Baseline aléatoire : affecte chaque service à un nœud choisi au hasard."""
    state = json.loads(Path(state_path).read_text())
    I = len(state["services"])
    J = len(state["nodes"])
    placements = [{"service_id": i, "node": random.randint(0, J-1)} for i in range(I)]
    mapping = {"placements": placements, "migrations": []}
    Path(out_path).write_text(json.dumps(mapping, indent=2))
    print(f"[OK] Random mapping écrit dans {out_path}")

def run_greedy(state_path, out_path):
    """Greedy : affecte chaque service au nœud avec la plus grande capacité CPU libre."""
    state = json.loads(Path(state_path).read_text())
    nodes = state["nodes"]
    services = state["services"]

    # Capacités CPU disponibles par nœud
    available_cpu = [n["cap"]["cpu"] for n in nodes]
    placements = []

    for svc in services:
        cpu_req = svc["req"]["cpu"]
        # chercher le nœud qui a le plus de CPU libre suffisant
        best_node = None
        best_capacity = -1
        for j, cap in enumerate(available_cpu):
            if cap >= cpu_req and cap > best_capacity:
                best_node = j
                best_capacity = cap
        if best_node is None:
            # fallback si aucun nœud n'a assez de CPU
            best_node = random.randint(0, len(nodes)-1)
        else:
            # réduire la capacité disponible
            available_cpu[best_node] -= cpu_req
        placements.append({"service_id": svc["id"], "node": best_node})

    mapping = {"placements": placements, "migrations": []}
    Path(out_path).write_text(json.dumps(mapping, indent=2))
    print(f"[OK] Greedy mapping écrit dans {out_path}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Baselines for Edge Service Placement")
    ap.add_argument("--algo", choices=["random","greedy"], required=True, help="Type d'algorithme baseline")
    ap.add_argument("--state", required=True, help="Path vers le fichier state.json")
    ap.add_argument("--out", required=True, help="Path du fichier mapping.json de sortie")
    args = ap.parse_args()

    if args.algo == "random":
        run_random(args.state, args.out)
    elif args.algo == "greedy":
        run_greedy(args.state, args.out)
