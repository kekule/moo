import json
import numpy as np
from pathlib import Path
from pymoo.algorithms.moo.nsga3 import NSGA3
from pymoo.termination import get_termination
from pymoo.optimize import minimize
from pymoo.util.ref_dirs import get_reference_directions
from problem import EdgePlacementProblem

def _select_solution_from_population(prob, pop):
    F = pop.get("F"); X = pop.get("X"); CV = pop.get("CV")
    if F is None or len(F) == 0:
        if CV is None or len(CV) == 0:
            raise RuntimeError("Optimizer population is empty; no candidates to select from.")
        best = int(np.argmin(CV)); return X[best], None
    feas = np.where(CV <= 0)[0] if CV is not None else []
    if len(feas) > 0:
        Ff = F[feas]; fmin = Ff.min(axis=0); fmax = Ff.max(axis=0)
        Fn = (Ff - fmin) / (fmax - fmin + 1e-9)
        idx = feas[int(np.argmin(np.linalg.norm(Fn, axis=1)))]
        return X[idx], F[idx]
    best = int(np.argmin(CV)) if CV is not None else 0
    return X[best], None

def _auto_partitions(pop_size):
    # For M=3 objectives: dirs = (p+2)(p+1)/2 <= pop_size
    # Solve for p: pick the largest p with dirs <= pop_size
    p = 1
    while (p+2)*(p+1)//2 <= pop_size:
        p += 1
    return max(1, p-1)

def run_optimizer(state_path, out_path, generations=200, pop_size=120, seed=42):
    prob = EdgePlacementProblem(state_path=state_path, use_migration=True)
    print(f"[INFO] Problem loaded: I={prob.I} services, J={prob.J} nodes, n_constr={prob._n_constr}")

    p = _auto_partitions(pop_size)   # ensure #ref_dirs <= pop_size
    ref_dirs = get_reference_directions("das-dennis", 3, n_partitions=p)
    print(f"[INFO] Using n_partitions={p}, ref_dirs={len(ref_dirs)}, pop_size={pop_size}")

    algorithm = NSGA3(pop_size=pop_size, ref_dirs=ref_dirs, eliminate_duplicates=True)
    termination = get_termination("n_gen", generations)

    res = minimize(prob, algorithm, termination, seed=seed, save_history=False, verbose=True)

    F = getattr(res, "F", None)
    if F is not None and len(F) > 0:
        fmin = F.min(axis=0); fmax = F.max(axis=0)
        Fn = (F - fmin) / (fmax - fmin + 1e-9)
        idx = int(np.argmin(np.linalg.norm(Fn, axis=1)))
        z = res.X[idx]
        print(f"[INFO] Selected feasible solution idx={idx}, F={F[idx]}")
    else:
        pop = res.algorithm.pop
        CV = pop.get("CV")
        feas = np.where(CV <= 0)[0] if CV is not None else []
        print(f"[WARN] No feasible in res.F → fallback. CV_min={np.min(CV) if CV is not None else 'n/a'}, feasibles={len(feas)}")
        z, _ = _select_solution_from_population(prob, pop)

    I = prob.I
    pos = np.rint(z[:I]).astype(int)
    mig = np.rint(z[I:]).astype(int) if len(z) >= 2*I else np.full(I, -1, dtype=int)
    pos = np.clip(pos, 0, prob.J-1)
    mig = np.where(mig < 0, -1, np.clip(mig, 0, prob.J-1))

    mapping = {
        "placements": [{"service_id": int(i), "node": int(pos[i])} for i in range(I)],
        "migrations": [{"service_id": int(i), "target_node": int(mig[i])} for i in range(I) if int(mig[i]) >= 0]
    }
    Path(out_path).write_text(json.dumps(mapping, indent=2))
    print(f"[INFO] Mapping written to {out_path}")
    return out_path

if __name__ == "__main__":
    import argparse, os
    print(f"[INFO] optimizer.py file = {__file__}")
    print(f"[INFO] CWD = {os.getcwd()}")
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--out",   required=True)
    ap.add_argument("--gens", type=int, default=200)
    ap.add_argument("--pop",  type=int, default=120)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    run_optimizer(args.state, args.out, generations=args.gens, pop_size=args.pop, seed=args.seed)
