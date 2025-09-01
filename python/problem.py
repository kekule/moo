
import json
import numpy as np
from pymoo.core.problem import ElementwiseProblem

class EdgePlacementProblem(ElementwiseProblem):
    """
    NSGA-III problem: multi-criteria placement & migration in collaborative edge.
    Decision vector z = [pos[0..I-1], mig[0..I-1]]
      pos[i] in [0, J-1]        -> node index for service i
      mig[i] in [-1, 0..J-1]    -> migration target (-1: none)
    """
    def __init__(self, state_path: str, use_migration: bool = True):
        self.state = json.load(open(state_path, "r"))
        self.I = len(self.state["services"])
        self.J = len(self.state["nodes"])
        self.use_migration = use_migration

        # Decision space
        n_var = self.I + (self.I if use_migration else 0)
        xl = np.zeros(n_var, dtype=float)
        xu = np.zeros(n_var, dtype=float)
        xu[:self.I] = self.J - 1
        if use_migration:
            xl[self.I:] = -1
            xu[self.I:] = self.J - 1

        # --- IMPORTANT ---
        # Number of constraints = 3 per node (CPU/MEM/BW) + QoS per service + "banned" per service
        self._n_constr = 3*self.J + self.I + self.I
        super().__init__(n_var=n_var, n_obj=3, n_constr=self._n_constr, xl=xl, xu=xu, elementwise_evaluation=True)

        # Distances user -> node
        self.dist = np.zeros((self.I, self.J))
        for i, svc in enumerate(self.state["services"]):
            ux, uy = svc["user"]["x"], svc["user"]["y"]
            for j, node in enumerate(self.state["nodes"]):
                nx, ny = node["x"], node["y"]
                self.dist[i, j] = ((ux - nx)**2 + (uy - ny)**2)**0.5

        # Bandwidth between nodes
        self.bw = np.zeros((self.J, self.J))
        for link in self.state["links"]:
            a, b, cap = link["a"], link["b"], link["bandwidth_mbps"]
            self.bw[a][b] = self.bw[b][a] = cap

    def _evaluate(self, z, out, *args, **kwargs):
        I, J = self.I, self.J
        pos = np.rint(z[:I]).astype(int)
        mig = np.rint(z[I:]).astype(int) if self.use_migration else np.full(I, -1, dtype=int)

        nodes = self.state["nodes"]
        svcs  = self.state["services"]

        # Aggregate loads from placements
        cpu_load = np.zeros(J)
        mem_load = np.zeros(J)
        bw_load  = np.zeros(J)

        for i in range(I):
            j = pos[i]
            req = svcs[i]["req"]
            cpu_load[j] += req["cpu"]
            mem_load[j] += req["mem"]
            bw_load[j]  += req["bw"]

        # Objectives
        v = self.state.get("net_speed_km_per_ms", 0.2)
        alpha = self.state.get("alpha_energy", 0.001)
        delta = self.state.get("delta_downtime", 1.0)
        t_down = self.state.get("t_down_ms", 10.0)

        f_latency = 0.0
        for i in range(I):
            j = pos[i]
            cpu_ratio = svcs[i]["req"]["cpu"] / max(nodes[j]["cap"]["cpu"], 1e-6)
            net_delay = self.dist[i, j] / v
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
                bw   = max(self.bw[src, tgt], 1e-6)
                f_cost += (size / bw) + delta * t_down

        # Constraints
        g = []

        # Capacity per node
        for j in range(J):
            g.append(cpu_load[j] - nodes[j]["cap"]["cpu"])
            g.append(mem_load[j] - nodes[j]["cap"]["mem"])
            g.append(bw_load[j]  - nodes[j]["cap"]["bw"])

        # QoS latency per service
        for i in range(I):
            j = pos[i]
            cpu_ratio = svcs[i]["req"]["cpu"] / max(nodes[j]["cap"]["cpu"], 1e-6)
            net_delay = self.dist[i, j] / v
            max_lat   = svcs[i]["qos"]["max_latency"]
            g.append((cpu_ratio + net_delay) - max_lat)

        # Banned nodes per service (if any)
        for i in range(I):
            banned = set(svcs[i].get("banned_nodes", []))
            g.append(1.0 if pos[i] in banned else -1.0)

        # Ensure correct shape for G
        g = np.asarray(g, dtype=float)
        if g.size < self._n_constr:
            g = np.pad(g, (0, self._n_constr - g.size), constant_values=-1.0)
        elif g.size > self._n_constr:
            g = g[:self._n_constr]

        out["F"] = np.array([f_latency, f_energy, f_cost], dtype=float)
        out["G"] = g
