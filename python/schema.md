
# iFogSIM2 ↔ Optimizer JSON Exchange

## Input: state.json
Exported by iFogSIM2 before each optimization cycle.

```json
{
  "alpha_energy": 0.001,
  "delta_downtime": 1.0,
  "t_down_ms": 10.0,
  "net_speed_km_per_ms": 0.2,
  "nodes": [
    {"id": 0, "x": 0.0, "y": 0.0, "cap": {"cpu": 32, "mem": 64, "bw": 1000}, "power": {"idle": 50}},
    ...
  ],
  "links": [
    {"a": 0, "b": 1, "bandwidth_mbps": 800},
    ...
  ],
  "services": [
    {"id": 0, "user": {"x": 0.5, "y": 0.2}, "req": {"cpu": 2, "mem": 2, "bw": 10},
     "qos": {"max_latency": 25.0}, "migration": {"state_mb": 200}, "current_node": 2},
    ...
  ]
}
```

## Output: mapping.json
Produced by the optimizer and consumed by iFogSIM2.

```json
{
  "placements": [{"service_id": 0, "node": 1}, ...],
  "migrations": [{"service_id": 0, "target_node": 1}, ...]
}
```
