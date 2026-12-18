#!/usr/bin/env bash
# Usage: ./scripts/sample_cluster.sh <out_csv> [interval_s]
set -euo pipefail

OUT_CSV="${1:?Usage: sample_cluster.sh <out_csv> [interval_s]}"
INTERVAL="${2:-5}"
mkdir -p "$(dirname "$OUT_CSV")"

echo "epoch,iso_utc,desired_replicas,ready_replicas,available_replicas,total_cpu_m,total_mem_mi,pod_count_top,per_pod_cpu_m" > "$OUT_CSV"
echo "[sampler] Writing cluster metrics every ${INTERVAL}s -> ${OUT_CSV} (Ctrl+C or kill to stop)"

while true; do
  EPOCH=$(date +%s.%N)
  ISO=$(date -u +"%Y-%m-%dT%H:%M:%SZ")

  HPA_DESIRED=$(kubectl get hpa cell-detection-hpa -o jsonpath='{.status.desiredReplicas}' 2>/dev/null || true)
  DEPLOY_SPEC=$(kubectl get deploy cell-detection -o jsonpath='{.spec.replicas}' 2>/dev/null || echo "0")
  DEPLOY_READY=$(kubectl get deploy cell-detection -o jsonpath='{.status.readyReplicas}' 2>/dev/null || echo "0")
  DEPLOY_AVAIL=$(kubectl get deploy cell-detection -o jsonpath='{.status.availableReplicas}' 2>/dev/null || echo "0")

  DESIRED="${HPA_DESIRED:-$DEPLOY_SPEC}"
  READY="${DEPLOY_READY:-0}"
  AVAIL="${DEPLOY_AVAIL:-0}"

  TOP_OUT=$(kubectl top pods -l app=cell-detection --no-headers 2>/dev/null || true)

  read -r CPU_M MEM_MI N_TOP PER_POD <<< "$(python3 - "$TOP_OUT" <<'PY'
import sys
raw = sys.argv[1].strip()
if not raw:
    print("0 0 0 ")
    raise SystemExit(0)

def parse_cpu_m(tok):
    if tok.endswith("m"):
        return float(tok[:-1])
    return float(tok) * 1000.0

def parse_mem_mi(tok):
    for suf, mult in (("Gi", 1024.0), ("Mi", 1.0), ("Ki", 1.0/1024.0), ("G", 953.67), ("M", 0.95367)):
        if tok.endswith(suf):
            return float(tok[:-len(suf)]) * mult
    return float(tok) / (1024.0 * 1024.0)

tot_c, tot_m, items = 0.0, 0.0, []
for line in raw.splitlines():
    parts = line.split()
    if len(parts) < 3:
        continue
    name, c_s, m_s = parts[0], parts[1], parts[2]
    try:
        cm = parse_cpu_m(c_s)
        mm = parse_mem_mi(m_s)
    except ValueError:
        continue
    tot_c += cm
    tot_m += mm
    items.append(f"{name}={cm:.0f}")
print(f"{tot_c:.1f} {tot_m:.1f} {len(items)} {';'.join(items)}")
PY
)"

  echo "${EPOCH},${ISO},${DESIRED},${READY},${AVAIL},${CPU_M},${MEM_MI},${N_TOP},${PER_POD}" >> "$OUT_CSV"
  sleep "$INTERVAL"
done