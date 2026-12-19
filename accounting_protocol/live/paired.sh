#!/usr/bin/env bash
# Two rounds on four idle boards. A pair uses the same NUMA node and swaps
# assignments for its second round. Each unit runs on its own GPU.
set -euo pipefail
cd "$(dirname "$0")/.."
if (( $# != 8 )); then
    echo "usage: $0 BANK OUT PREFILL_N DECODE_N P_A P_B D_A D_B" >&2
    exit 2
fi
umask 077
bank=$1 out=$2
counts=("$3" "$3" "$4" "$4")
units=(prefill prefill decode decode)
devices=("$5" "$6" "$7" "$8")
mkdir "$out"
for r in 1 2; do
    dest="$out/$r"
    mkdir "$dest"
    pids=()
    for i in 0 1 2 3; do
        board=a; mode=bare
        if (( i % 2 )); then board=b; fi
        if (( (r + i) % 2 == 0 )); then mode=live; fi
        dev=${devices[i]}
        run="$dest/${units[i]}-$board-$mode"
        (
            trap 'touch "$run.failed"' ERR
            pci=$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader -i "$dev")
            pci=${pci,,}
            node=$(cat "/sys/bus/pci/devices/${pci:4}/numa_node")
            numactl --cpunodebind="$node" live/job.sh "$dev" python -u live/serve.py "$bank" "$run" \
                --unit "${units[i]}" --requests "${counts[i]}" --mode "$mode" --peers 4
        ) >"$run.log" 2>&1 &
        pids+=("$!")
    done
    status=0
    for pid in "${pids[@]}"; do wait "$pid" || status=1; done
    if (( status )); then exit 1; fi
    grep '^Completed' "$dest"/*.log
done
