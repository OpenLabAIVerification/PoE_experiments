#!/bin/bash
# run_survey.sh GPU1 GPU2 GPU3 GPU4: the four survey configurations, one per free GPU, in parallel (vLLM environment
# active, see run_config.sh)
D=$(cd "$(dirname "$0")/.." && pwd); mkdir -p "$D/logs"
"$D/scripts/run_config.sh" "$1" graphs --fingerprint 50 > "$D/logs/graphs.out" 2>&1 &
"$D/scripts/run_config.sh" "$2" eager --eager --fingerprint 50 > "$D/logs/eager.out" 2>&1 &
"$D/scripts/run_config.sh" "$3" graphs_mbt2048 --mbt 2048 --fingerprint 50 > "$D/logs/graphs_mbt2048.out" 2>&1 &
"$D/scripts/run_config.sh" "$4" graphs_fp8 --quant fp8 --fingerprint 50 > "$D/logs/graphs_fp8.out" 2>&1 &
wait
for n in graphs eager graphs_mbt2048 graphs_fp8; do echo "### $n"; cat "$D/logs/$n.out"; grep -E "startup:|^single|^long|^batch|^continuous|^pressure|fingerprint:|^done|Traceback|Error" "$D/runs/$n/run.log" | head -14; done
