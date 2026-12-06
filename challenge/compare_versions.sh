#!/usr/bin/env bash
set -euo pipefail

cd "$HOME/dl2-lab"

mkdir -p reports/canary-responses

OUT=reports/canary_comparison.csv

echo 'name,label,v10_anomaly,v11_anomaly,v10_score,v11_score,v10_ms,v11_ms' > "$OUT"

printf '%-25s %-8s %-8s %-8s\n' \
    "WINDOW" "EXPECTED" "V1.0" "V1.1"

while IFS=$'\t' read -r NAME LABEL PAYLOAD
do
    for VERSION in 10 11
    do
        if [[ "$VERSION" == 10 ]]; then
            PORT=8080
        else
            PORT=8081
        fi

        RESPONSE="reports/canary-responses/${NAME}-v${VERSION}.json"

        SEC=$(curl -fsS \
            --max-time 10 \
            -o "$RESPONSE" \
            -w '%{time_total}' \
            -X POST "localhost:$PORT/score" \
            -H 'Content-Type: application/json' \
            -d "@$PAYLOAD")

        DECISION=$(jq -r '.anomaly' "$RESPONSE")
        SCORE=$(jq -r '.score' "$RESPONSE")
        MS=$(awk -v s="$SEC" 'BEGIN {printf "%.3f", s*1000}')

        if [[ "$VERSION" == 10 ]]; then
            D10=$DECISION
            S10=$SCORE
            M10=$MS
        else
            D11=$DECISION
            S11=$SCORE
            M11=$MS
        fi
    done

    echo "$NAME,$LABEL,$D10,$D11,$S10,$S11,$M10,$M11" >> "$OUT"

    printf '%-25s %-8s %-8s %-8s\n' \
        "$NAME" "$LABEL" "$D10" "$D11"

done < <(
    jq -r '.[] | [.name,.label,.path] | @tsv' \
        challenge/payload_manifest.json
)

python - <<'PY'
import json
import numpy as np
import pandas as pd

d = pd.read_csv("reports/canary_comparison.csv")

assert len(d) == 26
assert d.label.sum() == 6

result = {}

print("\n========== CANARY COMPARISON ==========")

for version in ["v10", "v11"]:
    pred = d[f"{version}_anomaly"].astype(bool)
    y = d.label.astype(bool)
    ms = d[f"{version}_ms"]

    result[version] = {
        "requests": len(d),
        "incident_windows_detected": int((pred & y).sum()),
        "normal_windows_flagged": int((pred & ~y).sum()),
        "mean_ms": float(ms.mean()),
        "p50_ms": float(np.percentile(ms, 50)),
        "p95_ms": float(np.percentile(ms, 95)),
        "max_ms": float(ms.max()),
    }

    print(version, json.dumps(result[version], indent=2))

json.dump(
    result,
    open("reports/canary_summary.json", "w"),
    indent=2,
)

print("PASS: All 52 API requests completed")
print("PASS: Side-by-side comparison preserved")
PY
