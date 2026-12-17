#!/usr/bin/env bash
# Prueba de humo con datos SINTÉTICOS (no produce resultados de la tesis).
# Uso: bash run_demo.sh [--con-sensibilidad]
set -euo pipefail
OUT=results/demo; rm -rf "$OUT"; mkdir -p "$OUT"
python3 make_synthetic.py --clients 4000
python3 - "$OUT/config.yaml" <<'PY'
import sys, yaml
c = yaml.safe_load(open("config.yaml", encoding="utf-8"))
c["data"] = {"raw_csv": "data/synthetic.csv", "sample_clients": 0}
c["gmm"].update(k_range=[3, 5], stability_seeds=4)
c["search"].update(budget=15, seeds=6)
c["xgb_grid"] = [{"n_estimators": 60, "max_depth": 4, "learning_rate": 0.1}]
c["lmm"].update(n_classes=4); c["evaluation"]["bootstrap"] = 200
yaml.safe_dump(c, open(sys.argv[1], "w", encoding="utf-8"), allow_unicode=True)
PY
for f in phase1_panel_audit phase2_gmm_reference phase3_trajectories phase4_selection_training phase5_evaluation; do
  echo "== $f"; python3 "$f.py" --config "$OUT/config.yaml" --out "$OUT"
done
if [ "${1:-}" = "--con-sensibilidad" ]; then python3 phase6_sensitivity.py --config "$OUT/config.yaml" --out "$OUT"; fi
echo "Demostración terminada. Los números de $OUT provienen de datos sintéticos."
