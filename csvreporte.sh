#!/usr/bin/env bash
# Muestra columnas de un CSV de resultados alineadas en la terminal.
# Uso: bash csvreporte.sh <archivo.csv> [columna1 columna2 ... | all]
set -euo pipefail
[ $# -ge 1 ] && [ -f "$1" ] || { echo "Uso: bash csvreporte.sh <archivo.csv> [columnas | all]"; exit 1; }
python3 - "$@" <<'PY'
import sys, pandas as pd
d = pd.read_csv(sys.argv[1]); c = sys.argv[2:]
if c and c != ["all"]:
    bad = [x for x in c if x not in d]
    if bad: sys.exit(f"Columnas inexistentes: {bad}\nDisponibles: {list(d)}")
    d = d[c]
print(f"Archivo: {sys.argv[1]} | Filas: {len(d)} | Columnas: {d.shape[1]}\n")
print(d.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
PY
