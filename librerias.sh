#!/usr/bin/env bash
# Crea un entorno virtual e instala las dependencias. No requiere GPU.
set -euo pipefail
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip freeze > results/entorno.txt   # versiones exactas, para reproducir la ejecución
echo "Listo. Active el entorno con: source .venv/bin/activate"
