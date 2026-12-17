"""Dibuja las figuras del README. Uso: python3 figures/make_figures.py"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
INK, GREY, BLUE = "#1f2937", "#e5e7eb", "#1d4ed8"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})


def temporal():
    p = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))["periods"]
    months = [str(m) for m in pd.period_range("2015-01", "2016-05", freq="M")]
    col = {"reference": "#94a3b8", "train": "#93c5fd", "val": "#3b82f6", "test": "#1e3a8a"}
    name = {"reference": "Referencia: GMM congelado", "train": "Entrenamiento",
            "val": "Validación", "test": "Prueba (una sola vez)"}
    es = "ene feb mar abr may jun jul ago sep oct nov dic".split()
    fig, ax = plt.subplots(figsize=(12, 2.9))
    for i, m in enumerate(months):
        b = next((k for k, (lo, hi) in p.items() if lo <= m <= hi), None)
        ax.add_patch(plt.Rectangle((i + .04, 0), .92, 1, fc=col.get(b, "#f1f5f9"), ec="none"))
        ax.text(i + .5, -.18, f"{es[int(m[5:]) - 1]}\n{m[2:4]}", ha="center", va="top", color=INK, fontsize=10)
    for k, (lo, hi) in p.items():
        a, z = months.index(lo), months.index(hi) + 1
        ax.text((a + z) / 2, 1.15, name[k].replace(": ", ":\n").replace(" (", "\n("), ha="center", va="bottom", color=INK, fontsize=10)
    ax.text(0, -1.25, "Meses claros: separación de 3 meses entre bloques, o meses usados solo para verificar etiquetas.",
            color="#475569", fontsize=10)
    ax.set(xlim=(0, len(months)), ylim=(-1.4, 2.0)); ax.axis("off")
    fig.savefig(ROOT / "figures/F1_esquema_temporal.png", dpi=150, bbox_inches="tight", facecolor="white")


def pipeline():
    st = [("F1  Panel", "17 cortes mensuales\nauditoría E1"),
          ("F2  Segmentación", "PCA + GMM congelado\nBIC y ARI"),
          ("F3  Trayectorias", "margen, pendiente,\nvolatilidad, entropía"),
          ("F4  Selección", "Reactive GRASP\n+ XGBoost"),
          ("F5  Evaluación", "AP, lift@k, IC 95 %\nuna sola vez"),
          ("F6  Sensibilidad", "K, L, regla\ny SHAP")]
    fig, ax = plt.subplots(figsize=(13, 2.9))
    for i, (t, s) in enumerate(st):
        hot = i in (2, 3); x = i * 2.2
        ax.add_patch(plt.Rectangle((x, 1), 1.85, 1.15, fc="#dbeafe" if hot else "white", ec=BLUE if hot else "#94a3b8", lw=1.4))
        ax.text(x + .925, 1.88, t, ha="center", va="center", weight="bold", color=INK, fontsize=10)
        ax.text(x + .925, 1.38, s, ha="center", va="center", color=INK, fontsize=8.8)
        if i < 5:
            ax.annotate("", (x + 2.18, 1.58), (x + 1.87, 1.58), arrowprops=dict(arrowstyle="-|>", color="#64748b"))
    ax.add_patch(plt.Rectangle((2.2, 0), 6.25, .5, fc="#f8fafc", ec="#94a3b8", lw=1.2))
    ax.text(5.325, .25, "Líneas base de Markov: LB1 (transición) y LB2 (modelo latente)", ha="center", va="center", color=INK, fontsize=10)
    ax.plot([8.45, 9.725], [.25, .25], color="#64748b", lw=1)
    ax.annotate("", (9.725, 1), (9.725, .25), arrowprops=dict(arrowstyle="-|>", color="#64748b", shrinkA=0))
    ax.set(xlim=(-.1, 13), ylim=(-.1, 2.3)); ax.axis("off")
    fig.savefig(ROOT / "figures/F2_flujo_del_artefacto.png", dpi=150, bbox_inches="tight", facecolor="white")


temporal(); pipeline()
