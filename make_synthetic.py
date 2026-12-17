"""Genera un panel SINTÉTICO con el esquema de Santander para probar el código.

No reproduce la realidad: sirve solo para verificar que las fases se ejecutan.
Ningún valor obtenido con estos datos es un resultado de la tesis.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import PRODUCTS


def generate(n, seed):
    rng = np.random.default_rng(seed)
    months = pd.period_range("2015-01", "2016-05", freq="M")
    k = 4
    base = np.clip(rng.beta(0.5, 3.0, (k, len(PRODUCTS))), 0.01, 0.95)
    base[:, PRODUCTS.index("ind_cco_fin_ult1")] = [0.95, 0.8, 0.6, 0.3]
    seg = rng.integers(0, k, n); target = seg.copy(); mix = np.zeros(n)
    age = rng.integers(20, 80, n); tenure = rng.integers(0, 200, n)
    income = np.exp(rng.normal(11.3, 0.5, n) + 0.3 * seg)
    own = rng.random((n, len(PRODUCTS))) < base[seg]
    alive = np.ones(n, bool); rows = []
    for j, m in enumerate(months):
        start = (mix == 0) & (rng.random(n) < 0.06)          # inicio de una deriva gradual
        target[start] = (seg[start] + rng.integers(1, k, start.sum())) % k
        mix[start | (mix > 0)] += 1 / 4
        done = mix >= 1; seg[done] = target[done]; mix[done] = 0
        p = base[seg] * (1 - mix[:, None]) + base[target] * mix[:, None]
        renew = rng.random(own.shape) < np.where(mix[:, None] > 0, 0.45, 0.04)
        own = np.where(renew, rng.random(own.shape) < p, own)
        alive &= rng.random(n) > 0.004
        d = pd.DataFrame({"fecha_dato": f"{m}-28", "ncodpers": np.arange(n) + 15889,
                          "sexo": "H", "age": age + j // 12, "antiguedad": tenure + j,
                          "ind_nuevo": (tenure + j < 6).astype(int),
                          "ind_actividad_cliente": (own.sum(1) > 1).astype(int),
                          "renta": np.where(np.arange(n) % 7 == 0, np.nan, income),
                          "segmento": np.array(["01 - TOP", "02 - PARTICULARES",
                                                "03 - UNIVERSITARIO"])[np.minimum(seg, 2)]})
        d[PRODUCTS] = own.astype(int)
        rows.append(d[alive])
    return pd.concat(rows)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--clients", type=int, default=6000)
    a.add_argument("--seed", type=int, default=42)
    a.add_argument("--output", default="data/synthetic.csv")
    a = a.parse_args()
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    generate(a.clients, a.seed).to_csv(a.output, index=False)
    print("Datos SINTÉTICOS guardados en", a.output)
