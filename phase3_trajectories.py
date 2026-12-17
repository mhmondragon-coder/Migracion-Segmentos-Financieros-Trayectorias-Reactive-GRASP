"""FASE 3 (E2): variables A0, A1 y A2 (trayectorias) y etiquetas por origen."""
from pathlib import Path

import numpy as np
import pandas as pd

from common import ATTRS, PRODUCTS, check_periods, cli, load_config, log, month_range, save_json
from phase2_gmm_reference import ReferenceSegmentation, migration_labels  # noqa: F401 (joblib)


def trajectory_features(W):
    """W: (clientes, L, K) con los meses t-L+1..t. Solo usa información hasta t."""
    L = W.shape[1]
    top = -np.sort(-W, axis=2)
    p1, p2 = top[..., 0], top[..., 1]
    margin = p1 - p2
    ent = -(W * np.log(np.clip(W, 1e-12, None))).sum(2)
    x = np.arange(L) - (L - 1) / 2
    slope = lambda z: (z * x).sum(1) / (x ** 2).sum()
    f = {"tr_p1": p1[:, -1], "tr_p2": p2[:, -1], "tr_margen": margin[:, -1], "tr_entropia": ent[:, -1],
         "tr_margen_pend": slope(margin), "tr_p1_pend": slope(p1),
         "tr_margen_de": margin.std(1), "tr_p1_de": p1.std(1),
         "tr_entropia_cambio": ent[:, -1] - ent[:, -2]}
    for j in range(1, L):
        f[f"tr_margen_d{j}"] = margin[:, L - j] - margin[:, L - j - 1]
    for k in range(W.shape[2]):
        f[f"tr_dp{k}"] = W[:, -1, k] - W[:, -2, k]
    return f


def main():
    a = cli(__doc__).parse_args(); cfg = load_config(a.config); check_periods(cfg)
    out = Path(a.out); L = cfg["window_L"]
    z = np.load(out / "pertenencias.npz"); P, S, clients = z["P"], z["S"], z["clients"]
    months = list(z["months"]); K = P.shape[2]
    d = pd.read_parquet(out / "panel.parquet").set_index(["month", "ncodpers"]).sort_index()
    med = d.loc[month_range(cfg["periods"]["reference"]), ATTRS].median()  # imputación: solo referencia
    parts, checks = [], []
    for block in ("train", "val", "test"):
        for m in month_range(cfg["periods"][block]):
            t = months.index(m)
            if t - L + 1 < 0:
                raise ValueError("La ventana L excede la historia disponible")
            ok = (S[:, t - L + 1:t + 1] >= 0).all(1)
            W = P[ok][:, t - L + 1:t + 1].astype("float64"); ids = clients[ok]
            x = d.loc[m].loc[ids]
            f = {f"a0_{v}": x[v].fillna(med[v]).to_numpy() for v in ATTRS}
            f.update({f"a0_{v}": x[v].to_numpy() for v in PRODUCTS})
            f["a0_n_productos"] = x[PRODUCTS].sum(axis=1).to_numpy()
            f.update({f"a1_p{k}": W[:, -1, k] for k in range(K)})
            f.update({f"a2_{k}": v for k, v in trajectory_features(W).items()})
            q = pd.DataFrame(f).astype("float32")
            q.insert(0, "ncodpers", ids); q.insert(1, "origin", m); q.insert(2, "block", block)
            q["seg_t"] = S[ok, t]
            for h in cfg["horizons"]:
                q[f"y_h{h}"] = migration_labels(S, t, h, cfg["migration_rule"])[ok]
            checks.append({"origen": m, "bloque": block, "ultimo_mes_variables": m,
                           "ultimo_mes_etiqueta": months[min(t + max(cfg["horizons"]), len(months) - 1)]})
            parts.append(q)
    q = pd.concat(parts, ignore_index=True)
    q.to_parquet(out / "dataset.parquet", index=False)
    first = {b: cfg["periods"][b][0] for b in ("val", "test")}
    viol = sum(c["ultimo_mes_etiqueta"] > first[n] for c in checks for b, n in (("train", "val"), ("val", "test"))
               if c["bloque"] == b)
    save_json({"violaciones_temporales": int(viol), "detalle": checks}, out / "e2_control_fuga.json")
    log.info("Dataset: %d registros cliente-origen; violaciones temporales: %d", len(q), viol)
    if viol:
        raise SystemExit("PD1 incumplida: revise los periodos")


if __name__ == "__main__":
    main()
