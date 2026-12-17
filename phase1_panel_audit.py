"""FASE 1 (E1): construcción y auditoría del panel cliente-mes."""
from pathlib import Path

import numpy as np
import pandas as pd

from common import ATTRS, PRODUCTS, check_periods, cli, load_config, log, save_json, sha256


def read_panel(path, sample, seed):
    cols = ["fecha_dato", "ncodpers", "segmento"] + ATTRS + PRODUCTS
    if sample:  # se muestrean clientes, no filas, para conservar su historia completa
        ids = pd.unique(np.concatenate([c["ncodpers"].unique() for c in pd.read_csv(
            path, usecols=["ncodpers"], chunksize=1_000_000)]))
        ids = np.sort(ids)
        if len(ids) > sample:
            ids = np.random.default_rng(seed).choice(ids, sample, replace=False)
        keep = set(ids.tolist())
    parts = []
    for c in pd.read_csv(path, usecols=cols, chunksize=1_000_000, dtype=str):
        c["ncodpers"] = c["ncodpers"].astype("int64")
        if sample:
            c = c[c["ncodpers"].isin(keep)]
        for v in ATTRS + PRODUCTS:
            c[v] = pd.to_numeric(c[v].str.strip(), errors="coerce").astype("float32")
        parts.append(c)
    d = pd.concat(parts, ignore_index=True)
    d["month"] = d.pop("fecha_dato").str[:7]
    d.loc[d["antiguedad"] < 0, "antiguedad"] = np.nan  # -999999 = faltante en el original
    return d


def main():
    a = cli(__doc__).parse_args(); cfg = load_config(a.config); check_periods(cfg)
    src = cfg["data"]["raw_csv"]
    if not Path(src).exists():
        raise SystemExit(f"No existe {src}. Descárguelo de Kaggle (ver README) o ejecute make_synthetic.py")
    d = read_panel(src, cfg["data"]["sample_clients"], cfg["seed"])
    dup = int(d.duplicated(["ncodpers", "month"]).sum())
    d = d.drop_duplicates(["ncodpers", "month"]).sort_values(["ncodpers", "month"])
    audit = {"archivo": src, "sha256": sha256(src), "filas": len(d),
             "clientes": int(d["ncodpers"].nunique()), "cortes": int(d["month"].nunique()),
             "duplicados_cliente_mes": dup,
             "filas_por_mes": d["month"].value_counts().sort_index().to_dict(),
             "faltantes_pct": (d.isna().mean() * 100).round(3).to_dict()}
    d[PRODUCTS] = d[PRODUCTS].fillna(0)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    d.to_parquet(out / "panel.parquet", index=False)
    save_json(audit, out / "e1_auditoria.json")
    log.info("Panel: %d filas, %d clientes, %d cortes", len(d), audit["clientes"], audit["cortes"])


if __name__ == "__main__":
    main()
