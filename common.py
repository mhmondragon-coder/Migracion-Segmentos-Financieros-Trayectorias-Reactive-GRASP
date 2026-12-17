"""Utilidades compartidas por todas las fases."""
import argparse, hashlib, json, logging
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

PRODUCTS = [f"ind_{p}_ult1" for p in (
    "ahor_fin aval_fin cco_fin cder_fin cno_fin ctju_fin ctma_fin ctop_fin ctpp_fin "
    "deco_fin deme_fin dela_fin ecue_fin fond_fin hip_fin plan_fin pres_fin reca_fin "
    "tjcr_fin valo_fin viv_fin nomina nom_pens recibo").split()]
ATTRS = ["age", "antiguedad", "ind_nuevo", "ind_actividad_cliente", "renta"]

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("migraciones")


def cli(desc):
    p = argparse.ArgumentParser(description=desc)
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--out", default="results/run", help="carpeta de salida de la ejecución")
    return p


def load_config(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def month_range(pair):
    return [str(m) for m in pd.period_range(pair[0], pair[1], freq="M")]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=float), encoding="utf-8")


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def check_periods(cfg):
    """Controles L1 y L3: orden temporal y separación de h meses entre bloques."""
    idx = lambda m: pd.Period(m, "M").ordinal
    p, hmax = cfg["periods"], max(cfg["horizons"])
    if idx(p["reference"][1]) >= idx(p["train"][0]):
        raise ValueError("L1: el periodo de referencia debe terminar antes del primer origen")
    for a, b in (("train", "val"), ("val", "test")):
        if idx(p[b][0]) - idx(p[a][1]) < hmax:
            raise ValueError(f"L3: se requieren al menos {hmax} meses entre {a} y {b}")


def average_precision(y, s, w=None):
    """AP con pesos y manejo de empates (equivale a scikit-learn)."""
    y = np.asarray(y, float); s = np.asarray(s, float)
    w = np.ones_like(y) if w is None else np.asarray(w, float)
    o = np.argsort(-s, kind="mergesort")
    y, s, w = y[o], s[o], w[o]
    end = np.r_[np.where(np.diff(s))[0], len(s) - 1]
    tp, n = np.cumsum(y * w)[end], np.cumsum(w)[end]
    if tp[-1] <= 0:
        return float("nan")
    prec = np.divide(tp, n, out=np.zeros_like(tp), where=n > 0)
    return float(np.sum(np.diff(np.r_[0.0, tp]) / tp[-1] * prec))
