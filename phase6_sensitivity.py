"""FASE 6 (E4): sensibilidad de K, L y regla de migración, y explicaciones SHAP.

Cada escenario repite las fases 2 a 5 en su propia carpeta, con la base ya evaluada.
"""
import copy, shutil, subprocess, sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

from common import cli, load_config, load_json, log, save_json


def main():
    a = cli(__doc__).parse_args(); cfg = load_config(a.config); base = Path(a.out)
    if not (base / "e3_metricas.csv").exists():
        raise SystemExit("Ejecute primero las fases 1 a 5")
    K = load_json(base / "e1_gmm.json")["K"]; h0 = cfg["horizons"][0]
    sc = {f"K={k}": ("gmm", "k_fixed", k) for k in (K - 1, K + 1) if k >= 2}
    sc.update({f"L={l}": (None, "window_L", l) for l in (2, 3, 4) if l != cfg["window_L"]})
    other = "persistent" if cfg["migration_rule"] == "simple" else "simple"
    sc[f"regla={other}"] = (None, "migration_rule", other)

    def summary(d):
        m = pd.read_csv(d / "e3_metricas.csv").query("modelo in ['M2', 'M6']").set_index(["h", "modelo"])
        r = pd.read_csv(d / "e2_ejecuciones.csv"); r = r[(r.modelo == "M6") & (r.h == h0)].set_index("semilla").variables
        return m, r.str.split("|").map(set)

    bm, bs = summary(base); rows = []
    for name, (sec, key, val) in sc.items():
        c = copy.deepcopy(cfg); (c[sec] if sec else c)[key] = val
        d = base / "sensibilidad" / name.replace("=", "_"); shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
        shutil.copy(base / "panel.parquet", d); (d / "config.yaml").write_text(yaml.safe_dump(c, allow_unicode=True))
        for ph in ("phase2_gmm_reference", "phase3_trajectories", "phase4_selection_training", "phase5_evaluation"):
            subprocess.run([sys.executable, f"{ph}.py", "--config", str(d / "config.yaml"), "--out", str(d)], check=True)
        m, s = summary(d)
        # con otro K cambian las columnas de pertenencia: Jaccard solo informa los nombres compartidos
        jac = np.mean([len(bs[i] & s[i]) / len(bs[i] | s[i]) for i in bs.index if i in s.index])
        for h in cfg["horizons"]:
            x = m.loc[(h, "M6")]
            rows.append({"escenario": name, "h": h, "dAP_abs": abs(x.ap - bm.loc[(h, "M6")].ap),
                         "jaccard": jac if h == h0 else np.nan,
                         "brier_ok": bool(x.brier_cal <= m.loc[(h, "M2")].brier_cal)})
    r = pd.DataFrame(rows); r.to_csv(base / "e4_sensibilidad.csv", index=False); p = r[r.h == h0]
    save_json({"CE2": bool((p.dAP_abs <= .02).all() and p.jaccard.mean() >= .5 and p.brier_ok.all())}, base / "e4_decision.json")

    import shap
    e = pd.read_csv(base / "e2_ejecuciones.csv"); e = e[(e.modelo == "M6") & (e.h == h0)]
    clf, feats = joblib.load(base / e.loc[e.F_val.idxmax(), "archivo"])
    q = pd.read_parquet(base / "dataset.parquet", filters=[("block", "==", "test")])[feats]
    v = shap.TreeExplainer(clf).shap_values(q.sample(min(len(q), 5000), random_state=cfg["seed"]))
    pd.Series(np.abs(v).mean(0), feats, name="shap_medio_abs").sort_values(ascending=False).to_csv(
        base / "e4_shap.csv", index_label="variable")
    log.info("E4 terminado")


if __name__ == "__main__":
    main()
