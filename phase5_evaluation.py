"""FASE 5 (E3): evaluación única en prueba, intervalos y reglas de decisión."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, norm, wilcoxon
from sklearn.isotonic import IsotonicRegression

from common import (average_precision, check_periods, cli, load_config, load_json, log, save_json, sha256)
from phase4_selection_training import product_cube


def alert_metrics(y, s, origin, frac):
    """Precisión, sensibilidad y lift con k = frac de elegibles; media entre orígenes."""
    r = []
    for o in np.unique(origin):
        i = origin == o; k = max(1, int(round(frac * i.sum()))); top = np.argsort(-s[i], kind="mergesort")[:k]
        hit = y[i][top].sum(); r.append((hit / k, hit / max(y[i].sum(), 1), hit / k / max(y[i].mean(), 1e-12)))
    return dict(zip(("prec_k", "sens_k", "lift_k"), np.mean(r, 0)))


def bootstrap(y, scores, client, B, seed):
    """Bootstrap pareado por conglomerados de clientes; devuelve AP por réplica y modelo."""
    u, g = np.unique(client, return_inverse=True); rng = np.random.default_rng(seed)
    res = {k: np.empty(B) for k in scores}
    for b in range(B):
        w = np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[g]
        for k, s in scores.items():
            res[k][b] = average_precision(y, s, w)
    return res


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m)
    adj[o] = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * p[o]))
    return adj


def main():
    a = cli(__doc__).parse_args(); cfg = load_config(a.config); check_periods(cfg)
    out = Path(a.out); ev = cfg["evaluation"]; fr = load_json(out / "e2_configuraciones_congeladas.json")
    if fr["config"] != cfg:
        raise SystemExit("La configuración cambió después de congelarse en E2")
    for f, h_ in fr["sha256"].items():
        if sha256(out / f) != h_:
            raise SystemExit(f"Huella distinta en {f}: no se evalúa el bloque de prueba")
    if (out / "e3_metricas.csv").exists():
        raise SystemExit("E3 ya se ejecutó en esta carpeta: el bloque de prueba se usa una sola vez")
    runs = pd.read_csv(out / "e2_ejecuciones.csv"); mk = joblib.load(out / "modelos/markov.joblib")
    q = pd.read_parquet(out / "dataset.parquet", filters=[("block", "in", ["val", "test"])])
    z = np.load(out / "pertenencias.npz"); S, clients, months = z["S"], z["clients"], list(z["months"])
    last = months.index(cfg["periods"]["test"][1])
    panel = pd.read_parquet(out / "panel.parquet"); panel = panel[panel.month <= months[last]]
    al = mk["LB2"].filter(product_cube(panel, clients, np.array(months))[:, :last + 1], S[:, :last + 1] >= 0)
    lb = q[["ncodpers", "origin", "seg_t"]]
    ci = np.searchsorted(clients, lb.ncodpers); ti = lb.origin.map({m: i for i, m in enumerate(months)}).to_numpy()

    rows, seeds_ap, ci_rows, dec = [], [], [], {}; p_he3, pareto = [], {}
    for h in cfg["horizons"]:
        y = f"y_h{h}"; ok = q[y].notna(); te = q[ok & (q.block == "test")]; va = q[ok & (q.block == "val")]
        yt = te[y].to_numpy(); org = te.origin.to_numpy(); sc, nv = {}, {}
        for mname, g in runs[runs.h == h].groupby("modelo"):
            for r in g.itertuples():
                clf, feats = joblib.load(out / r.archivo)
                s = clf.predict_proba(te[feats])[:, 1]
                seeds_ap.append({"modelo": mname, "h": h, "semilla": r.semilla, "ap": average_precision(yt, s),
                                 "n_vars": r.n_vars, "F_val": r.F_val})
                if r.Index == g.F_val.idxmax():  # representante elegido en validación
                    iso = IsotonicRegression(out_of_bounds="clip").fit(clf.predict_proba(va[feats])[:, 1], va[y])
                    sc[mname], nv[mname] = s, r.n_vars; brier = np.mean((iso.predict(s) - yt) ** 2)
            rows.append({"modelo": mname, "h": h, "n_vars": nv[mname], "ap": average_precision(yt, sc[mname]),
                         **alert_metrics(yt, sc[mname], org, ev["k_alerts"]), "brier_cal": brier})
        pos = q.index.get_indexer(te.index); seg = te.seg_t.to_numpy()
        sc["LB1"] = mk["LB1"].score(seg, h); sc["LB2"] = mk["LB2"].score(al[ci[pos], ti[pos]], seg, h)
        for n in ("LB1", "LB2"):
            rows.append({"modelo": n, "h": h, "ap": average_precision(yt, sc[n]),
                         **alert_metrics(yt, sc[n], org, ev["k_alerts"])})
        bs = bootstrap(yt, sc, te.ncodpers.to_numpy(), ev["bootstrap"], cfg["seed"])
        for n, v in bs.items():
            ci_rows.append({"h": h, "contraste": n, "estimacion": average_precision(yt, sc[n]),
                            "ic_inf": np.nanpercentile(v, 2.5), "ic_sup": np.nanpercentile(v, 97.5)})
        d = {}
        for x, w in (("M2", "M1"), ("M6", "M2"), ("M6", "LB2")):
            v = bs[x] - bs[w]; d[x + w] = np.nanpercentile(v, 2.5)
            ci_rows.append({"h": h, "contraste": f"{x}-{w}", "ic_inf": d[x + w], "ic_sup": np.nanpercentile(v, 97.5),
                            "estimacion": average_precision(yt, sc[x]) - average_precision(yt, sc[w]),
                            "p_unilateral": (np.sum(v <= 0) + 1) / (len(v) + 1)})
        F = runs[runs.h == h].pivot_table(index="semilla", columns="modelo", values="F_val")[["M5", "M6"]].dropna()
        diff = (F.M6 - F.M5).to_numpy(); nz = diff[diff != 0]
        pw = wilcoxon(nz, alternative="greater").pvalue if len(nz) else 1.0
        p_he3.append(pw); r_eff = norm.isf(min(max(pw, 1e-16), 1 - 1e-16)) / np.sqrt(max(len(nz), 1))
        pt = pd.DataFrame([{"m": n, "ap": average_precision(yt, sc[n]), "v": nv[n]} for n in ("M3", "M4", "M5", "M6")]).set_index("m")
        m6 = pt.loc["M6"]; dom = [n for n in ("M3", "M4", "M5") if pt.ap[n] >= m6.ap and pt.v[n] <= m6.v
                                  and (pt.ap[n] > m6.ap or pt.v[n] < m6.v)]
        dec[h] = {"R1_HE1": bool(d["M2M1"] > 0),
                  "R2_HE2": bool(nv["M6"] <= 0.5 * nv["M2"] and d["M6M2"] > -ev["delta"]),
                  "R3_lift2": bool(next(r["lift_k"] for r in rows if r["modelo"] == "M6" and r["h"] == h) >= 2),
                  "M6_no_dominado": not dom, "M6_supera_LB2": bool(d["M6LB2"] > 0),
                  "HE3": {"mediana_dF": float(np.median(diff)), "p": pw, "r": float(r_eff)}}
    # Holm para HE1 en los horizontes secundarios y para HE3 entre horizontes
    C = pd.DataFrame(ci_rows); sec = [h for h in cfg["horizons"] if h != 1]
    for h, padj in zip(cfg["horizons"], holm(p_he3)):
        e = dec[h]["HE3"]; e["p_holm"] = float(padj); e["acepta"] = bool(e["mediana_dF"] > 0 and padj < .05 and e["r"] >= .3)
    ps = [C[(C.h == h) & (C.contraste == "M2-M1")].p_unilateral.iloc[0] for h in sec]
    for h, padj in zip(sec, holm(ps) if sec else []):
        dec[h]["R1_HE1"] = bool(dec[h]["R1_HE1"] and padj < 0.025)
    A = pd.DataFrame(seeds_ap); blocks = []
    for (h, s), g in A[A.modelo.isin(["M4", "M5", "M6"])].groupby(["h", "semilla"]):
        fix = A[(A.h == h) & A.modelo.isin(["M2", "M3"])].set_index("modelo").ap
        blocks.append([fix.M2, fix.M3, *g.set_index("modelo").ap[["M4", "M5", "M6"]]])
    B = np.array(blocks); fs, fp = friedmanchisquare(*B.T) if len(B) > 2 else (np.nan, np.nan)
    e = dec[1]; core = e["R1_HE1"] and e["R2_HE2"]
    pg = "refutada" if not core else "respaldada" if e["R3_lift2"] and e["M6_no_dominado"] else "respaldo parcial"
    pd.DataFrame(rows).to_csv(out / "e3_metricas.csv", index=False); C.to_csv(out / "e3_intervalos.csv", index=False)
    A.to_csv(out / "e3_por_semilla.csv", index=False)
    save_json({"PG_h1": pg, "por_horizonte": dec,
               "CE1": all(dec[h]["R3_lift2"] for h in cfg["horizons"] if h <= 2),
               "friedman_M2_M6": {"chi2": fs, "p": fp, "W_kendall": fs / (len(B) * 4)}}, out / "e3_decisiones.json")
    log.info("E3 terminado. PG: %s", pg)


if __name__ == "__main__":
    main()
