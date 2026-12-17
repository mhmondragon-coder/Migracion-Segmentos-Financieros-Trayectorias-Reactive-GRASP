"""FASE 4 (E2): ajuste en validación, selección M0-M6 y líneas base de Markov.

No lee el bloque de prueba. Al final congela las configuraciones con su huella.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from common import PRODUCTS, average_precision, check_periods, cli, load_config, log, save_json, sha256
from markov_baselines import LatentMarkov, TransitionMatrix
from reactive_grasp import (Budget, Merit, filter_select, grasp_select, random_select,
                            relevance_redundancy)


def new_model(params, seed):
    return XGBClassifier(**params, subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                         eval_metric="aucpr", random_state=seed, n_jobs=-1)


def columns(q):
    a0 = [c for c in q if c.startswith("a0_")]; a1 = a0 + [c for c in q if c.startswith("a1_")]
    return {"A0": a0, "A1": a1, "A2": a1 + [c for c in q if c.startswith("a2_")]}


def product_cube(panel, clients, months):
    Y = np.zeros((len(clients), len(months), len(PRODUCTS)), "int8")
    i = np.searchsorted(clients, panel["ncodpers"]); j = np.searchsorted(months, panel["month"])
    Y[i, j] = panel[PRODUCTS].to_numpy("int8")
    return Y


def main():
    a = cli(__doc__).parse_args(); cfg = load_config(a.config); check_periods(cfg)
    out = Path(a.out); sc = cfg["search"]; seed = cfg["seed"]
    q = pd.read_parquet(out / "dataset.parquet", filters=[("block", "in", ["train", "val"])])
    cols = columns(q); frozen = {}; runs = []
    (out / "modelos").mkdir(exist_ok=True)
    for h in cfg["horizons"]:
        y = f"y_h{h}"; tr = q[(q.block == "train") & q[y].notna()]; va = q[(q.block == "val") & q[y].notna()]
        for name, b in (("entrenamiento", tr), ("validación", va)):
            if b[y].sum() < 20:
                raise SystemExit(f"h={h}: muy pocas migraciones en {name}; revise la auditoría E1")
        best = {}
        for rep, c in cols.items():  # mismo espacio de hiperparámetros para cada representación
            ap = [average_precision(va[y], new_model(g, seed).fit(tr[c], tr[y]).predict_proba(va[c])[:, 1])
                  for g in cfg["xgb_grid"]]
            best[rep] = cfg["xgb_grid"][int(np.argmax(ap))]
        c2 = cols["A2"]; p = len(c2); lam = sc["lambda"]
        ts = tr.sample(min(len(tr), sc["max_search_rows"]), random_state=seed)
        Xt, yt = ts[c2].to_numpy(), ts[y].to_numpy(); Xv, yv = va[c2].to_numpy(), va[y].to_numpy()
        rel, red = relevance_redundancy(Xt, yt, seed)

        def merit_fn():
            f = lambda S: average_precision(yv, new_model(best["A2"], seed).fit(Xt[:, S], yt).predict_proba(Xv[:, S])[:, 1])
            return Merit(f, p, lam, sc["budget"])

        def keep(model, feats, rep, s, F=np.nan, used=0, info=None):
            clf = new_model(best[rep], s).fit(tr[feats], tr[y])
            pv = clf.predict_proba(va[feats])[:, 1]; f = f"modelos/{model}_h{h}_s{s}.joblib"
            joblib.dump((clf, feats), out / f)
            ap = average_precision(va[y], pv)
            runs.append({"modelo": model, "h": h, "semilla": s, "n_vars": len(feats), "p": p, "ap_val": ap,
                         "F_val": ap - lam * len(feats) / p if np.isnan(F) else F, "evaluaciones": used,
                         "archivo": f, "variables": "|".join(feats)})
            if info:
                save_json(info, out / f"modelos/{model}_h{h}_s{s}_alfas.json")

        for model, rep in (("M0", "A0"), ("M1", "A1"), ("M2", "A2")):
            keep(model, cols[rep], rep, seed)
        m = merit_fn(); filter_select(m, rel); keep("M3", [c2[j] for j in m.best], "A2", seed, m.best_F, m.used)
        for s in range(sc["seeds"]):
            for model in ("M4", "M5", "M6"):
                m = merit_fn(); rng = np.random.default_rng([seed, s]); info = None
                if model == "M4":
                    try:
                        random_select(m, p, rng)
                    except Budget:
                        pass
                else:
                    al = [sc["alpha_fixed"]] if model == "M5" else sc["alphas"]
                    info = grasp_select(m, rel, red, rng, al, sc["update_every"], sc["delta_reactive"])
                keep(model, [c2[j] for j in m.best], "A2", s, m.best_F, m.used, info)
            log.info("h=%d semilla %d/%d", h, s + 1, sc["seeds"])
        frozen[f"h{h}"] = {"xgb": best}

    # Líneas base de Markov: solo meses hasta el primer origen de validación
    z = np.load(out / "pertenencias.npz"); S, clients, months = z["S"], z["clients"], z["months"]
    last = list(months).index(cfg["periods"]["val"][0]); K = z["P"].shape[2]
    panel = pd.read_parquet(out / "panel.parquet", columns=["ncodpers", "month"] + PRODUCTS)
    Y = product_cube(panel[panel.month <= months[last]], clients, months)[:, :last + 1]; So = S[:, :last + 1]
    lm = cfg["lmm"]; i = np.random.default_rng(seed).permutation(len(clients))[:lm["max_clients"]]
    i = i[(So[i] >= 0).any(1)]
    lb2 = LatentMarkov(lm["n_classes"], lm["max_iter"], seed).fit(Y[i], So[i] >= 0)
    lb2.fit_mapping(Y[i], So[i] >= 0, So[i], K)
    joblib.dump({"LB1": TransitionMatrix().fit(S, K, last), "LB2": lb2}, out / "modelos/markov.joblib")

    r = pd.DataFrame(runs); r.to_csv(out / "e2_ejecuciones.csv", index=False)
    frozen["config"] = cfg
    frozen["sha256"] = {f.relative_to(out).as_posix(): sha256(f) for f in
                        [out / "e2_ejecuciones.csv", *sorted((out / "modelos").glob("*.joblib"))]}
    save_json(frozen, out / "e2_configuraciones_congeladas.json")
    log.info("Configuraciones congeladas: %d modelos", len(r))


if __name__ == "__main__":
    main()
