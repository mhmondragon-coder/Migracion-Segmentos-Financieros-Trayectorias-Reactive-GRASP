"""FASE 2 (E1): GMM de referencia congelado, estabilidad y tasa de migración."""
from itertools import combinations
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from common import PRODUCTS, check_periods, cli, load_config, log, month_range, save_json


class ReferenceSegmentation:
    """Preprocesamiento + GMM. Se ajusta una vez y después solo se aplica."""

    def fit_transform(self, d, var):
        self.median = d[["renta", "antiguedad"]].median()
        self.cols = [p for p in PRODUCTS if d[p].std() > 0]
        self.sc_p = StandardScaler().fit(d[self.cols])
        self.pca = PCA(var, svd_solver="full").fit(self.sc_p.transform(d[self.cols]))
        self.sc_c = StandardScaler().fit(self._cont(d))
        return self.transform(d)

    def _cont(self, d):
        c = d[["renta", "antiguedad"]].fillna(self.median).to_numpy(float)
        c[:, 0] = np.log1p(c[:, 0])
        return c

    def transform(self, d):
        return np.hstack([self.pca.transform(self.sc_p.transform(d[self.cols])),
                          self.sc_c.transform(self._cont(d))])

    def predict_proba(self, d):
        return self.gmm.predict_proba(self.transform(d))


def fit_gmm(X, k, seed):
    return GaussianMixture(k, covariance_type="full", reg_covar=1e-2, max_iter=300,
                           n_init=2, random_state=seed).fit(X)


def migration_labels(S, month_i, h, rule):
    """1 si el segmento dominante en t+h difiere del de t; NaN si no se observa."""
    if month_i + h >= S.shape[1]:
        return np.full(len(S), np.nan)
    now, fut = S[:, month_i], S[:, month_i + h]
    y = np.where((now < 0) | (fut < 0), np.nan, (now != fut).astype(float))
    if rule == "persistent":
        if month_i + h + 1 >= S.shape[1]:
            return np.full(len(S), np.nan)
        nxt = S[:, month_i + h + 1]
        y = np.where((y == 1) & (nxt != fut), np.where(nxt < 0, np.nan, 0.0), y)
    return y


def main():
    a = cli(__doc__).parse_args(); cfg = load_config(a.config); check_periods(cfg)
    out = Path(a.out); g = cfg["gmm"]; seed = cfg["seed"]
    d = pd.read_parquet(out / "panel.parquet")
    ref = d[d["month"].isin(month_range(cfg["periods"]["reference"]))]
    ref = ref.sample(min(len(ref), g["max_fit_rows"]), random_state=seed)
    seg = ReferenceSegmentation(); X = seg.fit_transform(ref, g["pca_variance"])
    ks = [g["k_fixed"]] if g["k_fixed"] else range(g["k_range"][0], g["k_range"][1] + 1)
    bic = {k: fit_gmm(X, k, seed).bic(X) for k in ks}
    K = min(bic, key=bic.get)
    fits = [fit_gmm(X, K, seed + s) for s in range(g["stability_seeds"])]
    labs = [f.predict(X) for f in fits]
    ari = [adjusted_rand_score(x, y) for x, y in combinations(labs, 2)]
    seg.gmm, seg.K = fits[0], K
    joblib.dump(seg, out / "segmentacion.joblib")

    months = sorted(d["month"].unique()); clients = np.sort(d["ncodpers"].unique())
    ci = np.searchsorted(clients, d["ncodpers"]); mi = d["month"].map({m: i for i, m in enumerate(months)}).to_numpy()
    P = np.full((len(clients), len(months), K), np.nan, "float32")
    for lo in range(0, len(d), 500_000):
        P[ci[lo:lo+500_000], mi[lo:lo+500_000]] = seg.predict_proba(d.iloc[lo:lo+500_000])
    S = np.where(np.isnan(P[..., 0]), -1, np.nan_to_num(P).argmax(-1)).astype("int16")
    np.savez_compressed(out / "pertenencias.npz", P=P, S=S, clients=clients, months=np.array(months))

    rates = []
    for m in sum((month_range(cfg["periods"][b]) for b in ("train", "val")), []):  # prueba excluida
        for h in cfg["horizons"]:
            for rule in ("simple", "persistent"):
                y = migration_labels(S, months.index(m), h, rule); seen = S[:, months.index(m)] >= 0
                rates.append({"origen": m, "h": h, "regla": rule, "elegibles": int((~np.isnan(y)).sum()),
                              "tasa_migracion": float(np.nanmean(y)) if (~np.isnan(y)).any() else np.nan,
                              "perdida_seguimiento": float(np.isnan(y[seen]).mean())})
    pd.DataFrame(rates).to_csv(out / "e1_tasa_migracion.csv", index=False)
    pd.crosstab(seg.gmm.predict(X), ref["segmento"].fillna("sin dato").to_numpy()).to_csv(
        out / "e1_contingencia_segmento_nativo.csv")
    save_json({"K": int(K), "BIC": {int(k): v for k, v in bic.items()}, "ARI_medio": float(np.mean(ari)),
               "ARI_min": float(np.min(ari)), "cumple_ARI_0.80": bool(np.mean(ari) >= 0.80),
               "referencia": cfg["periods"]["reference"]}, out / "e1_gmm.json")
    log.info("GMM congelado: K=%d, ARI medio=%.3f", K, np.mean(ari))


if __name__ == "__main__":
    main()
