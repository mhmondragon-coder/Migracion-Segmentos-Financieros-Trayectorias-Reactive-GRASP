"""Selectores de características con igual presupuesto: filtro (M3), búsqueda
aleatoria (M4), GRASP con alfa fijo (M5) y Reactive GRASP (M6).

Función de mérito: F(S) = AP_val(S) - lambda * |S| / p
Reactive GRASP sigue a Prais y Ribeiro (2000): la probabilidad de cada alfa se
actualiza según la calidad media de las soluciones que produjo.
"""
import numpy as np
from sklearn.feature_selection import mutual_info_classif


class Budget(Exception):
    """Se agotó el presupuesto de evaluaciones del clasificador."""


class Merit:
    def __init__(self, ap_fn, p, lam, budget):
        self.ap_fn, self.p, self.lam, self.budget = ap_fn, p, lam, budget
        self.cache, self.used, self.best, self.best_F = {}, 0, None, -np.inf

    def __call__(self, S):
        key = tuple(sorted(S))
        if key not in self.cache:
            if self.used >= self.budget:
                raise Budget
            self.used += 1
            F = self.ap_fn(list(key)) - self.lam * len(key) / self.p
            self.cache[key] = F
            if F > self.best_F:
                self.best, self.best_F = list(key), F
        return self.cache[key]


def relevance_redundancy(X, y, seed, max_rows=20000):
    """Relevancia (información mutua) y redundancia (|correlación|), solo con entrenamiento."""
    rng = np.random.default_rng(seed)
    i = rng.choice(len(X), min(len(X), max_rows), replace=False)
    rel = mutual_info_classif(X[i], y[i], random_state=seed)
    with np.errstate(invalid="ignore", divide="ignore"):
        red = np.nan_to_num(np.abs(np.corrcoef(X[i].T)))
    return rel / (rel.max() or 1), red


def filter_select(merit, rel):
    order = np.argsort(-rel)
    sizes = np.unique(np.linspace(1, len(rel), min(merit.budget, len(rel))).astype(int))
    for s in sizes:
        merit(order[:s])


def random_select(merit, p, rng):
    for _ in range(merit.budget * 20):
        merit(rng.choice(p, rng.integers(1, p + 1), replace=False))


def construct(rel, red, alpha, size, rng):
    """Construcción voraz aleatorizada con lista restringida de candidatos (LRC)."""
    S, rest = [], list(range(len(rel)))
    while len(S) < size:
        g = rel[rest] - (red[np.ix_(rest, S)].mean(1) if S else 0)
        rcl = np.flatnonzero(g >= g.max() - alpha * (g.max() - g.min()))
        S.append(rest.pop(int(rng.choice(rcl))))
    return S


def local_search(merit, S, p, rng, max_moves):
    """Primera mejora con movimientos de eliminar, agregar e intercambiar."""
    S, F = list(S), merit(S)
    for _ in range(max_moves):
        out = [j for j in range(p) if j not in S]
        move = rng.choice(["drop", "add", "swap"])
        T = list(S)
        if move != "add" and len(T) > 1:
            T.pop(int(rng.integers(len(T))))
        if move != "drop" and out:
            T.append(int(rng.choice(out)))
        F2 = merit(T)
        if F2 > F:
            S, F = T, F2
    return F


def grasp_select(merit, rel, red, rng, alphas, update_every, delta, moves=6):
    """Un solo alfa = GRASP clásico; varios = Reactive GRASP. Devuelve las probabilidades."""
    p = len(rel); alphas = np.asarray(alphas, float)
    prob = np.full(len(alphas), 1 / len(alphas)); hist = [[] for _ in alphas]; trace = []
    try:
        for it in range(1, merit.budget * 20):
            i = int(rng.choice(len(alphas), p=prob))
            S = construct(rel, red, alphas[i], int(rng.integers(2, max(3, p // 2) + 1)), rng)
            hist[i].append(local_search(merit, S, p, rng, moves))
            if len(alphas) > 1 and it % update_every == 0 and all(hist):
                q = np.clip([np.mean(h) / merit.best_F if merit.best_F > 0 else 1 for h in hist], 1e-6, None) ** delta
                prob = q / q.sum(); trace.append(prob.round(4).tolist())
    except Budget:
        pass
    return {"alphas": alphas.tolist(), "prob_final": prob.tolist(), "actualizaciones": trace}
