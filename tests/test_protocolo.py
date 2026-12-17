import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import average_precision, check_periods, load_config
from markov_baselines import LatentMarkov, TransitionMatrix
from phase2_gmm_reference import migration_labels
from phase3_trajectories import trajectory_features
from phase5_evaluation import holm
from reactive_grasp import Budget, Merit, grasp_select, random_select

ROOT = Path(__file__).resolve().parents[1]


def test_ap_igual_a_sklearn_con_empates_y_pesos():
    r = np.random.default_rng(0); y = r.integers(0, 2, 500); s = r.random(500).round(1); w = r.integers(0, 4, 500)
    assert average_precision(y, s) == pytest.approx(average_precision_score(y, s))
    assert average_precision(y, s, w) == pytest.approx(average_precision_score(y, s, sample_weight=w))


def test_periodos_validos_y_separacion():
    cfg = load_config(ROOT / "config.yaml"); check_periods(cfg)
    cfg["periods"]["val"] = ["2015-08", "2015-10"]
    with pytest.raises(ValueError):
        check_periods(cfg)


def test_etiquetas():
    S = np.array([[0, 0, 1, 1], [0, 1, 0, 0], [2, -1, 2, 2]])
    assert migration_labels(S, 1, 1, "simple")[:2].tolist() == [1, 1]
    assert np.isnan(migration_labels(S, 0, 1, "simple")[2])
    assert migration_labels(S, 0, 1, "persistent")[1] == 0  # oscila y vuelve


def test_trayectoria_valores():
    f = trajectory_features(np.array([[[.9, .1], [.75, .25], [.55, .45]]]))
    assert f["tr_margen"][0] == pytest.approx(.1)
    assert f["tr_margen_d1"][0] == pytest.approx(-.4)
    assert f["tr_margen_pend"][0] == pytest.approx(-.35)


@pytest.mark.parametrize("alphas", [[.3], [.1, .5, .9]])
def test_presupuesto_igual_y_probabilidades(alphas):
    p = 12; good = {1, 4, 7}; ap = lambda S: len(good & set(S)) / 3
    m = Merit(ap, p, .02, 40); r = np.random.default_rng(1)
    info = grasp_select(m, r.random(p), np.zeros((p, p)), r, alphas, 2, 8)
    m2 = Merit(ap, p, .02, 40)
    try:
        random_select(m2, p, np.random.default_rng(1))
    except Budget:
        pass
    assert m.used == m2.used == 40
    assert sum(info["prob_final"]) == pytest.approx(1)
    assert m.best_F == max(m.cache.values())


def test_markov():
    r = np.random.default_rng(3); n, T = 800, 8
    A = np.array([[.9, .1], [.2, .8]]); B = np.array([[.9, .8, .1, .1], [.1, .2, .9, .7]])
    X = np.zeros((n, T), int); X[:, 0] = r.integers(0, 2, n)
    for t in range(1, T):
        X[:, t] = (r.random(n) > A[X[:, t - 1], 0]).astype(int)
    Y = (r.random((n, T, 4)) < B[X]).astype(int); obs = r.random((n, T)) > .05
    m1 = LatentMarkov(2, 2, 0).fit(Y, obs).loglik; m = LatentMarkov(2, 100, 0).fit(Y, obs)
    assert m.loglik > m1
    assert sorted(np.diag(m.A)) == pytest.approx([.8, .9], abs=.06)
    m.fit_mapping(Y, obs, X, 2); s = m.score(m.filter(Y, obs)[:, -1], X[:, -1], 1)
    assert ((s >= 0) & (s <= 1)).all()
    assert np.diag(TransitionMatrix().fit(X, 2, T - 1).A) == pytest.approx([.9, .8], abs=.04)


def test_filtro_no_usa_el_futuro():
    r = np.random.default_rng(5); Y = r.integers(0, 2, (50, 6, 3)); obs = np.ones((50, 6), bool)
    m = LatentMarkov(2, 10, 0).fit(Y, obs); Z = Y.copy(); Z[:, 4:] = 1 - Z[:, 4:]
    assert np.allclose(m.filter(Y, obs)[:, :4], m.filter(Z, obs)[:, :4])


def test_holm():
    assert holm([.01, .04, .03]).tolist() == pytest.approx([.03, .06, .06])
