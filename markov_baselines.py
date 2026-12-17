"""Líneas base de Markov: LB1 (matriz de transición) y LB2 (modelo latente).

LB2 sigue la idea de Paas et al. (2007): clases latentes con indicadores Bernoulli
y cadena de primer orden con parámetros constantes. Esta versión no incluye
covariables. Las clases se traducen a los segmentos del GMM con P(segmento | clase).
"""
import numpy as np


class TransitionMatrix:
    def fit(self, S, K, last):
        C = np.full((K, K), 0.5)
        for t in range(last):  # usa pares (t, t+1) con t+1 <= last
            ok = (S[:, t] >= 0) & (S[:, t + 1] >= 0)
            np.add.at(C, (S[ok, t], S[ok, t + 1]), 1)
        self.A = C / C.sum(1, keepdims=True)
        return self

    def score(self, seg, h):
        return 1 - np.diag(np.linalg.matrix_power(self.A, h))[seg]


class LatentMarkov:
    def __init__(self, n_classes, max_iter=60, seed=0, tol=1e-5):
        self.C, self.max_iter, self.seed, self.tol = n_classes, max_iter, seed, tol

    def _logB(self, Y, obs):
        lb = Y @ np.log(self.B).T + (1 - Y) @ np.log(1 - self.B).T
        return np.where(obs[..., None], lb, 0.0)  # mes no observado: no aporta evidencia

    def _forward(self, Y, obs):
        lb = self._logB(Y, obs); m = lb.max(-1, keepdims=True); b = np.exp(lb - m)
        n, T = obs.shape; al = np.empty((n, T, self.C)); ll = np.zeros(n)
        for t in range(T):
            x = (self.pi if t == 0 else al[:, t - 1] @ self.A) * b[:, t]
            c = x.sum(1, keepdims=True); al[:, t] = x / c; ll += np.log(c[:, 0]) + m[:, t, 0]
        return al, b, ll

    def fit(self, Y, obs):
        """Y: (clientes, meses, productos) binario; obs: meses observados. EM hacia adelante-atrás."""
        rng = np.random.default_rng(self.seed); C = self.C; n, T, J = Y.shape
        Y = np.where(obs[..., None], Y, 0).astype(float)
        self.pi = np.full(C, 1 / C); self.A = np.full((C, C), 0.1 / max(C - 1, 1)); np.fill_diagonal(self.A, 0.9)
        mean = Y[obs].mean(0)
        self.B = np.clip(mean * rng.uniform(0.3, 1.9, (C, J)), 0.005, 0.95); prev = -np.inf
        for self.n_iter in range(1, self.max_iter + 1):
            al, b, ll = self._forward(Y, obs)
            be = np.ones((n, C)); G = np.empty_like(al); xi = np.zeros((C, C)); G[:, -1] = al[:, -1]
            for t in range(T - 2, -1, -1):
                v = b[:, t + 1] * be
                x = al[:, t]; den = ((x @ self.A) * v).sum(1, keepdims=True)
                xi += self.A * (x.T @ (v / den))
                be = v @ self.A.T; be /= be.max(1, keepdims=True)
                g = x * be; G[:, t] = g / g.sum(1, keepdims=True)
            self.pi = G[:, 0].mean(0) + 1e-9; self.pi /= self.pi.sum()
            self.A = (xi + 1e-6) / (xi + 1e-6).sum(1, keepdims=True)
            w = G * obs[..., None]
            self.B = np.clip(np.einsum("ntc,ntj->cj", w, Y) / (w.sum((0, 1))[:, None] + 1e-9), 1e-4, 1 - 1e-4)
            self.loglik = ll.sum()
            if abs(self.loglik - prev) < self.tol * abs(self.loglik):
                break
            prev = self.loglik
        return self

    def filter(self, Y, obs):
        """P(clase en t | historia hasta t) para cada mes."""
        return self._forward(np.where(obs[..., None], Y, 0).astype(float), obs)[0]

    def fit_mapping(self, Y, obs, S, K):
        al = self.filter(Y, obs); M = np.full((self.C, K), 1e-3)
        for k in range(K):
            M[:, k] += al[S == k].sum(0)
        self.M = M / M.sum(1, keepdims=True)
        return self

    def score(self, alpha_t, seg, h):
        fut = alpha_t @ np.linalg.matrix_power(self.A, h) @ self.M
        return 1 - fut[np.arange(len(seg)), seg]
