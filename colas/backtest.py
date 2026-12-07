"""Pruebas de backtesting del VaR: Kupiec, Christoffersen y bootstrap por bloques."""
import numpy as np
from scipy import stats


def kupiec(hits, p):
    """Cobertura incondicional (Kupiec, 1995). H0: la tasa de excepciones es p. LR ~ χ²(1).

    Devuelve (tasa observada, p-valor).
    """
    hits = np.asarray(hits, bool)
    n, x = len(hits), int(hits.sum())
    ph = x / n
    ll1 = 0.0 if x in (0, n) else x * np.log(ph) + (n - x) * np.log(1 - ph)
    lr = -2 * (x * np.log(p) + (n - x) * np.log(1 - p) - ll1)
    return ph, float(stats.chi2.sf(lr, 1))


def christoffersen(hits):
    """Independencia (Christoffersen, 1998). H0: una excepción hoy no cambia la probabilidad de otra mañana."""
    h = np.asarray(hits, int)
    a, b = h[:-1], h[1:]
    n00, n01 = ((a == 0) & (b == 0)).sum(), ((a == 0) & (b == 1)).sum()
    n10, n11 = ((a == 1) & (b == 0)).sum(), ((a == 1) & (b == 1)).sum()
    p01, p11 = n01 / max(n00 + n01, 1), n11 / max(n10 + n11, 1)
    p = (n01 + n11) / len(b)
    ll = lambda q, k0, k1: (k0 * np.log(1 - q) if k0 else 0) + (k1 * np.log(q) if k1 else 0)
    lr = -2 * (ll(p, n00 + n10, n01 + n11) - ll(p01, n00, n01) - ll(p11, n10, n11))
    return float(stats.chi2.sf(lr, 1))


def bootstrap_bloques(H, niveles, bloque=30, n_rep=2000, semilla=123):
    """Bootstrap circular por bloques de las excepciones, sin re-estimar el modelo.

    H: matriz (días × series) de excepciones, o un dict {variante: matriz}. Todas las variantes usan los mismos
    bloques en cada réplica. Devuelve la fracción de réplicas en que todas las series pasan Kupiec (p > 0.05);
    con un dict, devuelve ({variante: fracción}, fracción en que pasa al menos una variante).
    """
    unico = not isinstance(H, dict)
    Hs = {"_": H} if unico else H
    Hs = {k: np.asarray(v, bool) for k, v in Hs.items()}
    n = len(next(iter(Hs.values())))
    gen = np.random.default_rng(semilla)
    k = int(np.ceil(n / bloque))
    pasa = {v: 0 for v in Hs}
    alguna = 0
    for _ in range(n_rep):
        ini = gen.integers(0, n, k)
        idx = ((ini[:, None] + np.arange(bloque)) % n).ravel()[:n]
        ok = {v: all(kupiec(M[idx, j], p)[1] > 0.05 for j, p in enumerate(niveles)) for v, M in Hs.items()}
        for v in ok:
            pasa[v] += ok[v]
        alguna += any(ok.values())
    pasa = {v: c / n_rep for v, c in pasa.items()}
    return pasa["_"] if unico else (pasa, alguna / n_rep)
