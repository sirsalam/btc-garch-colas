"""Pruebas rápidas (sin internet): distribuciones, VaR/ES analíticos y pruebas de backtesting."""
import numpy as np
import pandas as pd
import pytest
from scipy import integrate, stats

from colas import garch as G
from colas.backtest import bootstrap_bloques, christoffersen, kupiec

GEN = np.random.default_rng(7)


@pytest.mark.parametrize("eta,lam", [(3.5, -0.3), (5.0, 0.0), (8.0, 0.4)])
def test_hansen_media_0_varianza_1(eta, lam):
    f = lambda z, k: z ** k * np.exp(G.skewt_logpdf(z, eta, lam))
    assert integrate.quad(f, -np.inf, np.inf, args=(0,))[0] == pytest.approx(1, abs=1e-6)
    assert integrate.quad(f, -np.inf, np.inf, args=(1,))[0] == pytest.approx(0, abs=1e-6)
    assert integrate.quad(f, -np.inf, np.inf, args=(2,))[0] == pytest.approx(1, abs=1e-5)


@pytest.mark.parametrize("eta,lam", [(3.5, -0.3), (8.0, 0.4)])
def test_hansen_ppf_es_inversa_de_cdf(eta, lam):
    u = np.linspace(0.001, 0.999, 99)
    assert G.skewt_cdf(G.skewt_ppf(u, eta, lam), eta, lam) == pytest.approx(u, abs=1e-9)


def test_hansen_con_lambda_0_es_la_t():
    z = np.linspace(-6, 6, 41)
    assert G.skewt_logpdf(z, 4.0, 0.0) == pytest.approx(G.t_std(4.0).logpdf(z))
    v = G.var_es_skewt(2.0, 4.0, 0.0, 0.05)
    assert v["largo"] == pytest.approx(G.var_es_t(2.0, 4.0, 0.05))
    assert v["corto"] == pytest.approx(G.var_es_t(2.0, 4.0, 0.05))


@pytest.mark.parametrize("alfa", [0.05, 0.01])
def test_var_es_t_contra_monte_carlo(alfa):
    nu, sigma = 4.0, 3.0
    r = sigma * G.t_std(nu).rvs(4_000_000, random_state=GEN)
    var, es = G.var_es_t(sigma, nu, alfa)
    q = np.quantile(-r, 1 - alfa)
    assert var == pytest.approx(q, rel=0.01)
    assert es == pytest.approx((-r)[-r >= q].mean(), rel=0.01)


def test_var_es_skewt_contra_monte_carlo():
    eta, lam, sigma, alfa = 4.0, -0.25, 2.0, 0.05
    r = sigma * G.skewt_ppf(GEN.uniform(size=4_000_000), eta, lam)
    v = G.var_es_skewt(sigma, eta, lam, alfa)
    for lado, perdida in (("largo", -r), ("corto", r)):
        q = np.quantile(perdida, 1 - alfa)
        assert v[lado][0] == pytest.approx(q, rel=0.01)
        assert v[lado][1] == pytest.approx(perdida[perdida >= q].mean(), rel=0.01)


def test_mv_recupera_hansen():
    z = G.skewt_ppf(GEN.uniform(size=200_000), 5.0, -0.3)
    eta, lam = G.ajustar_skewt(z)
    assert eta == pytest.approx(5.0, rel=0.05)
    assert lam == pytest.approx(-0.3, abs=0.02)


def test_fhs_usa_los_cuantiles_empiricos():
    z = np.arange(1, 101, dtype=float) - 50.5
    v = G.var_es_fhs(1.0, z, 0.05)
    assert v["largo"][0] == pytest.approx(-np.quantile(z, 0.05))
    assert v["corto"][0] == pytest.approx(np.quantile(z, 0.95))


def test_kupiec_y_christoffersen():
    hits = GEN.uniform(size=5000) < 0.05
    tasa, p = kupiec(hits, 0.05)
    assert tasa == pytest.approx(0.05, abs=0.01) and p > 0.01
    assert kupiec(GEN.uniform(size=5000) < 0.08, 0.05)[1] < 1e-6
    racimos = np.repeat(GEN.uniform(size=500) < 0.05, 10)   # excepciones en rachas de 10 días
    assert christoffersen(racimos) < 1e-6


def test_bootstrap_de_un_modelo_correcto_pasa_casi_siempre():
    H = GEN.uniform(size=(3000, 2)) < [0.05, 0.01]
    assert bootstrap_bloques(H, [0.05, 0.01], n_rep=300) > 0.7


def test_factores_fds_y_sin_mirar_el_futuro():
    fechas = pd.date_range("2020-01-01", periods=700, freq="D")
    escala = np.where(fechas.day_of_week >= 5, 0.5, 1.0)
    r = pd.Series(GEN.standard_t(5, 700) * escala, index=fechas)
    f = G.factores_fds(r)
    assert f[True] < 1 < f[False]
    m1 = G.ajustar_fds(r, desde="2020-01-01", last_obs=fechas[500])
    r2 = r.copy(); r2.iloc[500:] *= 10                         # cambiar el futuro no debe mover el ajuste
    m2 = G.ajustar_fds(r2, desde="2020-01-01", last_obs=fechas[500])
    assert m1["res"].params.values == pytest.approx(m2["res"].params.values)
    assert m1["colas"]["nu"] == pytest.approx(m2["colas"]["nu"])
