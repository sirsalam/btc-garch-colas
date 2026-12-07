"""GARCH(1,1) para BTC con factor de fin de semana y tres distribuciones para los residuos.

    r_t = 100·ln(C_t / C_{t-1}),   r̃_t = r_t / c_d(t)
    r̃_t = μ + ε_t,   ε_t = σ̃_t z_t,   σ̃²_t = ω + α ε²_{t-1} + β σ̃²_{t-1}
    σ²_t = c²_d(t) · σ̃²_t

c²_d es E[r² | fin de semana] / E[r²] o E[r² | entre semana] / E[r²]: BTC cotiza 7 días y el fin de semana se mueve
menos. El GARCH se estima por QML normal (con la t, ν ≈ 3 empuja α+β a 1) y la distribución de los residuos
estandarizados z se ajusta aparte:

    t      t de Student estandarizada, ν por máxima verosimilitud
    skewt  t sesgada de Hansen (1994), (η, λ) por máxima verosimilitud
    fhs    filtered historical simulation: cuantiles y ES empíricos de los z del pasado

El VaR y el ES se calculan con media 0 ("cuánto se puede mover, no hacia dónde").
"""
import numpy as np
import pandas as pd
from scipy import optimize, special, stats

COLAS = ("t", "skewt", "fhs")


# ---------------------------------------------------------------- σ²: GARCH(1,1) × factor de fin de semana

def factores_fds(r):
    """c² del fin de semana y de entre semana: E[r² | grupo] / E[r²]."""
    r2 = r ** 2
    fds = r.index.day_of_week >= 5
    return {True: float(r2[fds].mean() / r2.mean()), False: float(r2[~fds].mean() / r2.mean())}


def c2_de(fechas, f):
    return np.array([f[d.day_of_week >= 5] for d in pd.DatetimeIndex(fechas)])


def residuos_z(res, restar_mu=True):
    """(r̃ − μ̂)/σ̃, o con restar_mu=False z₀ = r̃/σ̃ (la misma variable que se evalúa con μ = 0).

    Si el ajuste usó last_obs, después de esa fecha son NaN: solo queda el pasado.
    """
    e = res.resid if restar_mu else res.resid + res.params["mu"]
    return e / res.conditional_volatility


def ajustar_fds(r, desde="2015-01-01", last_obs=None, colas="t", restar_mu=True):
    """GARCH(1,1) normal-QML sobre r/c_d y la distribución de los residuos.

    last_obs: estima solo con los datos anteriores a esa fecha (backtest sin mirar el futuro).
    """
    from arch import arch_model

    r = r[r.index >= desde]
    f = factores_fds(r if last_obs is None else r[r.index < last_obs])
    c2 = c2_de(r.index, f)
    res = arch_model(r / np.sqrt(c2), mean="Constant", vol="GARCH", p=1, q=1, dist="normal").fit(
        disp="off", last_obs=last_obs)
    d = ajustar_colas(residuos_z(res, restar_mu).dropna().values, colas)
    return dict(res=res, colas=d, fds=f)


# ---------------------------------------------------------------- t de Student estandarizada

def t_std(nu):
    """t de Student con varianza 1: si T ~ t_ν, z = T·√((ν−2)/ν)."""
    return stats.t(df=nu, scale=np.sqrt((nu - 2) / nu))


def nu_residuos(z):
    """ν de una t estandarizada por máxima verosimilitud."""
    z = np.asarray(z)
    o = optimize.minimize_scalar(lambda nu: -t_std(nu).logpdf(z).sum(), bounds=(2.05, 100), method="bounded")
    return float(o.x)


def var_es_t(sigma, nu, alfa):
    """VaR y ES analíticos de una cola, en %, para r = σ·z con z ~ t_ν estandarizada.

    VaR = −σ·c·q,   ES = σ·c·(ν + q²)/(ν − 1)·f_ν(q)/α,   q = t_ν⁻¹(α),  c = √((ν−2)/ν)
    """
    q = stats.t.ppf(alfa, nu)
    c = np.sqrt((nu - 2) / nu)
    return -sigma * c * q, sigma * c * (nu + q ** 2) / (nu - 1) * stats.t.pdf(q, nu) / alfa


# ---------------------------------------------------------------- t sesgada de Hansen (1994)
#
#   f(z) = b·c·(1 + ((b z + a)/(1 ∓ λ))² / (η − 2))^(−(η+1)/2),   − si z < −a/b, + si no
#   c = Γ((η+1)/2) / (√(π(η−2)) Γ(η/2)),  a = 4λc(η−2)/(η−1),  b² = 1 + 3λ² − a²
#
# Media 0 y varianza 1. λ < 0: cola izquierda más pesada. λ = 0: la t estandarizada.

def skewt_abc(eta, lam):
    c = np.exp(special.gammaln((eta + 1) / 2) - special.gammaln(eta / 2)) / np.sqrt(np.pi * (eta - 2))
    a = 4 * lam * c * (eta - 2) / (eta - 1)
    return a, np.sqrt(1 + 3 * lam ** 2 - a ** 2), c


def skewt_logpdf(z, eta, lam):
    a, b, c = skewt_abc(eta, lam)
    y = b * np.asarray(z, float) + a
    d = np.where(y < 0, 1 - lam, 1 + lam)
    return np.log(b * c) - (eta + 1) / 2 * np.log1p((y / d) ** 2 / (eta - 2))


def skewt_cdf(z, eta, lam):
    a, b, _ = skewt_abc(eta, lam)
    s = np.sqrt((eta - 2) / eta)
    y = b * np.asarray(z, float) + a
    izq = (1 - lam) * stats.t.cdf(y / ((1 - lam) * s), eta)
    der = (1 - lam) / 2 + (1 + lam) * (stats.t.cdf(y / ((1 + lam) * s), eta) - 0.5)
    return np.where(y < 0, izq, der)


def skewt_ppf(u, eta, lam):
    a, b, _ = skewt_abc(eta, lam)
    s = np.sqrt((eta - 2) / eta)
    u = np.asarray(u, float)
    m = (1 - lam) / 2
    y = np.where(u < m, (1 - lam) * s * stats.t.ppf(np.minimum(u, m) / (1 - lam), eta),
                 (1 + lam) * s * stats.t.ppf(0.5 + (np.maximum(u, m) - m) / (1 + lam), eta))
    return (y - a) / b


def ajustar_skewt(z):
    """(η, λ) de la t sesgada de Hansen por máxima verosimilitud."""
    z = np.asarray(z, float)
    o = optimize.minimize(lambda th: -skewt_logpdf(z, th[0], th[1]).sum(),
                          x0=[max(nu_residuos(z), 2.1), 0.0], method="L-BFGS-B",
                          bounds=[(2.05, 100), (-0.99, 0.99)])
    return float(o.x[0]), float(o.x[1])


def var_es_skewt(sigma, eta, lam, alfa):
    """VaR y ES de cada cola, en %, para r = σ·z con z ~ t sesgada de Hansen.

    Devuelve {"largo": (VaR, ES), "corto": (VaR, ES)}: la pérdida de quien compró y la de quien vendió en corto.
    """
    a, b, _ = skewt_abc(eta, lam)
    s = np.sqrt((eta - 2) / eta)
    k = lambda q, p: (eta + q ** 2) / (eta - 1) * stats.t.pdf(q, eta) / p   # E[T | T > |q|] de una t_η
    qi = stats.t.ppf(alfa / (1 - lam), eta)
    yi, eyi = (1 - lam) * s * qi, -(1 - lam) * s * k(qi, alfa / (1 - lam))
    qd = stats.t.ppf(1 - alfa / (1 + lam), eta)
    yd, eyd = (1 + lam) * s * qd, (1 + lam) * s * k(qd, alfa / (1 + lam))
    return {"largo": (-sigma * (yi - a) / b, -sigma * (eyi - a) / b),
            "corto": (sigma * (yd - a) / b, sigma * (eyd - a) / b)}


# ---------------------------------------------------------------- FHS (Barone-Adesi et al., 1999)

def var_es_fhs(sigma, z, alfa):
    """VaR y ES de cada cola con los cuantiles empíricos de los residuos z del pasado."""
    z = np.asarray(z, float)
    qi, qd = np.quantile(z, alfa), np.quantile(z, 1 - alfa)
    return {"largo": (-sigma * qi, -sigma * z[z <= qi].mean()),
            "corto": (sigma * qd, sigma * z[z >= qd].mean())}


# ---------------------------------------------------------------- interfaz común

def ajustar_colas(z, colas="t"):
    """Ajusta la distribución de z. Devuelve un dict con 'dist' y sus parámetros."""
    z = np.asarray(z, float)
    if colas == "t":
        return dict(dist="t", nu=nu_residuos(z))
    if colas == "skewt":
        eta, lam = ajustar_skewt(z)
        return dict(dist="skewt", eta=eta, lam=lam)
    if colas == "fhs":
        return dict(dist="fhs", z=np.sort(z))
    raise ValueError(f"colas debe ser una de {COLAS}: {colas!r}")


def var_es_colas(sigma, d, alfa):
    """VaR y ES de cada cola según la distribución d = ajustar_colas(...)."""
    if d["dist"] == "t":
        v = var_es_t(sigma, d["nu"], alfa)
        return {"largo": v, "corto": v}
    if d["dist"] == "skewt":
        return var_es_skewt(sigma, d["eta"], d["lam"], alfa)
    return var_es_fhs(sigma, d["z"], alfa)
