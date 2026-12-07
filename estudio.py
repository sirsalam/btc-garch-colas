"""¿Qué distribución de los residuos calibra mejor las dos colas del VaR de BTC?

Mismo σ² para todas las variantes (GARCH(1,1) normal-QML × factor de fin de semana). Fuera de muestra desde 2019,
re-estimación cada 30 días SOLO con el pasado (σ², factores y distribución de z), VaR con media 0.
Variantes: t, t sesgada de Hansen y FHS, cada una con z = (r̃ − μ̂)/σ̃ o con z₀ = r̃/σ̃ (sufijo _sin_mu).

Uso:  python estudio.py        (≈ 2 min; escribe resultados/*.csv y figuras/*.png)
"""
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from colas import garch as G
from colas.backtest import bootstrap_bloques, christoffersen, kupiec
from colas.datos import bajar

AQUI = Path(__file__).resolve().parent
RES, FIG = AQUI / "resultados", AQUI / "figuras"
DESDE, INICIO_OOS, FIN, BLOQUE = "2015-01-01", "2019-01-01", "2026-12-04", 30
NIVELES_VAR = (0.05, 0.01)
SERIES = [(a, lado) for a in NIVELES_VAR for lado in ("largo", "corto")]
VARIANTES = {f"{c}{'' if rm else '_sin_mu'}": (c, rm) for rm in (True, False) for c in G.COLAS}


def walk_forward(r, i0):
    """σ y VaR/ES a 1 día de cada cola para cada variante, día a día fuera de muestra."""
    filas, pars = [], []
    for k in range(i0, len(r), BLOQUE):
        fin = min(k + BLOQUE, len(r))
        m = G.ajustar_fds(r.iloc[:fin], desde=DESDE, last_obs=r.index[k])
        res = m["res"]
        c2 = G.c2_de(r.index[:fin], m["fds"])
        v = res.forecast(start=r.index[k - 1], horizon=1, reindex=False).variance.values[:-1, 0] * c2[k:fin]
        Z = {rm: G.residuos_z(res, restar_mu=rm).iloc[:k].dropna().values for rm in (True, False)}
        D = {n: G.ajustar_colas(Z[rm], c) for n, (c, rm) in VARIANTES.items()}
        pars.append(dict(fecha=r.index[k], mu=res.params["mu"], c2_fds=m["fds"][True], nu_t=D["t"]["nu"],
                         eta_skewt=D["skewt"]["eta"], lam_skewt=D["skewt"]["lam"],
                         z0_q05=np.quantile(Z[False], 0.05), z0_q95=np.quantile(Z[False], 0.95)))
        s = np.sqrt(v)
        for j, i in enumerate(range(k, fin)):
            f = dict(fecha=r.index[i], r=r.iloc[i], sigma=s[j])
            for n, d in D.items():
                for a in NIVELES_VAR:
                    for lado, (vv, ee) in G.var_es_colas(s[j], d, a).items():
                        f[(n, a, lado, "var")], f[(n, a, lado, "es")] = vv, ee
            filas.append(f)
    return pd.DataFrame(filas).set_index("fecha"), pd.DataFrame(pars).set_index("fecha")


def excepciones(F, n, a, lado):
    perdida = -F["r"] if lado == "largo" else F["r"]
    return (perdida > F[(n, a, lado, "var")]).values, perdida


def evaluar(F):
    filas = []
    for n in VARIANTES:
        for a, lado in SERIES:
            h, perdida = excepciones(F, n, a, lado)
            es = F[(n, a, lado, "es")].values
            tasa, pk = kupiec(h, a)
            xs = ((perdida.values - es) / F["sigma"].values)[h]   # McNeil-Frey: media 0 en las excepciones
            filas.append(dict(variante=n, nivel=f"{1 - a:.0%}", lado=lado, excepciones=int(h.sum()), tasa=tasa,
                              kupiec_p=pk, christoffersen_p=christoffersen(h),
                              cvar_real=perdida.values[h].mean(), cvar_pred=es[h].mean(),
                              mcneil_frey_p=stats.ttest_1samp(xs, 0).pvalue))
    return pd.DataFrame(filas)


def min_kupiec_por_tramo(F, tramos):
    out = {}
    for nombre, (a_, b_) in tramos.items():
        Ft = F[(F.index >= a_) & (F.index <= b_)]
        out[nombre] = {n: min(kupiec(excepciones(Ft, n, a, lado)[0], a)[1] for a, lado in SERIES) for n in VARIANTES}
    return pd.DataFrame(out)


def figuras(F, T):
    FIG.mkdir(exist_ok=True)
    colores = {"t": "#2E6F9E", "skewt": "#8E5BA8", "fhs": "#D98E04",
               "t_sin_mu": "#5AA9B5", "skewt_sin_mu": "#B07AA1", "fhs_sin_mu": "#C2504A"}

    # 1) tasa de excepciones al 95 %: largo vs corto, con la banda de no rechazo de Kupiec
    fig, ax = plt.subplots(figsize=(7, 5.5))
    n_dias = len(F)
    lo, hi = stats.binom.ppf([0.025, 0.975], n_dias, 0.05) / n_dias
    ax.add_patch(plt.Rectangle((lo * 100, lo * 100), (hi - lo) * 100, (hi - lo) * 100, color="0.92", zorder=0))
    ax.axvline(5, color="0.6", lw=0.8, ls="--"); ax.axhline(5, color="0.6", lw=0.8, ls="--")
    t95 = T[T.nivel == "95%"].pivot(index="variante", columns="lado", values="tasa") * 100
    desplaza = {"t": (6, -12), "t_sin_mu": (-50, -14), "skewt": (-40, 6)}
    for n, fila in t95.iterrows():
        ax.scatter(fila.largo, fila.corto, s=70, color=colores[n], zorder=3)
        ax.annotate(n, (fila.largo, fila.corto), xytext=desplaza.get(n, (6, 4)), textcoords="offset points",
                    fontsize=9)
    ax.set_xlim(3.8, 6.6); ax.set_ylim(3.8, 6.6); ax.set_aspect("equal")
    ax.set_xlabel("Excepciones del VaR 95 % del largo (%)")
    ax.set_ylabel("Excepciones del VaR 95 % del corto (%)")
    ax.set_title("VaR 95 % de BTC, 2019–2026: ¿qué variante cae en la zona gris?\n"
                 "(gris = el 95 % central de lo esperable con un modelo correcto)", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(FIG / "tasas_95.png", dpi=150); plt.close(fig)

    # 2) tasa móvil de 1 año del VaR 95 % del corto y deriva de BTC
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True, gridspec_kw=dict(height_ratios=[2, 1]))
    for n in ("t", "skewt", "fhs_sin_mu"):
        h, _ = excepciones(F, n, 0.05, "corto")
        a1.plot(F.index, pd.Series(h, index=F.index).rolling(365).mean() * 100, color=colores[n], label=n, lw=1.6)
    a1.axhline(5, color="0.4", lw=0.8, ls="--")
    a1.set_ylabel("% excepciones (1 año)"); a1.legend(frameon=False, ncol=3)
    a1.set_title("VaR 95 % del corto: excepciones en ventana móvil de 365 días", fontsize=10)
    deriva = (F["r"] / F["sigma"]).rolling(365).mean()
    a2.plot(F.index, deriva, color="0.3", lw=1.2); a2.axhline(0, color="0.6", lw=0.8)
    a2.set_ylabel("media de r/σ (1 año)")
    a2.set_title("La deriva alcista de 2019–2021 es la que rompe la cola del corto", fontsize=10)
    for a_ in (a1, a2):
        a_.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(FIG / "tasa_movil_corto.png", dpi=150); plt.close(fig)

    # 3) retornos y VaR 99 % de la t en las dos colas
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(F.index, F["r"], color="0.55", lw=0.5)
    ax.plot(F.index, -F[("t", 0.01, "largo", "var")], color="#C2504A", lw=0.9, label="VaR 99 % largo")
    ax.plot(F.index, F[("t", 0.01, "corto", "var")], color="#2E6F9E", lw=0.9, label="VaR 99 % corto")
    for lado, c in (("largo", "#C2504A"), ("corto", "#2E6F9E")):
        h, _ = excepciones(F, "t", 0.01, lado)
        ax.scatter(F.index[h], F["r"].values[h], s=12, color=c, zorder=3)
    ax.set_ylabel("retorno diario (%)"); ax.legend(frameon=False, ncol=2)
    ax.set_title("BTC-USD fuera de muestra y VaR 99 % a 1 día (GARCH + t); puntos = excepciones", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(FIG / "var_99.png", dpi=150); plt.close(fig)


def main():
    RES.mkdir(exist_ok=True)
    D = bajar(fin=FIN)
    r = D.r[D.index >= DESDE]
    i0 = r.index.get_indexer([r.index[r.index >= INICIO_OOS][0]])[0]
    F, P = walk_forward(r, i0)
    print(f"Fuera de muestra {F.index[0].date()} → {F.index[-1].date()}: {len(F)} días, {len(P)} re-estimaciones\n")

    T = evaluar(F)
    pd.set_option("display.width", 200)
    print(T.round(3).to_string(index=False))

    print("\nCriterio: Kupiec p > 0.05 en las 4 series (95 %/99 %, largo/corto)")
    resumen = T.groupby("variante", sort=False).agg(min_kupiec_p=("kupiec_p", "min"),
                                                    min_christoffersen_p=("christoffersen_p", "min"))
    resumen["pasa"] = resumen.min_kupiec_p > 0.05

    mitad = F.index[len(F) // 2]
    tramos = {"2019–2021": ("2019-01-01", "2021-12-31"), "2022–2023": ("2022-01-01", "2023-12-31"),
              "2024–2026": ("2024-01-01", FIN),
              "1.ª mitad": (F.index[0], F.index[len(F) // 2 - 1]), "2.ª mitad": (mitad, F.index[-1])}
    S = min_kupiec_por_tramo(F, tramos)

    niveles = [a for a, _ in SERIES]
    H = {n: np.column_stack([excepciones(F, n, a, lado)[0] for a, lado in SERIES]) for n in VARIANTES}
    pasa, alguna = bootstrap_bloques(H, niveles)
    resumen["bootstrap_pasa"] = pd.Series(pasa)
    print(resumen.round(3).to_string())
    print(f"Bootstrap: probabilidad de que pase al menos una de las {len(VARIANTES)} variantes: {alguna:.2f}")
    print("\nMínimo de Kupiec p por tramo\n", S.round(3).to_string())
    deriva = (F["r"] / F["sigma"])
    print("\nMedia de r/σ por tramo (deriva que el VaR con μ = 0 no ve):\n",
          pd.Series({t: deriva[(deriva.index >= a_) & (deriva.index <= b_)].mean()
                     for t, (a_, b_) in tramos.items()}).round(3).to_string())
    print("\nParámetros de z (mediana de las re-estimaciones):\n", P.median().round(4).to_string())

    T.to_csv(RES / "tabla_completa.csv", index=False)
    resumen.to_csv(RES / "resumen.csv")
    S.to_csv(RES / "kupiec_por_tramo.csv")
    P.to_csv(RES / "parametros.csv")
    figuras(F, T)
    print(f"\nListo: {RES.name}/*.csv y {FIG.name}/*.png")


if __name__ == "__main__":
    main()
