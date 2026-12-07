# ¿La t sesgada arregla el VaR de Bitcoin? GARCH + t vs. t de Hansen vs. FHS

*English summary: a walk-forward backtest (2019–2026, 2,895 days, 97 re-estimations, no look-ahead) of 1-day VaR/ES for BTC-USD with a GARCH(1,1) plus weekend factor. Three residual distributions are compared: Student-t, Hansen's skewed t and filtered historical simulation. The skewed t changes nothing (λ ≈ 0). What breaks the short-side tail is BTC's 2019–21 drift, not skewness. The only variant that passes Kupiec on all four tails does so because of that same bull run, and fails in the second half of the sample.*

---

**Pregunta.** Un GARCH(1,1) con residuos t de Student da un VaR a 1 día para BTC que funciona bien en la cola del largo. En la del **corto**, en cambio, falla: al 95 % las excepciones son el 6,1 % de los días, con Kupiec p = 0,010. ¿Se arregla cambiando la distribución de los residuos?

**Respuesta corta: no de forma robusta.** El problema no es el sesgo de la distribución, sino la deriva alcista de BTC en 2019–2021.

![Tasas de excepción al 95 %](figuras/tasas_95.png)

## Modelo

Rendimientos r_t = 100·ln(C_t / C_{t−1}), BTC-USD diario de Yahoo Finance (7 días por semana).

- **Volatilidad:** GARCH(1,1) estimado por QML normal sobre r_t / c_d(t). El factor c²_d = E[r² | fin de semana] / E[r²] recoge que el fin de semana cripto se mueve menos (c² ≈ 0,6).
- **Residuos z:** misma σ² para todas las variantes. Solo cambia la distribución de z:

| Variante | Distribución de z |
|---|---|
| `t` | t de Student estandarizada, ν por máxima verosimilitud |
| `skewt` | t sesgada de Hansen (1994), (η, λ) por máxima verosimilitud; VaR y ES analíticos por cola |
| `fhs` | *Filtered historical simulation* (Barone-Adesi et al., 1999): cuantiles y ES empíricos de los z pasados |
| `*_sin_mu` | Lo mismo pero sobre z₀ = r̃/σ̃, sin restar la μ estimada, que es la variable que se evalúa con media 0 |

- **VaR y ES** a 1 día, al 95 % y al 99 %, en **las dos colas**: la pérdida de un largo y la de un corto.

## Protocolo (sin mirar el futuro)

- Estimación desde 2015. Fuera de muestra del **2019-01-01 al 2026-12-04**: 2.895 días.
- Cada 30 días se re-estima todo (σ², factores de fin de semana y distribución de z) **solo con datos anteriores**: 97 re-estimaciones. Hay una prueba que lo verifica (`test_factores_fds_y_sin_mirar_el_futuro`).
- Pruebas de backtesting:
  - Kupiec (cobertura).
  - Christoffersen (independencia).
  - McNeil-Frey (calibración del ES).
  - Bootstrap circular por bloques de 30 días (2.000 réplicas).

## Resultados

Mínimo p de Kupiec en las 4 series (95 %/99 % × largo/corto). Pasa si es > 0,05.

| Variante | Muestra completa | 1.ª mitad (2019–2022) | 2.ª mitad (2022–2026) | Bootstrap: P(pasa) |
|---|---|---|---|---|
| `t` | 0,010 ❌ | 0,005 ❌ | **0,062 ✅** | 0,19 |
| `skewt` | 0,008 ❌ | 0,003 ❌ | 0,062 ✅ | 0,18 |
| `fhs` | 0,019 ❌ | 0,306 ✅ | 0,010 ❌ | 0,24 |
| `t_sin_mu` | 0,010 ❌ | 0,005 ❌ | 0,062 ✅ | 0,20 |
| `skewt_sin_mu` | 0,001 ❌ | 0,000 ❌ | 0,062 ✅ | 0,07 |
| `fhs_sin_mu` | **0,234 ✅** | 0,515 ✅ | 0,028 ❌ | **0,47** |

VaR 95 % del corto, que es la serie problemática:

| Variante | Excepciones | Kupiec p | CVaR real / predicho | McNeil-Frey p |
|---|---|---|---|---|
| `t` | 6,08 % | 0,010 | 6,63 / 7,36 % | 0,007 |
| `skewt` | 6,11 % | 0,008 | 6,61 / 7,27 % | 0,018 |
| `fhs_sin_mu` | 4,77 % | 0,562 | 7,00 / 7,25 % | 0,701 |

La tabla completa, con las 24 combinaciones, está en `resultados/tabla_completa.csv`.

## Qué aprendí

1. **La t sesgada no sirve aquí.** El λ de Hansen tiene mediana −0,011 en las 97 re-estimaciones: los residuos de BTC casi no tienen sesgo. La cola corta pasa de 6,08 % a 6,11 %.
2. **El culpable es la deriva.** El VaR se evalúa con media 0, pero entre 2019 y 2021 la media de r/σ fue de +0,07. Las subidas rompen el VaR del corto más seguido de lo esperado. Desde 2022 la t pasa Kupiec en las 4 series.

   ![Tasa móvil](figuras/tasa_movil_corto.png)

3. **La única variante que "pasa" no es de fiar.** `fhs_sin_mu` mete la deriva pasada en los cuantiles: q95 = +1,54 contra q05 = −1,51.
   - Gana gracias al mismo tramo alcista que causó el problema, y en la 2.ª mitad falla (99 % largo, p = 0,028).
   - Además se encontró *a posteriori*: fue la 6.ª variante probada sobre los mismos datos. Probar 6 variantes sube la probabilidad de que "alguna pase" de 0,47 a 0,59 en el bootstrap. Ese es el premio de la búsqueda de especificación, no evidencia.
4. **Conclusión práctica:** me quedo con la t. Una alternativa elegida mirando los datos solo se acepta si gana en datos que no se usaron para elegirla, es decir, con validación prospectiva.

![VaR 99 %](figuras/var_99.png)

## Cómo correrlo

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest                 # 14 pruebas rápidas, sin internet
python estudio.py      # ≈ 2 min: baja BTC-USD de Yahoo, escribe resultados/ y figuras/
```

La primera ejecución guarda los precios en `datos/btc_usd.csv` y las siguientes usan ese archivo. Yahoo puede revisar precios viejos, así que con una descarga nueva los números pueden moverse un poco en el tercer decimal.

## Estructura

```
colas/garch.py      GARCH × fin de semana; t, t sesgada de Hansen y FHS (VaR/ES por cola)
colas/backtest.py   Kupiec, Christoffersen, bootstrap por bloques
colas/datos.py      descarga y caché de BTC-USD
estudio.py          walk-forward, tablas y figuras
tests/              propiedades de las distribuciones, VaR/ES contra Monte Carlo, sin look-ahead
```

## Referencias

- Hansen, B. (1994). Autoregressive conditional density estimation. *International Economic Review*.
- Barone-Adesi, G., Giannopoulos, K. y Vosper, L. (1999). VaR without correlations for portfolios of derivative securities. *Journal of Futures Markets*.
- Kupiec, P. (1995). Techniques for verifying the accuracy of risk measurement models. *Journal of Derivatives*.
- Christoffersen, P. (1998). Evaluating interval forecasts. *International Economic Review*.
- McNeil, A. y Frey, R. (2000). Estimation of tail-related risk measures for heteroscedastic financial time series. *Journal of Empirical Finance*.

No es recomendación de inversión.

Licencia MIT.
