"""Fase 2: motor econométrico y de machine learning.

Entrada:  data/processed/series.csv  (generado por src/etl/run_etl.py)
Salida:   data/processed/resultados.json (todo lo que necesita la web)
          data/processed/mensual.csv     (panel mensual con series desestacionalizadas)

Métodos (todos reproducibles y documentados en la web, sección Metodología):
1. Desestacionalización STL robusta (Cleveland et al., 1990) sobre logaritmos.
2. Indicador Sintético de Actividad de Huelva (ISAH): modelo de factores dinámicos
   con frecuencias mixtas (statsmodels DynamicFactorMQ, Bańbura y Modugno, 2014)
   sobre afiliación, paro registrado, hipotecas (mensuales) y ocupados EPA (trimestral).
3. Probabilidad de recesión: modelo de cambio de régimen de Markov (Hamilton, 1989)
   con dos estados y media y varianza cambiantes, estimado sobre el ISAH.
4. Previsión de afiliación y paro registrado a 12 meses: SARIMA (econometría) y
   gradient boosting con retardos (machine learning), evaluados con validación
   walk-forward y combinados según su error fuera de muestra.
5. Indicador Sintético de la Economía de Huelva (ISEH): ver src/models/sintetico.py.
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.statespace.dynamic_factor_mq import DynamicFactorMQ
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.models import sintetico

warnings.filterwarnings("ignore")
OUT = Path("data/processed")
TERR = {"huelva": "Huelva", "andalucia": "Andalucía", "espana": "España"}
H = 12  # horizonte de previsión (meses)


# ---------------------------------------------------------------- utilidades
def cargar():
    d = pd.read_csv(OUT / "series.csv", parse_dates=["fecha"])
    m = d[d.frecuencia == "M"].pivot_table(index="fecha", columns="serie", values="valor")
    m = m.asfreq("MS")
    q = d[d.frecuencia == "Q"].pivot_table(index="fecha", columns="serie", values="valor")
    a = d[d.frecuencia == "A"].pivot_table(index="fecha", columns="serie", values="valor")
    return m, q, a


def desestacionalizar(s: pd.Series) -> pd.Series:
    """STL robusta sobre log(s). Rellena huecos aislados por interpolación antes de ajustar."""
    s = s.dropna()
    s = s.asfreq("MS").interpolate(limit=3)
    res = STL(np.log(s), period=12, robust=True, seasonal=13).fit()
    return np.exp(res.trend + res.resid).rename(s.name)


def tasa_interanual(s):
    return (s / s.shift(12) - 1) * 100


def a_lista(s: pd.Series, dec=2):
    s = s.dropna()
    return {"x": [f"{i:%Y-%m-%d}" for i in s.index], "y": [round(float(v), dec) for v in s.values]}


# ---------------------------------------------------------------- 2. ISAH
def indicador_sintetico(m_sa: pd.DataFrame, q: pd.DataFrame):
    mens = pd.DataFrame({
        "Afiliación": m_sa["afiliados_huelva"],
        "Paro registrado (inv.)": m_sa["paro_registrado_huelva"],
        "Hipotecas viviendas": m_sa["hipotecas_viviendas_huelva"],
    })
    # tasas de variación mensual en log (x100); el paro entra con signo cambiado
    g = np.log(mens).diff() * 100
    g["Paro registrado (inv.)"] *= -1
    g = g.loc["2012-02":]
    trim = q[["epa_ocupados_huelva"]].copy()
    trim.index = trim.index.to_period("Q").to_timestamp(how="start")
    trim = (np.log(trim).diff() * 100).loc["2012":]
    trim.columns = ["Ocupados EPA"]
    trim = trim.asfreq("QS").resample("QE").last()
    trim.index = trim.index.to_period("Q")
    g.index = g.index.to_period("M")
    media, desv = g.mean(), g.std()
    gz = (g - media) / desv
    tz = (trim - trim.mean()) / trim.std()
    try:
        mod = DynamicFactorMQ(gz, endog_quarterly=tz, factors=1, factor_orders=2,
                              idiosyncratic_ar1=True, standardize=False)
        res = mod.fit(disp=False, maxiter=500)
        f = res.factors.smoothed.iloc[:, 0]
        metodo = "DFM frecuencias mixtas (DynamicFactorMQ)"
        cargas = res.params.filter(like="loading").to_dict()
    except Exception as e:  # alternativa robusta: primer componente principal
        print("  DFM falló, se usa PCA:", e)
        x = gz.dropna()
        u, sv, vt = np.linalg.svd(x - x.mean(), full_matrices=False)
        f = pd.Series(u[:, 0] * sv[0], index=x.index)
        metodo = "Primer componente principal"
        cargas = dict(zip(x.columns, vt[0]))
    f.index = f.index.to_timestamp()
    # orienta el factor para que suba con la afiliación y lo escala a % interanual de afiliación
    afi_ia = tasa_interanual(m_sa["afiliados_huelva"])
    f3 = f.rolling(3).mean()
    if np.corrcoef(f3.reindex(afi_ia.index).dropna(), afi_ia.reindex(f3.dropna().index).dropna()
                   .reindex(f3.reindex(afi_ia.index).dropna().index))[0, 1] < 0:
        f = -f
    acum = f.rolling(12).sum()  # crecimiento acumulado en 12 meses del factor
    comun = pd.concat([acum, afi_ia], axis=1).dropna()
    b = np.polyfit(comun.iloc[:, 0], comun.iloc[:, 1], 1)
    isah = (acum * b[0] + b[1]).rename("ISAH")
    return isah, f.rename("factor"), metodo, {str(k): round(float(v), 3) for k, v in cargas.items()}


# ---------------------------------------------------------------- 3. Recesión
def prob_recesion(f: pd.Series):
    """Markov-switching de 2 regímenes (media y varianza cambiantes) sobre la media móvil
    de 6 meses del factor común. Se eligió la ventana de 6 meses porque con 1 o 3 meses el
    ruido mensual genera falsas alarmas; con 6 meses el modelo identifica 2012-13 y 2020."""
    y = f.rolling(6).mean().dropna()
    mod = MarkovRegression(y, k_regimes=2, trend="c", switching_variance=True)
    # La verosimilitud tiene varios máximos locales y la búsqueda aleatoria no siempre encuentra el
    # mejor. Se añade un arranque fijo (recesión = cuartil inferior, más volátil) para que el
    # resultado no cambie de una ejecución a otra con los mismos datos.
    bajo = y <= y.quantile(0.25)
    fijo = [0.94, 0.02, y[bajo].mean(), y[~bajo].mean(), y[bajo].var() * 2, y[~bajo].var()]
    best = None
    for semilla in range(-1, 8):
        np.random.seed(max(semilla, 0))
        try:
            r = (mod.fit(start_params=fijo, disp=False) if semilla < 0
                 else mod.fit(search_reps=20, disp=False))
            if best is None or r.llf > best.llf:
                best = r
        except Exception:
            continue
    medias = [best.params[f"const[{i}]"] for i in range(2)]
    rec = int(np.argmin(medias))
    return (best.smoothed_marginal_probabilities[rec] * 100,
            best.filtered_marginal_probabilities[rec] * 100,
            {"media_expansion": round(float(max(medias)), 3),
             "media_recesion": round(float(min(medias)), 3),
             "duracion_media_recesion_meses": round(float(1 / (1 - best.params[f"p[{rec}->{rec}]"]))
                                                    if f"p[{rec}->{rec}]" in best.params else
                                                    float(best.expected_durations[rec]), 1)})


# ---------------------------------------------------------------- 4. Previsión
def _sarima(y_log, h):
    m = SARIMAX(y_log, order=(1, 1, 1), seasonal_order=(0, 1, 1, 12),
                enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
    fc = m.get_forecast(h)
    return fc.predicted_mean, fc.conf_int(alpha=0.2)


def _gbm(y_log, h):
    """Gradient boosting directo: un modelo por horizonte con retardos de la variación interanual."""
    d = y_log.diff(12)  # variación interanual en log
    X = pd.DataFrame({f"l{k}": d.shift(k) for k in range(0, 13)})
    X["mes"] = d.index.month
    preds = {}
    for k in range(1, h + 1):
        yk = d.shift(-k)
        datos = pd.concat([X, yk.rename("y")], axis=1).dropna()
        mdl = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_depth=3,
                                            min_samples_leaf=10, random_state=0)
        mdl.fit(datos.drop(columns="y"), datos["y"])
        xk = X.iloc[[-1]].copy()
        xk["mes"] = (y_log.index[-1] + pd.DateOffset(months=k)).month
        preds[k] = mdl.predict(xk)[0]
    idx = pd.date_range(y_log.index[-1] + pd.DateOffset(months=1), periods=h, freq="MS")
    # nivel = nivel de hace 12 meses + variación interanual prevista
    base = pd.concat([y_log, pd.Series(np.nan, index=idx)])
    for k, fecha in enumerate(idx, 1):
        base[fecha] = base[fecha - pd.DateOffset(months=12)] + preds[k]
    return base[idx]


def prevision(s: pd.Series, nombre: str):
    y = np.log(s.dropna().asfreq("MS").interpolate(limit=3)).loc["2013":]
    # validación walk-forward: 24 orígenes, error a 1-12 meses
    errores = {"SARIMA": [], "Gradient boosting": []}
    for origen in range(24, 0, -2):
        tr = y.iloc[: len(y) - origen]
        real = y.iloc[len(y) - origen: len(y) - origen + H]
        if len(real) < 3:
            continue
        ps, _ = _sarima(tr, len(real))
        pg = _gbm(tr, len(real))
        errores["SARIMA"].append(np.mean(np.abs(np.exp(ps.values) / np.exp(real.values) - 1)) * 100)
        errores["Gradient boosting"].append(np.mean(np.abs(np.exp(pg.values) / np.exp(real.values) - 1)) * 100)
    mape = {k: float(np.mean(v)) for k, v in errores.items()}
    w = {k: (1 / v) / sum(1 / x for x in mape.values()) for k, v in mape.items()}
    ps, ci = _sarima(y, H)
    pg = _gbm(y, H)
    comb = w["SARIMA"] * ps + w["Gradient boosting"] * pg
    print(f"  Previsión {nombre}: MAPE SARIMA {mape['SARIMA']:.2f}%, GBM {mape['Gradient boosting']:.2f}%")
    return {
        "historico": a_lista(np.exp(y).loc["2019":], 0),
        "sarima": a_lista(np.exp(ps), 0),
        "gbm": a_lista(np.exp(pg), 0),
        "combinada": a_lista(np.exp(comb), 0),
        "ic80_inf": a_lista(np.exp(ci.iloc[:, 0]), 0),
        "ic80_sup": a_lista(np.exp(ci.iloc[:, 1]), 0),
        "mape": {k: round(v, 2) for k, v in mape.items()},
        "pesos": {k: round(v, 2) for k, v in w.items()},
    }


# ---------------------------------------------------------------- principal
def main():
    m, q, a = cargar()
    print("Desestacionalizando...")
    sa = {}
    for col in ["afiliados_huelva", "afiliados_andalucia", "afiliados_espana",
                "paro_registrado_huelva", "paro_registrado_andalucia", "paro_registrado_espana",
                "hipotecas_viviendas_huelva"]:
        sa[col] = desestacionalizar(m[col])
    m_sa = pd.DataFrame(sa)
    pd.concat([m.add_suffix("_bruto"), m_sa.add_suffix("_sa")], axis=1).to_csv(OUT / "mensual.csv")

    print("Indicador sintético (ISAH)...")
    isah, factor, metodo_isah, cargas = indicador_sintetico(m_sa, q)
    print("Probabilidad de recesión (Markov-switching)...")
    p_suav, p_filt, ms_info = prob_recesion(factor)
    print("Indicador sintético de la economía (ISEH)...")
    iseh = sintetico.calcular(m, a)
    print("Previsiones...")
    prev_afi = prevision(m["afiliados_huelva"], "afiliación")
    prev_paro = prevision(m["paro_registrado_huelva"], "paro registrado")

    # ------------------------------------------------- comparativa territorial
    comp = {}
    for t in TERR:
        afi, paro = m[f"afiliados_{t}"], m[f"paro_registrado_{t}"]
        comp[t] = {
            "afiliados_indice": a_lista(m_sa[f"afiliados_{t}"] / m_sa[f"afiliados_{t}"].loc["2019-01":"2019-12"].mean() * 100, 2),
            "afiliados_ia": a_lista(tasa_interanual(afi), 2),
            "paro_registrado_ia": a_lista(tasa_interanual(paro), 2),
            "paro_registrado_indice": a_lista(m_sa[f"paro_registrado_{t}"] / m_sa[f"paro_registrado_{t}"].loc["2019-01":"2019-12"].mean() * 100, 2),
            "epa_tasa_paro": a_lista(q[f"epa_tasa_paro_{t}"], 2),
            "inflacion": a_lista(tasa_interanual(m[f"ipc_{t}"]).loc["2003":], 1),
        }
    for t in TERR:  # PIB anual (precios corrientes): variación interanual
        s = a[f"pib_{t}"]
        comp[t]["pib_ia"] = a_lista((s / s.shift(1) - 1) * 100, 1)

    # ------------------------------------------------- cifras clave
    ult = lambda s: (s.dropna().index[-1], float(s.dropna().iloc[-1]))
    f_afi, v_afi = ult(m["afiliados_huelva"])
    f_par, v_par = ult(m["paro_registrado_huelva"])
    f_epa, v_epa = ult(q["epa_tasa_paro_huelva"])
    f_ipc, v_ipc = ult(tasa_interanual(m["ipc_huelva"]))
    f_isah, v_isah = ult(isah)
    f_iseh, v_iseh = ult(iseh["iseh"])
    f_rec, v_rec = ult(p_filt)
    clave = {
        "afiliados": {"fecha": f"{f_afi:%Y-%m}", "valor": v_afi,
                      "var_ia": float(tasa_interanual(m["afiliados_huelva"]).loc[f_afi]),
                      "var_mensual_sa": float((m_sa["afiliados_huelva"].pct_change() * 100).loc[f_afi])},
        "paro_registrado": {"fecha": f"{f_par:%Y-%m}", "valor": v_par,
                            "var_ia": float(tasa_interanual(m["paro_registrado_huelva"]).loc[f_par]),
                            "var_mensual_sa": float((m_sa["paro_registrado_huelva"].pct_change() * 100).loc[f_par])},
        "epa_tasa_paro": {"fecha": f"{f_epa.year}T{(f_epa.month - 1) // 3 + 1}", "valor": v_epa,
                          "var_ia_pp": float(v_epa - q["epa_tasa_paro_huelva"].shift(4).loc[f_epa]),
                          "andalucia": float(q["epa_tasa_paro_andalucia"].loc[f_epa]),
                          "espana": float(q["epa_tasa_paro_espana"].loc[f_epa])},
        "inflacion": {"fecha": f"{f_ipc:%Y-%m}", "valor": v_ipc,
                      "espana": float(tasa_interanual(m["ipc_espana"]).loc[f_ipc])},
        "isah": {"fecha": f"{f_isah:%Y-%m}", "valor": v_isah},
        "iseh": {"fecha": f"{f_iseh:%Y-%m}", "valor": v_iseh, "error": iseh["ajuste"]["rmse_sin_covid"],
                 "disponibles": iseh["disponibles"], "total": len(iseh["componentes"])},
        "prob_recesion": {"fecha": f"{f_rec:%Y-%m}", "valor": v_rec,
                          "max_12m": float(p_filt.iloc[-12:].max())},
        "hipotecas": {"fecha": f"{m['hipotecas_viviendas_huelva'].dropna().index[-1]:%Y-%m}",
                      "valor": float(m["hipotecas_viviendas_huelva"].dropna().iloc[-1])},
        "pib": {"anio": int(a["pib_huelva"].dropna().index[-1].year),
                "valor_meur": float(a["pib_huelva"].dropna().iloc[-1]) / 1000,
                "var": float(comp["huelva"]["pib_ia"]["y"][-1])},
    }

    sector = {k: a_lista(q[f"epa_ocupados_{k}_huelva"], 1)
              for k in ["agricultura", "industria", "construccion", "servicios"]}
    resultados = {
        "actualizado": pd.Timestamp.now(tz="Europe/Madrid").strftime("%Y-%m-%d %H:%M"),
        "clave": clave,
        "afiliados_huelva": {"bruto": a_lista(m["afiliados_huelva"], 0),
                             "sa": a_lista(m_sa["afiliados_huelva"], 0)},
        "paro_huelva": {"bruto": a_lista(m["paro_registrado_huelva"], 0),
                        "sa": a_lista(m_sa["paro_registrado_huelva"], 0)},
        "ocupados_sector": sector,
        "isah": a_lista(isah, 2),
        "iseh": {
            "serie": a_lista(iseh["iseh"], 2),
            "aportaciones": {k: a_lista(iseh["aportaciones"][k], 2) for k in sintetico.SECTORES},
            "sectores": {k: {"nombre": v[0], "peso": round(float(iseh["pesos"][k]), 4)}
                         for k, v in sintetico.SECTORES.items()},
            "componentes": iseh["componentes"],
            "pib_real": {"x": [f"{y}-07-01" for y in iseh["pib_real"].index if y >= 2010],
                         "y": [round(float(v), 2) for y, v in iseh["pib_real"].items() if y >= 2010]},
            "crecimiento_medio": round(iseh["media"], 2),
            "ajuste": iseh["ajuste"],
            "ajuste_empleo": iseh["ajuste_empleo"],
        },
        "afiliados_ia_huelva": a_lista(tasa_interanual(m_sa["afiliados_huelva"]), 2),
        "recesion": {"suavizada": a_lista(p_suav, 1), "filtrada": a_lista(p_filt, 1), **ms_info},
        "prevision_afiliados": prev_afi,
        "prevision_paro": prev_paro,
        "comparativa": comp,
        "metodo_isah": metodo_isah,
        "cargas_isah": cargas,
    }
    (OUT / "resultados.json").write_text(json.dumps(resultados, ensure_ascii=False))
    print("Guardado data/processed/resultados.json")
    print(json.dumps(clave, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
