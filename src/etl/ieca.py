"""Indicadores de Huelva del Boletín de Coyuntura Provincial del IECA (Junta de Andalucía).

https://www.juntadeandalucia.es/institutodeestadisticaycartografia/boletincoyuntura/boletin.htm?p=21

El IECA reúne en un Excel por indicador las series provinciales de Puertos del Estado, Datacomex,
CORES, SEPE, etc. Cada fichero tiene una hoja DATOS con las columnas
Fecha ('2026-M10', '2026-T3' o '2025'), Código Territorio, Territorio, valor, estado...
"""
import io
import time
import warnings

import pandas as pd
import requests

URL = "https://www.juntadeandalucia.es/institutodeestadisticaycartografia/indea/PubMedidaIndea/xls/BC_{}.xlsx"
HUELVA = "21"
warnings.filterwarnings("ignore", message="Workbook contains no default style")

# clave interna -> (fichero, frecuencia, fuente original)
SERIES = {
    "afiliados_agrario_huelva": ("Afiliados_medios_en_el_RG_S_E__Agrario", "M", "Seguridad Social (vía IECA)"),
    "afiliados_autonomos_agrario_huelva": ("Afiliados_medios_en_el_RETA_S_E__Agrario", "M", "Seguridad Social (vía IECA)"),
    "afiliados_total_ieca_huelva": ("Total_afiliados_medios", "M", "Seguridad Social (vía IECA)"),
    "gasoleo_agricola_huelva": ("Consumo_de_gasoleo_B__agricola_y_pesca_", "M", "CORES (vía IECA)"),
    "gasoleo_automocion_huelva": ("Consumo_de_gasoleo_A__automocion_", "M", "CORES (vía IECA)"),
    "gasolina_huelva": ("Consumo_total_de_gasolina", "M", "CORES (vía IECA)"),
    "puerto_mercancias_huelva": ("Transporte_maritimo_de_mercancias", "M", "Puertos del Estado (vía IECA)"),
    "exportaciones_huelva": ("Exportaciones_totales", "M", "Datacomex (vía IECA)"),
    "pernoctaciones_huelva": ("EOH_Total_pernoctaciones", "M", "INE, EOH (vía IECA)"),
    "colocaciones_huelva": ("Total_colocaciones_registradas", "M", "SEPE (vía IECA)"),
    "pib_real_huelva": ("PIB_a_precios_de_mercado__Indices_de_volumen_encadenados", "A",
                        "IECA, Contabilidad Provincial Anual"),
}


def _numero(v):
    """'3.955,69' -> 3955.69; '..' y vacíos -> None."""
    try:
        return float(str(v).replace(".", "").replace(",", "."))
    except ValueError:
        return None


def _fecha(t: str) -> pd.Timestamp:
    anio, _, periodo = t.partition("-")
    mes = int(periodo[1:]) if periodo.startswith("M") else 1
    return pd.Timestamp(int(anio), mes, 1)


def serie(fichero: str) -> pd.Series:
    for intento in range(3):
        try:
            r = requests.get(URL.format(fichero), timeout=120)
            r.raise_for_status()
            break
        except requests.RequestException:
            if intento == 2:
                raise
            time.sleep(5 * (intento + 1))
    df = pd.read_excel(io.BytesIO(r.content), sheet_name="DATOS", dtype=str)
    df = df[df["Código Territorio"] == HUELVA]
    s = pd.Series([_numero(v) for v in df.iloc[:, 3]], index=[_fecha(t) for t in df["Fecha"]], dtype="float64")
    return s.dropna().sort_index()


def descargar() -> pd.DataFrame:
    filas = []
    for clave, (fichero, freq, fuente) in SERIES.items():
        try:
            s = serie(fichero)
        except Exception as e:  # si falla un fichero, run_etl conserva la serie que ya había
            print(f"  ERROR IECA {clave}: {e}")
            continue
        print(f"  IECA {clave:<36} {len(s):>4} obs. Último: {s.index.max():%Y-%m}")
        filas.append(pd.DataFrame({"fecha": s.index, "serie": clave, "valor": s.values,
                                   "frecuencia": freq, "fuente": fuente, "codigo": "BC_" + fichero}))
    return pd.concat(filas, ignore_index=True)
