"""Paro registrado mensual (SEPE), a partir de los ficheros de datos abiertos por municipio.

Fuente: https://sede.sepe.gob.es/.../datos_abiertos/datos/Paro_por_municipios_{AÑO}_csv.csv
Un fichero por año (~10 MB). Se agregan los municipios a Huelva, Andalucía y España.
Los municipios con menos de 5 parados aparecen como '<5' y se cuentan como 2
(punto medio), lo que introduce un error despreciable en los totales.
"""
import io
from datetime import date
from pathlib import Path

import pandas as pd
import requests

URL = ("https://sede.sepe.gob.es/es/portaltrabaja/resources/sede/datos_abiertos/"
       "datos/Paro_por_municipios_{anio}_csv.csv")
URL_XLS = ("https://sede.sepe.gob.es/es/portaltrabaja/resources/sede/datos_abiertos/"
           "datos/Paro_por_municipios_{sem}_semestre_{anio}_xls.xls")
CACHE = Path("data/raw/sepe")
COLS_SECTOR = {"Paro Agricultura": "agricultura", "Paro Industria": "industria",
               "Paro Construcción": "construccion", "Paro Servicios": "servicios",
               "Paro Sin empleo Anterior": "sin_empleo_anterior"}


def _limpiar(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    df["Código mes"] = df["Código mes"].astype(str).str.strip().str[:6]
    return df[df["Código mes"].str.fullmatch(r"\d{6}", na=False)]


def _leer_anio(anio: int) -> pd.DataFrame | None:
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"paro_{anio}.parquet"
    actual = anio >= date.today().year - 1  # el año en curso (y el anterior) se vuelven a bajar
    if f.exists() and not actual:
        return pd.read_parquet(f)
    r = requests.get(URL.format(anio=anio), timeout=300)
    if r.status_code != 200 or len(r.content) < 10000:
        return None
    df = _limpiar(pd.read_csv(io.BytesIO(r.content), sep=";", skiprows=1,
                              encoding="latin1", dtype=str))
    meses = df["Código mes"].nunique()
    esperados = 12 if anio < date.today().year else date.today().month - 1
    if meses < esperados:  # algunos CSV anuales vienen incompletos: se completan con los XLS
        for sem in ["primer", "segundo"]:
            rx = requests.get(URL_XLS.format(sem=sem, anio=anio), timeout=300)
            if rx.status_code == 200 and len(rx.content) > 10000:
                x = _limpiar(pd.read_excel(io.BytesIO(rx.content), header=1, dtype=str))
                df = pd.concat([df, x[~x["Código mes"].isin(df["Código mes"])]])
    num = ["total Paro Registrado", *COLS_SECTOR]
    for c in num:
        df[c] = pd.to_numeric(df[c].astype(str).str.strip().replace("<5", "2"),
                              errors="coerce").fillna(0)
    df["prov"] = pd.to_numeric(df["Codigo Provincia"], errors="coerce").fillna(-1).astype(int)
    df["ca"] = pd.to_numeric(df["Código de CA"], errors="coerce").fillna(-1).astype(int)
    df["fecha"] = pd.to_datetime(df["Código mes"], format="%Y%m")
    keep = df[["fecha", "prov", "ca", *num]]
    agg = []
    for terr, filtro in [("huelva", keep["prov"] == 21), ("andalucia", keep["ca"] == 1),
                         ("espana", keep["prov"] > 0)]:
        g = keep[filtro].groupby("fecha")[num].sum()
        g["territorio"] = terr
        agg.append(g.reset_index())
    out = pd.concat(agg, ignore_index=True)
    out.to_parquet(f)
    return out


def descargar(desde: int = 2012) -> pd.DataFrame:
    partes = [p for a in range(desde, date.today().year + 1) if (p := _leer_anio(a)) is not None]
    df = pd.concat(partes, ignore_index=True)
    out = []
    for terr in ["huelva", "andalucia", "espana"]:
        d = df[df["territorio"] == terr].set_index("fecha").sort_index()
        s = d["total Paro Registrado"]
        print(f"  SEPE paro_registrado_{terr:<23} {len(s):>4} obs. Último: {s.index.max():%Y-%m}")
        out.append(pd.DataFrame({"fecha": s.index, "serie": f"paro_registrado_{terr}",
                                 "valor": s.values, "frecuencia": "M", "fuente": "SEPE",
                                 "codigo": "Paro por municipios"}))
        if terr == "huelva":
            for col, nombre in COLS_SECTOR.items():
                out.append(pd.DataFrame({"fecha": d.index, "serie": f"paro_{nombre}_huelva",
                                         "valor": d[col].values, "frecuencia": "M",
                                         "fuente": "SEPE", "codigo": "Paro por municipios"}))
    return pd.concat(out, ignore_index=True)
