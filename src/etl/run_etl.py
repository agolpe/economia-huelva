"""Fase 1: descarga todas las fuentes y guarda data/processed/series.csv (formato largo)."""
from pathlib import Path
import pandas as pd
from src.etl import ieca, ine, seg_social, sepe


def main():
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    partes = []
    for nombre, modulo in [("INE", ine), ("Seguridad Social", seg_social), ("SEPE", sepe), ("IECA", ieca)]:
        print(f"Descargando {nombre}...")
        try:
            partes.append(modulo.descargar())
        except Exception as e:  # una fuente caída no debe tumbar el resto
            print(f"  ERROR en {nombre}: {e}")
    nuevo = pd.concat(partes, ignore_index=True)
    destino = Path("data/processed/series.csv")
    if destino.exists():  # conserva las series de fuentes que hoy hayan fallado
        viejo = pd.read_csv(destino, parse_dates=["fecha"])
        viejo = viejo[~viejo["serie"].isin(nuevo["serie"].unique())]
        nuevo = pd.concat([viejo, nuevo], ignore_index=True)
    nuevo.sort_values(["serie", "fecha"]).to_csv(destino, index=False)
    print(f"Guardado {destino}: {nuevo['serie'].nunique()} series, {len(nuevo)} observaciones")


if __name__ == "__main__":
    main()
