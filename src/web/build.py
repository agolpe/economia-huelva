"""Fase 3: genera la web estática (web/index.html) a partir de data/processed/resultados.json.

La plantilla está en src/web/plantilla.html; aquí solo se insertan los datos.
"""
import json
import shutil
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]


def main():
    res = json.loads((RAIZ / "data/processed/resultados.json").read_text())
    html = (RAIZ / "src/web/plantilla.html").read_text()
    datos = json.dumps(res, ensure_ascii=False).replace("</", "<\\/")
    html = html.replace("/*__DATOS__*/null", datos)
    out = RAIZ / "web"
    out.mkdir(exist_ok=True)
    (out / "index.html").write_text(html)
    (out / "datos").mkdir(exist_ok=True)
    for f in ["series.csv", "mensual.csv", "resultados.json"]:
        shutil.copy(RAIZ / "data/processed" / f, out / "datos" / f)
    print(f"Web generada en {out / 'index.html'} ({len(html) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
