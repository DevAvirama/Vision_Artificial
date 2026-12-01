"""PDF vectorial 1:1. Imprimir a tamaño real y comprobar la regla antes del uso."""
import argparse
import json
from pathlib import Path

import cv2
from reportlab.lib.units import cm
from reportlab.pdfgen.canvas import Canvas

GEOMETRIA = Path(__file__).resolve().parents[1] / "porcitech-backend/app/vision/tablero.json"


def generar(destino, geometria=GEOMETRIA):
    spec = json.loads(Path(geometria).read_text())
    lado = spec["lado_tablero_cm"]
    pdf = Canvas(str(destino), pagesize=(lado * cm, lado * cm))
    pdf.scale(cm, cm)
    pdf.translate(lado / 2, lado / 2)
    dic = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, spec["diccionario"]))
    for identificador, esquinas in spec["esquinas_cm"].items():
        (x, y, _), (derecha, _, _), (_, abajo, _), _ = esquinas
        celdas = cv2.aruco.generateImageMarker(dic, int(identificador), 6)
        dx, dy = (derecha - x) / 6, (y - abajo) / 6
        for fila, valores in enumerate(celdas):
            for columna, valor in enumerate(valores):
                if valor == 0:
                    pdf.rect(x + columna * dx, y - (fila + 1) * dy, dx, dy, stroke=0, fill=1)
    pdf.setLineWidth(0.025)
    pdf.line(-5, 0, 5, 0)
    for i in range(11):
        pdf.line(i - 5, -0.2, i - 5, 0.2)
    pdf.setFont("Helvetica", 0.38)
    pdf.drawCentredString(0, -0.85, "10 cm - imprimir al 100 %")
    for signo_x in (-1, 1):
        for signo_y in (-1, 1):
            x, y = signo_x * lado / 2, signo_y * lado / 2
            pdf.line(x, y, x - signo_x * 0.4, y)
            pdf.line(x, y, x, y - signo_y * 0.4)
    pdf.showPage()
    pdf.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--geometria", type=Path, default=GEOMETRIA)
    args = parser.parse_args()
    generar(args.pdf, args.geometria)
