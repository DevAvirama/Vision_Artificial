"""Calibración administrativa de la Dahua en el backend desplegado."""
import argparse
import base64
from pathlib import Path

from cliente_pesajes import cliente_pesajes


def calibrar(ruta_foto=None, usar_rtsp=False, tamano_cm=10.0, *, tablero=False, transport=None):
    if bool(ruta_foto) == bool(usar_rtsp):
        raise ValueError("Elija una foto o la cámara fija.")
    datos = {"tamano_marcador_cm": str(tamano_cm), "desde_camara": str(usar_rtsp).lower()}
    if tablero:
        datos["tablero_requerido"] = "true"
    with cliente_pesajes(transport) as client:
        if usar_rtsp:
            resp = client.post("calibrar-aruco", data=datos)
        else:
            path = Path(ruta_foto)
            with path.open("rb") as archivo:
                resp = client.post("calibrar-aruco", data=datos, files={"file": (path.name, archivo)})
    if resp.status_code == 422:
        raise ValueError(resp.json().get("detail", "Captura rechazada"))
    resp.raise_for_status()
    resultado = resp.json()
    if resultado.get("imagen_anotada_base64"):
        contenido = resultado["imagen_anotada_base64"].split(",")[-1]
        Path("calibracion_confirmada.jpg").write_bytes(base64.b64decode(contenido))
    return resultado


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tablero", action="store_true", help="Calibrar con el tablero CV1 completo")
    grupo = parser.add_mutually_exclusive_group(required=True)
    grupo.add_argument("--foto")
    grupo.add_argument("--rtsp", action="store_true")
    parser.add_argument("--cm", type=float, default=10.0)
    args = parser.parse_args()
    try:
        resultado = calibrar(args.foto, args.rtsp, args.cm, tablero=args.tablero)
    except ValueError as exc:
        parser.exit(1, f"Calibración rechazada: {exc}\n")
    print(f"Escala guardada: {resultado['pixels_per_cm_base1280']} px/cm a 1280 px")
