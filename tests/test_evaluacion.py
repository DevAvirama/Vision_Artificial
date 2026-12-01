import csv
from urllib.parse import parse_qs

import httpx
import pytest

from evaluar_lote import evaluar_directorio
from calibrar_corral import calibrar


@pytest.fixture(autouse=True)
def conexion(monkeypatch):
    monkeypatch.setenv("PORCITECH_API_URL", "https://backend.example/api/v1/")
    monkeypatch.setenv("PORCITECH_API_TOKEN", "fixture")


def test_evaluacion_reporta_pares_y_rechazos(tmp_path, capsys):
    for nombre in ("par.jpg", "rechazo.jpg"):
        (tmp_path / nombre).write_bytes(b"foto")
    pesos = tmp_path / "pesos.csv"
    pesos.write_text("par.jpg,50\nrechazo.jpg,60\n")
    reporte = tmp_path / "salida.csv"

    def responder(req):
        assert str(req.url) == "https://backend.example/api/v1/pesajes/vision"
        assert req.headers["authorization"] == "Bearer fixture"
        assert b'name="persistir"\r\n\r\nfalse' in req.content
        assert b'name="tablero_requerido"\r\n\r\ntrue' in req.content
        if b'rechazo.jpg' in req.content:
            return httpx.Response(422, json={"codigo": "tablero_invalido"})
        return httpx.Response(200, json=dict(peso_estimado_kg=55, area_cm2=900, largo_cm=75,
                                             ancho_toracico_cm=30, pixels_per_cm_utilizado=10,
                                             algoritmo_peso="alomorfico_huxley"))

    evaluar_directorio(tmp_path, pesos, reporte, tablero=True, transport=httpx.MockTransport(responder))
    with reporte.open() as archivo:
        filas = {r["archivo"]: r for r in csv.DictReader(archivo)}
    assert float(filas["par.jpg"]["error_abs_kg"]) == 5
    assert float(filas["par.jpg"]["error_pct"]) == 10
    assert filas["rechazo.jpg"]["rechazo"] == "tablero_invalido"
    salida = capsys.readouterr().out
    assert "5.00 kg" in salida and "10.00%" in salida


@pytest.mark.parametrize("camara", [True, False])
def test_calibrar_con_backend(tmp_path, camara):
    foto = tmp_path / "foto.jpg"
    foto.write_bytes(b"foto")

    def responder(req):
        assert req.url.path == "/api/v1/pesajes/calibrar-aruco"
        assert req.headers["authorization"] == "Bearer fixture"
        if camara:
            assert parse_qs(req.content)[b"desde_camara"] == [b"true"]
            return httpx.Response(200, json={"pixels_per_cm_base1280": 12})
        assert b'filename="foto.jpg"' in req.content
        return httpx.Response(422, json={"detail": "Tablero incompleto"})

    transport = httpx.MockTransport(responder)
    if camara:
        assert calibrar(usar_rtsp=True, transport=transport)["pixels_per_cm_base1280"] == 12
    else:
        with pytest.raises(ValueError, match="Tablero incompleto"):
            calibrar(foto, transport=transport)
