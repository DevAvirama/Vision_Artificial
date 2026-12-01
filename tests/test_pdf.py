import runpy
import re
import subprocess
import json

import cv2
import numpy as np
import pytest

from generar_tablero import generar, GEOMETRIA


def test_pdf_fisico_y_esquinas_del_detector(tmp_path):
    pdf = tmp_path / "tablero.pdf"
    generar(pdf)
    info = subprocess.check_output(["pdfinfo", pdf], text=True)
    medidas = re.search(r"Page size:\s+([\d.]+) x ([\d.]+) pts", info)
    assert tuple(map(float, medidas.groups())) == pytest.approx((40 / 2.54 * 72,) * 2, abs=.01)
    subprocess.run(["pdftoppm", "-singlefile", "-r", "101.6", "-gray", pdf, tmp_path / "render"], check=True)
    img = cv2.imread(str(tmp_path / "render.pgm"), cv2.IMREAD_GRAYSCALE)
    dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    corners, ids, _ = cv2.aruco.ArucoDetector(dic).detectMarkers(img)
    assert sorted(ids.flatten()) == [10, 11, 12, 13]
    spec = json.loads(GEOMETRIA.read_text())
    for i, quad in zip(ids.flatten(), corners):
        puntos = np.array(spec["esquinas_cm"][str(i)])
        assert np.all(puntos[:, 2] == 0)
        esperado = (puntos[:, :2] * [1, -1] + 20) * 40
        np.testing.assert_allclose(quad[0], esperado, atol=1.1)

    detector = runpy.run_path(str(GEOMETRIA.with_suffix(".py")))["detectar_tablero"]
    medida = detector(img)
    np.testing.assert_array_equal(medida["esquinas_3d"], np.concatenate(list(spec["esquinas_cm"].values())))
    np.testing.assert_allclose(medida["esquinas_2d"], (medida["esquinas_3d"][:, :2] * [1, -1] + 20) * 40,
                               atol=1.1)
