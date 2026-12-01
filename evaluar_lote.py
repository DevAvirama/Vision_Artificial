"""
Script de Evaluación por Lotes (Batch Evaluation) para el Dataset de Visión Porcina.
Procesa un directorio de imágenes de cerdos, compara el peso estimado contra el peso
real de báscula y genera métricas estadísticas completas (MAE, MAPE, RMSE, R²).

Uso:
    python evaluar_lote.py --dir ruta/a/fotos/ --csv pesos_reales.csv
"""

import os
import sys
import argparse
import csv
from pathlib import Path
import numpy as np

import httpx
from cliente_pesajes import cliente_pesajes


def evaluar_directorio(
    directorio_fotos: str,
    archivo_pesos_csv: str = None,
    salida_reporte_csv: str = "reporte_evaluacion_lote.csv",
    *, tablero=False, transport=None
):
    dir_path = Path(directorio_fotos)
    if not dir_path.exists():
        print(f"[ERROR] El directorio '{directorio_fotos}' no existe.")
        sys.exit(1)

    # 1. Cargar pesos reales si se proporciona el CSV
    pesos_reales = {}
    if archivo_pesos_csv and os.path.exists(archivo_pesos_csv):
        print(f"Cargando pesos reales desde: {archivo_pesos_csv}...")
        with open(archivo_pesos_csv, newline="", encoding="utf-8-sig") as f:
            for partes in csv.reader(f):
                if len(partes) >= 2:
                    try:
                        nombre_archivo = partes[0].strip()
                        peso = float(partes[1].strip())
                        pesos_reales[nombre_archivo] = peso
                    except ValueError:
                        continue
        print(f"Se cargaron {len(pesos_reales)} pesos de referencia.")

    # 2. Buscar imágenes válidas
    extensiones = {".jpg", ".jpeg", ".png"}
    imagenes = sorted(p for p in dir_path.iterdir() if p.is_file() and p.suffix.lower() in extensiones)
    if not imagenes:
        print(f"[ERROR] No se encontraron imágenes en: {directorio_fotos}")
        sys.exit(1)

    print(f"\nIniciando evaluación de {len(imagenes)} imágenes contra el backend desplegado...")
    print("=" * 70)

    filas_reporte = []
    errores_absolutos = []
    errores_porcentuales = []
    pesos_y_true = []
    pesos_y_pred = []

    with cliente_pesajes(transport) as client:

        for idx, img_path in enumerate(imagenes, 1):
            nombre = img_path.name
            peso_real = pesos_reales.get(nombre, None)

            with open(img_path, "rb") as f:
                mime = "image/png" if img_path.suffix.lower() == ".png" else "image/jpeg"
                archivos = {"file": (nombre, f, mime)}
                data = {"persistir": "false", "fuente_captura": "web_upload"}
                if tablero:
                    data["tablero_requerido"] = "true"
                try:
                    resp = client.post("vision", files=archivos, data=data)
                except httpx.RequestError as e:
                    print(f"[{idx}/{len(imagenes)}] ❌ {nombre}: Error de conexión ({e})")
                    filas_reporte.append([nombre, peso_real] + [""] * 8 + ["conexion"])
                    continue

            if resp.status_code == 200:
                res = resp.json()
                peso_pred = res["peso_estimado_kg"]
                area = res["area_cm2"]
                largo = res["largo_cm"]
                ancho_t = res["ancho_toracico_cm"]
                ppc = res["pixels_per_cm_utilizado"]
                algoritmo = res["algoritmo_peso"]

                if peso_real is not None and peso_real > 0:
                    err_abs = abs(peso_pred - peso_real)
                    err_pct = (err_abs / peso_real) * 100.0
                    errores_absolutos.append(err_abs)
                    errores_porcentuales.append(err_pct)
                    pesos_y_true.append(peso_real)
                    pesos_y_pred.append(peso_pred)

                    print(
                        f"[{idx}/{len(imagenes)}] ✅ {nombre:22s} | Real: {peso_real:6.2f} kg | "
                        f"Pred: {peso_pred:6.2f} kg | Error: {err_abs:5.2f} kg ({err_pct:5.2f}%)"
                    )
                    filas_reporte.append([
                        nombre, peso_real, peso_pred, round(err_abs, 2), round(err_pct, 2),
                        area, largo, ancho_t, ppc, algoritmo
                    ])
                else:
                    print(
                        f"[{idx}/{len(imagenes)}] ℹ️  {nombre:22s} | Pred: {peso_pred:6.2f} kg | "
                        f"Área: {area:7.1f} cm² | Algoritmo: {algoritmo}"
                    )
                    filas_reporte.append([
                        nombre, "N/A", peso_pred, "N/A", "N/A", area, largo, ancho_t, ppc, algoritmo
                    ])
            else:
                detalle = resp.json().get("codigo", "rechazo_422") if resp.status_code == 422 else f"http_{resp.status_code}"
                filas_reporte.append([nombre, peso_real] + [""] * 8 + [detalle])
                print(f"[{idx}/{len(imagenes)}] ⚠️ {nombre}: {resp.status_code} - {resp.text}")



    # 3. Guardar reporte CSV detallado
    with open(salida_reporte_csv, "w", encoding="utf-8") as f_out:
        writer = csv.writer(f_out)
        writer.writerow("archivo,peso_real_kg,peso_predicho_kg,error_abs_kg,error_pct,area_cm2,largo_cm,ancho_torax_cm,ppc_utilizado,algoritmo,rechazo".split(","))
        for fila in filas_reporte:
            writer.writerow(fila if len(fila) == 11 else [*fila, ""])

    print("\n" + "=" * 70)
    print(f"📄 Reporte individual guardado en: {os.path.abspath(salida_reporte_csv)}")

    # 4. Estadísticas consolidadas si hubo pesos de referencia
    if errores_absolutos:
        mae = float(np.mean(errores_absolutos))
        mape = float(np.mean(errores_porcentuales))
        rmse = float(np.sqrt(np.mean(np.array(errores_absolutos) ** 2)))
        max_err = float(np.max(errores_absolutos))

        # Cálculo de R² (Coeficiente de Determinación)
        y_t = np.array(pesos_y_true)
        y_p = np.array(pesos_y_pred)
        ss_res = np.sum((y_t - y_p) ** 2)
        ss_tot = np.sum((y_t - np.mean(y_t)) ** 2)
        r2 = f"{1.0 - ss_res / ss_tot:.4f}" if ss_tot > 0 else "N/D"

        print("📊 MÉTRICAS GLOBALES DEL MODELO EN EL LOTE:")
        print("---------------------------------------------------------")
        print(f" • Muestras Evaluadas:             {len(errores_absolutos)}")
        print(f" • Error Absoluto Medio (MAE):      {mae:.2f} kg")
        print(f" • Error Porcentual Medio (MAPE):   {mape:.2f}% (Meta < 5%)")
        print(f" • Raíz del Error Cuadrático (RMSE):{rmse:.2f} kg")
        print(f" • Error Máximo Registrado:        {max_err:.2f} kg")
        print(f" • Coeficiente de Determinación (R²):{r2}")
        print("---------------------------------------------------------")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluador por Lotes de Pesaje Porcino")
    parser.add_argument("--tablero", action="store_true", help="Exigir tablero CV1 completo (CV2)")
    parser.add_argument("--dir", type=str, required=True, help="Ruta al directorio que contiene las fotos de cerdos")
    parser.add_argument("--csv", type=str, default=None, help="Ruta al archivo CSV con columnas: nombre_archivo,peso_real_kg")
    parser.add_argument("--salida", type=str, default="reporte_evaluacion_lote.csv", help="Ruta del CSV de salida con los resultados")
    args = parser.parse_args()

    evaluar_directorio(
        directorio_fotos=args.dir,
        archivo_pesos_csv=args.csv,
        tablero=args.tablero,
        salida_reporte_csv=args.salida
    )
