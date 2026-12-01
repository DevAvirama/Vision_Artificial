# PorciTech Vision — Estimación Biométrica de Peso Sin Contacto

> [!WARNING]
> **SOLO LABORATORIO — NO PRODUCCIÓN.** Este servidor (`:8001`) no tiene autenticación y existe
> para calibrar y probar el pipeline de visión. **No se despliega**: la estimación de peso en
> producción la sirve `porcitech-backend`. Salvaguardas (Ola 1 · S10):
>
> - No arranca con `ENVIRONMENT=production` ni `PORCITECH_ENTORNO=production`.
> - `python main.py` escucha en `127.0.0.1` (otra interfaz solo con `VISION_LAB_HOST`, a propósito).
> - CORS solo para `localhost`; cada respuesta lleva `X-PorciTech-Entorno: laboratorio`.
> - No acepta `rtsp_url` del cliente (422): la cámara se define en `VISION_RTSP_URL` (o `V380_RTSP_URL`).
> - La clave de Gemini (`GEMINI_API_KEY`) se envía en la cabecera `x-goog-api-key`, nunca en la URL.

Worker contenerizado de visión por computador para el ecosistema **PorciTech**. Procesa flujos de video en tiempo real (`RTSP`) para estimar el peso vivo de ejemplares porcinos sin estrés ni contacto físico, combinando segmentación de instancias con **YOLOv8**, calibración métrica mediante marcadores fiduciarios **ArUco** y regresión tabular con **XGBoost**.

- **Caso de estudio técnico:** [santiagoavirama.dev/proyectos/porcitech](https://santiagoavirama.dev/proyectos/porcitech)
- **Integración Backend:** [`DevAvirama/api_porcitech`](https://github.com/DevAvirama/api_porcitech)

---

## Pipeline de Inferencia Biométrica

```mermaid
flowchart LR
    RTSP[Flujo RTSP Cámara IP] --> CV[OpenCV Frame Capture & Filter]
    CV --> ARUCO[Detección Marcador ArUco<br/>Calibración cm/px]
    CV --> YOLO[YOLOv8 Segmentation<br/>Máscara Dorsal]
    ARUCO --> FEAT[Extracción de Rasgos Métricos<br/>Área, Longitud, Ancho]
    YOLO --> FEAT
    FEAT --> XGB[Modelo Regresor XGBoost<br/>Estimación en kg]
    XGB -->|POST /api/v1/pesajes| API[api_porcitech]
```

### Fases del Algoritmo

1. **Ingesta y Filtrado Óptico (`OpenCV`):** Captura resiliente de cuadros desde cámaras RTSP con descarte automático de fotogramas desenfocados o con oclusión parcial.
2. **Calibración Métrica (`ArUco`):** Identificación de marcadores fiduciarios de dimensiones físicas conocidas en el corral para calcular la relación real $\text{cm}/\text{px}$ y corregir distorsiones de perspectiva.
3. **Segmentación Morfométrica (`YOLOv8`):** Aislamiento de la silueta dorsal del animal para extraer área superficial proyectada, longitud dorsal y perímetro.
4. **Inferencia de Peso (`XGBoost`):** Predicción del peso en kilogramos a partir del vector de características calibradas y envío autenticado hacia `api_porcitech`.

---

## Variables de Entorno

| Variable               | Descripción                                         | Ejemplo                                    |
| :--------------------- | :-------------------------------------------------- | :----------------------------------------- |
| `RTSP_STREAM_URL`      | URI del flujo de video de la cámara IP              | `rtsp://user:pass@192.168.1.50:554/stream` |
| `API_CORE_URL`         | Endpoint base de `api_porcitech`                    | `http://api_porcitech:8000/api/v1`         |
| `WORKER_API_TOKEN`     | Token de autenticación del servicio                 | `eyJhbGciOi...`                            |
| `ARUCO_MARKER_SIZE_CM` | Lado físico real del marcador ArUco instalado       | `15.0`                                     |
| `CONFIDENCE_THRESHOLD` | Umbral mínimo de confianza para segmentación YOLOv8 | `0.80`                                     |

---

## Ejecución en Contenedor

```bash
git clone [https://github.com/DevAvirama/Vision_Artificial.git](https://github.com/DevAvirama/Vision_Artificial.git)
cd Vision_Artificial
cp .env.example .env
docker build -t porcitech-vision .
docker run -d --name porcitech-vision --restart unless-stopped --env-file .env porcitech-vision
```

## Tablero de referencia y evaluación T1

El generador y el detector comparten `app/vision/tablero.json` del backend. Con ambos
repositorios en directorios hermanos, `uv run python generar_tablero.py tablero.pdf`
produce una página de 40 × 40 cm. Para otra ubicación del backend, use
`--geometria ruta/a/tablero.json`. Imprima al 100 % y compruebe la regla de 10 cm.
La prueba de impresión usa Poppler (`pdfinfo` y `pdftoppm`).

Configure `PORCITECH_API_URL` con la URL del backend desplegado, incluido
`/api/v1`, y `PORCITECH_API_TOKEN` con el token de sesión.
`uv run python evaluar_lote.py --dir fotos --csv pesos.csv --salida resultados.csv`
evalúa JPEG y PNG en vista previa y registra los rechazos en el CSV.
El CSV de entrada contiene nombre de archivo y peso de báscula en kg.
Añada `--tablero` para exigir el tablero de cuatro marcadores en el backend CV2.
T1 conserva por defecto la referencia ArUco individual.

`uv run python calibrar_corral.py --rtsp` calibra desde la cámara fija y guarda
su calibración en el backend. Requiere token de administrador. También admite
`--foto` para un fotograma de esa cámara y `--tablero` para calibración CV2.
