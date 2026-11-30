"""
PorciTech Vision — servidor de LABORATORIO (no producción).

S10/A-12: este servicio es una herramienta de experimentación para calibrar y probar el
pipeline de visión. NO se despliega: la API de producción es `porcitech-backend`.
- No arranca si ENVIRONMENT/PORCITECH_ENTORNO vale "production".
- `main.py` escucha en 127.0.0.1 por defecto y el CORS solo admite localhost.
- No acepta `rtsp_url` del cliente: usa solo la cámara de VISION_RTSP_URL / V380_RTSP_URL.
- La clave de Gemini viaja en la cabecera `x-goog-api-key`, nunca en la URL.
"""
import os
import json
import time
import base64
import asyncio
import tempfile
import threading
from pathlib import Path
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional
from urllib.parse import urlparse, urlunparse

import cv2
import httpx
import numpy as np
from fastapi import FastAPI, File, Form, UploadFile, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, ConfigDict, field_validator
from ultralytics import YOLO

# Forzar transporte TCP y timeout de 5s en FFMPEG para streams RTSP (`timeout`: FFmpeg >= 5
# eliminó `stimeout`).
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|timeout;5000000"

# ============================================================================
# 0. SOLO LABORATORIO (S10/A-12)
# ============================================================================
ENTORNO_LABORATORIO = "laboratorio"
GEMINI_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"


def verificar_entorno_laboratorio() -> None:
    """Impide usar este servidor como servicio de producción."""
    for variable in ("ENVIRONMENT", "PORCITECH_ENTORNO"):
        if (os.getenv(variable) or "").strip().lower() == "production":
            raise RuntimeError(
                f"vision-artificial es solo de laboratorio y no debe ejecutarse con {variable}=production. "
                "La estimación de peso en producción la sirve porcitech-backend."
            )
    print(
        "[PorciTech Vision] AVISO: servidor de LABORATORIO, sin autenticación. "
        "No lo exponga fuera de la máquina local ni lo despliegue."
    )


def rtsp_url_configurada() -> str:
    """URL de la cámara definida en el servidor (el cliente no puede elegirla)."""
    return (os.getenv("VISION_RTSP_URL") or os.getenv("V380_RTSP_URL") or "").strip()


def enmascarar_rtsp(rtsp_url: str) -> str:
    """Oculta usuario y contraseña de una URL RTSP antes de mostrarla."""
    try:
        partes = urlparse(rtsp_url)
        if partes.username or partes.password:
            puerto = f":{partes.port}" if partes.port else ""
            return urlunparse(partes._replace(netloc=f"***:***@{partes.hostname or ''}{puerto}"))
        return rtsp_url
    except Exception:
        return "rtsp://***"


ARCHIVO_CALIBRACION = Path("calibracion_camara.json")

# ============================================================================
# 1. CONSTANTES DE CALIBRACIÓN ALOMÉTRICA Y ESCALA CENITAL
# ============================================================================
DEFAULT_REF_WIDTH = 1280
DEFAULT_PIXELS_PER_CM_AT_1280 = 15.2  # Fallback de fábrica para cámara cenital a ~2.20m de altura
COEF_ALOMETRICO_A = 0.0245
EXPONENTE_ALOMETRICO_B = 1.052
FACTOR_OCUPACION_DORSAL = 0.76
MIN_AREA_PIXELES = 3000.0

# Configuración de marcador ArUco por defecto
ARUCO_DICCIONARIO_DEFAULT = cv2.aruco.DICT_4X4_50
DEFAULT_MARKER_SIZE_CM = 10.0
# Alineado con porcitech-backend/app/vision/pipeline.py: se prueban en orden.
# DICT_4X4_100 incluye los IDs 0..49 de DICT_4X4_50.
ARUCO_DICTIONARIES = [
    ("DICT_4X4_100", cv2.aruco.DICT_4X4_100),
    ("DICT_4X4_50", cv2.aruco.DICT_4X4_50),
    ("DICT_5X5_100", cv2.aruco.DICT_5X5_100),
]
PESO_MAXIMO_FISIOLOGICO_KG = 500.0
_YOLO_INFER_LOCK = threading.Lock()
_CALIBRATION_LOCK = threading.Lock()


# ============================================================================
# 2. ESQUEMAS PYDANTIC V2
# ============================================================================
class BoundingBoxSchema(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float
    ancho_px: int
    alto_px: int
    resolucion: str
    pixels_per_cm_aplicado: float


class DeteccionIndividualSchema(BaseModel):
    confianza: float = Field(..., ge=0.0, le=1.0)
    peso_estimado_kg: float = Field(..., gt=0.0)
    area_pixeles: float
    area_cm2: float
    largo_cm: float
    ancho_cm: float
    ancho_toracico_cm: float
    ratio_aspecto: float
    momentos_hu: List[float] = Field(default_factory=list, description="7 Momentos invariantes de Hu en escala logarítmica")
    vector_caracteristicas_xgboost: List[float] = Field(default_factory=list, description="Vector listo para inferencia/entrenamiento con XGBoost")
    algoritmo_peso: str = Field("alomorfico_huxley", description="Algoritmo usado para esta detección: xgboost o alomorfico_huxley")
    peso_huxley_referencia_kg: Optional[float] = Field(None, description="Peso Huxley de referencia para comparar con XGBoost")
    bbox: BoundingBoxSchema
    bounding_box: Dict[str, int]


class ConceptoVeterinarioSchema(BaseModel):
    condicion_corporal_bcs: Optional[int] = Field(None, ge=1, le=5, description="Puntuación de Condición Corporal (BCS) de 1 (emaciado) a 5 (obeso)")
    clasificacion_bcs: Optional[str] = Field(None, description="Clasificación cualitativa: Emaciado, Delgado, Ideal, Sobrepeso, Obeso")
    alerta_canibalismo_lesiones: bool = Field(False, description="True si se detectan mordeduras de cola (tail-biting), orejas o laceraciones")
    descripcion_lesiones: Optional[str] = Field(None, description="Detalle clínico de las lesiones detectadas")
    evaluacion_clinica_general: str = Field(..., description="Concepto zootécnico general sobre el desarrollo corporal")
    recomendaciones_manejo: str = Field(..., description="Recomendaciones nutricionales o sanitarias preventivas")


class InferenciaVisionResponse(BaseModel):
    status: str = "ok"
    fecha_registro: datetime
    total_detectados: int
    metodo_calibracion: str  # "aruco_guardado", "aruco_en_vivo", "manual_parametro", "fabrica_cenital"
    algoritmo_peso: str      # "alomorfico_huxley" o "xgboost"
    pixels_per_cm_utilizado: float
    peso_estimado_kg: float
    confianza: float
    area_cm2: float
    largo_cm: float
    ancho_cm: float
    ancho_toracico_cm: float
    bbox: Dict[str, Any]
    imagen_anotada_base64: str
    detecciones: List[DeteccionIndividualSchema]
    concepto_veterinario: Optional[ConceptoVeterinarioSchema] = Field(None, description="Evaluación preliminar de salud y bienestar emitida por Gemini Multimodal")

    model_config = ConfigDict(from_attributes=True)


class CalibracionRespuesta(BaseModel):
    status: str = "ok"
    mensaje: str
    pixels_per_cm_base1280: float
    tamano_marcador_cm: float
    marcador_id: int
    fecha_calibracion: str
    resolucion_captura: str
    imagen_anotada_base64: str


def _rechazar_rtsp_url(valor: Any) -> None:
    if valor is not None:
        raise ValueError(
            "rtsp_url ya no se acepta: la cámara se configura en el servidor (VISION_RTSP_URL)."
        )


class CapturaRTSPRequest(BaseModel):
    # S10: sin `rtsp_url` del cliente (SSRF hacia cualquier host/protocolo que abra FFmpeg).
    rtsp_url: Optional[str] = Field(None, description="Obsoleto: enviar este campo devuelve 422.")

    @field_validator("rtsp_url", mode="before")
    @classmethod
    def _sin_rtsp_url(cls, valor: Any) -> None:
        _rechazar_rtsp_url(valor)
        return None

    pixels_per_cm: Optional[float] = Field(
        None, gt=1.0, le=100.0, description="Override manual opcional de calibración"
    )
    conf_threshold: float = Field(0.45, ge=0.1, le=0.99)
    tamano_marcador_cm: Optional[float] = Field(
        None, gt=1.0, le=100.0,
        description="Lado real del marcador si aparece en la escena (por defecto: el de la calibración guardada o 10 cm)"
    )
    validar_bordes: bool = Field(
        False, description="Si es True, rechaza capturas donde el cerdo toque el borde de la imagen"
    )
    evaluar_veterinaria: bool = Field(
        False, description="Si es True, activa el análisis clínico multimodal con la API de Gemini"
    )
    gemini_api_key: Optional[str] = Field(
        None, description="API Key opcional de Google Gemini (o toma la variable GEMINI_API_KEY)"
    )


class CalibrarRTSPRequest(BaseModel):
    rtsp_url: Optional[str] = Field(None, description="Obsoleto: enviar este campo devuelve 422.")

    @field_validator("rtsp_url", mode="before")
    @classmethod
    def _sin_rtsp_url(cls, valor: Any) -> None:
        _rechazar_rtsp_url(valor)
        return None

    tamano_marcador_cm: float = Field(10.0, gt=1.0, le=100.0, description="Tamaño real del lado del marcador en cm")
    diccionario_aruco: Optional[int] = Field(
        None, description="ID del diccionario ArUco de OpenCV (None = probar DICT_4X4_100, DICT_4X4_50 y DICT_5X5_100)"
    )


# ============================================================================
# 3. GESTIÓN DE CALIBRACIÓN PERSISTENTE (JSON LOCAL)
# ============================================================================
def cargar_calibracion_persistente() -> Optional[Dict[str, Any]]:
    """Carga los parámetros guardados de calibración métrica desde calibracion_camara.json."""
    if ARCHIVO_CALIBRACION.exists():
        try:
            with open(ARCHIVO_CALIBRACION, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"[PorciTech Vision] Advertencia al leer {ARCHIVO_CALIBRACION}: {e}")
    return None


def guardar_calibracion_persistente(
    pixels_per_cm_1280: float,
    tamano_marcador_cm: float,
    marcador_id: int,
    resolucion: str
) -> Dict[str, Any]:
    """Persiste en disco la calibración métrica obtenida con el marcador ArUco."""
    datos = {
        "pixels_per_cm_base1280": round(pixels_per_cm_1280, 4),
        "tamano_marcador_cm": tamano_marcador_cm,
        "marcador_id": marcador_id,
        "resolucion_calibracion": resolucion,
        "ancho_referencia": DEFAULT_REF_WIDTH,
        "fecha_calibracion": datetime.now(timezone.utc).isoformat(),
        "estado": "calibrado"
    }
    # Escritura atómica: un lector concurrente nunca ve un JSON a medio escribir.
    destino = ARCHIVO_CALIBRACION.resolve()
    with _CALIBRATION_LOCK:
        fd, tmp_path = tempfile.mkstemp(prefix=".calibracion_", suffix=".json", dir=str(destino.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(datos, f, indent=2, ensure_ascii=False)
            os.replace(tmp_path, destino)
        except Exception:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise
    return datos


def tamano_marcador_por_defecto() -> float:
    """Lado del marcador: el usado en la última calibración guardada o 10 cm."""
    calib = cargar_calibracion_persistente()
    try:
        valor = float((calib or {}).get("tamano_marcador_cm") or DEFAULT_MARKER_SIZE_CM)
        return valor if valor > 0 else DEFAULT_MARKER_SIZE_CM
    except (TypeError, ValueError):
        return DEFAULT_MARKER_SIZE_CM


def resolve_pig_class_ids(model: Any) -> Optional[List[int]]:
    """IDs de clase porcina del modelo YOLO (None si el modelo no tiene esa clase)."""
    names = getattr(model, "names", None)
    items = names.items() if isinstance(names, dict) else enumerate(names or [])
    matched = [
        int(k) for k, v in items
        if any(t in str(v).lower() for t in ("pig", "cerdo", "porcin"))
    ]
    return matched or None


def predict_yolo_safe(model: Any, source: np.ndarray, conf: float = 0.45) -> Any:
    """model.predict protegido por lock de hilos y filtrado a la clase porcina."""
    kwargs: Dict[str, Any] = {"source": source, "conf": conf, "verbose": False}
    pig_classes = resolve_pig_class_ids(model)
    if pig_classes is not None:
        kwargs["classes"] = pig_classes
    with _YOLO_INFER_LOCK:
        return model.predict(**kwargs)


def estimar_peso_hibrido(
    xgb_model: Optional[Any],
    vector_xgboost: List[float],
    area_cm2: float,
) -> Dict[str, Any]:
    """XGBoost con validación de rango fisiológico [1, 500] kg y fallback a Huxley."""
    peso_huxley = round(COEF_ALOMETRICO_A * (area_cm2 ** EXPONENTE_ALOMETRICO_B), 2)
    if xgb_model is not None:
        try:
            import xgboost as xgb
            dmatrix = xgb.DMatrix(np.array([vector_xgboost], dtype=np.float32))
            peso_predicho = float(xgb_model.predict(dmatrix)[0])
            if 1.0 <= peso_predicho <= PESO_MAXIMO_FISIOLOGICO_KG:
                return {
                    "peso_estimado_kg": round(peso_predicho, 2),
                    "algoritmo_peso": "xgboost",
                    "peso_huxley_referencia_kg": peso_huxley,
                }
            print(f"[PorciTech Vision] XGBoost fuera de rango ({peso_predicho:.2f} kg); usando Huxley.")
        except Exception as e:
            print(f"[PorciTech Vision] Error en XGBoost predict ({e}), usando fallback Huxley.")
    return {
        "peso_estimado_kg": peso_huxley,
        "algoritmo_peso": "alomorfico_huxley",
        "peso_huxley_referencia_kg": peso_huxley,
    }


# ============================================================================
# 4. FUNCIONES DE DETECCIÓN ARUCO Y MORFOMETRÍA AVANZADA
# ============================================================================
def detectar_marcador_aruco(
    frame: np.ndarray,
    tamano_marcador_cm: float = DEFAULT_MARKER_SIZE_CM,
    diccionario_id: Optional[int] = None
) -> Optional[Dict[str, Any]]:
    """
    Detecta el marcador fiducial ArUco en el frame y calcula la escala exacta píxeles/cm.
    Si no se indica diccionario, prueba DICT_4X4_100, DICT_4X4_50 y DICT_5X5_100
    (mismo orden que el backend). Dibuja el contorno cian del marcador sobre el frame.
    """
    if frame is None or frame.size == 0 or tamano_marcador_cm <= 0:
        return None

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    detector_params = cv2.aruco.DetectorParameters()
    candidatos = [("CUSTOM", diccionario_id)] if diccionario_id is not None else ARUCO_DICTIONARIES

    for nombre_dict, dict_const in candidatos:
        try:
            aruco_dict = cv2.aruco.getPredefinedDictionary(dict_const)
            detector = cv2.aruco.ArucoDetector(aruco_dict, detector_params)
            esquinas, ids, _ = detector.detectMarkers(gray)
        except Exception:
            continue

        if ids is None or len(esquinas) == 0:
            continue

        pts = esquinas[0][0]  # Array de 4 puntos (x, y)
        marker_id = int(ids.flatten()[0])
        lado_px_promedio = sum(
            float(np.linalg.norm(pts[i] - pts[(i + 1) % 4])) for i in range(4)
        ) / 4.0

        if lado_px_promedio > 10.0:
            ppc_medido = float(lado_px_promedio / tamano_marcador_cm)
            _, ancho = frame.shape[:2]
            # Normalizar a base 1280px para independencia de resolución
            ppc_base1280 = ppc_medido / (ancho / float(DEFAULT_REF_WIDTH))

            cv2.aruco.drawDetectedMarkers(frame, esquinas, ids, borderColor=(255, 255, 0))
            cv2.putText(
                frame,
                f"ArUco ID {marker_id}: {ppc_medido:.2f} px/cm",
                (int(pts[0][0]), max(int(pts[0][1]) - 15, 25)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 0),
                2
            )

            return {
                "pixels_per_cm_medido": ppc_medido,
                "pixels_per_cm_base1280": ppc_base1280,
                "marcador_id": marker_id,
                "diccionario": nombre_dict,
                "lado_px_promedio": lado_px_promedio,
                "esquinas": pts.tolist()
            }
    return None


def calcular_momentos_hu(contorno: np.ndarray) -> List[float]:
    """Calcula los 7 Momentos Invariantes de Hu en escala logarítmica simétrica."""
    m = cv2.moments(contorno)
    hu = cv2.HuMoments(m).flatten()
    hu_log = []
    for h in hu:
        if abs(h) > 1e-15:
            hu_log.append(round(-float(np.sign(h) * np.log10(abs(h))), 4))
        else:
            hu_log.append(0.0)
    return hu_log


def calcular_ancho_toracico_px(contorno: np.ndarray, largo_px: float, ancho_px: float) -> float:
    """
    Calcula el ancho torácico dorsal mediante corte transversal en la franja
    anterior-media de la caja torácica (entre el 30% y 45% de la longitud del cuerpo).
    """
    try:
        rect = cv2.minAreaRect(contorno)
        (cx, cy), (w, h), angulo = rect

        # Orientar la dimensión mayor a lo largo del eje horizontal X
        if w < h:
            angulo += 90.0

        mat_rot = cv2.getRotationMatrix2D((cx, cy), angulo, 1.0)
        pts = contorno.reshape(-1, 2)
        pts_rot = cv2.transform(np.array([pts]), mat_rot)[0]

        x_min, x_max = np.min(pts_rot[:, 0]), np.max(pts_rot[:, 0])
        longitud_real = x_max - x_min
        if longitud_real <= 0:
            return float(ancho_px)

        # Franja torácica: 30% a 45% desde el extremo craneal
        x_inicio = x_min + 0.30 * longitud_real
        x_fin = x_min + 0.45 * longitud_real
        pts_torax = pts_rot[(pts_rot[:, 0] >= x_inicio) & (pts_rot[:, 0] <= x_fin)]

        if len(pts_torax) >= 2:
            ancho_torax_px = float(np.max(pts_torax[:, 1]) - np.min(pts_torax[:, 1]))
            if 0.4 * ancho_px <= ancho_torax_px <= 1.4 * ancho_px:
                return round(ancho_torax_px, 2)

        # Fallback anatómico porcino estándar: ~92% del ancho dorsal máximo
        return round(float(ancho_px) * 0.92, 2)
    except Exception:
        return round(float(ancho_px) * 0.92, 2)


# ============================================================================
# 5. LIFESPAN (INICIALIZACIÓN DE MODELOS)
# ============================================================================
MAX_IMAGE_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB


@asynccontextmanager
async def lifespan(app: FastAPI):
    verificar_entorno_laboratorio()

    # 1. Cargar modelo YOLO
    model_path = os.getenv("YOLO_MODEL_PATH", "best.pt")
    if not os.path.exists(model_path) and os.path.exists("yolov8n-seg.pt"):
        model_path = "yolov8n-seg.pt"

    print(f"[PorciTech Vision] Cargando modelo YOLO desde: {model_path}...")
    yolo_model = YOLO(model_path)
    dummy_frame = np.zeros((640, 640, 3), dtype=np.uint8)
    yolo_model.predict(source=dummy_frame, verbose=False)
    app.state.model = yolo_model
    app.state.yolo_lock = asyncio.Lock()

    # 2. Verificar modelo XGBoost opcional
    xgb_path = os.getenv("XGBOOST_MODEL_PATH", "modelo_peso_xgboost.json")
    app.state.xgb_model = None
    if os.path.exists(xgb_path):
        try:
            import xgboost as xgb
            app.state.xgb_model = xgb.Booster()
            app.state.xgb_model.load_model(xgb_path)
            print(f"[PorciTech Vision] Modelo XGBoost cargado exitosamente desde: {xgb_path}")
        except Exception as e:
            print(f"[PorciTech Vision] No se pudo inicializar XGBoost ({e}). Usando fórmula alométrica.")
    else:
        print("[PorciTech Vision] No hay modelo XGBoost local. Utilizando fórmula alométrica calibrada de Huxley.")

    # 3. Cargar calibración persistente
    calib = cargar_calibracion_persistente()
    if calib:
        print(f"[PorciTech Vision] Calibración ArUco cargada de disco: {calib.get('pixels_per_cm_base1280')} px/cm (base 1280)")
    else:
        print(f"[PorciTech Vision] Sin calibración previa. Usando escala de fábrica ({DEFAULT_PIXELS_PER_CM_AT_1280} px/cm).")

    yield

    app.state.model = None
    app.state.xgb_model = None


app = FastAPI(
    title="Microservicio de Visión PorciTech (SOLO LABORATORIO — no producción)",
    description=(
        "Herramienta de laboratorio sin autenticación para calibrar y probar el pipeline de visión. "
        "No desplegar: la API de producción es porcitech-backend."
    ),
    version="2.1.0",
    lifespan=lifespan
)

# Solo laboratorio: el navegador de la propia máquina (S10).
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.middleware("http")
async def marcar_entorno_laboratorio(request: Request, call_next):
    respuesta = await call_next(request)
    respuesta.headers["X-PorciTech-Entorno"] = ENTORNO_LABORATORIO
    return respuesta


# ============================================================================
# 6. PIPELINE MORFOMÉTRICO Y ESTIMACIÓN DE PESO
# ============================================================================
def decodificar_imagen_ram_sync(contents: bytes) -> np.ndarray:
    nparr = np.frombuffer(contents, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if frame is None or frame.size == 0:
        raise ValueError("No se pudo decodificar la imagen enviada.")
    return frame


def capturar_frame_v380_rtsp_sync(
    rtsp_url: str,
    warmup_grabs: int = 12,
    timeout_sec: float = 6.0
) -> np.ndarray:
    inicio = time.monotonic()
    cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap.isOpened():
        raise ConnectionError(
            f"No fue posible conectar con la cámara en '{enmascarar_rtsp(rtsp_url)}'. "
            "Verifique que RTSP esté activo y que la IP sea alcanzable."
        )

    try:
        for _ in range(warmup_grabs):
            if (time.monotonic() - inicio) > timeout_sec:
                break
            cap.grab()

        exito, frame = cap.retrieve()
        if not exito or frame is None or frame.size == 0:
            exito, frame = cap.read()
            if not exito or frame is None or frame.size == 0:
                raise ValueError("La cámara entregó un fotograma vacío o corrupto.")
        return frame
    finally:
        cap.release()


def procesar_frame_morfometria_sync(
    model: YOLO,
    xgb_model: Optional[Any],
    frame: np.ndarray,
    pixels_per_cm_override: Optional[float] = None,
    conf_threshold: float = 0.45,
    validar_bordes: bool = False,
    tamano_marcador_cm: Optional[float] = None
) -> Dict[str, Any]:
    alto_orig, ancho_orig = frame.shape[:2]
    if not tamano_marcador_cm or tamano_marcador_cm <= 0:
        tamano_marcador_cm = tamano_marcador_por_defecto()
    img_anotada = frame.copy()

    # 1. Determinación de la escala métrica (Prioridades: 1. ArUco en vivo, 2. Override manual, 3. Calibración guardada, 4. Fábrica)
    metodo_calibracion = "fabrica_cenital"
    base_ppc = DEFAULT_PIXELS_PER_CM_AT_1280

    # Intento de detección ArUco en el fotograma actual
    resultado_aruco = detectar_marcador_aruco(img_anotada, tamano_marcador_cm)
    if resultado_aruco is not None:
        base_ppc = resultado_aruco["pixels_per_cm_base1280"]
        metodo_calibracion = "aruco_en_vivo"
    elif pixels_per_cm_override and pixels_per_cm_override > 0:
        base_ppc = pixels_per_cm_override
        metodo_calibracion = "manual_parametro"
    else:
        # Cargar calibración persistente de disco si no hay marcador en la foto
        calib = cargar_calibracion_persistente()
        if calib and "pixels_per_cm_base1280" in calib:
            base_ppc = float(calib["pixels_per_cm_base1280"])
            metodo_calibracion = "aruco_guardado"

    factor_resolucion = ancho_orig / float(DEFAULT_REF_WIDTH)
    pixels_per_cm_efectivo = base_ppc * factor_resolucion
    if pixels_per_cm_efectivo <= 0:
        raise ValueError("El factor de calibración pixels_per_cm debe ser mayor a 0.")

    # 2. Inferencia con YOLO (thread-safe y filtrada a la clase porcina)
    resultados = predict_yolo_safe(model, frame, conf=conf_threshold)
    if not resultados or len(resultados[0].boxes) == 0:
        raise ValueError("No se detectó ningún ejemplar porcino en la imagen.")

    res = resultados[0]
    boxes = res.boxes
    tiene_mascaras = res.masks is not None and len(res.masks.xy) > 0
    detecciones: List[DeteccionIndividualSchema] = []
    descartados_borde = 0

    for idx in range(len(boxes)):
        conf = float(boxes.conf[idx].cpu().numpy())
        x1, y1, x2, y2 = [float(v) for v in boxes.xyxy[idx].cpu().numpy()]

        if validar_bordes:
            margen_px = 6.0
            if (
                x1 <= margen_px
                or y1 <= margen_px
                or x2 >= (ancho_orig - margen_px)
                or y2 >= (alto_orig - margen_px)
            ):
                descartados_borde += 1
                continue

        # 3. Geometría y contornos
        usa_mascara = False
        if tiene_mascaras and idx < len(res.masks.xy) and len(res.masks.xy[idx]) >= 3:
            contorno = np.array(res.masks.xy[idx], dtype=np.int32)
            area_pixeles = float(cv2.contourArea(contorno))
            if area_pixeles < MIN_AREA_PIXELES:
                continue

            (_, _), (dim1_px, dim2_px), _ = cv2.minAreaRect(contorno)
            largo_px = float(max(dim1_px, dim2_px))
            ancho_px = float(min(dim1_px, dim2_px))
            x_rect, y_rect, w_rect, h_rect = cv2.boundingRect(contorno)

            # Cálculo de Ancho Torácico y Momentos de Hu
            ancho_torax_px = calcular_ancho_toracico_px(contorno, largo_px, ancho_px)
            momentos_hu = calcular_momentos_hu(contorno)
            usa_mascara = True

            cv2.polylines(img_anotada, [contorno], isClosed=True, color=(16, 185, 129), thickness=3)
        else:
            w_rect = int(max(x2 - x1, 1.0))
            h_rect = int(max(y2 - y1, 1.0))
            x_rect, y_rect = int(x1), int(y1)
            area_bbox = float(w_rect * h_rect)
            if area_bbox < MIN_AREA_PIXELES:
                continue

            largo_px = float(max(w_rect, h_rect))
            ancho_px = float(min(w_rect, h_rect))
            area_pixeles = area_bbox * FACTOR_OCUPACION_DORSAL
            ancho_torax_px = float(ancho_px * 0.92)
            momentos_hu = [0.0] * 7

        # 4. Conversión métrica
        largo_cm = round(largo_px / pixels_per_cm_efectivo, 2)
        ancho_cm = round(ancho_px / pixels_per_cm_efectivo, 2)
        ancho_toracico_cm = round(ancho_torax_px / pixels_per_cm_efectivo, 2)
        area_cm2 = round(area_pixeles / (pixels_per_cm_efectivo ** 2), 2)
        ratio_aspecto = round(largo_cm / max(ancho_cm, 0.01), 2)

        # Vector listo para XGBoost
        vector_xgboost = [area_cm2, largo_cm, ancho_cm, ancho_toracico_cm, ratio_aspecto] + momentos_hu

        # 5. Inferencia de Peso: XGBoost solo con máscara real (sin máscara Hu=[0]*7 queda
        #    fuera de distribución) y dentro de rango fisiológico; si no, Huxley.
        est = estimar_peso_hibrido(xgb_model if usa_mascara else None, vector_xgboost, area_cm2)
        peso_estimado_kg = est["peso_estimado_kg"]
        algoritmo_peso = est["algoritmo_peso"]

        bbox_obj = BoundingBoxSchema(
            x1=round(x1, 1),
            y1=round(y1, 1),
            x2=round(x2, 1),
            y2=round(y2, 1),
            ancho_px=w_rect,
            alto_px=h_rect,
            resolucion=f"{ancho_orig}x{alto_orig}",
            pixels_per_cm_aplicado=round(pixels_per_cm_efectivo, 3)
        )

        detecciones.append(
            DeteccionIndividualSchema(
                confianza=round(conf, 4),
                peso_estimado_kg=peso_estimado_kg,
                area_pixeles=round(area_pixeles, 1),
                area_cm2=area_cm2,
                largo_cm=largo_cm,
                ancho_cm=ancho_cm,
                ancho_toracico_cm=ancho_toracico_cm,
                ratio_aspecto=ratio_aspecto,
                momentos_hu=momentos_hu,
                vector_caracteristicas_xgboost=vector_xgboost,
                algoritmo_peso=algoritmo_peso,
                peso_huxley_referencia_kg=est["peso_huxley_referencia_kg"],
                bbox=bbox_obj,
                bounding_box={"x": x_rect, "y": y_rect, "ancho": w_rect, "alto": h_rect}
            )
        )

        # Anotación visual
        cv2.rectangle(img_anotada, (int(x1), int(y1)), (int(x2), int(y2)), (16, 185, 129), 3)
        etiqueta = f"Porcino: {conf*100:.1f}% | {peso_estimado_kg} kg ({algoritmo_peso})"
        cv2.putText(
            img_anotada,
            etiqueta,
            (int(x1), max(int(y1) - 10, 24)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (16, 185, 129),
            2
        )

    if not detecciones:
        if descartados_borde > 0:
            raise ValueError("El porcino toca el borde del encuadre cenital. Capture cuando esté centrado.")
        raise ValueError("No se detectó ningún ejemplar porcino válido.")

    detecciones.sort(key=lambda d: d.confianza, reverse=True)
    principal = detecciones[0]

    _, buffer_jpg = cv2.imencode(".jpg", img_anotada, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    imagen_base64 = f"data:image/jpeg;base64,{base64.b64encode(buffer_jpg).decode('utf-8')}"

    return {
        "fecha_registro": datetime.now(timezone.utc),
        "total_detectados": len(detecciones),
        "metodo_calibracion": metodo_calibracion,
        "algoritmo_peso": principal.algoritmo_peso,
        "pixels_per_cm_utilizado": round(pixels_per_cm_efectivo, 3),
        "peso_estimado_kg": principal.peso_estimado_kg,
        "confianza": principal.confianza,
        "area_cm2": principal.area_cm2,
        "largo_cm": principal.largo_cm,
        "ancho_cm": principal.ancho_cm,
        "ancho_toracico_cm": principal.ancho_toracico_cm,
        "bbox": principal.bbox.model_dump(),
        "imagen_anotada_base64": imagen_base64,
        "detecciones": detecciones,
        "concepto_veterinario": None
    }


# ============================================================================
# 7. EVALUACIÓN CLÍNICA MULTIMODAL CON GEMINI PRO / FLASH
# ============================================================================
async def evaluar_concepto_veterinario_gemini_async(
    imagen_base64: str,
    peso_kg: float,
    area_cm2: float,
    largo_cm: float,
    ancho_toracico_cm: float,
    api_key_override: Optional[str] = None
) -> Optional[ConceptoVeterinarioSchema]:
    """
    Envía la imagen anotada a la API multimodal de Gemini para emitir un diagnóstico
    veterinario preliminar sobre condición corporal (BCS), bienestar y lesiones.
    """
    api_key = api_key_override or os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("[PorciTech Gemini] No se proporcionó GEMINI_API_KEY. Omitiendo evaluación clínica.")
        return None

    pure_b64 = imagen_base64
    if "," in pure_b64:
        pure_b64 = pure_b64.split(",", 1)[1]

    prompt = (
        "Actúa como un médico veterinario zootecnista especialista en producción porcina y bienestar animal. "
        "Analiza la siguiente imagen cenital del cerdo evaluado. "
        f"Métricas estimadas por visión artificial: Peso: {peso_kg} kg, Área dorsal: {area_cm2} cm², "
        f"Longitud: {largo_cm} cm, Ancho torácico: {ancho_toracico_cm} cm.\n\n"
        "Debes emitir un concepto veterinario preliminar respondiendo OBLIGATORIAMENTE en formato JSON puro con estas claves:\n"
        "{\n"
        '  "condicion_corporal_bcs": <int del 1 al 5>,\n'
        '  "clasificacion_bcs": "<Emaciado|Delgado|Ideal|Sobrepeso|Obeso>",\n'
        '  "alerta_canibalismo_lesiones": <true o false>,\n'
        '  "descripcion_lesiones": "<detalles de mordeduras de cola, orejas, eritemas o null>",\n'
        '  "evaluacion_clinica_general": "<resumen de conformación, lomo y desarrollo muscular>",\n'
        '  "recomendaciones_manejo": "<recomendación zootécnica nutricional o ambiental>"\n'
        "}"
    )

    # S10/M-19: la clave va en la cabecera `x-goog-api-key`, nunca en la URL (que acaba en
    # logs de proxies, historiales y trazas de excepciones de httpx).
    url = GEMINI_ENDPOINT
    cabeceras = {"x-goog-api-key": api_key, "Content-Type": "application/json"}
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {
                        "inline_data": {
                            "mime_type": "image/jpeg",
                            "data": pure_b64
                        }
                    }
                ]
            }
        ],
        "generationConfig": {
            "response_mime_type": "application/json"
        }
    }

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(url, json=payload, headers=cabeceras)
            if resp.status_code == 200:
                data = resp.json()
                texto_json = data["candidates"][0]["content"]["parts"][0]["text"]
                parsed = json.loads(texto_json)
                return ConceptoVeterinarioSchema(**parsed)
            else:
                print(f"[PorciTech Gemini] Error {resp.status_code} al consultar Gemini: {resp.text[:500]}")
                return None
    except Exception as e:
        print(f"[PorciTech Gemini] Excepción al invocar Gemini: {type(e).__name__}")
        return None


# ============================================================================
# 7. ENDPOINTS DE CALIBRACIÓN ARUCO
# ============================================================================
@app.post("/calibrar", response_model=CalibracionRespuesta)
async def calibrar_con_foto(
    file: UploadFile = File(...),
    tamano_marcador_cm: float = Form(DEFAULT_MARKER_SIZE_CM),
    diccionario_id: Optional[int] = Form(None)
):
    """
    Recibe una fotografía del corral VACÍO con el marcador ArUco colocado en el suelo.
    Calcula la escala métrica exacta, la guarda en 'calibracion_camara.json'
    y permite retirar el marcador físico.
    """
    contents = await file.read(MAX_IMAGE_UPLOAD_BYTES + 1)
    if not contents:
        raise HTTPException(status_code=400, detail="El archivo enviado está vacío.")

    frame = await asyncio.to_thread(decodificar_imagen_ram_sync, contents)
    resultado = detectar_marcador_aruco(frame, tamano_marcador_cm, diccionario_id)

    if resultado is None:
        raise HTTPException(
            status_code=422,
            detail="No se encontró ningún marcador ArUco en la fotografía. "
                   "Asegúrese de buena iluminación y de que el marcador esté plano en el suelo."
        )

    alto, ancho = frame.shape[:2]
    resolucion_str = f"{ancho}x{alto}"

    # Guardar en disco permanentemente
    guardar_calibracion_persistente(
        pixels_per_cm_1280=resultado["pixels_per_cm_base1280"],
        tamano_marcador_cm=tamano_marcador_cm,
        marcador_id=resultado["marcador_id"],
        resolucion=resolucion_str
    )

    _, buffer_jpg = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    img_b64 = f"data:image/jpeg;base64,{base64.b64encode(buffer_jpg).decode('utf-8')}"

    return {
        "status": "ok",
        "mensaje": f"Calibración exitosa. Escala guardada: {resultado['pixels_per_cm_base1280']:.3f} px/cm (base 1280). Puede retirar el marcador del corral.",
        "pixels_per_cm_base1280": round(resultado["pixels_per_cm_base1280"], 3),
        "tamano_marcador_cm": tamano_marcador_cm,
        "marcador_id": resultado["marcador_id"],
        "fecha_calibracion": datetime.now(timezone.utc).isoformat(),
        "resolucion_captura": resolucion_str,
        "imagen_anotada_base64": img_b64
    }


@app.post("/calibrar-rtsp", response_model=CalibracionRespuesta)
async def calibrar_desde_rtsp(payload: CalibrarRTSPRequest):
    """
    Captura un fotograma en vivo desde la cámara RTSP apuntando al marcador en el corral
    y persiste la calibración métrica.
    """
    rtsp_url = rtsp_url_configurada()
    if not rtsp_url:
        raise HTTPException(
            status_code=503,
            detail="Defina VISION_RTSP_URL (o V380_RTSP_URL) en el entorno del servidor de laboratorio."
        )
    try:
        frame = await asyncio.to_thread(capturar_frame_v380_rtsp_sync, rtsp_url)
    except ConnectionError as e:
        raise HTTPException(status_code=502, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=504, detail=str(e))

    resultado = detectar_marcador_aruco(frame, payload.tamano_marcador_cm, payload.diccionario_aruco)
    if resultado is None:
        raise HTTPException(
            status_code=422,
            detail="No se detectó ningún marcador ArUco en el stream de la cámara RTSP."
        )

    alto, ancho = frame.shape[:2]
    resolucion_str = f"{ancho}x{alto}"

    guardar_calibracion_persistente(
        pixels_per_cm_1280=resultado["pixels_per_cm_base1280"],
        tamano_marcador_cm=payload.tamano_marcador_cm,
        marcador_id=resultado["marcador_id"],
        resolucion=resolucion_str
    )

    _, buffer_jpg = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    img_b64 = f"data:image/jpeg;base64,{base64.b64encode(buffer_jpg).decode('utf-8')}"

    return {
        "status": "ok",
        "mensaje": f"Calibración RTSP completada. Escala guardada: {resultado['pixels_per_cm_base1280']:.3f} px/cm.",
        "pixels_per_cm_base1280": round(resultado["pixels_per_cm_base1280"], 3),
        "tamano_marcador_cm": payload.tamano_marcador_cm,
        "marcador_id": resultado["marcador_id"],
        "fecha_calibracion": datetime.now(timezone.utc).isoformat(),
        "resolucion_captura": resolucion_str,
        "imagen_anotada_base64": img_b64
    }


@app.get("/calibracion-actual")
async def obtener_calibracion_actual():
    """Devuelve el estado de la calibración métrica persistida actualmente en disco."""
    calib = cargar_calibracion_persistente()
    if calib:
        return {"status": "calibrado", "datos": calib}
    return {
        "status": "sin_calibrar",
        "mensaje": "No hay archivo de calibración previo. Utilizando valor de fábrica (15.2 px/cm).",
        "pixels_per_cm_defecto": DEFAULT_PIXELS_PER_CM_AT_1280
    }


# ============================================================================
# 8. ENDPOINTS DE PESAJE EN PRODUCCIÓN (SIN MARCADOR REQUERIDO)
# ============================================================================
@app.get("/health")
async def health_check(request: Request):
    modelo_listo = getattr(request.app.state, "model", None) is not None
    calib = cargar_calibracion_persistente()
    return {
        "status": "ok" if modelo_listo else "degraded",
        "service": "vision-artificial",
        "model_loaded": modelo_listo,
        "xgboost_loaded": getattr(request.app.state, "xgb_model", None) is not None,
        "camara_calibrada": calib is not None,
        "calibracion": calib
    }


@app.post("/estimar-peso", response_model=InferenciaVisionResponse)
async def estimar_peso(
    request: Request,
    file: UploadFile = File(...),
    pixels_per_cm: Optional[float] = Form(None),
    conf_threshold: float = Form(0.45),
    validar_bordes: bool = Form(False),
    tamano_marcador_cm: Optional[float] = Form(None, description="Lado real del marcador si aparece en la foto"),
    evaluar_veterinaria: bool = Form(False, description="Activa el diagnóstico clínico multimodal con Gemini"),
    gemini_api_key: Optional[str] = Form(None, description="API Key opcional de Google Gemini")
):
    """
    Recibe la imagen del cerdo (SIN necesidad de marcador en el piso),
    utiliza la calibración previamente guardada en 'calibracion_camara.json'
    y calcula el peso y morfometría completa.
    Opcionalmente invoca a Gemini Multimodal para evaluación de salud animal.
    """
    contents = await file.read(MAX_IMAGE_UPLOAD_BYTES + 1)
    if not contents:
        raise HTTPException(status_code=400, detail="El archivo enviado está vacío.")
    if len(contents) > MAX_IMAGE_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="La imagen supera los 15 MB permitidos.")

    yolo_lock: Optional[asyncio.Lock] = getattr(request.app.state, "yolo_lock", None)
    xgb_model = getattr(request.app.state, "xgb_model", None)

    try:
        frame = await asyncio.to_thread(decodificar_imagen_ram_sync, contents)
        if yolo_lock is not None:
            async with yolo_lock:
                resultado = await asyncio.to_thread(
                    procesar_frame_morfometria_sync,
                    model=request.app.state.model,
                    xgb_model=xgb_model,
                    frame=frame,
                    pixels_per_cm_override=pixels_per_cm,
                    conf_threshold=conf_threshold,
                    validar_bordes=validar_bordes,
                    tamano_marcador_cm=tamano_marcador_cm
                )
        else:
            resultado = await asyncio.to_thread(
                procesar_frame_morfometria_sync,
                model=request.app.state.model,
                xgb_model=xgb_model,
                frame=frame,
                pixels_per_cm_override=pixels_per_cm,
                conf_threshold=conf_threshold,
                validar_bordes=validar_bordes,
                tamano_marcador_cm=tamano_marcador_cm
            )

        if evaluar_veterinaria:
            concepto = await evaluar_concepto_veterinario_gemini_async(
                imagen_base64=resultado["imagen_anotada_base64"],
                peso_kg=resultado["peso_estimado_kg"],
                area_cm2=resultado["area_cm2"],
                largo_cm=resultado["largo_cm"],
                ancho_toracico_cm=resultado["ancho_toracico_cm"],
                api_key_override=gemini_api_key
            )
            resultado["concepto_veterinario"] = concepto

        return resultado
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.post("/estimar-peso-rtsp", response_model=InferenciaVisionResponse)
async def estimar_peso_desde_camara_rtsp(
    payload: CapturaRTSPRequest,
    request: Request
):
    """
    Se conecta al stream RTSP de la cámara, captura el fotograma en vivo del cerdo,
    calcula el peso aplicando la calibración guardada y opcionalmente evalúa con Gemini.
    """
    rtsp_url = rtsp_url_configurada()
    if not rtsp_url:
        raise HTTPException(
            status_code=503,
            detail="Defina VISION_RTSP_URL (o V380_RTSP_URL) en el entorno del servidor de laboratorio."
        )

    try:
        frame = await asyncio.to_thread(capturar_frame_v380_rtsp_sync, rtsp_url)
    except ConnectionError as e:
        raise HTTPException(status_code=502, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=504, detail=str(e))

    yolo_lock: Optional[asyncio.Lock] = getattr(request.app.state, "yolo_lock", None)
    xgb_model = getattr(request.app.state, "xgb_model", None)

    try:
        if yolo_lock is not None:
            async with yolo_lock:
                resultado = await asyncio.to_thread(
                    procesar_frame_morfometria_sync,
                    model=request.app.state.model,
                    xgb_model=xgb_model,
                    frame=frame,
                    pixels_per_cm_override=payload.pixels_per_cm,
                    conf_threshold=payload.conf_threshold,
                    validar_bordes=payload.validar_bordes,
                    tamano_marcador_cm=payload.tamano_marcador_cm
                )
        else:
            resultado = await asyncio.to_thread(
                procesar_frame_morfometria_sync,
                model=request.app.state.model,
                xgb_model=xgb_model,
                frame=frame,
                pixels_per_cm_override=payload.pixels_per_cm,
                conf_threshold=payload.conf_threshold,
                validar_bordes=payload.validar_bordes,
                tamano_marcador_cm=payload.tamano_marcador_cm
            )

        if payload.evaluar_veterinaria:
            concepto = await evaluar_concepto_veterinario_gemini_async(
                imagen_base64=resultado["imagen_anotada_base64"],
                peso_kg=resultado["peso_estimado_kg"],
                area_cm2=resultado["area_cm2"],
                largo_cm=resultado["largo_cm"],
                ancho_toracico_cm=resultado["ancho_toracico_cm"],
                api_key_override=payload.gemini_api_key
            )
            resultado["concepto_veterinario"] = concepto

        return resultado
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
