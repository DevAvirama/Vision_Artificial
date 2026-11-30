# Re-exporta la aplicación FastAPI desde visionArtificial.py
# SOLO LABORATORIO (S10): escucha en 127.0.0.1 salvo que VISION_LAB_HOST indique otra
# interfaz a propósito; no hay autenticación, no lo exponga ni lo despliegue.
import os

from visionArtificial import app

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host=os.getenv("VISION_LAB_HOST", "127.0.0.1"), port=8001, reload=True)
