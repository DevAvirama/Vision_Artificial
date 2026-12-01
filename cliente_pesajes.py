"""PORCITECH_API_URL incluye /api/v1. PORCITECH_API_TOKEN es un bearer token."""
import os

import httpx


def cliente_pesajes(transport=None):
    base = os.environ["PORCITECH_API_URL"].rstrip("/")
    token = os.environ["PORCITECH_API_TOKEN"]
    return httpx.Client(base_url=base + "/pesajes/", headers={"Authorization": f"Bearer {token}"},
                        timeout=45, transport=transport)
