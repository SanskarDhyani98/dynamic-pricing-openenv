"""Run the HTTP server: python -m dynamic_pricing_openenv"""

from __future__ import annotations

import os

import uvicorn

if __name__ == "__main__":
    host = os.environ.get("OPENENV_HOST", "0.0.0.0")
    port = int(os.environ.get("OPENENV_PORT", "8000"))
    uvicorn.run(
        "dynamic_pricing_openenv.app:app",
        host=host,
        port=port,
        reload=False,
    )
