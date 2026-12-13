"""FastAPI app — run from the ``backend/`` directory::

    uvicorn app.main:app --reload

 lifespan: the LightGBM booster + fallback event cache are loaded ONCE at
 startup (Phase 4 "inference service loads LightGBM once"), then every
 request is read-only against SQLite.
"""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app import config
from app.routers.api import router
from app.services.inference import inference


@asynccontextmanager
async def lifespan(app: FastAPI):
    inference.load()  # booster + feature_order + dedup mode + event cache
    yield


app = FastAPI(
    title="Elephant Risk API",
    version="1.0.0",
    description=(
        "Cell-level RELATIVE human-elephant conflict risk for the "
        "Kaziranga-influenced landscape. Scores are relative ranking "
        "values for field verification — NOT calibrated attack "
        "probabilities, NOT real-time alarms, NOT elephant locations."
    ),
    lifespan=lifespan,
)

# §5: allow the Next.js dev server only
app.add_middleware(
    CORSMiddleware,
    allow_origins=[config.FRONTEND_ORIGIN],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)
