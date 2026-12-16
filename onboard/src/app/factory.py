import logging

from fastapi import FastAPI, APIRouter

from .lifespan import lifespan
from .apis.repositories import api_router as repository_router

logger = logging.getLogger()

def inject_router(app: FastAPI) -> None:
  api_router = APIRouter(prefix="/api")
  api_router.include_router(repository_router)
  app.include_router(api_router)

def create_app() -> FastAPI:
  app = FastAPI(
    title="Disaster Mapping System",
    name="Disaster Mapping System",
    version="1.0.0",
    debug=True,
    lifespan=lambda app: lifespan(app),
    logger=logger,
    redirect_slashes=False,
  )

  return app
