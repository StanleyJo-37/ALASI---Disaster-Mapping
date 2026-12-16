from contextlib import asynccontextmanager

from fastapi import FastAPI
from injector import Injector, Module, provider, singleton
from fastapi_injector import attach_injector

from .model.loader import load_model
from .model.types import AblationStudyType, DeviceType

class SegmentationModelService:
    def __init__(self, model_type: AblationStudyType, device: DeviceType = "cpu"):
        self.model = load_model(model_type, False, device)

    # TODO: CREATE DTOs LATER.
    def predict(self, data: dict) -> dict:
        return self.model.forward(data['images'])

class SegmentationModelModule(Module):
    @singleton
    @provider
    def provide_model_service(self, model_type: AblationStudyType, device: DeviceType = "cpu") -> SegmentationModelService:
        return SegmentationModelModule(model_type, device)

@asynccontextmanager
async def lifespan(app: FastAPI):
    injector = Injector([SegmentationModelModule()])
    attach_injector(app, injector)
    
    injector.get(SegmentationModelService)
    yield
