import os
import logging
from typing import List

from fastapi import FastAPI, APIRouter, status
from fastapi.middleware.cors import CORSMiddleware

from .schemas import (
	RootResponse,
	HealthResponse,
	GenerateRequest,
	GenerateResponse,
)


logger = logging.getLogger("ai_story_generator")
logging.basicConfig(level=logging.INFO)


def get_allowed_origins() -> List[str]:
	raw = os.getenv("ALLOWED_ORIGINS", "http://localhost:3000")
	return [o.strip() for o in raw.split(",") if o.strip()]


router = APIRouter()


@router.get("/", response_model=RootResponse, status_code=status.HTTP_200_OK)
async def root() -> RootResponse:
	"""Root endpoint to indicate the API is running."""
	return RootResponse(message="AI Story Generator API Running")


@router.get("/health", response_model=HealthResponse, status_code=status.HTTP_200_OK)
async def health() -> HealthResponse:
	"""Simple health check endpoint."""
	return HealthResponse(status="ok")


@router.post(
	"/generate",
	response_model=GenerateResponse,
	status_code=status.HTTP_201_CREATED,
)
async def generate(payload: GenerateRequest) -> GenerateResponse:
	"""Accept a script payload and acknowledge receipt.

	Note: AI generation is not implemented yet.
	"""
	script_length = len(payload.script) if payload.script is not None else 0
	logger.info("Received script of length %d", script_length)
	return GenerateResponse(status="received", script_length=script_length)


def create_app() -> FastAPI:
	"""Application factory for production-ready instantiation."""
	app = FastAPI(title="AI Story Generator API")

	# Configure CORS
	origins = get_allowed_origins()
	app.add_middleware(
		CORSMiddleware,
		allow_origins=origins,
		allow_credentials=True,
		allow_methods=["*"],
		allow_headers=["*"],
	)

	app.include_router(router)

	return app


app = create_app()

