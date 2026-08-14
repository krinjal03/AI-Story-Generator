from pydantic import BaseModel, Field


class RootResponse(BaseModel):
    message: str = Field(..., example="AI Story Generator API Running")


class HealthResponse(BaseModel):
    status: str = Field(..., example="ok")


class GenerateRequest(BaseModel):
    script: str = Field(..., description="The script text to generate a story from")


class GenerateResponse(BaseModel):
    status: str = Field(..., example="received")
    script_length: int = Field(..., description="Length of the submitted script")
