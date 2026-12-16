from fastapi import FastAPI

from app.api.routes.research import router as research_router


app = FastAPI(
    title="AI Researcher Agent API",
    description="Research automation API powered by LangGraph.",
    version="1.0.0",
)


app.include_router(research_router)


@app.get("/health")
def health_check():
    """Check API availability."""

    return {
        "status": "healthy",
        "service": "AI Researcher Agent API",
    }
