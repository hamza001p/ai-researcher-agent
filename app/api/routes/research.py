import logging
from uuid import UUID

from fastapi import APIRouter, HTTPException
from sqlalchemy import select

from app.database.connection import SessionLocal
from app.database.models import ResearchRun
from app.schemas.research_api import ResearchRequest, ResearchResponse
from app.services.research_api_service import create_research_run


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/research",
    tags=["Research"],
)



@router.post(
    "",
    response_model=ResearchResponse,
    status_code=201,
)
def start_research(request: ResearchRequest):
    """Execute research and save the final result."""

    try:
        return create_research_run(request.topic)

    except Exception:
        logger.exception("Research execution failed.")
        raise HTTPException(
            status_code=500,
            detail="Research execution failed.",
        )



@router.get(
    "/{research_id}",
    response_model=ResearchResponse,
)
def get_research(research_id: UUID):
    """Retrieve a saved research result."""

    try:
        with SessionLocal() as session:
            statement = select(ResearchRun).where(
                ResearchRun.id == research_id
            )

            research_run = session.scalar(statement)

            if research_run is None:
                raise HTTPException(
                    status_code=404,
                    detail="Research run not found.",
                )

            return research_run

    except HTTPException:
        raise

    except Exception:
        logger.exception("Research retrieval failed.")
        raise HTTPException(
            status_code=500,
            detail="Research retrieval failed.",
        )
