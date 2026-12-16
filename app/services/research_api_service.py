from app.database.connection import SessionLocal
from app.database.models import ResearchRun
from app.services.research_graph import build_research_graph


def create_research_run(topic: str) -> ResearchRun:
    """Execute the research graph and persist its final result."""

    if not topic or not topic.strip():
        raise ValueError("Research topic cannot be empty.")

    graph = build_research_graph()

    final_state = graph.invoke(
        {
            "research_topic": topic.strip(),
        }
    )

    research_result = final_state.get("research_result")

    if research_result is None:
        raise ValueError("Research graph did not produce a final result.")

    result_data = research_result.model_dump(
        mode="json",
    )

    with SessionLocal() as session:
        research_run = ResearchRun(
            topic=topic.strip(),
            result=result_data,
        )

        session.add(research_run)
        session.commit()
        session.refresh(research_run)

        return research_run
