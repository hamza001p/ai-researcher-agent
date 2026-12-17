
from datetime import datetime, timezone
from uuid import uuid4
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app.api.main import app
from app.database.models import ResearchRun


client = TestClient(app)


def create_mock_research_run():
    """Create a valid research run for API tests."""

    return ResearchRun(
        id=uuid4(),
        topic="AI in Healthcare",
        result={
            "synthesis": {
                "main_answer": "Insufficient evidence was retrieved.",
                "key_findings": [],
                "evidence_conflicts": [],
                "limitations": ["Insufficient evidence."],
                "unanswered_questions": ["AI in Healthcare"],
                "overall_confidence": "low",
                "insufficient_evidence": True,
            },
            "evidence_mappings": [],
        },
        created_at=datetime.now(timezone.utc),
    )


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


@patch("app.api.routes.research.create_research_run")
def test_start_research_success(mock_create):
    research_run = create_mock_research_run()
    mock_create.return_value = research_run

    response = client.post(
        "/research",
        json={"topic": "AI in Healthcare"},
    )

    assert response.status_code == 201
    assert response.json()["topic"] == "AI in Healthcare"
    assert response.json()["id"] == str(research_run.id)


@patch("app.api.routes.research.create_research_run")
def test_start_research_value_error(mock_create):
    mock_create.side_effect = ValueError("Internal graph failure")

    response = client.post(
        "/research",
        json={"topic": "AI in Healthcare"},
    )

    assert response.status_code == 500
    assert response.json()["detail"] == "Research execution failed."


@patch("app.api.routes.research.create_research_run")
def test_start_research_unexpected_error(mock_create):
    mock_create.side_effect = RuntimeError("Unexpected failure")

    response = client.post(
        "/research",
        json={"topic": "AI in Healthcare"},
    )

    assert response.status_code == 500
    assert response.json()["detail"] == "Research execution failed."


@patch("app.api.routes.research.SessionLocal")
def test_get_research_success(mock_session_local):
    research_run = create_mock_research_run()

    mock_session = MagicMock()
    mock_session.scalar.return_value = research_run
    mock_session_local.return_value.__enter__.return_value = mock_session

    response = client.get(f"/research/{research_run.id}")

    assert response.status_code == 200
    assert response.json()["id"] == str(research_run.id)
    assert response.json()["topic"] == "AI in Healthcare"


@patch("app.api.routes.research.SessionLocal")
def test_get_research_not_found(mock_session_local):
    mock_session = MagicMock()
    mock_session.scalar.return_value = None
    mock_session_local.return_value.__enter__.return_value = mock_session

    response = client.get(f"/research/{uuid4()}")

    assert response.status_code == 404
    assert response.json()["detail"] == "Research run not found."

def test_start_research_rejects_empty_topic():
    response = client.post(
        "/research",
        json={"topic": ""},
    )

    assert response.status_code == 422


def test_start_research_rejects_whitespace_topic():
    response = client.post(
        "/research",
        json={"topic": "   "},
    )

    assert response.status_code == 422
@patch("app.api.routes.research.SessionLocal")
def test_get_research_database_error(mock_session_local):
    mock_session = MagicMock()
    mock_session.scalar.side_effect = RuntimeError("Database unavailable")

    mock_session_local.return_value.__enter__.return_value = mock_session

    response = client.get(f"/research/{uuid4()}")

    assert response.status_code == 500
    assert response.json()["detail"] == "Research retrieval failed."


@patch("app.services.research_api_service.SessionLocal")
@patch("app.services.research_api_service.build_research_graph")
def test_start_research_end_to_end(
    mock_build_graph,
    mock_session_local,
):
    """Test API, research service, graph execution and persistence together."""

    # Mock the graph's final research result.
    research_result = MagicMock()
    research_result.model_dump.return_value = create_mock_research_run().result

    mock_graph = MagicMock()
    mock_graph.invoke.return_value = {
        "research_result": research_result,
    }
    mock_build_graph.return_value = mock_graph

    # Mock the database session.
    mock_session = MagicMock()
    mock_session_local.return_value.__enter__.return_value = mock_session

    research_id = uuid4()

    def refresh_research_run(research_run):
        research_run.id = research_id
        research_run.created_at = datetime.now(timezone.utc)

    mock_session.refresh.side_effect = refresh_research_run

    # Execute the actual API endpoint.
    response = client.post(
        "/research",
        json={"topic": "AI in Healthcare"},
    )

    # Verify the API response.
    assert response.status_code == 201
    assert response.json()["id"] == str(research_id)
    assert response.json()["topic"] == "AI in Healthcare"
    assert response.json()["result"]["synthesis"]["overall_confidence"] == "low"

    # Verify graph execution.
    mock_build_graph.assert_called_once()
    mock_graph.invoke.assert_called_once_with(
        {"research_topic": "AI in Healthcare"}
    )

    # Verify database persistence.
    mock_session.add.assert_called_once()
    mock_session.commit.assert_called_once()
    mock_session.refresh.assert_called_once()

    saved_run = mock_session.add.call_args.args[0]
    assert saved_run.topic == "AI in Healthcare"
    assert saved_run.result == create_mock_research_run().result
