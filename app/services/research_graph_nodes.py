
from app.schemas.research_graph_state import ResearchGraphState
from app.services.research_planner import generate_research_plan
from app.services.research_search import search_and_rank_research_plan
from app.services.document_chunker import chunk_research_source
from app.services.vector_store import add_chunks_to_vector_store
from app.services.research_pipeline import retrieve_and_rerank_chunks
from app.services.research_synthesizer import synthesize_research
from app.schemas.research_result import ResearchResult
from app.services.evidence_mapper import map_evidence_to_sources
from app.services.citation_generator import generate_apa_citation
from app.services.citation_verifier import verify_citation



def planning_node(
    state: ResearchGraphState,
) -> dict:
    """Generate a research plan from the supplied research topic."""

    research_topic = state.get("research_topic")

    if not research_topic or not research_topic.strip():
        raise ValueError("Research topic cannot be empty.")

    research_plan = generate_research_plan(
        research_topic=research_topic
    )

    return {
        "research_plan": research_plan,
    }


def discovery_node(
    state: ResearchGraphState,
) -> dict:
    """Discover, evaluate, and rank research sources."""

    research_plan = state.get("research_plan")

    if research_plan is None:
        raise ValueError("Research plan is required.")

    ranked_sources = search_and_rank_research_plan(
        plan=research_plan
    )

    return {
        "ranked_sources": ranked_sources,
    }


def storage_node(
    state: ResearchGraphState,
) -> dict:
    """Chunk ranked research sources and store them in ChromaDB."""

    ranked_sources = state.get("ranked_sources")

    if ranked_sources is None:
        raise ValueError("Ranked sources are required.")

    all_chunks = []

    for ranked_source in ranked_sources:
        chunks = chunk_research_source(
            ranked_source.research_source
        )
        all_chunks.extend(chunks)

    if all_chunks:
        add_chunks_to_vector_store(all_chunks)

    return {}

def retrieval_node(
    state: ResearchGraphState,
) -> dict:
    """Retrieve and rerank relevant research chunks."""

    research_topic = state.get("research_topic")

    if not research_topic or not research_topic.strip():
        raise ValueError("Research topic cannot be empty.")

    retrieved_chunks = retrieve_and_rerank_chunks(
        query=research_topic
    )

    return {
        "retrieved_chunks": retrieved_chunks,
    }

def synthesis_node(
    state: ResearchGraphState,
) -> dict:
    """Generate an evidence-based research synthesis."""

    research_topic = state.get("research_topic")

    if not research_topic or not research_topic.strip():
        raise ValueError("Research topic cannot be empty.")

    retrieved_chunks = state.get("retrieved_chunks", [])

    research_synthesis = synthesize_research(
        query=research_topic,
        retrieved_chunks=retrieved_chunks,
    )

    return {
        "research_synthesis": research_synthesis,
    }

def citation_node(
    state: ResearchGraphState,
) -> dict:
    """Generate APA 7 citations and verify citation metadata."""

    research_synthesis = state.get("research_synthesis")

    if research_synthesis is None:
        raise ValueError("Research synthesis is required.")

    retrieved_chunks = state.get("retrieved_chunks", [])

    evidence_mappings = map_evidence_to_sources(
        retrieved_chunks
    )

    enriched_mappings = []

    for mapping in evidence_mappings:
        apa_citation = generate_apa_citation(
            mapping.citation
        )

        citation_verification = verify_citation(
            mapping.citation
        )

        enriched_mapping = mapping.model_copy(
            update={
                "apa_citation": apa_citation,
                "citation_verification": citation_verification,
            }
        )

        enriched_mappings.append(enriched_mapping)

    research_result = ResearchResult(
        synthesis=research_synthesis,
        evidence_mappings=enriched_mappings,
    )

    return {
        "research_result": research_result,
    }
