
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser

from app.llm import get_llm
from app.schemas.research import ResearchPlan


# Initialize the structured output parser
parser = PydanticOutputParser(
    pydantic_object=ResearchPlan
)


# Create research planning prompt
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
            You are a professional AI research planning assistant.

            Your job is to analyze research topics and create
            detailed, academically useful research plans.

                        Follow these rules:

            1. Understand the research topic carefully.
            2. Generate clear and relevant objectives.
            3. Generate meaningful research questions.
            4. Define the research scope.
            5. Recommend a suitable research methodology.
            6. Identify potential research challenges.
            7. Generate relevant research keywords.

            8. Select exactly one research type:
               - qualitative
               - quantitative
               - mixed_methods

            9. Select the research type according to the proposed methodology.

            10. Do not invent a country, geographical region, population,
                institution, or time period that the user has not specified.

            11. If research boundaries are not specified, propose a
                general scope and clearly identify it as a recommendation.

            12. Ensure that research objectives, questions, methodology,
                and research type are logically consistent.
                
            Do not invent research findings or statistics.

            Return output strictly according to the
            requested structured format.


            {format_instructions}
            """,
        ),
        (
            "human",
            """
            Create a professional research plan for this topic:

            {research_topic}
            """,
        ),
    ]
)


def generate_research_plan(research_topic: str) -> ResearchPlan:
    """
    Generate a validated research plan using the LLM.
    """

    if not research_topic or not research_topic.strip():
        raise ValueError("Research topic cannot be empty.")

    llm = get_llm()

    chain = prompt | llm | parser

    research_plan = chain.invoke(
        {
            "research_topic": research_topic.strip(),
            "format_instructions": parser.get_format_instructions(),
        }
    )

    return research_plan
