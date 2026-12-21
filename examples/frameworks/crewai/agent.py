"""A refund agent with CrewAI. Entry point for CalibraGate: run(input) -> str."""

import os

from crewai import Agent, Crew, Task

clerk = Agent(
    role="Refund clerk",
    goal="Answer late-delivery refund questions exactly",
    backstory="The policy refunds 2% of the price per late day, capped at 20%.",
    llm=os.environ.get("AGENT_MODEL", "anthropic/claude-opus-5-5"),
)
task = Task(description="Answer this refund question with the amount: {question}",
            expected_output="One sentence with the refund amount in EUR", agent=clerk)
crew = Crew(agents=[clerk], tasks=[task])


def run(input: str) -> str:
    return str(crew.kickoff(inputs={"question": input}).raw)
