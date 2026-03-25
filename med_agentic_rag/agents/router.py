"""LangGraph ReAct agent orchestration.

Why LangGraph over plain LangChain agents?
- LangGraph models the agent as an explicit state machine (nodes + edges).
- You can inspect, interrupt, and replay any step — critical for debugging
  medical queries where you need to audit tool calls.
- create_react_agent implements the ReAct pattern:
    Think → Act (call tool) → Observe (tool result) → Think → ...
  until the agent decides it has enough information to answer.
"""

from langchain_core.messages import HumanMessage
from langgraph.prebuilt import create_react_agent

from med_agentic_rag.agents.tools import llm, pdf_tool, sql_tools
from med_agentic_rag.logging_config import get_logger

logger = get_logger(__name__)

# Combine all tools the agent can choose from
tools = [pdf_tool] + sql_tools

logger.info("Initializing LangGraph ReAct agent with %d tools...", len(tools))
agent_executor = create_react_agent(llm, tools)
logger.info("Agent ready.")


def ask_agent(question: str) -> str:
    """Run a question through the agent and return the final answer.

    This is a convenience function for CLI use and testing.
    The FastAPI endpoint calls agent_executor.invoke() directly.

    Args:
        question: Natural language question (English or Arabic).

    Returns:
        The agent's final synthesized answer as a string.
    """
    logger.info("Processing question: %.80s", question)
    response = agent_executor.invoke({"messages": [HumanMessage(content=question)]})
    answer: str = response["messages"][-1].content
    logger.info("Answer produced (%d chars)", len(answer))
    return answer


if __name__ == "__main__":
    sample = (
        "How many patients are registered in the hospital? "
        "Also, what EEG feature extraction techniques does the research describe?"
    )
    print(ask_agent(sample))
