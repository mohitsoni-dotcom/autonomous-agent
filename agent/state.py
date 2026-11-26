"""
Agent state definition using TypedDict for LangGraph.
Tracks everything the agent knows and has done throughout its lifecycle.
"""

from typing import Any, Optional
from typing_extensions import TypedDict, Annotated
import operator


class AgentState(TypedDict):
    """
    The complete state of the autonomous agent at any point in time.
    LangGraph uses this to pass data between nodes in the graph.
    """

    # --- Input ---
    goal: str                           # The original high-level goal
    user_context: Optional[str]         # Additional context provided by user

    # --- Planning ---
    plan: list[str]                     # Ordered list of sub-tasks
    current_step: int                   # Index into the plan
    reasoning: str                      # Latest reasoning from the planner

    # --- Execution ---
    messages: Annotated[list[dict], operator.add]   # Full conversation history
    tool_calls: Annotated[list[dict], operator.add] # Log of all tool calls
    observations: Annotated[list[str], operator.add] # Tool results / observations

    # --- Memory ---
    scratchpad: str                     # Short-term working memory
    retrieved_memories: list[str]       # Relevant long-term memories

    # --- Output ---
    final_answer: Optional[str]         # The agent's final response
    artifacts: list[dict]               # Files, code, data produced

    # --- Control Flow ---
    iteration: int                      # Safety counter for max iterations
    status: str                         # "running" | "complete" | "error" | "needs_input"
    error: Optional[str]                # Last error message if any
