"""
Core Autonomous Agent built on LangGraph.

Architecture:
  PLAN → EXECUTE → OBSERVE → REFLECT → (loop or FINISH)

Each node is a pure function that takes AgentState and returns a partial state update.
LangGraph handles routing and state merging automatically.
"""

import json
import datetime
from typing import Literal

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode

from agent.state import AgentState
from tools import ALL_TOOLS
from memory.memory_manager import MemoryManager
from config.settings import settings


# ═══════════════════════════════════════════════════════════════════
#  LLM Factory
# ═══════════════════════════════════════════════════════════════════

def _build_llm(bind_tools: bool = False):
    """Instantiate the LLM from configured provider."""
    provider = settings.LLM_PROVIDER.lower()

    if provider == "openai":
        from langchain_openai import ChatOpenAI
        llm = ChatOpenAI(
            model=settings.OPENAI_MODEL,
            temperature=settings.AGENT_TEMPERATURE,
            openai_api_key=settings.OPENAI_API_KEY,
        )
    elif provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        llm = ChatAnthropic(
            model=settings.ANTHROPIC_MODEL,
            temperature=settings.AGENT_TEMPERATURE,
            anthropic_api_key=settings.ANTHROPIC_API_KEY,
        )
    elif provider == "groq":
        from langchain_groq import ChatGroq
        llm = ChatGroq(
            model=settings.GROQ_MODEL,
            temperature=settings.AGENT_TEMPERATURE,
            groq_api_key=settings.GROQ_API_KEY,
        )
    else:
        raise ValueError(f"Unknown LLM provider: {provider}. Choose 'openai', 'anthropic', or 'groq'.")

    if bind_tools:
        llm = llm.bind_tools(ALL_TOOLS)
    return llm


# ═══════════════════════════════════════════════════════════════════
#  System Prompt
# ═══════════════════════════════════════════════════════════════════

SYSTEM_PROMPT = """\
You are an autonomous AI agent. Your job is to independently achieve the user's goal \
using reasoning, planning, and tool use — with minimal human supervision.

## Your Capabilities
- **web_search**: Search the internet for current information
- **wikipedia_search**: Look up factual information from Wikipedia
- **python_repl**: Execute Python code for calculations, data processing, analysis
- **calculator**: Evaluate mathematical expressions precisely
- **read_file / write_file / append_file / list_files / delete_file**: Manage files in your workspace

## Reasoning Protocol
1. **Think before acting**: Reason step-by-step about what the goal requires.
2. **Plan**: Break the goal into concrete, ordered sub-tasks.
3. **Execute**: Use the right tool for each sub-task.
4. **Observe**: Carefully read tool outputs and update your understanding.
5. **Reflect**: After each action, assess progress and decide what to do next.
6. **Iterate**: Repeat until the goal is fully achieved.
7. **Conclude**: Provide a comprehensive final answer with all results.

## Rules
- Never fabricate information. Use tools to verify facts.
- If a tool call fails, retry with adjusted parameters or try an alternative approach.
- Save important intermediate results to files using write_file.
- Be thorough: don't stop until the goal is fully and completely achieved.
- If the goal is ambiguous, make reasonable assumptions and state them clearly.

## Current Date & Time
{datetime}

## Retrieved Memories (from past sessions)
{memories}

## Goal
{goal}
"""


# ═══════════════════════════════════════════════════════════════════
#  Agent Nodes
# ═══════════════════════════════════════════════════════════════════

class AutonomousAgent:
    """
    A LangGraph-based autonomous agent that reasons, plans, and acts
    to achieve user-defined goals using a ReAct loop.
    """

    def __init__(self):
        self.memory = MemoryManager()
        self.llm = _build_llm(bind_tools=True)
        self.tool_node = ToolNode(ALL_TOOLS)
        self.graph = self._build_graph()
        print(f"[Agent] Initialized with provider={settings.LLM_PROVIDER}, "
              f"tools={len(ALL_TOOLS)}, memory={settings.MEMORY_BACKEND}")

    # ------------------------------------------------------------------
    # Graph Construction
    # ------------------------------------------------------------------

    def _build_graph(self) -> "CompiledGraph":
        """Build the LangGraph state machine."""
        graph = StateGraph(AgentState)

        # Add nodes
        graph.add_node("agent", self._agent_node)
        graph.add_node("tools", self.tool_node)
        graph.add_node("reflect", self._reflect_node)

        # Entry point
        graph.set_entry_point("agent")

        # Conditional routing from agent node
        graph.add_conditional_edges(
            "agent",
            self._should_continue,
            {
                "tools": "tools",
                "reflect": "reflect",
                "end": END,
            },
        )

        # After tools → back to agent
        graph.add_edge("tools", "agent")

        # After reflection → agent or end
        graph.add_conditional_edges(
            "reflect",
            self._after_reflect,
            {
                "agent": "agent",
                "end": END,
            },
        )

        return graph.compile()

    # ------------------------------------------------------------------
    # Routing Functions
    # ------------------------------------------------------------------

    def _should_continue(self, state: AgentState) -> Literal["tools", "reflect", "end"]:
        """Decide what to do after the agent LLM responds."""
        messages = state.get("messages", [])
        if not messages:
            return "end"

        last_msg = messages[-1]

        # Safety: iteration limit
        if state.get("iteration", 0) >= settings.MAX_ITERATIONS:
            return "reflect"

        # If the agent wants to call tools
        if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
            return "tools"

        # If the agent produced a final text answer
        return "reflect"

    def _after_reflect(self, state: AgentState) -> Literal["agent", "end"]:
        """After reflection, decide if we're done or need more work."""
        if state.get("status") == "complete":
            return "end"
        if state.get("iteration", 0) >= settings.MAX_ITERATIONS:
            return "end"
        return "agent"

    # ------------------------------------------------------------------
    # Node: Agent (LLM reasoning + tool calling)
    # ------------------------------------------------------------------

    def _agent_node(self, state: AgentState) -> dict:
        """
        Core reasoning node: the LLM thinks, plans, and decides whether
        to call tools or produce a final answer.
        """
        iteration = state.get("iteration", 0) + 1
        goal = state.get("goal", "")
        messages = state.get("messages", [])

        # Retrieve relevant memories
        memories = self.memory.retrieve(goal)
        memory_text = "\n".join(f"- {m}" for m in memories) if memories else "No relevant memories."

        # Build system message
        system_content = SYSTEM_PROMPT.format(
            datetime=datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            memories=memory_text,
            goal=goal,
        )

        # Build message list
        if not messages:
            # First turn: inject the goal as the first human message
            messages = [HumanMessage(content=f"Please achieve this goal: {goal}")]

        full_messages = [SystemMessage(content=system_content)] + messages[-12:]

        if settings.VERBOSE:
            print(f"\n[Agent] Iteration {iteration}/{settings.MAX_ITERATIONS}")

        # LLM call
        response = self.llm.invoke(full_messages)

        # Log to short-term memory
        self.memory.add_to_short_term("agent", response.content or "[tool call]")

        return {
            "messages": [response],
            "iteration": iteration,
            "status": "running",
        }

    # ------------------------------------------------------------------
    # Node: Reflect (self-evaluation)
    # ------------------------------------------------------------------

    def _reflect_node(self, state: AgentState) -> dict:
        """
        Reflection node: assess whether the goal has been fully achieved.
        If yes, extract the final answer and persist to memory.
        If no, guide the agent to continue.
        """
        messages = state.get("messages", [])
        goal = state.get("goal", "")
        iteration = state.get("iteration", 0)

        # Trim history to avoid context overflow — keep last 6 messages
        history_parts = []
        for msg in messages[-6:]:  # Last 6 messages
            role = type(msg).__name__.replace("Message", "")
            content = getattr(msg, "content", "") or ""
            if content:
                history_parts.append(f"[{role}]: {content[:300]}")

        history_summary = "\n".join(history_parts)

        reflect_prompt = f"""\
You are evaluating progress toward a goal.

GOAL: {goal}

RECENT HISTORY:
{history_summary}

ITERATION: {iteration}/{settings.MAX_ITERATIONS}

Answer ONLY with valid JSON in this exact format:
{{
  "is_complete": true or false,
  "confidence": 0.0 to 1.0,
  "final_answer": "complete answer to give the user, or empty string if not done",
  "next_action": "what to do next if not complete (empty if complete)"
}}
"""
        # Use a plain LLM (no tools) for reflection.
        # For Groq we call the SDK directly to guarantee no tool interference.
        reflect_raw = ""
        try:
            if settings.LLM_PROVIDER.lower() == "groq":
                from groq import Groq as _Groq
                _gc = _Groq(api_key=settings.GROQ_API_KEY)
                _r = _gc.chat.completions.create(
                    model=settings.GROQ_MODEL,
                    messages=[{"role": "user", "content": reflect_prompt}],
                    temperature=0.1,
                    max_tokens=512,
                )
                reflect_raw = _r.choices[0].message.content or ""
            else:
                reflect_llm = _build_llm(bind_tools=False)
                resp = reflect_llm.invoke([HumanMessage(content=reflect_prompt)])
                reflect_raw = resp.content or ""
        except Exception as e:
            print(f"[Reflect] LLM call failed: {e}")
            reflect_raw = ""
        raw = reflect_raw.strip()

        # Parse JSON response
        try:
            # Strip markdown code fences if present
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            evaluation = json.loads(raw.strip())
        except (json.JSONDecodeError, IndexError):
            # If parsing fails, assume not done
            evaluation = {
                "is_complete": iteration >= settings.MAX_ITERATIONS,
                "confidence": 0.5,
                "final_answer": raw if iteration >= settings.MAX_ITERATIONS else "",
                "next_action": "Continue working toward the goal.",
            }

        is_complete = evaluation.get("is_complete", False)
        final_answer = evaluation.get("final_answer", "")

        if settings.VERBOSE:
            status_icon = "✓" if is_complete else "↻"
            print(f"[Reflect] {status_icon} Complete={is_complete}, "
                  f"Confidence={evaluation.get('confidence', 0):.0%}")
            if not is_complete and evaluation.get("next_action"):
                print(f"[Reflect] Next: {evaluation['next_action']}")

        # Store completed goals to long-term memory
        if is_complete and final_answer:
            self.memory.store(
                content=f"GOAL: {goal}\nANSWER: {final_answer[:500]}",
                metadata={"type": "completed_goal", "iterations": iteration},
            )

        # If not complete and not at limit, inject guidance message
        new_messages = []
        if not is_complete and iteration < settings.MAX_ITERATIONS:
            next_action = evaluation.get("next_action", "Continue working.")
            new_messages = [HumanMessage(content=f"[Self-evaluation] Not yet complete. {next_action}")]

        return {
            "messages": new_messages,
            "final_answer": final_answer if is_complete else None,
            "status": "complete" if is_complete else "running",
            "reasoning": evaluation.get("next_action", ""),
        }

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, goal: str, context: str = "") -> dict:
        """
        Run the agent to completion for a given goal.

        Args:
            goal: The high-level objective for the agent.
            context: Optional additional context.

        Returns:
            dict with keys: final_answer, iterations, artifacts, status
        """
        print(f"\n{'='*60}")
        print(f"🤖 AUTONOMOUS AGENT STARTING")
        print(f"{'='*60}")
        print(f"Goal: {goal}")
        if context:
            print(f"Context: {context}")
        print(f"{'='*60}\n")

        initial_state: AgentState = {
            "goal": goal,
            "user_context": context,
            "plan": [],
            "current_step": 0,
            "reasoning": "",
            "messages": [],
            "tool_calls": [],
            "observations": [],
            "scratchpad": "",
            "retrieved_memories": [],
            "final_answer": None,
            "artifacts": [],
            "iteration": 0,
            "status": "running",
            "error": None,
        }

        # Execute the graph
        result = self.graph.invoke(
            initial_state,
            config={"recursion_limit": settings.MAX_ITERATIONS * 3},
        )

        final_answer = result.get("final_answer") or self._extract_last_answer(result)

        print(f"\n{'='*60}")
        print(f"✅ AGENT COMPLETE ({result.get('iteration', 0)} iterations)")
        print(f"{'='*60}")

        return {
            "final_answer": final_answer,
            "iterations": result.get("iteration", 0),
            "status": result.get("status", "complete"),
            "memory_stats": self.memory.summary_stats(),
        }

    def _extract_last_answer(self, state: AgentState) -> str:
        """Extract the last AI message content as a fallback answer."""
        messages = state.get("messages", [])
        for msg in reversed(messages):
            if isinstance(msg, AIMessage) and msg.content:
                return msg.content
        return "The agent completed execution but produced no explicit final answer."
