# Autonomous AI Agent

An autonomous AI agent that **perceives** its environment, **reasons** about goals, and takes **independent action** to achieve specific outcomes with minimal human supervision.

Built with **LangGraph** for stateful agent orchestration, the agent uses a **ReAct loop** (Reason → Act → Observe → Reflect) to iteratively work toward any goal using a rich set of tools.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    AUTONOMOUS AGENT LOOP                        │
│                                                                 │
│   ┌─────────┐    ┌─────────┐    ┌──────────┐    ┌──────────┐  │
│   │  PLAN   │───▶│ REASON  │───▶│   ACT    │───▶│ OBSERVE  │  │
│   │  Goal   │    │  (LLM)  │    │  (Tools) │    │ Results  │  │
│   └─────────┘    └─────────┘    └──────────┘    └────┬─────┘  │
│                       ▲                               │        │
│                       │         ┌──────────┐          │        │
│                       └─────────│ REFLECT  │◀─────────┘        │
│                                 │(Evaluate)│                   │
│                                 └──────────┘                   │
└─────────────────────────────────────────────────────────────────┘
         │                                           │
    ┌────▼────┐                               ┌──────▼─────┐
    │  Memory │                               │   Tools    │
    │Short+LT │                               │ 9 built-in │
    └─────────┘                               └────────────┘
```

### Key Components

| Component | Description |
|-----------|-------------|
| **Agent Core** (`agent/core.py`) | LangGraph state machine with PLAN → EXECUTE → OBSERVE → REFLECT nodes |
| **State** (`agent/state.py`) | Typed state shared across all graph nodes |
| **Memory** (`memory/`) | Hybrid memory: short-term (sliding window) + long-term (ChromaDB vector store) |
| **Tools** (`tools/`) | 9 tools: web search, Python REPL, file I/O, Wikipedia, calculator |
| **Config** (`config/`) | Environment-based settings with sensible defaults |

### Tools Available

| Tool | Description |
|------|-------------|
| `web_search` | Searches the web via Tavily (falls back to DuckDuckGo) |
| `wikipedia_search` | Retrieves factual summaries from Wikipedia |
| `python_repl` | Executes Python code with a persistent session namespace |
| `calculator` | Evaluates math expressions (trig, logs, stats) safely |
| `read_file` | Reads files from the workspace |
| `write_file` | Writes/creates files in the workspace |
| `append_file` | Appends content to existing files |
| `list_files` | Lists files in the workspace directory |
| `delete_file` | Deletes files from the workspace |

### LLM Providers

| Provider | Models | Notes |
|----------|--------|-------|
| **OpenAI** | `gpt-4o`, `gpt-4o-mini` | Default, best performance |
| **Anthropic** | `claude-3-5-sonnet-20241022` | Strong reasoning |
| **Groq** | `llama-3.3-70b-versatile` | Free tier available, very fast |

---

## Installation

### Prerequisites

- Python **3.10** or higher
- `pip` package manager
- An API key for at least one LLM provider

### Step 1 — Clone or Extract

```bash
# If using GitHub:
git clone https://github.com/YOUR_USERNAME/autonomous-agent.git
cd autonomous-agent

# If using ZIP:
unzip autonomous-agent.zip
cd autonomous-agent
```

### Step 2 — Create a Virtual Environment

```bash
python -m venv venv

# Activate it:
# On Windows:
venv\Scripts\activate

# On macOS/Linux:
source venv/bin/activate
```

### Step 3 — Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4 — Configure Environment

```bash
# Copy the example environment file
cp .env.example .env   # Linux/macOS
copy .env.example .env  # Windows
```

Open `.env` in any text editor and fill in **at minimum** one LLM provider key:

```env
# Option A — OpenAI (recommended)
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-your-key-here

# Option B — Anthropic Claude
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=sk-ant-your-key-here

# Option C — Groq (free tier available at groq.com)
LLM_PROVIDER=groq
GROQ_API_KEY=gsk_your-key-here
```

> **Optional:** Add a free [Tavily](https://tavily.com) API key for better web search results.  
> Without it, the agent falls back to DuckDuckGo (no key required).

---

## Usage

### Interactive Mode (Recommended)

```bash
python main.py
```

You'll get a prompt where you can type any goal:

```
🎯 Goal> Research the causes of the 2008 financial crisis and summarize them
🎯 Goal> Write a Python merge sort implementation with tests
🎯 Goal> Calculate compound interest on $5000 at 6% for 10 years
🎯 Goal> memory          ← view memory stats
🎯 Goal> exit            ← quit
```

### Single-Shot Mode

```bash
# Run a single goal and exit
python main.py --goal "Explain the difference between TCP and UDP"

# Output as JSON
python main.py --goal "List the planets in the solar system" --json
```

### Demo Mode

```bash
# Run all built-in demo tasks
python main.py --demo
```

The demo runs 4 tasks showcasing different capabilities:
1. **Research & Summarize** — LLM landscape research with file output
2. **Data Analysis** — Sales data statistics and reporting
3. **Code Generation** — Binary Search Tree implementation
4. **Planning** — 30-day Python learning curriculum

### Environment Check

```bash
python main.py --check
```

---

## Configuration Reference

All settings live in `.env`. Here are the most important ones:

| Variable | Default | Description |
|----------|---------|-------------|
| `LLM_PROVIDER` | `openai` | LLM backend: `openai`, `anthropic`, `groq` |
| `OPENAI_API_KEY` | — | OpenAI API key |
| `OPENAI_MODEL` | `gpt-4o` | OpenAI model name |
| `ANTHROPIC_API_KEY` | — | Anthropic API key |
| `GROQ_API_KEY` | — | Groq API key |
| `TAVILY_API_KEY` | — | Tavily search key (optional) |
| `MAX_ITERATIONS` | `15` | Safety cap on agent loop iterations |
| `MEMORY_BACKEND` | `chroma` | `chroma` (persistent) or `in_memory` |
| `WORKSPACE_DIR` | `./workspace` | Directory for agent-created files |
| `VERBOSE` | `true` | Print iteration-level logs |
| `AGENT_TEMPERATURE` | `0.1` | LLM temperature (lower = more deterministic) |

---

## Project Structure

```
autonomous-agent/
├── main.py                    # Entry point (CLI)
├── requirements.txt           # Python dependencies
├── .env.example               # Environment variable template
│
├── agent/
│   ├── __init__.py
│   ├── core.py                # LangGraph agent graph (main logic)
│   └── state.py               # AgentState TypedDict definition
│
├── tools/
│   ├── __init__.py
│   ├── web_search.py          # Tavily / DuckDuckGo search
│   ├── code_executor.py       # Safe Python REPL
│   ├── file_manager.py        # Workspace file I/O
│   ├── wikipedia_tool.py      # Wikipedia lookup
│   └── calculator.py          # Safe math evaluator
│
├── memory/
│   ├── __init__.py
│   └── memory_manager.py      # Short-term + ChromaDB long-term memory
│
├── config/
│   ├── __init__.py
│   └── settings.py            # Settings from environment variables
│
└── examples/
    ├── demo.py                # Full demo suite
    └── example_tasks.py       # Individual example tasks
```

---

## How It Works

### 1. Perceive
The agent receives a natural-language **goal** (e.g., *"Research quantum computing and write a report"*). It retrieves semantically relevant **memories** from past sessions to inform its approach.

### 2. Reason
The LLM backbone reasons about what the goal requires, breaking it into sub-tasks and deciding which tools to use.

### 3. Act
The agent calls tools autonomously:
- Searches the web for current information
- Executes Python code for data analysis
- Reads and writes files for persistent output
- Looks up facts on Wikipedia
- Performs precise calculations

### 4. Observe
Tool outputs are fed back into the agent's context. The agent reads results, updates its understanding, and plans the next action.

### 5. Reflect
After each tool call (or sequence), a dedicated **reflection node** evaluates whether the goal has been achieved. If not, it generates guidance for the next iteration.

### 6. Learn
When a goal is successfully completed, the goal and its answer are stored in **long-term memory** (ChromaDB) for retrieval in future sessions.

---

## Design Decisions

| Decision | Rationale |
|----------|-----------|
| **LangGraph over raw loops** | Provides explicit state management, conditional routing, and easy extensibility |
| **ReAct + Reflect pattern** | Separates tool-calling from self-evaluation; enables autonomous course correction |
| **Hybrid memory** | Short-term (sliding window) for recency; ChromaDB (vector) for semantic recall across sessions |
| **Tool safety checks** | AST-level code analysis blocks dangerous imports/calls in the Python REPL |
| **Multi-provider LLM** | Avoids vendor lock-in; supports OpenAI, Anthropic, and Groq out of the box |
| **Environment config** | All secrets in `.env`; no hardcoded credentials |

---

## Example Output

```
╔══════════════════════════════════════════════════════╗
║           AUTONOMOUS AI AGENT  v1.0.0                ║
║   Perceive · Reason · Plan · Act · Reflect · Learn   ║
╚══════════════════════════════════════════════════════╝

🎯 Goal> Calculate prime numbers up to 100 and find their sum

[Agent] Iteration 1/15
[Agent] Iteration 2/15
[Reflect] ✓ Complete=True, Confidence=98%

──────────────────────────────────────────────────────
📋 FINAL ANSWER:
──────────────────────────────────────────────────────
The prime numbers up to 100 are:
2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43,
47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97

Count: 25 primes
Sum: 1,060
──────────────────────────────────────────────────────
⏱  Completed in 2 iteration(s)
```

---

## Troubleshooting

| Issue | Fix |
|-------|-----|
| `OPENAI_API_KEY not set` | Copy `.env.example` → `.env` and add your key |
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` in the activated venv |
| `ChromaDB init failed` | Switch to `MEMORY_BACKEND=in_memory` in `.env` |
| Search returns no results | Add `TAVILY_API_KEY` or leave blank for DuckDuckGo fallback |
| Agent loops excessively | Reduce `MAX_ITERATIONS` or be more specific in the goal |

---

## License

MIT — see [LICENSE](LICENSE) for details.
