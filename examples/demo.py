"""
Demonstration tasks showcasing the agent's capabilities across
diverse problem domains: research, computation, coding, and planning.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from agent.core import AutonomousAgent


DEMO_TASKS = [
    {
        "name": "Research & Summarize",
        "goal": (
            "Research what Large Language Models (LLMs) are, explain how the transformer "
            "architecture works, and list 5 major LLMs with their key features. "
            "Save a summary report to 'llm_research.md' in the workspace."
        ),
    },
    {
        "name": "Data Analysis & Computation",
        "goal": (
            "Analyze the following dataset of monthly sales figures (in $000s): "
            "[120, 135, 98, 142, 167, 183, 155, 190, 210, 178, 220, 245]. "
            "Calculate: mean, median, standard deviation, month-over-month growth rates, "
            "best and worst months, and total annual revenue. "
            "Save a formatted analysis report to 'sales_analysis.md'."
        ),
    },
    {
        "name": "Code Generation",
        "goal": (
            "Write a Python implementation of a Binary Search Tree (BST) with the following operations: "
            "insert, search, delete, inorder traversal, and find min/max. "
            "Include docstrings and test cases. Save to 'bst_implementation.py' in the workspace."
        ),
    },
    {
        "name": "Multi-Step Planning",
        "goal": (
            "Create a comprehensive 30-day study plan for someone learning Python from scratch. "
            "Include: daily topics, recommended resources (books, websites, tutorials), "
            "practice projects for each week, and milestones to track progress. "
            "Format it as a structured document and save to 'python_study_plan.md'."
        ),
    },
]


def run_single_demo(agent: AutonomousAgent, task: dict) -> dict:
    """Run one demo task and return the result."""
    print(f"\n{'━'*60}")
    print(f"📌 Demo: {task['name']}")
    print(f"{'━'*60}")
    return agent.run(task["goal"])


def run_all_demos():
    """Run all demo tasks sequentially with the same agent (shared memory)."""
    agent = AutonomousAgent()
    results = []

    for i, task in enumerate(DEMO_TASKS, 1):
        print(f"\n[{i}/{len(DEMO_TASKS)}] Running: {task['name']}")
        try:
            result = run_single_demo(agent, task)
            results.append({
                "task": task["name"],
                "status": result.get("status", "complete"),
                "iterations": result.get("iterations", 0),
            })
            print(f"\n✅ Completed: {task['name']} ({result.get('iterations', 0)} iterations)")
        except Exception as e:
            print(f"\n❌ Failed: {task['name']} — {e}")
            results.append({"task": task["name"], "status": "error", "error": str(e)})

    # Summary
    print(f"\n{'═'*60}")
    print("📊 DEMO SUMMARY")
    print(f"{'═'*60}")
    for r in results:
        icon = "✅" if r["status"] == "complete" else "❌"
        it = r.get("iterations", "?")
        print(f"  {icon} {r['task']} ({it} iterations)")
    print(f"{'═'*60}\n")

    return results


if __name__ == "__main__":
    run_all_demos()
