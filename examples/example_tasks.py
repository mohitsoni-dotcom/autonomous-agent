"""
Standalone example: run a single custom task.

Usage:
    python examples/example_tasks.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from agent.core import AutonomousAgent


def example_research():
    """Example: Research task with web search and file output."""
    agent = AutonomousAgent()
    result = agent.run(
        goal=(
            "Find the top 5 programming languages in 2024 by popularity, "
            "explain what each is best used for, and save a formatted report to "
            "'top_languages_2024.md' in the workspace."
        )
    )
    print("\n📄 Result:")
    print(result["final_answer"])


def example_calculation():
    """Example: Complex mathematical analysis."""
    agent = AutonomousAgent()
    result = agent.run(
        goal=(
            "Calculate compound interest for an investment of $10,000 at 7% annual interest "
            "for 20 years, compounding monthly. Show the year-by-year breakdown, "
            "total interest earned, and compare it to simple interest over the same period."
        )
    )
    print("\n📄 Result:")
    print(result["final_answer"])


def example_coding():
    """Example: Code generation and execution."""
    agent = AutonomousAgent()
    result = agent.run(
        goal=(
            "Write and execute Python code that: "
            "1) Generates 100 random numbers between 1 and 1000, "
            "2) Finds all prime numbers in the list, "
            "3) Calculates statistics (count, min, max, mean of primes), "
            "4) Saves the results to 'prime_analysis.txt'."
        )
    )
    print("\n📄 Result:")
    print(result["final_answer"])


if __name__ == "__main__":
    print("Running Example Tasks...\n")
    example_research()
