#!/usr/bin/env python3
"""
Autonomous AI Agent — Main Entry Point

Usage:
    python main.py                          # Interactive CLI mode
    python main.py --goal "your goal here" # Single-shot mode
    python main.py --demo                   # Run all demo tasks
"""

import argparse
import sys
import os
import json
from pathlib import Path


def print_banner():
    banner = r"""
  ╔══════════════════════════════════════════════════════╗
  ║           AUTONOMOUS AI AGENT  v1.0.0                ║
  ║   Perceive · Reason · Plan · Act · Reflect · Learn   ║
  ╚══════════════════════════════════════════════════════╝
"""
    print(banner)


def check_environment():
    """Validate that required environment variables are set."""
    from config.settings import settings

    provider = settings.LLM_PROVIDER.lower()
    issues = []

    if provider == "openai" and not settings.OPENAI_API_KEY:
        issues.append("OPENAI_API_KEY is not set")
    elif provider == "anthropic" and not settings.ANTHROPIC_API_KEY:
        issues.append("ANTHROPIC_API_KEY is not set")
    elif provider == "groq" and not settings.GROQ_API_KEY:
        issues.append("GROQ_API_KEY is not set")

    if issues:
        print("\n⚠️  Configuration Issues:")
        for issue in issues:
            print(f"   • {issue}")
        print("\nPlease copy .env.example to .env and fill in your API keys.")
        print("See README.md for setup instructions.\n")
        sys.exit(1)

    print(f"✓ LLM Provider : {provider.upper()} ({getattr(settings, provider.upper() + '_MODEL', 'unknown')})")
    print(f"✓ Memory Backend: {settings.MEMORY_BACKEND}")
    print(f"✓ Max Iterations: {settings.MAX_ITERATIONS}")
    print(f"✓ Web Search    : {'enabled' if settings.ENABLE_WEB_SEARCH else 'disabled'}")
    print(f"✓ Code Execution: {'enabled' if settings.ENABLE_CODE_EXECUTION else 'disabled'}")


def run_interactive():
    """Interactive REPL loop for chatting with the agent."""
    from agent.core import AutonomousAgent

    print("\n🔁 Interactive Mode — type your goal and press Enter.")
    print("   Commands: 'exit' to quit, 'memory' to view memory stats\n")

    agent = AutonomousAgent()

    while True:
        try:
            goal = input("🎯 Goal> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\nGoodbye!")
            break

        if not goal:
            continue
        if goal.lower() in {"exit", "quit", "q"}:
            print("Goodbye!")
            break
        if goal.lower() == "memory":
            stats = agent.memory.summary_stats()
            print(f"\nMemory Stats: {json.dumps(stats, indent=2)}\n")
            continue

        result = agent.run(goal)

        print(f"\n{'─'*60}")
        print("📋 FINAL ANSWER:")
        print(f"{'─'*60}")
        print(result["final_answer"])
        print(f"{'─'*60}")
        print(f"⏱  Completed in {result['iterations']} iteration(s)\n")


def run_single_shot(goal: str, output_json: bool = False):
    """Run the agent for a single goal and exit."""
    from agent.core import AutonomousAgent

    agent = AutonomousAgent()
    result = agent.run(goal)

    if output_json:
        print(json.dumps(result, indent=2))
    else:
        print(f"\n{'─'*60}")
        print("📋 FINAL ANSWER:")
        print(f"{'─'*60}")
        print(result["final_answer"])
        print(f"{'─'*60}")
        print(f"⏱  Iterations: {result['iterations']}")
        print(f"📊 Memory: {result['memory_stats']}")


def run_demo():
    """Run the built-in demonstration tasks."""
    print("\n📺 Running Demo Tasks...\n")
    # Import and run all demo tasks
    sys.path.insert(0, str(Path(__file__).parent))
    from examples.demo import run_all_demos
    run_all_demos()


def main():
    print_banner()

    parser = argparse.ArgumentParser(
        description="Autonomous AI Agent — perceives, reasons, plans, and acts.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py
  python main.py --goal "Research the latest advancements in quantum computing"
  python main.py --goal "Write a Python script to sort a list of numbers" --json
  python main.py --demo
        """
    )
    parser.add_argument(
        "--goal", "-g",
        type=str,
        help="Goal for the agent to achieve (single-shot mode)",
    )
    parser.add_argument(
        "--demo", "-d",
        action="store_true",
        help="Run demonstration tasks",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output result as JSON (single-shot mode only)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check environment configuration and exit",
    )

    args = parser.parse_args()

    # Always check environment first
    check_environment()

    if args.check:
        print("\n✅ Environment check passed.")
        return

    if args.demo:
        run_demo()
    elif args.goal:
        run_single_shot(args.goal, output_json=args.json)
    else:
        run_interactive()


if __name__ == "__main__":
    main()
