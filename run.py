#!/usr/bin/env python3
"""Command line for the Pine Script Expert agent: a question, a chat, or a database check."""

import argparse
import asyncio
import logging
import sys


async def check_database():
    """Check the database setup"""
    from db import database_connect, validate_schema

    try:
        async with database_connect() as pool:
            is_valid = await validate_schema(pool)
            if is_valid:
                print("Database schema is valid")

                # Count documents
                count = await pool.fetchval("SELECT COUNT(*) FROM pinescript_docs")
                print(f"Database contains {count} documentation sections")

                if count == 0:
                    print(
                        "Warning: No documentation found in database. "
                        "Run 'python crawler.py' to add documentation."
                    )
            else:
                print(
                    "Database schema is not valid. Run 'python db.py init' to set up the database."
                )
    except Exception as e:
        print(f"Error checking database: {e}")


async def query(question: str, preset: str | None) -> None:
    """Answer one question and print the response."""
    from agent import run_agent
    from validation import status_line

    if preset:
        from pinescript_expert.config import MODEL_PRESETS

        label = f"{preset} ({MODEL_PRESETS[preset]})" if preset in MODEL_PRESETS else preset
        print(f"Model: {label}")
    result = await run_agent(question, preset=preset, on_status=print)
    if result is None:
        sys.exit("Error: no response from the agent (details in the log above).")

    print("\nResponse:")
    print(result.output)
    if line := status_line(result.output):
        print("\n" + line)


async def interactive(preset: str | None) -> None:
    """Chat until 'exit' or the end of input; each answer sees the earlier turns."""
    from agent import run_agent
    from validation import status_line

    print("Ask any question about Pine Script v6.")
    print("Type 'clear' to forget the conversation, 'exit' to quit.")
    if preset:
        print(f"Model preset: {preset}")

    history = None
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if question.lower() in ("exit", "quit", "q"):
            return
        if question.lower() in ("clear", "cls"):
            history = None
            print("Conversation history cleared.")
            continue
        if not question:
            continue

        result = await run_agent(question, preset=preset, message_history=history, on_status=print)
        if result is None:
            print("Error: no response from the agent (details in the log above).")
            continue
        print("\n" + result.output)
        if line := status_line(result.output):
            print("\n" + line)
        history = result.all_messages()


def main(argv: list[str] | None = None) -> None:
    model_help = (
        "a preset (default, astra, opus, flash; see pinescript_expert/config.py) "
        "or any OpenRouter model ID"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    query_parser = commands.add_parser("query", help="answer one question")
    query_parser.add_argument("question", nargs="+")
    query_parser.add_argument("--model", help=model_help)
    interactive_parser = commands.add_parser("interactive", help="chat in the terminal")
    interactive_parser.add_argument("--model", help=model_help)
    commands.add_parser("check", help="check the database schema and count the documents")
    args = parser.parse_args(argv)

    if args.command != "check":
        from pinescript_expert.config import configured_key

        if not configured_key("OPENAI_API_KEY"):
            sys.exit(
                "OPENAI_API_KEY is missing or a placeholder: "
                "add your key to .env or export it in the shell."
            )
        # the agent logs its steps and errors; check prints only its own result
        logging.basicConfig(
            level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
        )

    if args.command == "query":
        asyncio.run(query(" ".join(args.question), args.model))
    elif args.command == "interactive":
        asyncio.run(interactive(args.model))
    else:
        asyncio.run(check_database())


if __name__ == "__main__":
    main()
