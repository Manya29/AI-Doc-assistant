"""Ask questions from the terminal.

    python -m docai.ask "Who wrote Kashi Yatre?"
    python -m docai.ask --retrieve-only "Who wrote Kashi Yatre?"
    python -m docai.ask            # interactive mode, empty line to quit
"""

import argparse

from docai.assistant import DocAssistant


def show(assistant: DocAssistant, question: str, retrieve_only: bool) -> None:
    if retrieve_only:
        for i, s in enumerate(assistant.retrieve(question), start=1):
            print(f"[{i}] {s.source} {s.location}  score={s.score:.3f}\n    {s.text[:200]!r}\n")
        return
    result = assistant.ask(question)
    print(f"\n{result.answer}\n")
    print("Sources:")
    for i, s in enumerate(result.sources, start=1):
        print(f"  [{i}] {s.source} {s.location} (score {s.score:.2f})")
    print(f"({result.latency_ms} ms{', refused' if result.refused else ''})\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask questions about your documents.")
    parser.add_argument("question", nargs="*")
    parser.add_argument("--retrieve-only", action="store_true", help="show matching chunks, skip the LLM")
    args = parser.parse_args()

    assistant = DocAssistant()
    if args.question:
        show(assistant, " ".join(args.question), args.retrieve_only)
        return
    while question := input("Question (empty to quit): ").strip():
        show(assistant, question, args.retrieve_only)


if __name__ == "__main__":
    main()
