"""CLI fallback for HR Assistant v2."""
import os
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
from dotenv import load_dotenv
from rag_chain import build_chain
load_dotenv()

def main():
    print("=" * 55)
    print("  HR Assistant v2.0 — CLI Mode")
    print("=" * 55)
    chain = build_chain()
    while True:
        q = input("\nYou: ").strip()
        if not q:
            continue
        if q.lower() in {"quit", "exit", "q"}:
            print("Goodbye!")
            break
        print("\nHR Assistant: ", end="", flush=True)
        for chunk in chain.stream(q):
            print(chunk, end="", flush=True)
        print()

if __name__ == "__main__":
    main()
