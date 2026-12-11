import argparse

from model_service import ADAPTER_DIR, QwenTutorService

parser = argparse.ArgumentParser(description="Run inference with the fine-tuned Qwen adapter.")
parser.add_argument(
    "--prompt",
    default="What is the difference between a list and a tuple?",
    help="Question or prompt to send to the model.",
)
parser.add_argument(
    "--system",
    default="You are a helpful AI engineering and Python tutor.",
    help="System instruction passed in the chat template.",
)
parser.add_argument("--max-new-tokens", type=int, default=128)
parser.add_argument(
    "--base-only",
    action="store_true",
    help="Disable the LoRA adapter and query the raw base model.",
)
parser.add_argument(
    "--interactive",
    action="store_true",
    help="Start an interactive Q&A loop in the terminal.",
)
args = parser.parse_args()

if not ADAPTER_DIR.is_dir() and not args.base_only:
    raise FileNotFoundError(
        f"Trained adapter not found at {ADAPTER_DIR}. Run Fine.py first (or pass --base-only)."
    )

service = QwenTutorService(load_adapter=not args.base_only)


def ask(question: str) -> str:
    messages = [
        {"role": "system", "content": args.system},
        {"role": "user", "content": question},
    ]
    result = service.generate(
        messages,
        max_new_tokens=args.max_new_tokens,
        use_adapter=not args.base_only,
    )
    return result.text


if args.interactive:
    print("Interactive mode ready (type 'exit' to quit).")
    while True:
        try:
            question = input("\nYou: ").strip()
        except (KeyboardInterrupt, EOFError):
            print()
            break
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue
        print("\nModel:", ask(question))
else:
    print(ask(args.prompt))
