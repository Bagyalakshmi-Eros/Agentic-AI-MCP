from __future__ import annotations

import argparse

from modules.agent import ErosAgent


def _cmd_run(args: argparse.Namespace) -> int:
    agent = ErosAgent()
    if args.warmup:
        agent.warmup()

    session_id = agent.new_session()
    result = agent.process(
        session_id=session_id,
        user_prompt=args.prompt,
        image_path=args.image_path or "",
        audio_path=args.audio_path or "",
        user_id=args.user_id,
    )
    print(result.get("response_text", ""))
    if result.get("output_images"):
        print("\nOutput images:")
        for p in result["output_images"]:
            print("-", p)
    if result.get("output_audios"):
        print("\nOutput audios:")
        for p in result["output_audios"]:
            print("-", p)
    if result.get("output_videos"):
        print("\nOutput videos:")
        for p in result["output_videos"]:
            print("-", p)
    return 0


def _cmd_mcp(_: argparse.Namespace) -> int:
    # Import lazily so web/pipeline usage doesn't require MCP-only deps
    # (e.g., tritonclient) unless the MCP server is actually started.
    from modules.infra.mcp_server import main as mcp_main

    mcp_main()
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="main.py",
        description="Standard entrypoint: pipeline execution (agent core).",
    )
    sub = p.add_subparsers(dest="cmd", required=False)

    run_p = sub.add_parser("run", help="Run the agent pipeline once.")
    run_p.add_argument("--prompt", required=True, help="User prompt text.")
    run_p.add_argument("--image-path", default="", help="Optional local image file path.")
    run_p.add_argument("--audio-path", default="", help="Optional local audio file path.")
    run_p.add_argument("--user-id", default="default_user", help="User id for memory.")
    run_p.add_argument("--warmup", action="store_true", help="Warm up model first.")
    run_p.set_defaults(func=_cmd_run)

    mcp_p = sub.add_parser("mcp", help="Start MCP server (SSE).")
    mcp_p.set_defaults(func=_cmd_mcp)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "cmd", None):
        # Default to pipeline execution contract.
        parser.print_help()
        return 2
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

