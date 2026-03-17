import sys
from pathlib import Path


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    src_dir = project_root / "src"
    sys.path.insert(0, str(src_dir))

    from eros_automation.mcp.server import main as mcp_main

    mcp_main()


if __name__ == "__main__":
    main()

