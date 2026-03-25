from __future__ import annotations

"""
Standard entrypoint: API/server.

Exports `app` for ASGI servers and provides a `main()` for direct execution.
"""

from modules.infra.web_app import app, main

__all__ = ["app", "main"]


if __name__ == "__main__":
    main()

