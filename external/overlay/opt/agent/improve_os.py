#!/usr/bin/env python3
"""CLI entry so the agent (or a human) can trigger OS self-improvement."""
import sys
from self_os import SelfOS

def main():
    if len(sys.argv) < 3:
        print("Usage: improve_os.py <file> <goal description>")
        print("Example: improve_os.py hardware/drivers.py 'add better RPLidar parsing'")
        sys.exit(1)
    rel = sys.argv[1]
    goal = " ".join(sys.argv[2:])
    try:
        from grok_client import GrokClient
        grok = GrokClient()
    except Exception:
        grok = None
    sos = SelfOS(grok_client=grok)
    ok = sos.request_improvement(rel, goal)
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()
