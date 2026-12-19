"""
Check the Gemini connection.

    python -m pipeline.check_gemini                      # list the models your key can use
    python -m pipeline.check_gemini --model <name>       # also send one tiny test message

Reads GEMINI_API_KEY from the .env file in the Market-Study folder.
The key is never printed.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from pipeline.config import ROOT


def get_key(env_file: Path) -> str | None:
    load_dotenv(env_file, override=False)
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    return key or None


def main(argv: list[str] | None = None, env_file: Path = ROOT / ".env") -> int:
    p = argparse.ArgumentParser(prog="python -m pipeline.check_gemini")
    p.add_argument("--model", help="model to send a test message to, e.g. one from the list")
    a = p.parse_args(argv)

    key = get_key(env_file)
    if not key:
        print(f"No GEMINI_API_KEY found. Add it to {env_file} (see .env.example).", file=sys.stderr)
        return 2

    from google import genai              # imported here so the message above needs no network
    from google.genai import errors

    try:
        with genai.Client(api_key=key) as client:
            names = []
            for m in client.models.list():
                if "generateContent" in (m.supported_actions or []):
                    names.append(m.name.removeprefix("models/"))
            print(f"Key works. {len(names)} text models available:")
            for n in sorted(names):
                print("  ", n)

            if a.model:
                r = client.models.generate_content(model=a.model, contents="Reply with exactly: OK")
                used = r.usage_metadata.total_token_count if r.usage_metadata else "?"
                print(f"\nTest message to {a.model}: {r.text.strip()!r} ({used} tokens)")
    except errors.ClientError as e:
        print(f"Gemini refused the request ({e.code}): {e.message}", file=sys.stderr)
        return 3
    except errors.APIError as e:
        print(f"Gemini error ({e.code}): {e.message}. Try again in a minute.", file=sys.stderr)
        return 4
    return 0


if __name__ == "__main__":
    sys.exit(main())