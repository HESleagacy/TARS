"""Create private local configuration without overwriting an existing .env."""

from pathlib import Path
import os
import secrets


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    content = (root / ".env.example").read_text()
    for name in ("TARS_API_KEY", "POSTGRES_PASSWORD", "REDIS_PASSWORD", "NEO4J_PASSWORD"):
        content = content.replace(f"{name}=\n", f"{name}={secrets.token_hex(24)}\n")
    destination = root / ".env"
    descriptor = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w") as stream:
        stream.write(content)
    print("Created private .env with generated local credentials. Set GROQ_API_KEY to enable live reasoning.")


if __name__ == "__main__":
    main()
