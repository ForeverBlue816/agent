"""Author identifiers are hashed before they reach any output file."""
import hashlib
import os
import secrets
from pathlib import Path


def get_salt(data_root):
    """Return AUTHOR_SALT, or a per-data-root salt kept outside git."""
    env = os.environ.get("AUTHOR_SALT")
    if env:
        return env
    path = Path(data_root) / ".author_salt"
    if path.exists():
        return path.read_text(encoding="utf-8").strip()
    salt = secrets.token_hex(32)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(salt, encoding="utf-8")
    return salt


def hash_author(author, salt):
    if not author or author in ("[deleted]", "None", "none"):
        return None
    return hashlib.sha256(f"{salt}:{author}".encode("utf-8")).hexdigest()
