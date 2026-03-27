"""Documentation search: local README first, GitHub fallback."""

from pathlib import Path
from typing import Optional

FTMP_ROOT = Path(__file__).resolve().parent.parent.parent
README_PATH = FTMP_ROOT / "README.md"
GITHUB_README_URL = "https://raw.githubusercontent.com/JianYang-Lab/FTMP/main/README.md"


def _load_readme() -> Optional[str]:
    """Load README content, preferring local file with GitHub fallback."""
    # Local first
    if README_PATH.exists():
        return README_PATH.read_text(encoding="utf-8")

    # GitHub fallback
    try:
        import requests
        resp = requests.get(GITHUB_README_URL, timeout=10)
        resp.raise_for_status()
        return resp.text
    except Exception:
        return None


def search_docs(query: str) -> str:
    """Search README documentation for lines matching the query.

    Performs case-insensitive line matching and returns up to 20 matches
    with surrounding context.
    """
    content = _load_readme()
    if content is None:
        return "ERROR: Could not load README.md (neither local nor GitHub)."

    query_lower = query.lower()
    lines = content.splitlines()
    matches = []

    for i, line in enumerate(lines):
        if query_lower in line.lower():
            # Include 1 line of context before and after
            start = max(0, i - 1)
            end = min(len(lines), i + 2)
            context = "\n".join(f"  {j+1}: {lines[j]}" for j in range(start, end))
            matches.append(context)

        if len(matches) >= 20:
            break

    if not matches:
        return f"No matches found for '{query}' in README.md."

    header = f"Found {len(matches)} match(es) for '{query}':\n"
    return header + "\n---\n".join(matches)
