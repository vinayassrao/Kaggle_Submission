"""Embed all diagram links in the Markdown source."""
import base64
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def embed(match):
    alt, path = match.groups()
    data = base64.b64encode((ROOT / path).read_bytes()).decode("ascii")
    return f"![{alt}](data:image/png;base64,{data})"


source = (ROOT / "guide_source.md").read_text(encoding="utf-8")
guide = re.sub(r"!\[([^\]]*)\]\((images/[^)]+\.png)\)", embed, source)
(ROOT.parent / "Generalist_Gaming_Agent_Beginner_Guide.md").write_text(guide, encoding="utf-8")
