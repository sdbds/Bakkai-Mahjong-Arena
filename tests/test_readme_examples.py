"""Run the Python examples readers actually see, not copies of them."""

from pathlib import Path
import subprocess
import sys

from markdown_it import MarkdownIt
import pytest

import bakkai_arena as ba


ROOT = Path(__file__).resolve().parents[1]
READMES = ("README.md", "README.zh-CN.md", "README.ja.md", "README.ko.md")


def _examples():
    parser = MarkdownIt("commonmark")
    locations: dict[str, list[str]] = {}
    for name in READMES:
        found = False
        for token in parser.parse((ROOT / name).read_text(encoding="utf-8")):
            if token.type != "fence" or token.info.strip().lower() not in {"python", "py"}:
                continue
            first_line = token.map[0] + 2
            if not token.content.strip():
                raise ValueError(f"{name}:{first_line}: empty Python example")
            found = True
            locations.setdefault(token.content, []).append(f"{name}:{first_line}")
        if not found:
            raise ValueError(f"{name}: no Python examples found")

    # Translations can add examples independently. Run identical snippets only once.
    return [pytest.param(source, id=", ".join(refs)) for source, refs in locations.items()]


@pytest.mark.parametrize("source", _examples())
def test_readme_example(source: str, tmp_path: Path) -> None:
    # Start fresh for every snippet, using the same wheel or local build as pytest.
    script = tmp_path / "example.py"
    script.write_text(source, encoding="utf-8")
    package_root = Path(ba.__file__).resolve().parents[1]
    runner = (
        "import runpy, sys\n"
        "sys.path.insert(0, sys.argv.pop())\n"
        "runpy.run_path('example.py', run_name='__main__')"
    )
    subprocess.run(
        [sys.executable, "-I", "-B", "-c", runner, str(package_root)],
        cwd=tmp_path,
        check=True,
        timeout=60,
    )
