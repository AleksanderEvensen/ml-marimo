"""Export the course notebooks and their index to dist/ for GitHub Pages."""

from html import escape
from pathlib import Path
import re
import shutil
import subprocess
import sys
from urllib.parse import quote


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "dist"


def main():
    notebooks = sorted((ROOT / "notebooks").glob("*.py"))
    if not notebooks:
        raise SystemExit("No notebooks found in notebooks/.")

    if OUTPUT.exists():
        shutil.rmtree(OUTPUT)
    OUTPUT.mkdir()

    links = []
    for notebook in notebooks:
        print(f"Exporting {notebook.name}", flush=True)
        subprocess.run(
            [
                sys.executable, "-m", "marimo", "export", "html-wasm",
                str(notebook), "-o", str(OUTPUT / f"{notebook.stem}.html"),
                "--mode", "run", "--no-sandbox",
            ],
            cwd=ROOT,
            check=True,
        )
        heading = re.search(
            r"^\s*# (\d{2} .+)$", notebook.read_text(encoding="utf-8"), re.MULTILINE
        )
        title = heading[1] if heading else notebook.stem.replace("_", " ")
        links.append(
            f'<li><a href="{quote(notebook.stem)}.html">{escape(title)}</a></li>'
        )

    (OUTPUT / ".nojekyll").touch()
    (OUTPUT / "index.html").write_text(
        """<!doctype html>
<html lang="nb">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>TDT4172 · Introduksjon til maskinlæring</title>
  <style>
    :root { color-scheme: light dark; }
    body { max-width: 52rem; margin: 4rem auto; padding: 0 1.25rem;
           font: 1.05rem/1.6 system-ui, sans-serif; }
    header p { font-size: .85rem; letter-spacing: .12em; }
    h1 { font-size: clamp(2rem, 5vw, 3rem); line-height: 1.15; }
    ul { list-style: none; padding: 0; margin-top: 2rem; }
    li { border-bottom: 1px solid #8885; }
    a { display: block; padding: .85rem 0; color: light-dark(#1859a3, #92c6ff);
        text-decoration: none; }
    a:hover { text-decoration: underline; }
    a:focus-visible { outline: 2px solid currentColor; outline-offset: 3px; }
  </style>
</head>
<body>
  <header>
    <p>TDT4172 · NTNU</p>
    <h1>Introduksjon til maskinlæring</h1>
    <p>Interaktive notatbøker med forklaringer, figurer og oppgaver.
       Velg et tema og prøv deg frem. Første åpning kan ta litt tid.</p>
  </header>
  <main>
    <nav aria-label="Notatbøker">
      <ul>
"""
        + "\n".join(f"        {link}" for link in links)
        + """
      </ul>
    </nav>
  </main>
</body>
</html>
""",
        encoding="utf-8",
    )
    print(f"Exported {len(notebooks)} notebooks to {OUTPUT}")


if __name__ == "__main__":
    main()
