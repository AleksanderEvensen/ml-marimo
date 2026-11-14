# AGENTS.md

This file provides guidance to coding agents working in this repository.

## What this project is

Marimo notebooks for working through TDT4172 *Introduksjon til maskinlæring* (NTNU).
The project is managed with uv on Python 3.13.

## Read-only folders

`source-material/` contains local course material and a symlink to solved course
projects. Use these files as reference only. Do not edit them or their symlink
targets, and do not commit or publish them.

## Commands

| Command | What it does |
|---|---|
| `uv run marimo export html nb.py -o nb.html` | Export to static HTML |
| `uv run marimo edit --watch nb.py` | Browser editor that reloads on disk changes (long-running server) |

Verify edits with `marimo check` and `uv run nb.py`. Both finish on their own. Don't start
`marimo edit`, `marimo run` or `marimo new` unless the user asks, because they start
long-running servers. If the user has a notebook open with `--watch`, your saved edits
appear in their browser.

## How marimo works (pitfalls when hand-editing)

- A notebook is a plain `.py` file. Each `@app.cell` function is a cell. Its parameters are
  the globals it reads, and its `return` tuple lists the globals it defines. After a hand
  edit, run `uv run marimo check --fix nb.py` to regenerate the signatures. Keep the header,
  the `app = marimo.App(...)` line and the `if __name__ == "__main__": app.run()` block.
- Execution is reactive and follows the dependency graph, not page order. Each global name
  must be defined in exactly one cell, and cycles are not allowed. Prefix a name with `_`
  to keep it local to its cell.
- Mutations are not tracked. Mutate an object only in the cell that defines it; otherwise,
  create a new object.
- The last expression in a cell is its output. Use raw strings (`r"""`/`rf"""`) for
  `mo.md` with LaTeX.
- Names from `with app.setup:` are available in every cell without being parameters. An
  `@app.function` may only use setup names or other `@app.function`s. If it uses a variable
  from a normal cell, `check --fix` turns it into a regular cell and it can no longer be
  imported.
