# TDT4172 · Introduksjon til maskinlæring

Interactive marimo notebooks for TDT4172 at NTNU, managed with uv and Python 3.13.

## Publish to GitHub Pages

1. Push this repository to GitHub with `main` as the default branch.
2. In **Settings → Pages → Build and deployment**, select **GitHub Actions** as
   the source. Do this before the first deployment, or rerun the workflow afterward.
3. Push to `main`, or run **Publish notebooks to GitHub Pages** manually from the
   **Actions** tab. The deployment provides the published site URL.

The workflow checks the notebooks, exports them as interactive WebAssembly HTML,
generates an index page, and deploys `dist/`. Pull requests to `main` run the checks
and build without deploying. New notebooks in `notebooks/` are included automatically.
Only the generated site is uploaded; the reference and course-material folders are
not included.

Notebook controls and quizzes remain interactive in the browser. The default
export downloads Python and packages when opened, so visitors need internet access
and the first load can take some time. Browser package versions may differ from
those in the local `uv.lock`.

## Build locally

```sh
uv sync --locked
uv run --locked marimo check --strict notebooks/*.py
uv run --locked marimo check --strict --select MW notebooks/*.py
uv run --locked python scripts/build_pages.py
python3 -m http.server --directory dist
```

Open <http://localhost:8000>. The build replaces the generated `dist/` directory.
The notebooks share one set of marimo assets, and all links are relative so the
site also works under a GitHub Pages repository path.

See [marimo's GitHub Pages guide](https://docs.marimo.io/guides/publishing/github/)
for details.
