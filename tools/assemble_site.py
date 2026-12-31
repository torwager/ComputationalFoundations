#!/usr/bin/env python3
"""Assemble the publishable site from a finished Jupyter Book 2 build.

Run after `jupyter book build --html` (in CompFound/):

    python tools/assemble_site.py --out dist

It copies CompFound/_build/html to the output folder and adds what the book
build does not produce itself:

1. matlab_html/     The HTML exports of the MATLAB live scripts, which pages
                    embed with <iframe src="/ComputationalFoundations/matlab_html/NAME.html">.
2. pypi/all.json    An empty package index. Without it, in-browser Python
                    (JupyterLite) fails when a notebook installs a package.
3. NAME.html stubs  The Jupyter Book 1 site served each page as NAME.html.
                    The new site serves it as a folder with a new name
                    (glm2_param_inference.html -> glm2-param-inference/).
                    Each stub forwards an old address to the new one, so
                    existing links and bookmarks keep working.
4. .nojekyll        Tells GitHub Pages to serve folders that start with "_".

Uses only the Python standard library.
"""
import argparse
import html
import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
BOOK = REPO / "CompFound"

# Old addresses whose page was later renamed or dropped, mapped to the source
# file that replaced them ("" means the home page). Every current page gets a
# stub from its own file name automatically; only exceptions are listed here.
RENAMED = {
    "intro.html": "",
    "ashardataset.html": "glm3_ashardataset.md",
    "glm_param_inference.html": "glm2_param_inference.md",
    "glm3b_matlab_glm_answerkey.html": "glm6_matlab_glm_answerkey.md",
    "glm4_weightedleastsquares.html": "glm5_weightedleastsquares.md",
    # Jupyter Book 1 utility and template-sample pages with no counterpart now
    "genindex.html": "",
    "search.html": "",
    "markdown.html": "",
    "markdown-notebooks.html": "",
    "notebooks.html": "",
}

STUB = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>This page has moved</title>
<link rel="canonical" href="{target}">
<meta name="robots" content="noindex">
<meta http-equiv="refresh" content="0; url={target}">
<script>location.replace({target_js} + location.hash);</script>
</head>
<body>
<p>This page has moved to <a href="{target}">{target}</a>.</p>
</body>
</html>
"""


def page_addresses(build):
    """Map each source file name (e.g. 'glm1.md') to its address in the new site."""
    pages = {}
    for f in sorted((build / "site" / "content").glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        location, slug = d.get("location"), d.get("slug")
        if not location or not slug:
            continue
        # slug uses "." between folders; "index" is the home page
        address = "" if slug == "index" else slug.replace(".", "/") + "/"
        pages[location.lstrip("/")] = address
    return pages


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="dist", help="output folder (replaced if it exists)")
    args = ap.parse_args()

    build = BOOK / "_build"
    built_html = build / "html"
    if not (built_html / "index.html").exists():
        sys.exit(f"No build found at {built_html}. Run `jupyter book build --html` in CompFound/ first.")

    out = Path(args.out).resolve()
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(built_html, out)

    # 1. Embedded MATLAB pages
    shutil.copytree(BOOK / "html_extra" / "matlab_html", out / "matlab_html")

    # 2. Empty package index for JupyterLite
    (out / "pypi").mkdir(exist_ok=True)
    (out / "pypi" / "all.json").write_text("{}\n")

    # 3. Forwarding stubs at the old addresses
    pages = page_addresses(build)
    stubs = {}
    for source, address in pages.items():
        if "/" in source:  # the old site had no pages in subfolders
            continue
        stubs[Path(source).stem + ".html"] = address
    for old, source in RENAMED.items():
        if source and source not in pages:
            sys.exit(f"Redirect {old}: {source} is not a page in this build.")
        stubs[old] = pages[source] if source else ""
    written = 0
    for old, address in sorted(stubs.items()):
        dest = out / old
        if dest.exists():
            continue  # never overwrite a real page
        target = "./" + address
        dest.write_text(STUB.format(target=html.escape(target), target_js=json.dumps(target)), encoding="utf-8")
        written += 1

    # 4. GitHub Pages: do not run Jekyll
    (out / ".nojekyll").write_text("")

    n_matlab = len(list((out / "matlab_html").glob("*.html")))
    print(f"Assembled {out}: {len(pages)} pages, {n_matlab} embedded MATLAB pages, {written} forwarding stubs.")


if __name__ == "__main__":
    main()
