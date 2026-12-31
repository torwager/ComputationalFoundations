# ComputationalFoundations
Psych 178, Computational Foundations for Neuroscience

See the published version here:
https://torwager.github.io/ComputationalFoundations/

## Building the book

The book source is in `CompFound/` and is built with [Jupyter Book](https://jupyterbook.org) version 2. The configuration and table of contents are in `CompFound/myst.yml`.

You need Python and [Node.js](https://nodejs.org) (version 22 or later).

```bash
pip install -r CompFound/requirements.txt
cd CompFound
jupyter book start
```

`jupyter book start` prints the address of a live preview (usually http://localhost:3000) and rebuilds as you edit. Two things do not show in this preview, because they are added when the site is assembled (below): the embedded MATLAB live-script pages, and forwarding from old page addresses.

To build and check the complete site exactly as it is published:

```bash
cd CompFound
BASE_URL=/ComputationalFoundations jupyter book build --html
cd ..
python tools/assemble_site.py --out dist/ComputationalFoundations
python -m http.server 8000 --directory dist
```

Then open http://localhost:8000/ComputationalFoundations/.

Notebooks are not re-run during a build; the site shows the outputs stored in each `.ipynb` file.

## Publishing

`.github/workflows/deploy.yml` builds the site on every push to `main` and publishes it to GitHub Pages. It also builds (without publishing) on each pull request, so a broken build shows up before merging.

One-time setup: in the repository's **Settings > Pages**, set **Source** to **GitHub Actions**. Until that is done the workflow's publish step fails and the site keeps showing the last version pushed to the `gh-pages` branch.

## Running code in the browser

Python notebooks in the book can run in the reader's own browser, with no server and nothing to install (`jupyter: lite: true` in `myst.yml`). On a notebook page, click the power icon at the top right, wait for it to start (about a minute the first time), then run the cells from top to bottom.

This works for notebooks that use only packages available in the browser (numpy, scipy, pandas, matplotlib, scikit-learn, statsmodels). Notebooks that download large models or need TensorFlow still have to be run on Colab or locally.

## Tutorial code in MATLAB and Python

The linear maps tutorials (`CompFound/linmaps1_…` to `linmaps7_…`) show every code block in two synced tabs, MATLAB and Python. The same code exists in three places, which need to be kept in step when you change it:

- the tabs on the page (`CompFound/linmapsN_NAME.md`), which are static;
- the MATLAB script, `CompFound/matlab_code/linmapsN_NAME.m`;
- the Python lab notebook, `CompFound/labs/linmapsN_NAME_python.ipynb`, which is what runs in the browser.

Lab notebooks are stored already run, with their outputs, because the site build does not run them. After editing one, re-run it before committing:

```bash
jupyter nbconvert --to notebook --execute --inplace CompFound/labs/linmapsN_NAME_python.ipynb
```

Keep lab notebooks to numpy, scipy, pandas, matplotlib, scikit-learn and statsmodels, so that they run in the browser, and keep each cell to a few seconds. Each lab is listed in `myst.yml` as a child of its page.

## MATLAB live scripts

Several pages embed a MATLAB live script as a web page.

- Live script sources are in `CompFound/matlab_live/` (`.mlx`).
- Their HTML exports are in `CompFound/html_extra/matlab_html/`. `tools/assemble_site.py` copies that folder to `matlab_html/` at the root of the published site, and a page embeds one with `<iframe src="/ComputationalFoundations/matlab_html/NAME.html" width="100%" height="800px"></iframe>`. The size of the frame is set in `CompFound/css/custom.css`.

After editing a live script, re-export it from MATLAB (R2022a or later), with `CompFound` as the current folder:

```matlab
export("matlab_live/NAME.mlx", "html_extra/matlab_html/NAME.html");
```

## Old page addresses

The site used to be built with Jupyter Book 1, which served each page as `NAME.html` (for example `glm2_param_inference.html`). Jupyter Book 2 serves the same page as `glm2-param-inference/`. `tools/assemble_site.py` writes a small forwarding page at every old address, so existing links and bookmarks still work. If you rename or remove a page, add its old address to the `RENAMED` table in that script.
