# ComputationalFoundations
Psych 178, Computational Foundations for Neuroscience

See the published version here:
https://torwager.github.io/ComputationalFoundations/intro.html

## Building the book

The book source is in `CompFound/` and is built with [Jupyter Book](https://jupyterbook.org) version 1.

```bash
pip install -r CompFound/requirements.txt
jupyter-book build CompFound
```

The built site is written to `CompFound/_build/html/`; open `index.html` there to preview it.

`requirements.txt` pins `jupyter-book<2`. Jupyter Book 2 is a different build system with a different config format, and this book's `_config.yml` and `_toc.yml` are written for version 1.

## Publishing

The published site is served from the `gh-pages` branch. After building, push the built HTML there:

```bash
pip install ghp-import
ghp-import -n -p -f CompFound/_build/html
```

## MATLAB live scripts

Several pages embed a MATLAB live script as a web page.

- Live script sources are in `CompFound/matlab_live/` (`.mlx`).
- Their HTML exports are in `CompFound/html_extra/matlab_html/`. Everything in `html_extra/` is copied as-is to the root of the built site (see `html_extra_path` in `_config.yml`), so a page embeds one with `<iframe src="matlab_html/NAME.html">`.

After editing a live script, re-export it from MATLAB (R2022a or later), with `CompFound` as the current folder:

```matlab
export("matlab_live/NAME.mlx", "html_extra/matlab_html/NAME.html");
```
