"""Build the Quarto sources of the website from the repository.

The README and the notebooks on GitHub are the only sources. This script copies
them into site/_build/, with
  * README.md as the home page, and final_results/README.md as a page;
  * every notebooks/*.ipynb as one page, shown with its saved outputs (not
    executed), with its code cells folded;
  * links rewritten: links between site pages point to the site, and links to
    any other file of the repository point to that file on GitHub;
  * at the top of each page, a link back to the same file on GitHub (and, for
    a notebook, a link to open it in Colab);
  * a generated _quarto.yml.

Usage (from the repository root; needs Quarto 1.8):
    python3 site/build_site.py
    quarto render site/_build          # output in site/_build/_site/
"""
import json
import os
import re
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "site" / "_build"
GITHUB = "https://github.com/jmoortgat/gas-brine-eos-benchmark"
COLAB = "https://colab.research.google.com/github/jmoortgat/gas-brine-eos-benchmark/blob"
SITE_URL = "https://jmoortgat.github.io/gas-brine-eos-benchmark/"
BRANCH = "main"

# source file (relative to the repository root) -> page file in the site, and navbar text
PAGES = {"README.md": "index.md", "final_results/README.md": "final_results.md"}
DOC_TITLES = {"index.md": "Home", "final_results.md": "Stored results"}
NB_TITLES = {"paperV_eight_model_benchmark.ipynb": "Executable paper"}
NOTEBOOKS = sorted((REPO / "notebooks").glob("*.ipynb"))
for f in NOTEBOOKS:
    PAGES[f"notebooks/{f.name}"] = f"notebooks/{f.name}"

LINK = re.compile(r"(\]\()([^)\s]+)(\))")
H1 = re.compile(r"^# (.+)$", re.M)
NEW_TAB = '{target="_blank"}'


def site_name(target: str) -> str:
    return re.sub(r"\.(md|ipynb)$", ".html", target)


def resolve(target: str, source: str) -> str:
    """Rewrite one link target of the file `source` (both relative to the repository)."""
    if re.match(r"[a-z][a-z0-9+.-]*:", target) or target.startswith("#"):
        return target
    path, _, anchor = target.partition("#")
    repo_path = (REPO / Path(source).parent / path).resolve().relative_to(REPO).as_posix()
    here = Path(PAGES[source]).parent
    if repo_path in PAGES:
        url = os.path.relpath(site_name(PAGES[repo_path]), here)
    elif (REPO / repo_path).is_dir():
        url = f"{GITHUB}/tree/{BRANCH}/{repo_path}".rstrip("/.")
    else:
        url = f"{GITHUB}/blob/{BRANCH}/{repo_path}"
    return url + (f"#{anchor}" if anchor else "")


def is_notebook(url: str) -> bool:
    return (url.split("#")[0].endswith(".ipynb") or "colab.research.google.com/github" in url
            or re.search(r"(^|/)notebooks/[^/#]+\.html", url) is not None)


def relink(text: str, source: str) -> str:
    """Rewrite the links of a page; links to notebooks (site page, GitHub, Colab) open a new tab."""
    def one(m):
        url = resolve(m.group(2), source)
        tail = text[m.end():m.end() + 1]
        attr = NEW_TAB if is_notebook(url) and tail != "{" else ""
        return m.group(1) + url + m.group(3) + attr
    return LINK.sub(one, text)


def md_page(source: str) -> tuple[str, str]:
    text = (REPO / source).read_text()
    # the home page does not link to the site itself (links to pages of the site stay)
    text = "\n".join(l for l in text.splitlines() if f"]({SITE_URL})" not in l
                     and "jmoortgat.github.io/gas-brine-eos-benchmark]" not in l) + "\n"
    m = H1.search(text)
    title = m.group(1).strip() if m else Path(source).stem
    if m:
        text = text[:m.start()] + text[m.end():].lstrip("\n")
    back = (f"[View this page on GitHub]({GITHUB}/blob/{BRANCH}/{source})"
            "{.github-link}\n\n")
    return title, "---\ntitle: " + json.dumps(title) + "\n---\n\n" + back + relink(text, source)


def notebook_page(source: str) -> dict:
    nb = json.loads((REPO / source).read_text())
    for cell in nb["cells"]:
        if cell["cell_type"] == "markdown":
            cell["source"] = relink("".join(cell["source"]), source)
    # the first heading becomes the page title
    first = "".join(nb["cells"][0]["source"])
    m = H1.search(first) if nb["cells"][0]["cell_type"] == "markdown" else None
    title = m.group(1).strip() if m else Path(source).stem
    if m:
        nb["cells"][0]["source"] = first[:m.start()] + first[m.end():].lstrip("\n")
    links = (f"[View this notebook on GitHub]({GITHUB}/blob/{BRANCH}/{source}){{.github-link target=\"_blank\"}} "
             f"[Open in Colab]({COLAB}/{BRANCH}/{source}){{.github-link target=\"_blank\"}}\n\n"
             "This page shows the notebook with the outputs of its last run; open it in "
             "Colab or Jupyter to run the code.")
    # browser-tab title without LaTeX: $\mathrm{CO_{2}}$ -> CO2
    plain = re.sub(r"\$([^$]*)\$", lambda m: re.sub(r"\\[A-Za-z]+|[_^{}]", "", m.group(1)), title)
    front = {"cell_type": "raw", "metadata": {},
             "source": "---\ntitle: " + json.dumps(title) + "\npagetitle: " + json.dumps(plain) + "\n---"}
    intro = {"cell_type": "markdown", "metadata": {}, "source": links}
    nb["cells"] = [front, intro] + nb["cells"]
    for cell in nb["cells"]:
        cell.pop("id", None)
        # Quarto (1.8) joins a cell source given as one string without its line
        # breaks (words run together, the front matter shows as text): store lists
        if isinstance(cell["source"], str):
            cell["source"] = cell["source"].splitlines(keepends=True)
    nb["nbformat_minor"] = max(nb.get("nbformat_minor", 4), 4)
    return nb


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    docs, nbs = [], []
    for source, target in PAGES.items():
        dst = OUT / target
        dst.parent.mkdir(parents=True, exist_ok=True)
        if source.endswith(".ipynb"):
            dst.write_text(json.dumps(notebook_page(source), indent=1))
            nbs.append((target, NB_TITLES.get(Path(source).name, Path(source).stem)))
        else:
            title, body = md_page(source)
            dst.write_text(body)
            docs.append((target, DOC_TITLES.get(target, title)))
    shutil.copy(REPO / "site" / "styles.css", OUT / "styles.css")
    doc_items = "\n".join(f"      - href: {t}\n        text: \"{n}\"" for t, n in docs)
    nb_items = "\n".join(f"      - href: {t}\n        text: \"{n}\"" for t, n in nbs)
    (OUT / "_quarto.yml").write_text(f"""project:
  type: website
  output-dir: _site

execute:
  enabled: false                 # notebooks are shown with their saved outputs

website:
  title: "Gas-brine EoS benchmark"
  site-url: {SITE_URL}
  repo-url: {GITHUB}
  navbar:
    left:
{doc_items}
{nb_items}
    right:
      - icon: github
        href: {GITHUB}
  page-footer:
    center: "Generated from the README and the notebook of the [repository]({GITHUB}); edit those, not this site."

format:
  html:
    theme:
      light: cosmo
      dark: darkly
    css: styles.css
    toc: true
    code-fold: true
    code-summary: "Code"
""")
    print(f"wrote {len(docs)} pages and {len(nbs)} notebooks to {OUT}")


if __name__ == "__main__":
    main()
