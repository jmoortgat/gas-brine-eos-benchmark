"""Helpers for the executable paper notebook in this folder.

    from nbtools import run, show, show_tex_table

``run(script)`` runs a table or figure script of the benchmark once per session,
from ``code/``, with ``code/`` on PYTHONPATH and ``PAPERV_OUT`` set to
``notebooks/_build``, so that the figures and tables are written there and the
files of ``paper/`` stay as they are. With ``RUN_LONG = True`` the arguments
given as ``long`` are used instead (recomputation of model results).

The scripts run in a separate Python process. ``PYTHON`` selects its
interpreter: the environment variable ``BENCH_PYTHON`` if set, otherwise the
interpreter of the notebook kernel. The e-PR-CPA and eSAFT-VR Mie
implementations need ``numba`` and ``teqp`` in that environment.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CODE = REPO / "code"
BUILD = Path(os.environ.get("PAPERV_NOTEBOOK_BUILD", REPO / "notebooks" / "_build"))
FIG = BUILD / "figures"
TAB = BUILD / "tables"

PYTHON = os.environ.get("BENCH_PYTHON", sys.executable)
RUN_LONG = False
_done: set = set()


def run(script: str, *args: str, long: tuple | None = None) -> None:
    """Run a script of the repository (path relative to the repository root) once per session.

    With RUN_LONG the arguments are ``long`` when it is given; a script that has
    no long form runs with ``args`` in both cases.
    """
    if RUN_LONG and long is not None:
        args = tuple(long)
    key = (script, tuple(args))
    if key in _done:
        return
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONPATH": str(CODE), "PAPERV_OUT": str(BUILD),
           "MPLBACKEND": "Agg", "PYTHONWARNINGS": "ignore",
           "MPLCONFIGDIR": str(BUILD / ".matplotlib")}
    r = subprocess.run([PYTHON, str(REPO / script), *args], cwd=CODE, env=env,
                       capture_output=True, text=True)
    if r.returncode != 0:
        print((r.stdout or "")[-1500:])
        print((r.stderr or "")[-3000:])
        raise RuntimeError(f"{script} failed")
    _done.add(key)


def show(*names, width: int = 820, max_px: int = 1640) -> None:
    """Display PNG files of notebooks/_build/figures (or a path relative to the repository).

    The embedded image is reduced to at most ``max_px`` pixels wide and 256
    colours; the file on disk keeps its full resolution.
    """
    import io
    from IPython.display import Image, display
    for n in names:
        p = Path(n)
        if not p.is_absolute():
            p = (FIG / p) if (FIG / p).exists() else (REPO / p)
        if not p.exists():
            print("not found:", p)
            continue
        data = p.read_bytes()
        try:
            from PIL import Image as PILImage
            im = PILImage.open(io.BytesIO(data)).convert("RGB")
            if im.width > max_px:
                im = im.resize((max_px, round(im.height * max_px / im.width)), PILImage.LANCZOS)
            im = im.quantize(colors=256, method=PILImage.Quantize.MEDIANCUT,
                             dither=PILImage.Dither.NONE)
            buf = io.BytesIO()
            im.save(buf, format="PNG", optimize=True)
            data = buf.getvalue()
        except ImportError:
            pass
        display(Image(data=data, format="png", width=width))


# --------------------------------------------------------------------------
# generated LaTeX tables -> HTML
# --------------------------------------------------------------------------

_SUB = str.maketrans("0123456789+-", "₀₁₂₃₄₅₆₇₈₉₊₋")
_SUP = str.maketrans("0123456789+-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻")
_SYM = {"bullet": "•", "mu": "μ", "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ",
        "Delta": "Δ", "varepsilon": "ε", "epsilon": "ε", "sigma": "σ", "phi": "φ", "rho": "ρ",
        "lambda": "λ", "xi": "ξ", "kappa": "κ", "omega": "ω", "tau": "τ", "eta": "η",
        "theta": "θ", "chi": "χ", "nu": "ν", "pi": "π", "psi": "ψ", "zeta": "ζ",
        "le": "≤", "ge": "≥", "leq": "≤", "geq": "≥", "times": "×", "cdot": "·", "pm": "±",
        "approx": "≈", "infty": "∞", "dagger": "†", "circ": "°", "ln": "ln", "log": "log",
        "exp": "exp", "sim": "~", "prime": "′"}


def _group(t: str, i: int):
    """(content, end) of the brace group at t[i], or the single character there."""
    if i < len(t) and t[i] == "{":
        depth = 0
        for j in range(i, len(t)):
            depth += {"{": 1, "}": -1}.get(t[j], 0)
            if depth == 0:
                return t[i + 1:j], j + 1
        return t[i + 1:], len(t)
    return (t[i], i + 1) if i < len(t) else ("", i)


def _ce(x: str) -> str:
    x = re.sub(r"\^\{?(\d*[+\-])\}?", lambda m: m.group(1).translate(_SUP), x)
    return re.sub(r"(?<=[A-Za-z)])(\d+)", lambda m: m.group(1).translate(_SUB), x)


def _math(t: str) -> str:
    out, i = [], 0
    while i < len(t):
        ch = t[i]
        if ch in "_^":
            m = re.match(r"\\[A-Za-z]+", t[i + 1:])
            if m:                       # x_\alpha: one command as the script
                g, i = m.group(0), i + 1 + m.end()
            else:
                g, i = _group(t, i + 1)
            tag = "sub" if ch == "_" else "sup"
            out.append(f"<{tag}>{_math(g)}</{tag}>")
        elif ch == "\\":
            m = re.match(r"\\([A-Za-z]+|.)", t[i:])
            if not m:                   # a trailing backslash
                i += 1
                continue
            name = m.group(1)
            i += m.end()
            if name in ("rm", "mathrm", "text", "mathbf", "mathit", "operatorname", "textrm", "bf"):
                if i < len(t) and t[i] == "{":
                    g, i = _group(t, i)
                    out.append(_math(g))
                else:
                    while i < len(t) and t[i] == " ":
                        i += 1
            elif name == "ce":
                g, i = _group(t, i)
                out.append(_ce(g))
            elif name in (",", ";", " ", "quad"):
                out.append(" ")
            elif name == "%":
                out.append("%")
            else:
                out.append(_SYM.get(name, ""))
        elif ch in "{}":
            i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


#: citation key -> author names and year, e.g. "Duan and Sun (2003)" (set by the setup cell)
CITE: dict = {}


def _cite(m) -> str:
    names = [CITE.get(k.strip(), k.strip()) for k in m.group(2).split(",")]
    if m.group(1) == "citet":
        return "; ".join(names)
    return "(" + "; ".join(names) + ")"


def latex_cell(c: str) -> str:
    """One LaTeX table cell -> HTML."""
    c = c.strip()
    c = re.sub(r"\\(citet|citep|cite)\{([^}]*)\}", _cite, c)
    for cmd, tag in (("textbf", "b"), ("textit", "i"), ("emph", "i")):
        while True:
            m = re.search(r"\\" + cmd + r"\{", c)
            if not m:
                break
            g, e = _group(c, m.end() - 1)
            c = c[:m.start()] + f"<{tag}>{g}</{tag}>" + c[e:]
    while True:
        m = re.search(r"\\ce\{", c)
        if not m:
            break
        g, e = _group(c, m.end() - 1)
        c = c[:m.start()] + _ce(g) + c[e:]
    c = re.sub(r"\$([^$]*)\$", lambda m: _math(m.group(1)), c)
    c = c.replace("---", "—").replace("--", "–").replace("~", " ").replace("\\,", " ")
    c = c.replace("\\%", "%").replace("\\&", "&").replace("\\_", "_")
    c = re.sub(r"\\(footnotesize|small|raggedright|centering)\b", "", c)
    c = re.sub(r"\\[a-zA-Z]+\*?", "", c).replace("{", "").replace("}", "")
    return c.strip()


def _split_row(line: str):
    """Cells of a tabular row, with \\multicolumn spans: [(html, span), ...]."""
    cells = []
    depth, cur = 0, []
    for ch in line:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        if ch == "&" and depth == 0 and (not cur or cur[-1] != "\\"):
            cells.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    cells.append("".join(cur))
    out = []
    for c in cells:
        m = re.match(r"\s*\\multicolumn\{(\d+)\}\{[^}]*\}\{", c)
        if m:
            g, _ = _group(c, m.end() - 1)
            out.append((latex_cell(g), int(m.group(1))))
        else:
            out.append((latex_cell(c), 1))
    return out


def tex_rows(path, head: str = ""):
    """Rows of a generated LaTeX tabular or longtable body: [(is_header, cells), ...].

    The rows above the first \\midrule are the header.
    """
    t = head + "\n" + Path(path).read_text()
    t = re.sub(r"(?m)^\s*%.*$", "", t)
    t = re.sub(r"\\begin\{tabular\}\{(?:[^{}]|\{[^{}]*\})*\}", "", t)
    t = t.replace("\\end{tabular}", "")
    if "\\endhead" in t:            # longtable body: drop the repeated head and the foot
        head = t.split("\\endfirsthead")[0]
        body = t.split("\\endlastfoot")[-1] if "\\endlastfoot" in t else t.split("\\endhead")[-1]
        t = head + body
    rows = []
    is_head = "\\midrule" in t
    for chunk in re.split(r"\\\\(?:\[[^\]]*\])?", t):
        txt = " ".join(ln.strip() for ln in chunk.strip().splitlines())
        if "\\midrule" in txt:
            is_head = False
        txt = re.sub(r"\\(toprule|midrule|bottomrule|hline|addlinespace)(\[[^\]]*\])?"
                     r"|\\cmidrule(\([^)]*\))?\{[^}]*\}", "", txt).strip()
        if txt:
            rows.append((is_head, _split_row(txt)))
    return rows


def show_tex_table(path, head: str = "") -> None:
    """Display a generated LaTeX table (tabular or longtable body) as an HTML table.

    ``head``: LaTeX header rows for a generated file that holds only the body rows.
    """
    from IPython.display import HTML, display
    rows = tex_rows(path, head)
    n_head = sum(1 for h, _ in rows if h)
    st = 'style="padding:2px 8px;text-align:{a};border:none{b}"'
    out = ['<table style="border-collapse:collapse;border-top:2px solid;border-bottom:2px solid;'
           'font-size:90%;width:auto">']
    for k, (head, cells) in enumerate(rows):
        tag = "th" if head else "td"
        b = ";border-bottom:1px solid" if head and k == n_head - 1 else ""
        tds = []
        for html, span in cells:
            a = "center" if span > 1 and head else "left"
            sp = f' colspan="{span}"' if span > 1 else ""
            tds.append(f"<{tag}{sp} " + st.format(a=a, b=b) + f">{html}</{tag}>")
        out.append("<tr>" + "".join(tds) + "</tr>")
    out.append("</table>")
    display(HTML("".join(out)))


#: alias of latex_cell, kept for scripts that compare the notebook tables with the published ones
_cell = latex_cell
