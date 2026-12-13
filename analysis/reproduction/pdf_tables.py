"""Read numeric tables from the source PDFs (pdftotext -layout).

Each value is assigned to a column of the table header. When a data line holds
as many values as the header has columns, the values are assigned in order;
otherwise each value goes to the header column whose centre is nearest to the
value's centre on the line. The rule follows
Correlation/code/scripts/check_correlations_published.py (2026-10-22), which
was checked against the Duan and Mao (2006) anchor values of
code/tests/test_correlations.py.
"""
import re
import subprocess

NUM = re.compile(r"\d+\.\d+")


def layout_lines(pdf, first=None, last=None):
    cmd = ["pdftotext", "-layout"]
    if first is not None:
        cmd += ["-f", str(first)]
    if last is not None:
        cmd += ["-l", str(last)]
    cmd += [str(pdf), "-"]
    return subprocess.run(cmd, capture_output=True, text=True,
                          check=True).stdout.splitlines()


def _centres(line, pattern):
    return [(m.start() + len(m.group()) / 2.0, float(m.group()))
            for m in re.finditer(pattern, line)]


def grid_table(lines, title_re, header_re, row_re=r"\s*(\d+(?:\.\d+)?)\s{2,}",
               min_cols=5, section_re=None, stop_re=None):
    """Return a list of (section, row_key, column_key, value).

    title_re   regex that starts the table (matched with re.search)
    header_re  regex for one column-header number (e.g. r"\\b\\d{3}\\.15\\b")
    row_re     regex that matches the row key at the start of a data line
    section_re optional regex with one group (e.g. salinity block label)
    stop_re    regex that ends the table
    """
    out = []
    inside, cols, section = False, None, None
    for ln in lines:
        if not inside:
            if re.search(title_re, ln):
                inside = True
            continue
        if stop_re and re.search(stop_re, ln):
            break
        if section_re:
            ms = re.search(section_re, ln)
            if ms:
                section = ms.group(1)
                continue
        hs = _centres(ln, header_re)
        if cols is None:
            if len(hs) >= min_cols:
                cols = hs
            continue
        m = re.match(row_re, ln)
        if not m:
            continue
        key = float(m.group(1))
        vals = [(mm.start() + len(mm.group()) / 2.0, float(mm.group()))
                for mm in NUM.finditer(ln, m.end() - 1)]
        if not vals:
            continue
        if len(vals) == len(cols):
            for (c, v), (_, col) in zip(vals, cols):
                out.append((section, key, col, v))
        else:
            for c, v in vals:
                col = min(cols, key=lambda h: abs(h[0] - c))[1]
                out.append((section, key, col, v))
    return out
