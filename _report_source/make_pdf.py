"""Convert Markdown reports to PDF (Markdown -> HTML -> headless Chrome).

Several Markdown files can be combined into one PDF (each starts on a new
page). Images are resolved relative to each Markdown file, and $...$ math is
rendered with MathJax.

Usage:
    python _report_source/make_pdf.py _report_source/week1/ACTIVITY_REPORT.md \
        _report_source/week1/LEARNING_DOC.md \
        --out report/week1/Week1_Kickoff_Report_and_Learning_Document.pdf
    python _report_source/make_pdf.py ROADMAP.md --out report/week1/Timeline_Plan_Weeks2-9.pdf
"""
import argparse
import os
import re
import subprocess
import tempfile

import markdown

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

CSS = """
@page { size: Letter; margin: 0.8in 0.75in; }
body { font-family: -apple-system, "Helvetica Neue", Arial, sans-serif; font-size: 10.5pt;
       line-height: 1.45; color: #0b0b0b; }
h1 { font-size: 18pt; margin: 0 0 6pt; border-bottom: 2px solid #2a78d6; padding-bottom: 4pt; }
.title { text-align: center; margin-bottom: 10pt; }
.title .kicker { font-size: 16pt; color: #333; margin-bottom: 2pt; }
.title h1 { border-bottom: none; }
h2 { font-size: 13pt; margin: 16pt 0 6pt; color: #1c4f8f; }
h3 { font-size: 11pt; margin: 12pt 0 4pt; }
table { border-collapse: collapse; margin: 6pt 0 10pt; font-size: 9.5pt; width: 100%; }
th, td { border: 1px solid #c9c8c1; padding: 3pt 6pt; text-align: left; vertical-align: top; }
th { background: #eef3fa; }
tr { page-break-inside: avoid; }
code { font-family: Menlo, monospace; font-size: 8.8pt; background: #f2f1ec; padding: 0 2pt; }
pre { background: #f2f1ec; padding: 6pt 8pt; font-size: 7.6pt; white-space: pre-wrap; page-break-inside: avoid; }
pre code { background: none; padding: 0; }
img { max-width: 100%; display: block; margin: 8pt auto; page-break-inside: avoid; }
"""

MATH = re.compile(r"\$(.+?)\$")
IMG_SRC = re.compile(r'src="(?!https?:|file:|/)([^"]+)"')
LIST_ITEM = re.compile(r"^\s*(?:[-*+]|\d+\.)\s")


def separate_lists(md_text):
    """Python-Markdown needs a blank line before a list; GitHub does not."""
    out, in_code = [], False
    for line in md_text.splitlines():
        if line.startswith("```"):
            in_code = not in_code
        prev = out[-1] if out else ""
        if (not in_code and LIST_ITEM.match(line) and prev.strip()
                and not LIST_ITEM.match(prev) and not prev.startswith((" ", "\t"))):
            out.append("")
        out.append(line)
    return "\n".join(out)


def to_html(sources, title):
    """Render one or more Markdown files into a single HTML page, each starting on a new page."""
    maths, parts = [], []

    def stash(m):
        maths.append(m.group(0))
        return f"MATHPLACEHOLDER{len(maths) - 1}X"

    for src in sources:
        base = os.path.dirname(src)
        body = markdown.markdown(MATH.sub(stash, separate_lists(open(src).read())),
                                 extensions=["tables", "fenced_code"])
        # Make relative image paths absolute so every source keeps its own base folder.
        body = IMG_SRC.sub(lambda m: f'src="file://{os.path.normpath(os.path.join(base, m.group(1)))}"', body)
        parts.append(body)
    body = '<div style="page-break-before: always"></div>'.join(parts)
    for i, m in enumerate(maths):
        body = body.replace(f"MATHPLACEHOLDER{i}X", m.replace("<", "&lt;"))
    mathjax = ""
    if maths:
        mathjax = ("<script>MathJax={tex:{inlineMath:[['$','$']]},svg:{fontCache:'global'}};</script>"
                   '<script src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-svg.js"></script>')
    return (f'<!doctype html><html><head><meta charset="utf-8"><title>{title}</title>'
            f"<style>{CSS}</style>{mathjax}</head><body>{body}</body></html>")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("sources", nargs="+", help="Markdown file(s), combined in this order")
    p.add_argument("--out", required=True, help="output PDF path")
    p.add_argument("--title", default="")
    args = p.parse_args()

    html = to_html([os.path.abspath(s) for s in args.sources], args.title)
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False) as f:
        f.write(html)
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    "--allow-file-access-from-files", "--virtual-time-budget=15000",
                    f"--print-to-pdf={os.path.abspath(args.out)}", f"file://{f.name}"],
                   check=True, capture_output=True)
    os.unlink(f.name)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
