"""Convert Markdown reports to PDF (Markdown -> HTML -> headless Chrome).

Images are resolved relative to each Markdown file, and $...$ math is
rendered with MathJax.

Usage:
    python report/make_pdf.py report/week1_report/ACTIVITY_REPORT.md out.pdf [--title "..."]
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


def to_html(md_text, base_dir, title):
    # Protect math from the Markdown parser (underscores, asterisks, backslashes).
    maths = []

    def stash(m):
        maths.append(m.group(0))
        return f"MATHPLACEHOLDER{len(maths) - 1}X"

    body = markdown.markdown(MATH.sub(stash, separate_lists(md_text)), extensions=["tables", "fenced_code"])
    for i, m in enumerate(maths):
        body = body.replace(f"MATHPLACEHOLDER{i}X", m.replace("<", "&lt;"))
    mathjax = ""
    if maths:
        mathjax = ("<script>MathJax={tex:{inlineMath:[['$','$']]},svg:{fontCache:'global'}};</script>"
                   '<script src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-svg.js"></script>')
    return (f'<!doctype html><html><head><meta charset="utf-8"><title>{title}</title>'
            f'<base href="file://{base_dir}/"><style>{CSS}</style>{mathjax}</head>'
            f"<body>{body}</body></html>")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("src")
    p.add_argument("out")
    p.add_argument("--title", default="")
    args = p.parse_args()

    src = os.path.abspath(args.src)
    html = to_html(open(src).read(), os.path.dirname(src), args.title)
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
