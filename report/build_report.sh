#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
command -v pandoc >/dev/null || { echo "ERROR: need pandoc (sudo apt-get install -y pandoc)"; exit 1; }
# 1) self-contained printable HTML (always works for CJK; print to PDF from browser, A4)
# pandoc 3.x uses --embed-resources; pandoc 2.x uses --self-contained. Pick what's supported.
EMBED=--self-contained
pandoc --help 2>/dev/null | grep -q 'embed-resources' && EMBED=--embed-resources
pandoc report.md -o report.html --standalone $EMBED --css print.css --toc --metadata lang=zh
echo "OK -> report/report.html  (open in browser, Ctrl+P -> Save as PDF, A4)"
# 2) try direct PDF via a CJK-capable engine if available
if command -v xelatex >/dev/null; then
  pandoc report.md -o report.pdf --pdf-engine=xelatex \
    -V CJKmainfont="Noto Sans CJK SC" -V geometry:a4paper,margin=2cm --toc 2>/dev/null \
    && echo "OK -> report/report.pdf" || echo "(xelatex PDF failed; use report.html to print)"
elif command -v weasyprint >/dev/null; then
  weasyprint report.html report.pdf && echo "OK -> report/report.pdf (weasyprint)" || echo "(weasyprint failed; use report.html)"
else
  echo "(no xelatex/weasyprint; use report.html for printing)"
fi
