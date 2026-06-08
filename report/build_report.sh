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

# 2) direct A4 PDF via xelatex. Auto-pick installed fonts so this works across machines.
#    pick_font: echo the first candidate family that fontconfig actually has installed.
pick_font() { for f in "$@"; do fc-list 2>/dev/null | grep -qi "$f" && { echo "$f"; return 0; }; done; return 1; }

if command -v xelatex >/dev/null; then
  # CJK body: prefer Noto/Source Han; AR PL UMing (serif) is the reliable Debian fallback.
  # Droid Sans Fallback is last because it lacks U+00B7 (the "·" used in formulas/masthead).
  CJK=$(pick_font "Noto Sans CJK SC" "Source Han Sans SC" "Source Han Sans CN" \
                  "WenQuanYi Zen Hei" "AR PL UMing CN" "Droid Sans Fallback") || CJK=""
  # Latin/Greek/symbols (β σ μ → ↔ ≪ ≫ …): DejaVu Sans has the widest coverage here.
  MAIN=$(pick_font "DejaVu Sans" "Noto Sans" "Liberation Sans") || MAIN=""
  MONO=$(pick_font "DejaVu Sans Mono" "Liberation Mono" "Noto Sans Mono") || MONO=""

  if [ -z "$CJK" ]; then
    echo "(no CJK font found for xelatex; install fonts-noto-cjk or fonts-arphic-uming. Use report.html to print)"
  else
    ARGS=(-V CJKmainfont="$CJK" -V geometry:a4paper,margin=2cm --toc)
    [ -n "$MAIN" ] && ARGS+=(-V mainfont="$MAIN")
    [ -n "$MONO" ] && ARGS+=(-V monofont="$MONO")
    echo "PDF fonts -> CJK: ${CJK}; main: ${MAIN:-default}; mono: ${MONO:-default}"
    if pandoc report.md -o report.pdf --pdf-engine=xelatex "${ARGS[@]}" 2>/tmp/report_pdf.log; then
      echo "OK -> report/report.pdf  (A4, ready to print)"
    else
      echo "(xelatex PDF failed — last lines of /tmp/report_pdf.log:)"; tail -8 /tmp/report_pdf.log
      command -v weasyprint >/dev/null && { weasyprint report.html report.pdf && echo "OK -> report/report.pdf (weasyprint fallback)"; }
    fi
  fi
elif command -v weasyprint >/dev/null; then
  weasyprint report.html report.pdf && echo "OK -> report/report.pdf (weasyprint)" || echo "(weasyprint failed; use report.html)"
else
  echo "(no xelatex/weasyprint; use report.html for printing)"
fi
