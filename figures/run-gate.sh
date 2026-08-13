#!/bin/bash
# Regenerate every figure and gate it. Writes the verbatim gate output to
# figures/gate-report.txt, which is what figures/README.md quotes -- so the
# quoted verdicts cannot drift from the figures in the repo.
#
#     bash figures/run-gate.sh
#
# Exit status is non-zero if any figure fails a blocking check.
set -uo pipefail

PY=/usr/local/bin/python3
# Point this at your copy of the figure QC checker, or export FIGURE_QC before running.
QC="${FIGURE_QC:-$HOME/figure_qc.py}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$HERE/gate-report.txt"
FIGS=(fig1-percolation fig2-validation fig3-probes fig4-saliency fig5-limits)

cd "$HERE" || exit 1
{
  echo "figure QC gate -- $(date '+%Y-%m-%d %H:%M:%S')"
  echo "interpreter: $PY"
  echo "placed width: 180 mm"
  echo
} > "$OUT"

status=0
for f in "${FIGS[@]}"; do
  echo "=== $f ===" | tee -a "$OUT"
  "$PY" "$QC" "$f.py" --placed-width-mm 180 --verbose 2>&1 \
    | grep -vE "UserWarning|^\s+(fig|out)\.savefig" \
    | tee -a "$OUT"
  # figure_qc exits non-zero when a blocking check fails
  "$PY" "$QC" "$f.py" --placed-width-mm 180 --verbose > /dev/null 2>&1 || status=1
  echo | tee -a "$OUT"
done

echo "overall: $([ $status -eq 0 ] && echo ALL BLOCKING CHECKS PASS || echo FAILURES PRESENT)" \
  | tee -a "$OUT"
exit $status
