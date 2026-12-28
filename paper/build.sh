#!/bin/sh
# builds one document (main or supplement) and stops at the first real error; after the supplement its numbers are written down for main.tex
# the reference list of main.tex cites further entries (Supplemental Material), so bibtex runs twice
f="${1:-main}"
for k in 1 2 3 4; do
  pdflatex -interaction=nonstopmode -halt-on-error "$f" > "build_$f.txt" || { grep -n "^!" -A4 "build_$f.txt" | head -12; exit 1; }
  [ "$k" -le 2 ] && bibtex "$f" > "bib_$f.txt"
done
[ "$f" = supplement ] && python -I -X utf8 -B make_sm_numbers.py
grep -E "Output written|undefined|Overfull|multiply" "build_$f.txt" | head -20
grep -i "error\|warning--" "bib_$f.txt" | head -5
