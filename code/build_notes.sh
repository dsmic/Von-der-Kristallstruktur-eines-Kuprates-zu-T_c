#!/bin/bash
# Build the PDFs of the notes: code/build_notes.sh [name ...] (names without .md; default: every note that already has a PDF).
# Without implicit figures the images stay where they are in the text, next to their caption paragraph.
cd "$(dirname "$0")/../notes" || exit 1
[ $# -gt 0 ] || set -- $(for p in *.pdf; do [ -f "${p%.pdf}.md" ] && echo "${p%.pdf}"; done)
for f in "$@"; do
  pandoc "$f.md" -f markdown-implicit_figures -o "$f.pdf" --pdf-engine=lualatex -V lang=de -V geometry:margin=2.0cm -V mainfont="Libertinus Serif" \
    -V mathfont="Libertinus Math" -V monofont="DejaVu Sans Mono" -V fontsize=10pt -V colorlinks=true --resource-path=. && echo "$f.pdf"
done
