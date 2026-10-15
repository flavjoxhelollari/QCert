#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
if [[ -d /workspace/qcert-tex/usr/share/texlive/texmf-dist ]]; then
 export TEXMFHOME=/workspace/qcert-tex/usr/share/texlive/texmf-dist
 export TEXMFVAR=/workspace/.texlive/texmf-var
 export TEXMFCONFIG=/workspace/.texlive/texmf-config
fi
latexmk -pdf -interaction=nonstopmode -halt-on-error main_paper.tex
