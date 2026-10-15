#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
latexmk -pdf -interaction=nonstopmode -halt-on-error main_paper.tex
latexmk -pdf -interaction=nonstopmode -halt-on-error main_paper_review.tex
