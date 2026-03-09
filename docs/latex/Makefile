# docs/latex/Makefile
#
# Build the LaTeX technical report.
#
# Usage:
#   make        # build PDF
#   make clean  # remove build artifacts
#
# Notes:
# - Prefers latexmk if available; otherwise uses pdflatex + bibtex.
# - Output PDF: main.pdf

TEX=main.tex
PDF=main.pdf

LATEXMK := $(shell command -v latexmk 2>/dev/null)
PDFLATEX := $(shell command -v pdflatex 2>/dev/null)
BIBTEX := $(shell command -v bibtex 2>/dev/null)

.PHONY: all clean

all: $(PDF)

$(PDF): $(TEX) chapters/*.tex references.bib
ifeq ($(LATEXMK),)
	@echo "latexmk not found; using pdflatex + bibtex."
	@if [ -z "$(PDFLATEX)" ]; then echo "Error: pdflatex not found in PATH."; exit 1; fi
	@if [ -z "$(BIBTEX)" ]; then echo "Error: bibtex not found in PATH."; exit 1; fi
	pdflatex -interaction=nonstopmode -halt-on-error $(TEX)
	bibtex main
	pdflatex -interaction=nonstopmode -halt-on-error $(TEX)
	pdflatex -interaction=nonstopmode -halt-on-error $(TEX)
else
	@echo "Using latexmk."
	latexmk -pdf -interaction=nonstopmode -halt-on-error -bibtex $(TEX)
endif

clean:
	@rm -f *.aux *.bbl *.blg *.fdb_latexmk *.fls *.log *.out *.toc *.synctex.gz $(PDF)
