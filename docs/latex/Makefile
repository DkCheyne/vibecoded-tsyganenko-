# docs/latex/Makefile
#
# Build the LaTeX technical report.
#
# Usage:
#   make            # build main.pdf
#   make clean      # remove build artifacts
#   make distclean  # remove artifacts + PDF
#
# Notes:
# - Prefers latexmk if available; otherwise uses pdflatex + bibtex.
# - Run from docs/latex/ (this Makefile assumes main.tex is in the same dir).

TEX=main
PDF=$(TEX).pdf

LATEXMK := $(shell command -v latexmk 2>/dev/null)
PDFLATEX := $(shell command -v pdflatex 2>/dev/null)
BIBTEX := $(shell command -v bibtex 2>/dev/null)

.PHONY: all clean distclean

all: $(PDF)

$(PDF): $(TEX).tex references.bib $(wildcard chapters/*.tex)
ifdef LATEXMK
	latexmk -pdf -interaction=nonstopmode -halt-on-error $(TEX).tex
else
ifndef PDFLATEX
	$(error "pdflatex not found; install TeX Live or MikTeX, or install latexmk")
endif
ifndef BIBTEX
	$(error "bibtex not found; install TeX Live or MikTeX")
endif
	pdflatex -interaction=nonstopmode -halt-on-error $(TEX).tex
	bibtex $(TEX)
	pdflatex -interaction=nonstopmode -halt-on-error $(TEX).tex
	pdflatex -interaction=nonstopmode -halt-on-error $(TEX).tex
endif

clean:
ifdef LATEXMK
	latexmk -c
else
	rm -f *.aux *.bbl *.blg *.fdb_latexmk *.fls *.log *.out *.toc *.lof *.lot
endif

distclean: clean
	rm -f $(PDF)
