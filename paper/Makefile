.PHONY: all figures pdf clean overleaf

PYTHON ?= python3

all: figures pdf

figures:
	MPLCONFIGDIR=/tmp/matplotlib $(PYTHON) generate_figures.py

pdf: see_what_i_see.tex references.bib fig1_bypass_and_vestigialization.pdf fig2_7b_cover_story_and_w1_split.pdf fig3_split_brain_latent_addressing.pdf fig4_cross_tokenizer_showdown.pdf
	pdflatex -interaction=nonstopmode see_what_i_see.tex
	bibtex see_what_i_see
	pdflatex -interaction=nonstopmode see_what_i_see.tex
	pdflatex -interaction=nonstopmode see_what_i_see.tex

overleaf:
	zip -j see_what_i_see_overleaf.zip \
		see_what_i_see.tex \
		references.bib \
		fig1_bypass_and_vestigialization.pdf \
		fig2_7b_cover_story_and_w1_split.pdf \
		fig3_split_brain_latent_addressing.pdf \
		fig4_cross_tokenizer_showdown.pdf

clean:
	rm -f *.aux *.bbl *.blg *.log *.out *.toc *.fls *.fdb_latexmk
