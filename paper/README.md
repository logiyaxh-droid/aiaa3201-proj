# Paper Source (CVPR 8+2 Format & Full Supplementary)

This directory contains the LaTeX source for:

- **`main.pdf`** (`main.tex`): Standalone **8-page main paper + 2-page references** (10 pages total).
- **`main_with_suppl.pdf`** (`main_with_suppl.tex`): Complete **20-page manuscript + supplementary material** (`sec/X_suppl.tex`).

## Building Locally

Requires `pdflatex` and `bibtex` (TeX Live or MiKTeX) with standard packages (`booktabs`, `multirow`, `makecell`, `colortbl`, `cuted`, `microtype`, `cleveref`).

```bash
cd paper

# Build standalone 8+2 page main paper
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex

# Build full paper + supplementary material
pdflatex -interaction=nonstopmode main_with_suppl.tex
bibtex main_with_suppl
pdflatex -interaction=nonstopmode main_with_suppl.tex
pdflatex -interaction=nonstopmode main_with_suppl.tex
```

## Layout

- `main.tex` / `main_with_suppl.tex`: Top-level entry points (CVPR `cvpr.sty` + `ieeenat_fullname.bst`).
- `preamble.tex`: Shared macros, typography settings, and self-contained `\graphicspath{{fig/}}`.
- `sec/`: Modular sections (`0_abstract.tex`, `1_intro.tex`, `2_related.tex`, `3_benchmark.tex`, `5_method.tex`, `6_experiments.tex`, `7_conclusion.tex`, `X_suppl.tex`).
- `fig/`: Self-contained publication figures (main paper + supplementary) referenced by the manuscript and `teaser.tex`.
