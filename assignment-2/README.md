# CS156 Assignment 2 — Individual Cat Identification Pipeline

This directory contains the code, figures, and LaTeX source for the CS156 Second Pipeline Assignment (*Individual Cat Identification from Personal Photos Using Unsupervised Representations and Transfer Learning*).

## Repository Contents

| File / Directory | Description |
| :--- | :--- |
| `implementation.ipynb` | End-to-end experimental notebook covering RetinaNet cropping, data augmentation, Naive PCA, Convolutional Autoencoder, Frozen ResNet50 1-shot matching, Linear Head fine-tuning, and unfrozen `layer4` fine-tuning. |
| `labeler.html` | Lightweight browser-based annotation tool built to manually label the 116 RetinaNet cat crops into Cats 1–4 or skipped false positives (`labels.json`). |
| `assignment-2.tex` | LaTeX source (APA 7 format) for the written assignment report. |
| `assignment-2.pdf` | Compiled PDF of the final written report. |
| `pipeline.html` | Source HTML/SVG diagram used to render the full pipeline architecture figure (`assets/pipeline.png`). |
| `make_reference_figure.py` | Script used to generate the 4-panel reference cat figure (`assets/reference_cats.jpg`). |
| `assets/` | All report figures, including the reference cats, pipeline diagram, labeler screenshot, Conv AE activation comparison, 2D PCA embedding projections, and exported notebook plots (`assets/nb/`). |
| `pyproject.toml` & `uv.lock` | Python dependency specification and lockfile managed with `uv` (PyTorch, torchvision, scikit-learn, matplotlib, Pillow, NumPy). |
| `references.bib` | BibTeX entries for cited works. |
