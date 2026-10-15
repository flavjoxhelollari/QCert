# QCert PI presentation

A ten-minute update based on the PI-integrated ACM TIST paper at commit `057bad8cb44521e1f2fc91930b4a7b922c5e9d85`.

- `slides.pdf`: eight main slides plus four backups, in 16:9 format.
- `speaker_notes.md`: ready-to-say script, figure explanations, timing and answers to likely questions.
- `slides.tex`: editable Beamer source.
- `figures/`: unchanged PDFs from the revised paper. Slide 6 uses a LaTeX viewport of the MNIST row of Figure 10; no data or plotted values are changed.
- `QCert_PI_presentation.zip`: full editable presentation project.

Build with a standard TeX Live installation: `bash build.sh`. No simulator, training or QPU execution is involved.

The update distinguishes computational experiments (attacks, CUDA-Q, correlation control), same-observation hardware reanalysis, and visualizations of existing hardware examples. It does not describe a new physical-device campaign. The last paper-editing pass integrated these completed results; it did not execute them again.

All figure numbers and page references refer to the 38-page paper in `../pi-integrated/`. Word reductions compare the two ACM sources with the same TeXcount settings.
