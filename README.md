# phd_presentation

Presentation covering my background and work during the PhD: parametric stellarator geometry (jax-sbgeom),
deterministic neutronics (jax-sn) and integration as graph operations (cottax).

**Slides:** https://timobogaarts.github.io/phd_presentation/ (arrow keys to step; best in Chrome, 1920 × 1080).

Built with [Quarto](https://quarto.org) + reveal.js:

```bash
quarto render index.qmd      # -> index.html
quarto preview index.qmd     # live
quarto publish gh-pages index.qmd --no-prompt   # update the GitHub Pages site
```

The animations are Manim scenes in `anim/` (`anim/render.sh`), the generated figures come from the scripts in `figures/`.
