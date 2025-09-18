# Color Deconvolution Module

A hybrid implementation that combines a numerically stable core with user-friendly helper APIs.

## Highlights
- Accepts images supplied as NumPy arrays or PIL Images in either 0..255 or 0..1 ranges.
- Cached basis matrices for fast processing after colors are set.
- Sampling helpers (`set_colors_from_image`, `sample_color`) for workflow parity with the Berger et al. plug-in.
- Safe component visualisation (grayscale and cyan/magenta overlays) with divide-by-zero guards.
- Convenience wrapper `deconvolve_colors` plus `export_colors` to persist the three reference vectors.

## Quick Start
```python
from PIL import Image
import numpy as np
from color_deconvolution import ColorDeconvolution, deconvolve_colors

img = Image.open("document.jpg")

cd = ColorDeconvolution()
cd.set_colors(
    paper=(240, 240, 240),
    undesired=(50, 50, 200),
    desired=(30, 30, 30),
)

clean = cd.remove_undesired(img)
components = cd.component_image(img, component="both")
clean.save("document_clean.png")
Image.fromarray(components).save("document_components.png")
```

## Sampling helper
```python
cd = ColorDeconvolution()
cd.set_colors_from_image(
    image=np.asarray(img),
    paper_pos=(10, 10),
    undesired_pos=(120, 80),
    desired_pos=(150, 200),
    sample_size=5,
)
```

## Tests
```
python -m unittest discover -s tests
```

## Requirements
- Python 3.8+
- NumPy
- Pillow (optional, only needed if you work with `PIL.Image` objects)
