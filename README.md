# Flowing Pixels

Load any image and watch it dissolve into motion as pixels get pulled through one of ten
mathematical flow fields, from a turbulent Perlin-noise drift to a black hole with an orbiting
accretion disk, a radial explosion, a vortex, or just plain sine-wave ripples. Everything's
Numba-JIT compiled and parallelized so it stays smooth even as pixels churn.

The best part is time control. A history system captures 60 snapshots a second, so you can
rewind frame by frame and then let go to flow forward again, except now you're branching off in
a new direction, since everything after the point you rewound to gets discarded. Every run ends
up tracing its own diverging path through the same image.

```bash
pip install pygame numpy numba pillow psutil
python main.py
```

Controls: `I` imports an image, `SPACE` starts and stops the flow, `R` restores it, `1` through
`0` switch patterns, scroll adjusts speed, click and drag disturbs the flow by hand, and `F`
toggles a visualization of the flow field itself.
