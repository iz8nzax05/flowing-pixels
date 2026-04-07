# Flowing Pixels

Load any image and watch it dissolve into motion — pixels pulled through 10 different mathematical flow fields. Rewind time to any point, then flow forward again in a new direction.

---

## Flow patterns

| # | Pattern | How it moves |
|---|---------|--------------|
| 1 | **Perlin Noise** | Organic, turbulent flow using custom Numba-JIT Perlin noise |
| 2 | **Spiral** | Rotational flow with radius-based angle offset |
| 3 | **Zero Gravity** | No ambient flow — mouse drag is the only force |
| 4 | **Gravity Well** | All pixels pulled toward center, inverse-distance weighted |
| 5 | **Wind** | Directional sweep with Perlin-noise variation |
| 6 | **Explosion** | Radial outward burst with time-based expansion |
| 7 | **Black Hole** | Central orb with accretion disk ring — Gaussian falloff, orbital rotation |
| 8 | **Vortex** | Rotating tangential flow, strength falls off with distance |
| 9 | **Shock Wave** | Repeating expanding pulses from center — Gaussian pulse front |
| 10 | **Wavy Lines** | Horizontal sine waves with cross-axis variation |

---

## Time control

The history system captures 60 snapshots per second. Rewind frame-by-frame, then let go — from that point, all future history is discarded and a new branch begins. Every session generates a unique diverging path through the same image.

---

## Features

- Load any PNG or JPG image
- 10 Numba-JIT flow field patterns, all parallelized with `prange()`
- Branching history — rewind to any frame and fork a new direction
- Mouse drag interacts with Zero Gravity mode
- Velocity diffusion for fluid-like pixel interaction
- Flow field visualization toggle
- Resizable/fullscreen window

---

## Running it

```bash
pip install pygame numpy numba pillow psutil
python main.py
```

Controls: `I` import image · `SPACE` start/stop · `R` restore · `1–0` patterns · scroll wheel speed · click+drag disturb · `F` flow viz

---

## Structure

```
main.py            # App loop, input, UI (726 lines)
flow_fields.py     # 10 Numba-JIT flow field generators (463 lines)
pixel_manager.py   # Pixel advection, velocity diffusion, history system (428 lines)
image_loader.py    # Image loading and grid conversion (95 lines)
preset_selector.py # Pattern selection UI (140 lines)
slider.py          # UI slider widget (110 lines)
```

**~1,960 lines.**
