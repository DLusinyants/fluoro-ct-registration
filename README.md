# Fluoroscopy-to-CT Registration

2D/3D rigid registration of a CT volume to intraoperative fluoroscopy, the step
that lets a navigation system put a preoperative CT plan onto the patient on the
table. The project renders digitally reconstructed radiographs (DRRs) from CT by
perspective ray casting, compares them to fluoroscopy shots, and searches for
the 6-DOF pose that makes them match.

![Biplane registration result](docs/registration.png)

## What it does

- **DRR rendering** (`drrreg/drr.py`): perspective ray casting through the CT
  with trilinear interpolation, using a C-arm model (source-to-axis and
  source-to-detector distances, detector pitch, gantry angle).
- **Multithreaded C++ ray caster** (`cpp/`): the same renderer in C++17 with
  `std::thread`, exposed through a C ABI and loaded from Python with `ctypes`.
  It is used automatically once built, and the tests check it against the
  NumPy path.
- **Similarity metrics** (`drrreg/registration.py`): normalised
  cross-correlation and gradient correlation. Gradient correlation is the
  default because it ignores the intensity offset between real fluoroscopy and
  DRRs.
- **Biplane optimisation**: AP and lateral views are scored together. One view
  alone can't pin down depth along the beam; two roughly orthogonal views can.
- **Coarse-to-fine search**: Powell's method on a downsampled detector first,
  then at full resolution.
- **Accuracy reporting**: target registration error (TRE) at pedicle and
  vertebral body landmarks, the points that matter for screw placement.
- **Digital lumbar phantom** (`drrreg/phantom.py`): three lumbar levels with
  cortical shell, cancellous core, pedicles, lamina and spinous processes. The
  ground-truth pose is known, so accuracy can be measured exactly.

## Results

From a random initial misalignment of a few degrees and millimetres, with
noise added to the "fluoroscopy" images:

```
mean TRE before   : 5.92 mm
mean TRE after    : 0.01 mm  (max 0.02 mm)
similarity (GC)   : 0.9955
```

Validated against the digital phantom with known ground truth. Next for
clinical images: scatter, beam hardening, detector distortion (see the C-arm
distortion project) and patient motion.

## C++ acceleration

```bash
cmake -S cpp -B build
cmake --build build --config Release     # puts the library inside drrreg/
ctest --test-dir build -C Release        # analytic C++ tests
python examples/benchmark.py
```

On a 2-core machine with a 96³ volume and 160 samples per ray:

```
  detector   numpy ms    C++ ms  speed-up  max rel diff
     64^2       52.2       5.8      9.0x      1.34e-07
    128^2      224.9      14.9     15.1x      1.28e-07
    256^2     1214.2      68.7     17.7x      1.37e-07
```

The full biplane registration demo drops from 27.7 s to 3.4 s. Choose a
backend with `render_drr(..., backend="native" | "numpy" | "auto")`.

## Usage

```bash
pip install -r requirements.txt
python examples/run_demo.py --out results
pytest
```

```python
from drrreg import CArmGeometry, make_spine_phantom, render_drr, register

vol = make_spine_phantom(size=64, spacing=1.5)
views = [CArmGeometry(gantry_deg=0), CArmGeometry(gantry_deg=90)]
fixed = [render_drr(vol, 1.5, [0, 0, 0, 0, 0, 0], g) for g in views]
result = register(fixed, views, vol, 1.5, init_params=[3, -2, 2, 4, -4, 3])
print(result.params)   # ~[0, 0, 0, 0, 0, 0]
```

## Conventions

- Pose parameters are `[rx, ry, rz, tx, ty, tz]` in degrees and millimetres,
  mapping volume coordinates to world: `p_world = R @ p_volume + t`.
- Volumes are indexed `volume[x, y, z]` with isotropic spacing in mm.
- Gantry angle 0 is AP; 90 is lateral.

## Possible next steps

- Load real CT from DICOM and real fluoroscopy frames.
- Port the C++ ray caster to the GPU (CUDA) for real-time rates at full detector resolution.
- Add a learned initialisation so registration works from larger misalignments.

## License

MIT
