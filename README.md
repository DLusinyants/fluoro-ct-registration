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
- **Synthetic spine phantom** (`drrreg/phantom.py`): three lumbar levels with
  cortical shell, cancellous core, pedicles, lamina and spinous processes, so
  everything runs without patient data.

## Results

From a random initial misalignment of a few degrees and millimetres, with
noise added to the "fluoroscopy" images:

```
mean TRE before   : 5.92 mm
mean TRE after    : 0.01 mm  (max 0.02 mm)
similarity (GC)   : 0.9955
```

This is a best case: the phantom is synthetic and the fixed images are rendered
by the same projector. Real data adds scatter, beam hardening, detector
distortion (see the C-arm distortion project) and patient motion.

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
- Move the ray caster to the GPU (CUDA or OpenCL) for real-time speeds.
- Add a learned initialisation so registration works from larger misalignments.

## License

MIT
