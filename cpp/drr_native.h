// Native DRR ray caster: perspective line integrals through a CT volume.
// Exposed with a plain C ABI so Python can load it with ctypes (no build-time
// Python dependency), and usable directly from C++.
#pragma once

#if defined(_WIN32)
#define DRR_API extern "C" __declspec(dllexport)
#else
#define DRR_API extern "C" __attribute__((visibility("default")))
#endif

// volume   : float32, C order, shape (nx, ny, nz), indexed [x][y][z]
// spacing  : isotropic voxel size, mm
// R, t     : volume -> world pose (row-major 3x3, mm); p_world = R p_vol + t
// src      : X-ray source position (world, mm), 3 values
// det      : detector pixel centres (world, mm), n_rays * 3 values
// s0, s1   : sample the ray between these distances from the source (mm)
// n_samples: samples per ray (trilinear interpolation, zero outside the volume)
// n_threads: worker threads (<= 0 means hardware concurrency)
// out      : n_rays line integrals
// Returns 0 on success, non-zero on bad arguments.
DRR_API int drr_render(const float* volume, int nx, int ny, int nz, double spacing,
                       const double* R, const double* t, const double* src,
                       const double* det, int n_rays, double s0, double s1,
                       int n_samples, int n_threads, double* out);

DRR_API const char* drr_version();
