#include "drr_native.h"

#include <algorithm>
#include <cmath>
#include <thread>
#include <vector>

namespace {

struct Volume {
    const float* data;
    int nx, ny, nz;

    float at(int i, int j, int k) const {
        return data[(static_cast<long long>(i) * ny + j) * nz + k];
    }

    // Trilinear interpolation in index space. Samples outside [0, n-1] on any
    // axis return 0, matching scipy.ndimage.map_coordinates(order=1, mode="constant").
    double sample(double x, double y, double z) const {
        if (x < 0 || y < 0 || z < 0 || x > nx - 1 || y > ny - 1 || z > nz - 1) return 0.0;
        int i = std::min(static_cast<int>(x), nx - 2);
        int j = std::min(static_cast<int>(y), ny - 2);
        int k = std::min(static_cast<int>(z), nz - 2);
        const double fx = x - i, fy = y - j, fz = z - k;
        const double c00 = at(i, j, k) * (1 - fx) + at(i + 1, j, k) * fx;
        const double c10 = at(i, j + 1, k) * (1 - fx) + at(i + 1, j + 1, k) * fx;
        const double c01 = at(i, j, k + 1) * (1 - fx) + at(i + 1, j, k + 1) * fx;
        const double c11 = at(i, j + 1, k + 1) * (1 - fx) + at(i + 1, j + 1, k + 1) * fx;
        const double c0 = c00 * (1 - fy) + c10 * fy;
        const double c1 = c01 * (1 - fy) + c11 * fy;
        return c0 * (1 - fz) + c1 * fz;
    }
};

struct Job {
    Volume vol;
    double spacing;
    double Rt[9];     // R transposed (world -> volume rotation)
    double t[3];
    double src[3];
    const double* det;
    double s0, step;
    int n_samples;
    double half[3];   // (n - 1) / 2 per axis: volume centre in index space
};

void cast_range(const Job& job, double* out, int begin, int end) {
    for (int r = begin; r < end; ++r) {
        const double* d = job.det + 3 * r;
        double dir[3] = {d[0] - job.src[0], d[1] - job.src[1], d[2] - job.src[2]};
        const double len = std::sqrt(dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]);
        for (double& c : dir) c /= len;

        // Start point and per-sample step, both mapped straight into voxel index
        // space so the inner loop is just additions.
        double p[3], dp[3];
        for (int a = 0; a < 3; ++a) {
            const double w0 = job.src[a] + dir[a] * job.s0 - job.t[a];
            p[a] = w0;
            dp[a] = dir[a] * job.step;
        }
        double idx[3], didx[3];
        for (int a = 0; a < 3; ++a) {
            idx[a] = (job.Rt[3 * a] * p[0] + job.Rt[3 * a + 1] * p[1] + job.Rt[3 * a + 2] * p[2])
                     / job.spacing + job.half[a];
            didx[a] = (job.Rt[3 * a] * dp[0] + job.Rt[3 * a + 1] * dp[1] + job.Rt[3 * a + 2] * dp[2])
                      / job.spacing;
        }

        double sum = 0.0;
        for (int s = 0; s < job.n_samples; ++s) {
            sum += job.vol.sample(idx[0] + s * didx[0], idx[1] + s * didx[1], idx[2] + s * didx[2]);
        }
        out[r] = sum * job.step;
    }
}

}  // namespace

DRR_API int drr_render(const float* volume, int nx, int ny, int nz, double spacing,
                       const double* R, const double* t, const double* src,
                       const double* det, int n_rays, double s0, double s1,
                       int n_samples, int n_threads, double* out) {
    if (!volume || !R || !t || !src || !det || !out) return 1;
    if (nx < 2 || ny < 2 || nz < 2 || n_rays <= 0 || n_samples < 2 || spacing <= 0) return 2;

    Job job{};
    job.vol = {volume, nx, ny, nz};
    job.spacing = spacing;
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) job.Rt[3 * r + c] = R[3 * c + r];
    for (int a = 0; a < 3; ++a) { job.t[a] = t[a]; job.src[a] = src[a]; }
    job.det = det;
    job.s0 = s0;
    job.step = (s1 - s0) / (n_samples - 1);
    job.n_samples = n_samples;
    job.half[0] = (nx - 1) / 2.0;
    job.half[1] = (ny - 1) / 2.0;
    job.half[2] = (nz - 1) / 2.0;

    unsigned hw = std::thread::hardware_concurrency();
    int threads = n_threads > 0 ? n_threads : static_cast<int>(hw ? hw : 1);
    threads = std::max(1, std::min(threads, n_rays));

    if (threads == 1) {
        cast_range(job, out, 0, n_rays);
        return 0;
    }
    std::vector<std::thread> pool;
    const int chunk = (n_rays + threads - 1) / threads;
    for (int w = 0; w < threads; ++w) {
        const int b = w * chunk, e = std::min(n_rays, b + chunk);
        if (b < e) pool.emplace_back(cast_range, std::cref(job), out, b, e);
    }
    for (auto& th : pool) th.join();
    return 0;
}

DRR_API const char* drr_version() { return "drr_native 0.1.0"; }
