// Analytic checks for the native ray caster (no Python needed).
#include <cmath>
#include <cstdio>
#include <vector>

#include "drr_native.h"

static int failures = 0;
#define CHECK(cond)                                                     \
    do {                                                                \
        if (!(cond)) {                                                  \
            std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond); \
            ++failures;                                                 \
        }                                                               \
    } while (0)

int main() {
    // A uniform cube of value 1: the line integral through its centre along an
    // axis equals the cube's extent between the first and last voxel centres.
    const int n = 21;
    const double spacing = 2.0;
    std::vector<float> vol(n * n * n, 1.0f);
    const double I[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    const double t[3] = {0, 0, 0};
    const double src[3] = {0, -600, 0};
    const double det[3] = {0, 400, 0};       // one ray straight through the centre
    double out = 0;

    CHECK(drr_render(vol.data(), n, n, n, spacing, I, t, src, det, 1, 500, 700, 4001, 1, &out) == 0);
    const double expected = (n - 1) * spacing;  // 40 mm
    CHECK(std::fabs(out - expected) < 0.1);

    // Translating the volume sideways by more than its half-width makes the ray miss.
    const double t_far[3] = {100, 0, 0};
    CHECK(drr_render(vol.data(), n, n, n, spacing, I, t_far, src, det, 1, 500, 700, 401, 1, &out) == 0);
    CHECK(out == 0.0);

    // Threaded and single-threaded results are identical.
    std::vector<double> dets;
    for (int i = 0; i < 64; ++i) dets.insert(dets.end(), {(i - 32) * 0.5, 400.0, (i % 8) * 0.5});
    std::vector<double> a(64), b(64);
    drr_render(vol.data(), n, n, n, spacing, I, t, src, dets.data(), 64, 500, 700, 256, 1, a.data());
    drr_render(vol.data(), n, n, n, spacing, I, t, src, dets.data(), 64, 500, 700, 256, 4, b.data());
    for (int i = 0; i < 64; ++i) CHECK(a[i] == b[i]);

    // Bad arguments are rejected rather than crashing.
    CHECK(drr_render(nullptr, n, n, n, spacing, I, t, src, det, 1, 500, 700, 10, 1, &out) != 0);
    CHECK(drr_render(vol.data(), 1, n, n, spacing, I, t, src, det, 1, 500, 700, 10, 1, &out) != 0);

    if (failures) {
        std::printf("%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("all native DRR tests passed (%s)\n", drr_version());
    return 0;
}
