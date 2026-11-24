/**
 * @file bench_host_act.cpp
 * @brief Price the host rescale+SiLU pass that the split-rescale head design needs (FINDINGS §72).
 *
 * §71 showed the FP16 array loses precision with large weight magnitudes, and that scaling weights
 * by 1/16 makes the conv exact. The rescale must sit BETWEEN conv and activation, so the host does
 * `y = silu(x * scale)` per affected stage. §72 measured that at 2.56 ms in numpy, which would sink
 * the design — but the real head fuses SiLU into a vectorised OpenMP loop, so this measures the
 * actual implementation instead of a numpy upper bound.
 *
 * Uses the same numerically stable SiLU as detect_head.cpp (x / (1 + exp(-x))), which does not
 * overflow for large negative x the way a naive np.exp does.
 *
 * Build: make CROSS_COMPILE=riscv64-linux-gnu- build/bench_host_act
 * Run:   ./bench_host_act [C H W iters]
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char **argv) {
    struct Geom { int C, H, W; const char *tag; };
    // The head's three scales, for both the 64-wide box branch and the 80-wide class branch.
    const Geom gs[] = {{64, 52, 52, "scale0 cv2"}, {80, 52, 52, "scale0 cv3"},
                       {64, 26, 26, "scale1 cv2"}, {80, 26, 26, "scale1 cv3"},
                       {64, 13, 13, "scale2 cv2"}, {80, 13, 13, "scale2 cv3"}};
    const int iters = argc > 4 ? std::atoi(argv[4]) : 200;
    const float scale = 16.0f;
    std::printf("host rescale(x%g)+SiLU, OpenMP, %d iters\n", scale, iters);
    double total = 0;
    for (const auto &g : gs) {
        const size_t n = static_cast<size_t>(g.C) * g.H * g.W;
        std::vector<float> x(n), y(n);
        for (size_t i = 0; i < n; ++i) x[i] = static_cast<float>((i % 2001)) / 100.0f - 10.0f;
        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) {
#pragma omp parallel for schedule(static)
            for (size_t i = 0; i < n; ++i) {
                const float v = x[i] * scale;
                y[i] = v / (1.0f + std::exp(-v));
            }
        }
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count() / iters;
        total += ms;
        std::printf("  %-11s C=%2d %2dx%-2d %7zu elems  %7.4f ms/call  %6.1f Melem/s\n",
                    g.tag, g.C, g.H, g.W, n, ms, n / (ms * 1000.0));
        if (y[0] == 12345.0f) std::printf("unreachable\n");   // keep the result live
    }
    std::printf("  all six stages: %.4f ms total\n", total);
    return 0;
}
