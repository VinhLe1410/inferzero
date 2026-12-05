#include "base/src/log.h"
#include "base/zero/clrt.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr int C = 8192, nv = 32, nk = 16, head = 128, Di = nv * head;
constexpr int max_rows = 3, ab_width = 2 * nv, state_size = nv * head * head;
constexpr float eps = 1e-6f;
static_assert(C == (2 * nk + nv) * head);

enum class Path { base, direct, deferred };

std::vector<float> fixture(int n, std::uint32_t seed, float scale, float offset = 0.0f) {
    std::vector<float> v(n);
    for (float& x : v) {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        x = offset + (static_cast<int>(seed >> 16) - 32768) * (scale / 32768.0f);
    }
    return v;
}

int env_int(const char* name, int fallback) {
    const char* value = std::getenv(name);
    return value ? std::atoi(value) : fallback;
}

struct Snapshot {
    std::vector<float> conv, gates, output, verified_state, settled_state, settled_history;
};

struct Stage {
    ClRt& rt;
    std::vector<cl_mem> buffers;
    const std::vector<float> raw_qkv = fixture(max_rows * C, 11, 0.5f);
    const std::vector<float> old_history = fixture(3 * C, 23, 0.3f);
    const cl_mem qkv_seed = buffer(max_rows * C, raw_qkv.data());
    const cl_mem ab_seed = upload(fixture(max_rows * ab_width, 17, 2.0f));
    const cl_mem history_seed = buffer(3 * C, old_history.data());
    const cl_mem state_seed = upload(fixture(state_size, 29, 0.05f));
    const cl_mem cw = upload(fixture(4 * C, 31, 0.25f));
    const cl_mem bias = upload(fixture(nv, 37, 0.5f));
    const cl_mem ssm_a = upload(fixture(nv, 41, 0.2f, -0.3f));

    const cl_mem big = buffer(max_rows * C), gb = buffer(max_rows * ab_width);
    const cl_mem conv_out = buffer(max_rows * C), output = buffer(max_rows * Di);
    const cl_mem qkvin = buffer(max_rows * C), xin = buffer(max_rows * C);
    const cl_mem abin = buffer(max_rows * ab_width);
    const cl_mem history = buffer(3 * C), conv_pre = buffer(3 * C);
    cl_mem S = buffer(state_size), S_next = buffer(state_size);

    const int ct = std::max(1, env_int("ARC_CT", 1));
    cl_program plain_program, conv_program, recur_program;
    cl_kernel gates, conv, update, recur;

    Stage(ClRt& runtime, const std::string& kernel_dir) : rt(runtime) {
        const std::string source = read_file(kernel_dir + "/ops.cl");
        const std::string opts = std::string("-cl-std=CL3.0 -cl-mad-enable") + (rt.sg8 ? "" : " -DNO_SG8");
        const std::string large = " -cl-intel-256-GRF-per-thread";
        const int pf = std::clamp(env_int("ARC_GDN_PF", 1), 1, 8);
        const int l1pf = std::clamp(env_int("ARC_GDN_L1PF", zrt::integrated() ? 0 : 2), 0, 64);
        const bool fuse2 = pf == 1 && env_int("ARC_GDN_FUSE2", 0) != 0;
        plain_program = rt.build(source, opts);
        conv_program = rt.build(source, opts + " -DCT=" + std::to_string(ct) +
                                          (env_int("ARC_CONV_GRF", 0) == 256 ? large : ""));
        recur_program = rt.build(source, opts + large +
                                           (pf > 1 ? " -DGDN_PF=" + std::to_string(pf) : "") +
                                           (l1pf > 1 ? " -DGDN_L1PF=" + std::to_string(l1pf) : "") +
                                           (fuse2 ? " -DGDN_FUSE2" : ""));
        gates = rt.kernel(plain_program, "gdn_gates");
        conv = rt.kernel(conv_program, "gdn_conv");
        update = rt.kernel(plain_program, "conv_state_update");
        recur = rt.kernel(recur_program, "gdn_recur");
        std::printf("Device: %s\nConv: %s\nRecur: %s\n", rt.device_id.c_str(), conv_program->opts.c_str(),
                    recur_program->opts.c_str());
    }

    ~Stage() {
        for (cl_kernel k : {gates, conv, update, recur}) clReleaseKernel(k);
        for (cl_program p : {plain_program, conv_program, recur_program}) clReleaseProgram(p);
        for (cl_mem b : buffers) clReleaseMemObject(b);
    }

    cl_mem buffer(size_t count, const float* data = nullptr) {
        return buffers.emplace_back(rt.buffer(CL_MEM_READ_WRITE, count * sizeof(float), data));
    }

    cl_mem upload(const std::vector<float>& data) { return buffer(data.size(), data.data()); }

    void copy(cl_mem src, cl_mem dst, size_t count) const {
        CL_CHECK(clEnqueueCopyBuffer(rt.queue, src, dst, 0, 0, count * sizeof(float), 0, nullptr, nullptr));
    }

    void finish() const { CL_CHECK(clFinish(rt.queue)); }

    std::vector<float> read(cl_mem src, size_t count) const {
        std::vector<float> data(count);
        CL_CHECK(clEnqueueReadBuffer(rt.queue, src, CL_TRUE, 0, count * sizeof(float), data.data(), 0, nullptr, nullptr));
        return data;
    }

    void reset(Path path, int T, bool poison = false) const {
        if (poison) {
            const float sentinel = std::numeric_limits<float>::quiet_NaN();
            for (cl_mem b : {big, gb, conv_out, output, qkvin, xin, abin, conv_pre, S_next}) {
                CL_CHECK(clEnqueueFillBuffer(rt.queue, b, &sentinel, sizeof sentinel, 0, b->size, 0, nullptr, nullptr));
            }
        }
        copy(qkv_seed, path == Path::base ? big : qkvin, T * C);
        copy(ab_seed, path == Path::base ? gb : abin, T * ab_width);
        copy(history_seed, history, 3 * C);
        copy(state_seed, S, state_size);
        finish();
    }

    void launch(cl_kernel kernel, size_t global, size_t local) const {
        CL_CHECK(clEnqueueNDRangeKernel(rt.queue, kernel, 1, nullptr, &global, &local, 0, nullptr, nullptr));
    }

    void update_history(cl_mem qkv, int rows) const {
        set_args(update, 0, qkv, history, C, rows);
        launch(update, C, 256);
    }

    void recurrence(cl_mem x, cl_mem ab, int rows) const {
        set_args(recur, 0, x, C, ab, nk, nv, S, rows, output, S_next);
        launch(recur, nv * head, 64);
    }

    void verify(Path path, int T) const {
        const cl_mem qkv = path == Path::base ? big : qkvin;
        const cl_mem ab = path == Path::base ? gb : abin;
        const cl_mem x = path == Path::base ? conv_out : xin;
        const int n = T * ab_width;
        set_args(gates, 0, ab, bias, ssm_a, nv, n);
        launch(gates, (n + 255) / 256 * 256, 256);

        set_args(conv, 0, qkv, history, cw, C, nk, T, eps, x);
        const size_t global[] = {C / head * 16, static_cast<size_t>(1 + (T - 1) / ct)}, local[] = {64, 1};
        CL_CHECK(clEnqueueNDRangeKernel(rt.queue, conv, 2, nullptr, global, local, 0, nullptr, nullptr));

        if (path != Path::deferred) copy(history, conv_pre, 3 * C);
        if (path == Path::base) {
            copy(qkv, qkvin, T * C);
            copy(x, xin, T * C);
            copy(ab, abin, n);
        }
        if (path != Path::deferred) update_history(qkv, T);
        recurrence(x, ab, T);
    }

    void settle(Path path, int T, int keep) {
        if (keep < T) {
            recurrence(xin, abin, keep);
            if (path != Path::deferred) copy(conv_pre, history, 3 * C);
        }
        if (keep < T || path == Path::deferred) update_history(qkvin, keep);
        std::swap(S, S_next);
    }

    Snapshot checked_trial(Path path, int T, int keep, const Snapshot* ref) {
        reset(path, T, true);
        verify(path, T);
        Snapshot s{read(xin, T * C), read(abin, T * ab_width), read(output, T * Di),
                   read(S_next, state_size), {}, {}};
        same("journal qkv", std::vector<float>(raw_qkv.begin(), raw_qkv.begin() + T * C), read(qkvin, T * C));
        if (path != Path::deferred) same("backed-up history", old_history, read(conv_pre, 3 * C));
        same("verify history", expected_history(path == Path::deferred ? 0 : T), read(history, 3 * C));

        settle(path, T, keep);
        s.settled_state = read(S, state_size);
        s.settled_history = read(history, 3 * C);
        same("settled output vs verify", s.output, read(output, T * Di));
        same("settled history", expected_history(keep), s.settled_history);
        same("unchanged start state", read(state_seed, state_size), read(S_next, state_size));
        if (keep == T) same("accepted state vs verify", s.verified_state, s.settled_state);

        if (ref) {
            same("verify conv output", ref->conv, s.conv);
            same("verify gates", ref->gates, s.gates);
            same("verify recurrent output", ref->output, s.output);
            same("verify recurrent state", ref->verified_state, s.verified_state);
            same("settled recurrent state", ref->settled_state, s.settled_state);
            same("settled history vs base", ref->settled_history, s.settled_history);
        }
        std::swap(S, S_next);
        return s;
    }

    std::vector<float> expected_history(int keep) const {
        std::vector<float> rows(old_history.begin() + keep * C, old_history.end());
        rows.insert(rows.end(), raw_qkv.begin(), raw_qkv.begin() + keep * C);
        return rows;
    }

    static void same(const char* name, const std::vector<float>& a, const std::vector<float>& b) {
        if (a.size() != b.size()) throw std::runtime_error(std::string(name) + ": size mismatch");
        for (size_t i = 0; i < a.size(); ++i) {
            if (!std::isfinite(a[i]) || !std::isfinite(b[i]) || std::memcmp(&a[i], &b[i], sizeof(float)) != 0) {
                char msg[160];
                std::snprintf(msg, sizeof msg, "%s[%zu]: %a != %a or non-finite", name, i, a[i], b[i]);
                throw std::runtime_error(msg);
            }
        }
    }

    double timed_trial(Path path, int T, int keep) {
        reset(path, T);
        using Clock = std::chrono::steady_clock;
        const auto start = Clock::now();
        verify(path, T);
        settle(path, T, keep);
        finish();
        const auto stop = Clock::now();
        std::swap(S, S_next);
        return std::chrono::duration<double, std::micro>(stop - start).count();
    }
};

double median(std::vector<double>& values) {
    std::sort(values.begin(), values.end());
    const size_t mid = values.size() / 2;
    return values.size() % 2 ? values[mid] : (values[mid - 1] + values[mid]) * 0.5;
}

} // namespace

int main(int argc, char** argv) try {
    const int blocks = argc > 2 ? std::atoi(argv[2]) : 100;
    if (argc > 3 || blocks < 1) throw std::runtime_error("usage: gdn [base/zero/kernels [ABBA-blocks]]");
    ClRt rt;
    if (!rt.init()) return 1;
    Stage stage(rt, argc > 1 ? argv[1] : "base/zero/kernels");
    std::puts("Inputs: synthetic QKV and raw alpha/beta preloaded into the selected destination before timing.");
    std::puts("Omitted: input norm, QKV/alpha/beta/Z projections, downstream norm/output, other layers and verifier head/decision.");
    std::puts("Scope: one layer, one sequence; verify and settlement submitted together, timed through the final queue wait.");

    for (int T : {2, 3}) {
        for (int keep = T; keep >= 1; --keep) {
            std::printf("T=%d keep=%d (%s)\n", T, keep, keep == T ? "accept all" : "rollback and replay");
            const auto ref = stage.checked_trial(Path::base, T, keep, nullptr);
            if (keep < T) {
                const auto prefix = stage.checked_trial(Path::base, keep, keep, nullptr);
                Stage::same("settled state vs prefix-only pass", prefix.verified_state, ref.settled_state);
            }
            stage.checked_trial(Path::direct, T, keep, &ref);
            stage.checked_trial(Path::deferred, T, keep, &ref);
            std::puts("  Bitwise checks passed for all stage outputs and states.");

            for (Path path : {Path::direct, Path::deferred}) {
                std::vector<double> a, b, delta;
                for (int i = -6; i < blocks; ++i) {
                    const double a1 = stage.timed_trial(Path::base, T, keep);
                    const double b1 = stage.timed_trial(path, T, keep);
                    const double b2 = stage.timed_trial(path, T, keep);
                    const double a2 = stage.timed_trial(Path::base, T, keep);
                    if (i < 0) continue;
                    a.insert(a.end(), {a1, a2});
                    b.insert(b.end(), {b1, b2});
                    delta.push_back(((b1 + b2) - (a1 + a2)) * 0.5);
                }
                std::printf("  %s n=%d ABBA blocks: base %.3f us, candidate %.3f us, paired delta %+.3f us (medians)\n",
                            path == Path::direct ? "direct" : "direct + deferred history", blocks,
                            median(a), median(b), median(delta));
            }
        }
    }
    return 0;
} catch (const std::exception& e) {
    LOG_ERR("gdn: %s\n", e.what());
    return 1;
}
