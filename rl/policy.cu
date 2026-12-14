#include "policy.hpp"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cmath>
#include <stdexcept>
#include <string>

namespace {
void check(cudaError_t err) {
    if (err != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(err));
}
void check(cublasStatus_t err) {
    if (err != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cuBLAS " + std::to_string(err));
}
struct Buffer {
    float *d;
    explicit Buffer(size_t n) {
        check(cudaMalloc(&d, n * 4));
        check(cudaMemset(d, 0, n * 4));
    }
    ~Buffer() { cudaFree(d); }
    Buffer(const Buffer &) = delete;
    void put(const void *src, size_t n, size_t pos = 0) {
        check(cudaMemcpy(d + pos, src, 4 * n, cudaMemcpyHostToDevice));
    }
};
__device__ float sig(float x) { return 1.f / (1.f + expf(-x)); }

// Each thread owns one recurrent channel for one agent. Layers mix channels
// via GEMM, while recurrence and its adjoint run in temporal order here.
template <bool Backward>
__global__ void scan(int B, int T, int H, const float *reset, const float *x, float *z, float *state,
                     float *y, float *dy, float *dx) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= B * H)
        return;
    float ds = 0;
    for (int j = 0; j < T; j++) {
        int t = Backward ? T - 1 - j : j, k = t * B * H + i;
        float *q = z + (k / H) * 3 * H + i % H;
        float a = q[0], g = sig(q[H]), p = sig(q[2 * H]), v = a >= 0 ? a + .5f : sig(a);
        bool first = reset[k / H] != 0;
        float prev = first ? 0 : state[k];
        if (!Backward) {
            float s = prev + g * (v - prev);
            state[k + B * H] = s;
            y[k] = p * s + (1 - p) * x[k];
        } else {
            float d = dy[k];
            ds += d * p;
            dx[k] = d * (1 - p);
            q[2 * H] = d * (state[k + B * H] - x[k]) * p * (1 - p);
            q[H] = ds * (v - prev) * g * (1 - g);
            q[0] = ds * g * (a >= 0 ? 1 : v * (1 - v));
            ds = first ? 0 : ds * (1 - g);
        }
    }
}

__global__ void objective(int N, int O, float *out, const int *act, const float *old, const float *adv,
                          const float *target, float clip, float entropy) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N)
        return;
    float *row = out + i * O, lp = 0;
    int heads[] = {0, 15, 30, O - 4, O - 1};
    float logp[39], mean[4] = {};
    for (int j = 0; j < 4; j++) {
        int a = heads[j], b = heads[j + 1];
        float m = row[a], sum = 0;
        for (int k = a + 1; k < b; k++)
            m = fmaxf(m, row[k]);
        for (int k = a; k < b; k++)
            sum += expf(row[k] - m);
        for (int k = a; k < b; k++) {
            logp[k] = row[k] - m - logf(sum);
            mean[j] += expf(logp[k]) * logp[k];
        }
        lp += logp[a + act[4 * i + j]];
    }
    float ratio = expf(lp - old[i]);
    bool clipped = adv[i] > 0 ? ratio > 1 + clip : ratio < 1 - clip;
    float dl = clipped ? 0 : -adv[i] * ratio;
    for (int j = 0; j < 4; j++)
        for (int k = heads[j]; k < heads[j + 1]; k++) {
            float p = expf(logp[k]);
            row[k] = (dl * ((k - heads[j] == act[4 * i + j]) - p) + entropy * p * (logp[k] - mean[j])) / N;
        }
    row[O - 1] = (row[O - 1] - target[i]) / N;
}
__global__ void adam(int n, float *w, const float *grad, float *m, float *v, float lr, float c1, float c2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    float g = grad[i];
    m[i] = .9f * m[i] + .1f * g;
    v[i] = .999f * v[i] + .001f * g * g;
    w[i] -= lr * (m[i] / c1) / (sqrtf(v[i] / c2) + 1e-8f);
}
} // namespace

struct Policy::Impl {
    int B, T, I, H, L, O, N, W, iter = 0;
    Buffer w, grad, m, v, obs, reset, x, z, state, out, dx, actions, old, adv, target;
    cublasHandle_t handle;
    Impl(int b, int t, int i, int h, int l, int o, const std::vector<float> &init)
        : B(b), T(t), I(i), H(h), L(l), O(o), N(B * T), W(init.size()), w(W), grad(W), m(W), v(W), obs(N * I),
          reset(N), x(size_t(L + 1) * N * H), z(size_t(L) * 3 * N * H), state(size_t(L) * (N + B) * H),
          out(N * O), dx(2 * N * H), actions(4 * N), old(N), adv(N), target(N) {
        check(cublasCreate(&handle));
        w.put(init.data(), W);
    }
    ~Impl() { cublasDestroy(handle); }
    // Row-major weights [output,input]. cuBLAS sees the transposed storage.
    void linear(float *input, float *output, int offset, int rows, int a, int b) {
        float one = 1, zero = 0;
        check(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, b, rows, a, &one, w.d + offset, a, input, a,
                          &zero, output, b));
    }
    void backward(float *input, float *dout, float *din, int offset, int a, int b, float beta = 0) {
        float one = 1, zero = 0;
        check(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_T, a, b, N, &one, input, a, dout, b, &zero,
                          grad.d + offset, a));
        if (din)
            check(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, a, N, b, &one, w.d + offset, a, dout, b,
                              &beta, din, a));
    }
    int layer(int l) { return (I + O + 3 * l * H) * H; }
    void forward(int start, int steps) {
        int base = start * B, rows = steps * B;
        float *u = x.d + base * H;
        linear(obs.d + base * I, u, 0, rows, I, H);
        for (int l = 0; l < L; l++) {
            float *q = z.d + size_t(l * N + base) * 3 * H;
            linear(u, q, layer(l), rows, H, 3 * H);
            scan<false><<<(B * H + 255) / 256, 256>>>(B, steps, H, reset.d + base, u, q,
                                                      state.d + size_t(l * (N + B) + base) * H, u + N * H,
                                                      nullptr, nullptr);
            u += N * H;
        }
        linear(u, out.d + base * O, I * H, rows, H, O);
    }
    void update(float lr, float clip, float ent) {
        forward(0, T);
        objective<<<(N + 127) / 128, 128>>>(N, O, out.d, (int *)actions.d, old.d, adv.d, target.d, clip, ent);
        float *a = dx.d, *b = a + N * H;
        backward(x.d + size_t(L) * N * H, out.d, a, I * H, H, O);
        for (int l = L - 1; l >= 0; l--) {
            float *u = x.d + size_t(l) * N * H, *q = z.d + size_t(l) * 3 * N * H;
            scan<true><<<(B * H + 255) / 256, 256>>>(B, T, H, reset.d, u, q,
                                                     state.d + size_t(l) * (N + B) * H, nullptr, a, b);
            backward(u, q, b, layer(l), H, 3 * H, 1);
            std::swap(a, b);
        }
        backward(obs.d, a, nullptr, 0, I, H);
        float norm;
        check(cublasSnrm2(handle, W, grad.d, 1, &norm));
        if (!std::isfinite(norm))
            throw std::runtime_error("nonfinite gradient");
        if (norm > 1) {
            float scale = 1 / norm;
            check(cublasSscal(handle, W, &scale, grad.d, 1));
        }
        ++iter;
        adam<<<(W + 255) / 256, 256>>>(W, w.d, grad.d, m.d, v.d, lr, 1 - powf(.9f, iter),
                                       1 - powf(.999f, iter));
        check(cudaGetLastError());
    }
};
Policy::Policy(int b, int t, int i, int h, int l, int o, const std::vector<float> &init)
    : p(new Impl(b, t, i, h, l, o, init)) {}
Policy::~Policy() { delete p; }
void Policy::step(int t, const float *obs, const float *reset, float *output) {
    auto &s = *p;
    if (t == 0)
        for (int l = 0; l < s.L; l++) {
            auto d = s.state.d + size_t(l) * (s.N + s.B) * s.H;
            check(cudaMemcpy(d, d + s.N * s.H, 4 * s.B * s.H, cudaMemcpyDeviceToDevice));
        }
    s.obs.put(obs, s.B * s.I, t * s.B * s.I);
    s.reset.put(reset, s.B, t * s.B);
    s.forward(t, 1);
    check(cudaMemcpy(output, s.out.d + t * s.B * s.O, 4 * s.B * s.O, cudaMemcpyDeviceToHost));
}
// Read the value of the successor without advancing the rollout state.
void Policy::bootstrap(const float *obs, const float *reset, float *out) {
    auto &s = *p;
    Buffer input(s.B * s.I), mask(s.B), tmp(2 * s.B * s.H), q(3 * s.B * s.H), carry(2 * s.B * s.H),
        y(s.B * s.O);
    input.put(obs, s.B * s.I);
    mask.put(reset, s.B);
    float *a = tmp.d, *b = a + s.B * s.H;
    s.linear(input.d, a, 0, s.B, s.I, s.H);
    for (int l = 0; l < s.L; l++) {
        check(cudaMemcpy(carry.d, s.state.d + (size_t(l) * (s.N + s.B) + s.N) * s.H, 4 * s.B * s.H,
                         cudaMemcpyDeviceToDevice));
        s.linear(a, q.d, s.layer(l), s.B, s.H, 3 * s.H);
        scan<false>
            <<<(s.B * s.H + 255) / 256, 256>>>(s.B, 1, s.H, mask.d, a, q.d, carry.d, b, nullptr, nullptr);
        std::swap(a, b);
    }
    s.linear(a, y.d, s.I * s.H, s.B, s.H, s.O);
    check(cudaMemcpy(out, y.d, 4 * s.B * s.O, cudaMemcpyDeviceToHost));
}
void Policy::learn(const int *a, const float *old, const float *adv, const float *returns, float lr,
                   float clip, float ent, int epochs) {
    auto &s = *p;
    s.actions.put(a, 4 * s.N);
    s.old.put(old, s.N);
    s.adv.put(adv, s.N);
    s.target.put(returns, s.N);
    for (int j = 0; j < epochs; j++)
        s.update(lr, clip, ent);
    check(cudaDeviceSynchronize());
}
void Policy::weights(float *out) { check(cudaMemcpy(out, p->w.d, p->W * 4, cudaMemcpyDeviceToHost)); }
