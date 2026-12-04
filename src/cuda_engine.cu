// CUDA engine: weights stay on the device for the whole training session.
// Forward/backward use one thread per output neuron for matvec, and a flat
// kernel for the weight update. All math in double, mirroring the CPU engine.
#include "cuda_engine.h"
#include "model.h"
#include <cuda_runtime.h>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <utility>

#define CK(x) do { if ((x) != cudaSuccess) return false; } while (0)
#define CKV(x) do { if ((x) != cudaSuccess) return; } while (0)

namespace {
// out[i] = act?( B[i] + sum_j W[i*nin+j] * in[j] )
__global__ void matvecKernel(const double* W, const double* B, const double* in, double* out, int nin, int nout) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nout) return;
    double s = B[i];
    const double* w = W + (size_t)i * nin;
    for (int j = 0; j < nin; ++j) s += w[j] * in[j];
    out[i] = s;
}
__global__ void reluKernel(double* a, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && a[i] < 0) a[i] = 0;
}
__global__ void sigmoidKernel(double* a, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] = 1.0 / (1.0 + exp(-a[i]));
}
__global__ void softmaxKernel(double* a, int n) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    double mx = a[0];
    for (int i = 1; i < n; ++i) mx = fmax(mx, a[i]);
    double sum = 0;
    for (int i = 0; i < n; ++i) { a[i] = exp(a[i] - mx); sum += a[i]; }
    for (int i = 0; i < n; ++i) a[i] /= sum;
}
__global__ void deltaOutKernel(double* delta, const double* prob, int label, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) delta[i] = (i == label ? 1.0 : 0.0) - prob[i];
}
// next[j] = actD(aPrev[j]) * sum_i delta[i] * W[i*nin+j]
__global__ void deltaHiddenKernel(const double* W, const double* delta, const double* aPrev, double* next, int nin, int nout, int relu) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= nin) return;
    double s = 0;
    for (int i = 0; i < nout; ++i) s += delta[i] * W[(size_t)i * nin + j];
    double y = aPrev[j];
    next[j] = s * (relu ? (y > 0 ? 1.0 : 0.0) : y * (1.0 - y));
}
__global__ void updateKernel(double* W, const double* delta, const double* aPrev, int nin, int nout, double lr, double wd) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)nin * nout;
    if (idx >= total) return;
    int i = (int)(idx / (size_t)nin);
    int j = (int)(idx % (size_t)nin);
    W[idx] += lr * delta[i] * aPrev[j] - lr * wd * W[idx];
}
__global__ void biasKernel(double* B, const double* delta, int n, double lr) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) B[i] += lr * delta[i];
}
int blocks(int n, int t = 256) { return (n + t - 1) / t; }
} // namespace

struct CudaEngine::Impl {
    std::vector<int> layers;
    bool relu = true;
    std::vector<double*> dW, dB, dActs;
    double* dDelta = nullptr;
    double* dNext = nullptr;
    void freeAll() {
        for (auto p : dW) cudaFree(p);
        for (auto p : dB) cudaFree(p);
        for (auto p : dActs) cudaFree(p);
        cudaFree(dDelta); cudaFree(dNext);
        dW.clear(); dB.clear(); dActs.clear(); dDelta = dNext = nullptr;
    }
    bool forwardDevice() {
        int L = (int)layers.size();
        for (int l = 0; l + 1 < L; ++l) {
            int nin = layers[l], nout = layers[l + 1];
            matvecKernel<<<blocks(nout), 256>>>(dW[l], dB[l], dActs[l], dActs[l + 1], nin, nout);
            if (l + 2 == L) softmaxKernel<<<1, 1>>>(dActs[l + 1], nout);
            else if (relu) reluKernel<<<blocks(nout), 256>>>(dActs[l + 1], nout);
            else sigmoidKernel<<<blocks(nout), 256>>>(dActs[l + 1], nout);
        }
        return cudaGetLastError() == cudaSuccess;
    }
};

CudaEngine::CudaEngine() = default;
CudaEngine::~CudaEngine() { shutdown(); }

std::string CudaEngine::probe() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) return "";
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) return "";
    return std::string(prop.name);
}

bool CudaEngine::init(const Model& m) {
    shutdown();
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) return false;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) return false;
    name_ = prop.name;
    auto impl = new Impl();
    impl->layers = m.layers;
    impl->relu = (m.act == "relu");
    int L = (int)m.layers.size();
    int maxN = 0;
    for (int n : m.layers) maxN = std::max(maxN, n);
    for (int l = 0; l + 1 < L; ++l) {
        double* w = nullptr; double* b = nullptr;
        size_t wn = (size_t)m.layers[l] * m.layers[l + 1];
        if (cudaMalloc(&w, wn * sizeof(double)) != cudaSuccess) { delete impl; return false; }
        if (cudaMalloc(&b, (size_t)m.layers[l + 1] * sizeof(double)) != cudaSuccess) { cudaFree(w); delete impl; return false; }
        std::vector<double> flat;
        flat.reserve(wn);
        for (auto& row : m.W[l]) for (double v : row) flat.push_back(v);
        if (cudaMemcpy(w, flat.data(), wn * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(b, m.B[l].data(), (size_t)m.layers[l + 1] * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaFree(w); cudaFree(b); impl->freeAll(); delete impl; return false;
        }
        impl->dW.push_back(w); impl->dB.push_back(b);
    }
    for (int l = 0; l < L; ++l) {
        double* a = nullptr;
        if (cudaMalloc(&a, (size_t)m.layers[l] * sizeof(double)) != cudaSuccess) { impl->freeAll(); delete impl; return false; }
        impl->dActs.push_back(a);
    }
    if (cudaMalloc(&impl->dDelta, (size_t)maxN * sizeof(double)) != cudaSuccess ||
        cudaMalloc(&impl->dNext, (size_t)maxN * sizeof(double)) != cudaSuccess) { impl->freeAll(); delete impl; return false; }
    impl_ = impl;
    ready_ = true;
    return true;
}

void CudaEngine::trainOne(const double* x, int label, double lr, double wd) {
    if (!ready_ || !impl_) return;
    Impl& im = *impl_;
    int L = (int)im.layers.size();
    CKV(cudaMemcpy(im.dActs[0], x, (size_t)im.layers[0] * sizeof(double), cudaMemcpyHostToDevice));
    if (!im.forwardDevice()) return;
    int noutLast = im.layers.back();
    deltaOutKernel<<<blocks(noutLast), 256>>>(im.dDelta, im.dActs[L - 1], label, noutLast);
    double* delta = im.dDelta;
    double* next = im.dNext;
    for (int l = L - 2; l >= 0; --l) {
        int nin = im.layers[l], nout = im.layers[l + 1];
        if (l > 0) deltaHiddenKernel<<<blocks(nin), 256>>>(im.dW[l], delta, im.dActs[l], next, nin, nout, im.relu ? 1 : 0);
        size_t total = (size_t)nin * nout;
        updateKernel<<<(unsigned)((total + 255) / 256), 256>>>(im.dW[l], delta, im.dActs[l], nin, nout, lr, wd);
        biasKernel<<<blocks(nout), 256>>>(im.dB[l], delta, nout, lr);
        if (l > 0) std::swap(delta, next);
    }
    CKV(cudaDeviceSynchronize());
}

std::vector<double> CudaEngine::forward(const double* x) {
    std::vector<double> out;
    if (!ready_ || !impl_) return out;
    Impl& im = *impl_;
    if (cudaMemcpy(im.dActs[0], x, (size_t)im.layers[0] * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess) return out;
    if (!im.forwardDevice()) return out;
    out.assign(im.layers.back(), 0.0);
    if (cudaMemcpy(out.data(), im.dActs.back(), out.size() * sizeof(double), cudaMemcpyDeviceToHost) != cudaSuccess) return std::vector<double>();
    return out;
}

void CudaEngine::syncTo(Model& m) {
    if (!ready_ || !impl_) return;
    Impl& im = *impl_;
    CKV(cudaDeviceSynchronize());
    int L = (int)im.layers.size();
    for (int l = 0; l + 1 < L; ++l) {
        std::vector<double> flat((size_t)im.layers[l] * im.layers[l + 1]);
        CKV(cudaMemcpy(flat.data(), im.dW[l], flat.size() * sizeof(double), cudaMemcpyDeviceToHost));
        size_t k = 0;
        for (auto& row : m.W[l]) for (double& v : row) v = flat[k++];
        CKV(cudaMemcpy(m.B[l].data(), im.dB[l], (size_t)im.layers[l + 1] * sizeof(double), cudaMemcpyDeviceToHost));
    }
}

void CudaEngine::shutdown() {
    if (impl_) { impl_->freeAll(); delete impl_; impl_ = nullptr; }
    ready_ = false;
}
