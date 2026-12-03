// C ABI over CudaEngine, exported from cuda_engine.dll.
// Used by the Electron edition through FFI (koffi) from the main process.
#include "cuda_engine.h"
#include "model.h"
#include <cstring>

#ifdef _WIN32
#define ICS_EXPORT __declspec(dllexport)
#else
#define ICS_EXPORT
#endif

namespace {
struct Session {
    CudaEngine eng;
    Model model;
};
} // namespace

extern "C" {

// Returns 1 and writes the device name (NUL-terminated) when a CUDA device is usable.
ICS_EXPORT int ics_available(char* buf, int len) {
    CudaEngine e;
    std::string name = e.probe();
    if (name.empty()) return 0;
    if (buf && len > 0) {
        std::strncpy(buf, name.c_str(), (size_t)len - 1);
        buf[len - 1] = '\0';
    }
    return 1;
}

// Create a session with weights uploaded to the GPU. Returns nullptr on failure
// (no CUDA device) so the caller can fall back to CPU/JS.
ICS_EXPORT void* ics_create(int nLayers, const int* layers, const double* flatW, const double* flatB, int relu) {
    if (!layers || nLayers < 2 || !flatW || !flatB) return nullptr;
    auto* s = new Session();
    Model& m = s->model;
    m.layers.assign(layers, layers + nLayers);
    m.act = relu ? "relu" : "sigmoid";
    m.classes.assign((size_t)layers[nLayers - 1], "c"); // names unused by the engine
    size_t wk = 0, bk = 0;
    for (int l = 0; l + 1 < nLayers; ++l) {
        std::vector<std::vector<double>> Wl;
        for (int i = 0; i < layers[l + 1]; ++i) {
            Wl.emplace_back(flatW + wk, flatW + wk + layers[l]);
            wk += (size_t)layers[l];
        }
        m.W.push_back(std::move(Wl));
        m.B.emplace_back(flatB + bk, flatB + bk + layers[l + 1]);
        bk += (size_t)layers[l + 1];
    }
    if (!s->eng.init(m)) { delete s; return nullptr; }
    return s;
}

ICS_EXPORT void ics_train_one(void* sess, const double* x, int label, double lr, double wd) {
    if (sess) static_cast<Session*>(sess)->eng.trainOne(x, label, lr, wd);
}

ICS_EXPORT void ics_forward(void* sess, const double* x, double* outProbs) {
    if (!sess || !outProbs) return;
    auto o = static_cast<Session*>(sess)->eng.forward(x);
    for (size_t i = 0; i < o.size(); ++i) outProbs[i] = o[i];
}

// Download the current weights back into flat buffers (same layout as ics_create).
ICS_EXPORT void ics_download(void* sess, double* flatW, double* flatB) {
    if (!sess) return;
    auto* s = static_cast<Session*>(sess);
    s->eng.syncTo(s->model);
    size_t wk = 0, bk = 0;
    for (size_t l = 0; l < s->model.W.size(); ++l) {
        for (auto& row : s->model.W[l]) for (double v : row) flatW[wk++] = v;
        for (double v : s->model.B[l]) flatB[bk++] = v;
    }
}

ICS_EXPORT void ics_destroy(void* sess) {
    if (!sess) return;
    auto* s = static_cast<Session*>(sess);
    s->eng.shutdown();
    delete s;
}

} // extern "C"
