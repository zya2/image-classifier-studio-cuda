// CUDA training/inference engine. Keeps model weights on the GPU for a whole
// training session. When CUDA is not compiled in, or no CUDA device is present
// at runtime, init()/probe() fail and the caller falls back to the CPU engine.
#pragma once
#include <string>
#include <vector>

struct Model;

class CudaEngine {
public:
    CudaEngine();
    ~CudaEngine();
    CudaEngine(const CudaEngine&) = delete;
    CudaEngine& operator=(const CudaEngine&) = delete;

    std::string probe();                    // device name, or "" if unavailable
    bool init(const Model& m);              // upload weights; false -> CPU fallback
    void trainOne(const double* x, int label, double lr, double wd);
    std::vector<double> forward(const double* x);
    void syncTo(Model& m);                  // download weights back into the model
    void shutdown();
    std::string deviceName() const { return name_; }

private:
    struct Impl;
    Impl* impl_ = nullptr;
    std::string name_;
    bool ready_ = false;
};
