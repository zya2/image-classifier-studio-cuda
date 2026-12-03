// Used when the build has no CUDA toolkit (ENABLE_CUDA=OFF): everything falls back to CPU.
#include "cuda_engine.h"
#include "model.h"

struct CudaEngine::Impl {};
CudaEngine::CudaEngine() = default;
CudaEngine::~CudaEngine() = default;
std::string CudaEngine::probe() { return ""; }
bool CudaEngine::init(const Model&) { return false; }
void CudaEngine::trainOne(const double*, int, double, double) {}
std::vector<double> CudaEngine::forward(const double*) { return {}; }
void CudaEngine::syncTo(Model&) {}
void CudaEngine::shutdown() {}
