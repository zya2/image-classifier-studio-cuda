// MLP image classifier core — same algorithm and JSON format as the original HTML version.
// Input: size x size RGB, quantized to 10 levels (0..9)/9. Hidden layers with ReLU (He init)
// or sigmoid (Xavier init), softmax output, cross-entropy SGD with L2 weight decay,
// augmentation = +-1px shift + random horizontal flip, replay from stored samples.
#pragma once
#include <string>
#include <vector>
#include <functional>
#include "json.h"

struct TrainConfig {
    double lr = 0.02;
    int epochs = 20;
    double wd = 0.0001;
    bool aug = true;
    int cap = 30;      // max stored samples per class
    int replay = 20;   // replay samples per epoch
};

struct Sample {
    std::vector<double> x;  // quantized values 0..1 (steps of 1/9)
    int y = 0;
};

struct Model {
    std::string condition;                 // memo only (HTML: condition / legacy title)
    std::string profile = "light";
    std::vector<std::string> classes;      // UTF-8 names
    int size = 12;                         // input is size x size
    std::string fit = "crop";              // crop | stretch
    std::vector<int> layers;               // [size*size*3, hidden..., numClasses]
    std::string act = "relu";              // relu | sigmoid
    std::vector<std::vector<std::vector<double>>> W; // [layer][out][in]
    std::vector<std::vector<double>> B;              // [layer][out]
    TrainConfig train;

    static Model create(const std::vector<int>& hidden, const std::string& actName,
                        int size, const std::string& fit, const std::vector<std::string>& classes);
    std::vector<double> forwardCpu(const std::vector<double>& x) const; // returns softmax probs
    void trainOneCpu(const std::vector<double>& x, int label, double lr, double wd);
    bool isFinite() const;

    Json toJson(const std::vector<Sample>& samples) const;
    static Model fromJson(const Json& j, std::vector<Sample>* outSamples); // throws, validates like HTML
};

int inputDim(int size); // size*size*3

// ---- samples ----
std::string encodeSample(const Sample& s);
Sample decodeSample(const std::string& t);
void enforceCap(std::vector<Sample>& list, int numClasses, int cap, const std::vector<const Sample*>& keep);
std::vector<Sample> pickBalanced(const std::vector<Sample>& pool, int numClasses, int k);
std::vector<double> augmentVec(const std::vector<double>& x, int size);

// ---- images ----
struct Image {
    int w = 0, h = 0;
    std::vector<unsigned char> rgba; // w*h*4, alpha already composited onto white by loader if needed
};
// Resize/crop to size x size and quantize, same approach as the HTML canvas pipeline
// (progressive halving then bilinear to final size).
std::vector<double> imageToVector(const Image& img, int size, const std::string& fit);

// ---- training session (CUDA if available & requested, else CPU) ----
// fresh: samples added this round (already appended to `samples` by caller logic in trainSession)
// trainSession handles: dedupe+append fresh vectors, cap, per-epoch [fresh + balanced replay] shuffled SGD.
// progress(epoch, epochs) is called at epoch boundaries. Returns false if training diverged (model restored by caller via snapshot).
struct TrainResult { double loss = 0; double acc = 0; int freshCount = 0; int replayPerEpoch = 0; bool usedCuda = false; std::string deviceName; };
bool trainSession(Model& m, std::vector<Sample>& samples, const std::vector<std::vector<double>>& freshVecs,
                  int label, const TrainConfig& cfg, TrainResult& result,
                  const std::function<void(int,int)>& progress);
std::vector<double> predict(const Model& m, const std::vector<double>& x, bool preferCuda, bool* usedCuda = nullptr);
std::string cudaDeviceName(); // "" when CUDA unavailable at runtime
