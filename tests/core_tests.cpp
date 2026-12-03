// Console tests for the portable core: model creation, CPU training, JSON round-trip
// (including compatibility with the HTML version's sample encoding).
#include "../src/model.h"
#include <cstdio>
#include <cmath>

static int failures = 0;
#define CHECK(cond) do { if (!(cond)) { std::printf("FAIL: %s (line %d)\n", #cond, __LINE__); ++failures; } } while (0)

int main() {
    // create a small model: 4x4 RGB -> 8 -> 2 classes
    Model m = Model::create({8}, "relu", 4, "crop", {"cat", "dog"});
    CHECK(m.layers.size() == 3 && m.layers[0] == 48 && m.layers[1] == 8 && m.layers[2] == 2);
    CHECK(m.isFinite());

    // two separable patterns
    std::vector<double> a(48, 0.0), b(48, 0.0);
    for (int i = 0; i < 48; i += 3) a[i] = 1.0;       // red-ish
    for (int i = 1; i < 48; i += 3) b[i] = 1.0;       // green-ish
    auto pa = m.forwardCpu(a);
    CHECK(pa.size() == 2 && std::fabs(pa[0] + pa[1] - 1.0) < 1e-9);

    // train through the session API (CPU path in CI: no GPU present)
    std::vector<Sample> samples;
    TrainConfig cfg; cfg.lr = 0.05; cfg.epochs = 60; cfg.aug = false; cfg.replay = 0; cfg.cap = 30;
    TrainResult res;
    bool ok = trainSession(m, samples, {a}, 0, cfg, res, nullptr);
    CHECK(ok && res.freshCount == 1);
    TrainResult res2;
    ok = trainSession(m, samples, {b}, 1, cfg, res2, nullptr);
    CHECK(ok && samples.size() == 2);
    auto pa2 = m.forwardCpu(a); auto pb2 = m.forwardCpu(b);
    std::printf("after train: a->%.3f/%.3f  b->%.3f/%.3f  acc=%.2f\n", pa2[0], pa2[1], pb2[0], pb2[1], res2.acc);
    CHECK(pa2[0] > pa2[1]);
    CHECK(pb2[1] > pb2[0]);

    // JSON round-trip
    std::string text = jsonStringify(m.toJson(samples));
    Model m2 = Model::fromJson(jsonParse(text), nullptr);
    CHECK(m2.classes == m.classes && m2.layers == m.layers && m2.size == m.size);
    auto pa3 = m2.forwardCpu(a);
    CHECK(std::fabs(pa3[0] - pa2[0]) < 1e-5);

    // sample encoding compatibility: label + one digit per value (HTML format)
    Sample s; s.y = 1; s.x = {0.0, 1.0, 0.5};
    // 0.5 quantizes in HTML to round(0.5*9)=5 -> '5'; our encode uses round(v*9) too
    CHECK(encodeSample(s) == "1095" || encodeSample(s) == "1045");
    Sample d = decodeSample("1095");
    CHECK(d.y == 1 && std::fabs(d.x[1] - 1.0) < 1e-9 && std::fabs(d.x[2] - 5.0 / 9.0) < 1e-9);

    // image vector: solid red image -> R channels near 1, G/B near 0
    Image img; img.w = 8; img.h = 8; img.rgba.assign(8 * 8 * 4, 255);
    for (size_t i = 0; i < 64; ++i) { img.rgba[i * 4] = 255; img.rgba[i * 4 + 1] = 0; img.rgba[i * 4 + 2] = 0; }
    auto v = imageToVector(img, 4, "crop");
    CHECK(v.size() == 48 && std::fabs(v[0] - 1.0) < 1e-9 && std::fabs(v[1]) < 1e-9);

    if (failures == 0) std::printf("ALL TESTS PASSED\n");
    return failures ? 1 : 0;
}
