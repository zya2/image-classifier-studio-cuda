#include "model.h"
#include "cuda_engine.h"
#include <cmath>
#include <random>
#include <algorithm>
#include <set>

static std::mt19937& rng() { static std::mt19937 r{ std::random_device{}() }; return r; }
static double randn() {
    static std::normal_distribution<double> nd(0.0, 1.0);
    return nd(rng());
}
static int rndInt(int n) { std::uniform_int_distribution<int> d(0, n - 1); return d(rng()); }
static double quantize(double v) { return std::round(v * 9.0) / 9.0; } // LEVELS=9 in HTML

int inputDim(int size) { return size * size * 3; }

static double actF(const std::string& act, double v) { return act == "relu" ? (v > 0 ? v : 0.0) : 1.0 / (1.0 + std::exp(-v)); }
static double actD(const std::string& act, double y) { return act == "relu" ? (y > 0 ? 1.0 : 0.0) : y * (1.0 - y); }

Model Model::create(const std::vector<int>& hidden, const std::string& actName, int size,
                    const std::string& fit, const std::vector<std::string>& classes) {
    Model m;
    m.classes = classes; m.size = size; m.fit = fit; m.act = actName;
    m.layers.push_back(inputDim(size));
    for (int h : hidden) m.layers.push_back(h);
    m.layers.push_back((int)classes.size());
    for (size_t l = 0; l + 1 < m.layers.size(); ++l) {
        int nin = m.layers[l], nout = m.layers[l + 1];
        bool he = actName == "relu" && l + 2 < m.layers.size();
        double sd = std::sqrt((he ? 2.0 : 1.0) / nin);
        std::vector<std::vector<double>> Wl(nout, std::vector<double>(nin));
        for (auto& row : Wl) for (double& v : row) v = randn() * sd;
        m.W.push_back(std::move(Wl));
        m.B.push_back(std::vector<double>(nout, 0.0));
    }
    return m;
}

// Full forward returning all activations (used by CPU train).
static std::vector<std::vector<double>> forwardAll(const Model& m, const std::vector<double>& x) {
    std::vector<std::vector<double>> acts;
    acts.push_back(x);
    std::vector<double> a = x;
    for (size_t l = 0; l < m.W.size(); ++l) {
        bool last = l + 1 == m.W.size();
        std::vector<double> z(m.W[l].size());
        for (size_t i = 0; i < m.W[l].size(); ++i) {
            double s = m.B[l][i];
            const auto& w = m.W[l][i];
            for (size_t j = 0; j < a.size(); ++j) s += w[j] * a[j];
            z[i] = s;
        }
        if (last) {
            double mx = *std::max_element(z.begin(), z.end());
            double sum = 0; for (double& v : z) { v = std::exp(v - mx); sum += v; }
            for (double& v : z) v /= sum;
            a = z;
        } else {
            for (double& v : z) v = actF(m.act, v);
            a = z;
        }
        acts.push_back(a);
    }
    return acts;
}

std::vector<double> Model::forwardCpu(const std::vector<double>& x) const {
    return forwardAll(*this, x).back();
}

void Model::trainOneCpu(const std::vector<double>& x, int label, double lr, double wd) {
    auto acts = forwardAll(*this, x);
    std::vector<double> delta(acts.back().size());
    for (size_t i = 0; i < delta.size(); ++i) delta[i] = ((int)i == label ? 1.0 : 0.0) - acts.back()[i];
    for (int l = (int)W.size() - 1; l >= 0; --l) {
        const auto& aPrev = acts[l];
        std::vector<double> next;
        if (l > 0) {
            next.assign(aPrev.size(), 0.0);
            for (size_t i = 0; i < W[l].size(); ++i)
                for (size_t j = 0; j < aPrev.size(); ++j) next[j] += delta[i] * W[l][i][j];
            for (size_t j = 0; j < next.size(); ++j) next[j] *= actD(act, aPrev[j]);
        }
        for (size_t i = 0; i < W[l].size(); ++i) {
            double g = lr * delta[i];
            for (size_t j = 0; j < aPrev.size(); ++j) W[l][i][j] += g * aPrev[j] - lr * wd * W[l][i][j];
            B[l][i] += g;
        }
        delta = std::move(next);
    }
}

bool Model::isFinite() const {
    for (auto& Wl : W) for (auto& r : Wl) for (double v : r) if (!std::isfinite(v)) return false;
    for (auto& b : B) for (double v : b) if (!std::isfinite(v)) return false;
    return true;
}

// ---- JSON ----
Json Model::toJson(const std::vector<Sample>& samples) const {
    Json j = Json::makeObj();
    j.obj["condition"] = Json::makeStr(condition);
    j.obj["profile"] = Json::makeStr(profile);
    Json cls = Json::makeArr(); for (auto& c : classes) cls.arr.push_back(Json::makeStr(c)); j.obj["classes"] = cls;
    j.obj["size"] = Json::makeNum(size);
    j.obj["fit"] = Json::makeStr(fit);
    Json lay = Json::makeArr(); for (int v : layers) lay.arr.push_back(Json::makeNum(v)); j.obj["layers"] = lay;
    j.obj["act"] = Json::makeStr(act);
    Json Wj = Json::makeArr();
    for (auto& Wl : W) { Json lj = Json::makeArr(); for (auto& r : Wl) { Json rj = Json::makeArr(); for (double v : r) rj.arr.push_back(Json::makeNum(v)); lj.arr.push_back(rj); } Wj.arr.push_back(lj); }
    j.obj["W"] = Wj;
    Json Bj = Json::makeArr();
    for (auto& b : B) { Json rj = Json::makeArr(); for (double v : b) rj.arr.push_back(Json::makeNum(v)); Bj.arr.push_back(rj); }
    j.obj["B"] = Bj;
    Json tr = Json::makeObj();
    tr.obj["lr"] = Json::makeNum(train.lr); tr.obj["epochs"] = Json::makeNum(train.epochs);
    tr.obj["wd"] = Json::makeNum(train.wd); tr.obj["aug"] = Json::makeBool(train.aug);
    tr.obj["cap"] = Json::makeNum(train.cap); tr.obj["replay"] = Json::makeNum(train.replay);
    j.obj["train"] = tr;
    Json sj = Json::makeArr(); for (auto& s : samples) sj.arr.push_back(Json::makeStr(encodeSample(s))); j.obj["samples"] = sj;
    return j;
}

static bool validNames(const std::vector<std::string>& a) {
    if (a.size() < 2 || a.size() > 20) return false;
    std::set<std::string> seen;
    for (auto& n : a) { if (n.empty() || !seen.insert(n).second) return false; }
    return true;
}

Model Model::fromJson(const Json& j, std::vector<Sample>* outSamples) {
    auto bad = [](const std::string& m) -> std::runtime_error { return std::runtime_error(m); };
    if (!j.isObj()) throw bad("形式が違います");
    Model m;
    const Json* act = j.find("act");
    if (!act || (act->str != "relu" && act->str != "sigmoid")) throw bad("活性化関数が不明です");
    m.act = act->str;
    const Json* sz = j.find("size");
    if (!sz || sz->type != Json::Num || sz->num < 4 || sz->num != std::floor(sz->num)) throw bad("size は4以上の整数です");
    m.size = (int)sz->num;
    const Json* fit = j.find("fit");
    if (!fit || (fit->str != "crop" && fit->str != "stretch")) throw bad("fit が不明です");
    m.fit = fit->str;
    if (j.has("condition")) m.condition = j.at("condition").asStr();
    else if (j.has("title")) m.condition = j.at("title").asStr();
    if (j.has("profile")) m.profile = j.at("profile").asStr("light");
    const Json* lay = j.find("layers");
    if (!lay || lay->type != Json::Arr) throw bad("layers がありません");
    for (auto& v : lay->arr) { if (v.type != Json::Num || v.num <= 0) throw bad("各層のノード数は正の整数です"); m.layers.push_back((int)v.num); }
    if (j.has("classes")) { for (auto& v : j.at("classes").arr) m.classes.push_back(v.asStr()); }
    else if (!m.layers.empty() && m.layers.back() == 2) m.classes = { "False", "True" };
    if (!validNames(m.classes)) throw bad("classes は空欄・重複なしで2〜20個入れてください");
    int n = inputDim(m.size), k = (int)m.classes.size();
    if (m.layers.size() < 2 || m.layers.front() != n || m.layers.back() != k) throw bad("入力/出力の数が合いません");
    const Json* W = j.find("W"); const Json* B = j.find("B");
    if (!W || !B || W->arr.size() != m.layers.size() - 1 || B->arr.size() != W->arr.size()) throw bad("層の数が合いません");
    for (size_t l = 0; l < W->arr.size(); ++l) {
        if ((int)W->arr[l].arr.size() != m.layers[l + 1] || (int)B->arr[l].arr.size() != m.layers[l + 1]) throw bad("層のサイズが合いません");
        std::vector<std::vector<double>> Wl;
        for (auto& r : W->arr[l].arr) {
            if ((int)r.arr.size() != m.layers[l]) throw bad("重みの列数が合いません");
            std::vector<double> row;
            for (auto& v : r.arr) { if (v.type != Json::Num || !std::isfinite(v.num)) throw bad("数値でない値があります"); row.push_back(v.num); }
            Wl.push_back(std::move(row));
        }
        m.W.push_back(std::move(Wl));
        std::vector<double> brow;
        for (auto& v : B->arr[l].arr) { if (v.type != Json::Num || !std::isfinite(v.num)) throw bad("数値でない値があります"); brow.push_back(v.num); }
        m.B.push_back(std::move(brow));
    }
    if (j.has("train")) {
        const Json& t = j.at("train");
        if (t.find("lr")) m.train.lr = t.at("lr").asNum(m.train.lr);
        if (t.find("epochs")) m.train.epochs = (int)t.at("epochs").asNum(m.train.epochs);
        if (t.find("wd")) m.train.wd = t.at("wd").asNum(m.train.wd);
        if (t.find("aug")) m.train.aug = t.at("aug").asBool(m.train.aug);
        if (t.find("cap")) m.train.cap = (int)t.at("cap").asNum(m.train.cap);
        if (t.find("replay")) m.train.replay = (int)t.at("replay").asNum(m.train.replay);
    }
    if (outSamples) {
        outSamples->clear();
        if (j.has("samples")) for (auto& t : j.at("samples").arr) {
            if (t.type != Json::Str || (int)t.str.size() != n + 1) throw bad("samples の形式が違います");
            outSamples->push_back(decodeSample(t.str));
        }
    }
    return m;
}

// ---- samples ----
std::string encodeSample(const Sample& s) {
    std::string out;
    // label as one base36 char, like the HTML version
    int y = s.y;
    out += (char)(y < 10 ? '0' + y : 'a' + (y - 10));
    for (double v : s.x) out += (char)('0' + (int)std::round(v * 9.0));
    return out;
}
Sample decodeSample(const std::string& t) {
    Sample s;
    char c = t[0];
    s.y = (c >= '0' && c <= '9') ? c - '0' : (c >= 'a' && c <= 'z' ? c - 'a' + 10 : 0);
    for (size_t i = 1; i < t.size(); ++i) s.x.push_back((t[i] - '0') / 9.0);
    return s;
}
void enforceCap(std::vector<Sample>& list, int numClasses, int cap, const std::vector<const Sample*>& keep) {
    std::set<const Sample*> keepSet(keep.begin(), keep.end());
    std::vector<std::vector<const Sample*>> recent(numClasses), older(numClasses);
    for (auto& s : list) (keepSet.count(&s) ? recent[s.y] : older[s.y]).push_back(&s);
    std::set<const Sample*> removed;
    for (int c = 0; c < numClasses; ++c) {
        int excess = (int)(recent[c].size() + older[c].size()) - cap;
        for (auto* group : { &older[c], &recent[c] }) {
            while (excess > 0 && !group->empty()) {
                int i = rndInt((int)group->size());
                removed.insert((*group)[i]);
                (*group)[i] = group->back(); group->pop_back();
                --excess;
            }
        }
    }
    if (!removed.empty()) {
        std::vector<Sample> out;
        for (auto& s : list) if (!removed.count(&s)) out.push_back(s);
        list = std::move(out);
    }
}
std::vector<Sample> pickBalanced(const std::vector<Sample>& pool, int numClasses, int k) {
    std::vector<Sample> out;
    if (!k || pool.empty()) return out;
    std::vector<std::vector<Sample>> b(numClasses);
    for (auto& s : pool) if (s.y < numClasses) b[s.y].push_back(s);
    for (auto& g : b) std::shuffle(g.begin(), g.end(), rng());
    while ((int)out.size() < k) {
        bool any = false;
        for (int d = 0; d < numClasses && (int)out.size() < k; ++d)
            if (!b[d].empty()) { out.push_back(b[d].back()); b[d].pop_back(); any = true; }
        if (!any) break;
    }
    return out;
}
std::vector<double> augmentVec(const std::vector<double>& x, int size) {
    int dx = rndInt(3) - 1, dy = rndInt(3) - 1;
    bool flip = (rndInt(2) == 0);
    std::vector<double> o(x.size());
    auto cl = [size](int v) { return std::min(size - 1, std::max(0, v)); };
    for (int r = 0; r < size; ++r) for (int c = 0; c < size; ++c) {
        int sr = cl(r - dy); int sc = cl(c - dx); if (flip) sc = size - 1 - sc;
        for (int k = 0; k < 3; ++k) o[(r * size + c) * 3 + k] = x[(sr * size + sc) * 3 + k];
    }
    return o;
}

// ---- image -> vector: bilinear resize with progressive halving ----
static void bilinear(const unsigned char* src, int sw, int sh, int sx0, int sy0, int sww, int shh,
                     std::vector<double>& dstRGB, int dw, int dh) {
    dstRGB.assign((size_t)dw * dh * 3, 0.0);
    for (int y = 0; y < dh; ++y) {
        double fy = sy0 + (y + 0.5) * shh / dh - 0.5;
        int y0 = (int)std::floor(fy); double wy = fy - y0;
        int ya = std::min(sh - 1, std::max(0, y0)), yb = std::min(sh - 1, std::max(0, y0 + 1));
        if (y0 < 0) { ya = yb = 0; } if (y0 >= sh) { ya = yb = sh - 1; }
        for (int x = 0; x < dw; ++x) {
            double fx = sx0 + (x + 0.5) * sww / dw - 0.5;
            int x0 = (int)std::floor(fx); double wx = fx - x0;
            int xa = std::min(sw - 1, std::max(0, x0)), xb = std::min(sw - 1, std::max(0, x0 + 1));
            if (x0 < 0) { xa = xb = 0; } if (x0 >= sw) { xa = xb = sw - 1; }
            for (int k = 0; k < 3; ++k) {
                double v00 = src[((size_t)ya * sw + xa) * 4 + k], v01 = src[((size_t)ya * sw + xb) * 4 + k];
                double v10 = src[((size_t)yb * sw + xa) * 4 + k], v11 = src[((size_t)yb * sw + xb) * 4 + k];
                double v = (v00 * (1 - wx) + v01 * wx) * (1 - wy) + (v10 * (1 - wx) + v11 * wx) * wy;
                dstRGB[((size_t)y * dw + x) * 3 + k] = v / 255.0;
            }
        }
    }
}
std::vector<double> imageToVector(const Image& img, int size, const std::string& fit) {
    int sx0 = 0, sy0 = 0, sww = img.w, shh = img.h;
    if (fit == "crop") { int s = std::min(img.w, img.h); sx0 = (img.w - s) / 2; sy0 = (img.h - s) / 2; sww = shh = s; }
    // progressive halving on byte buffers (approx. of the HTML canvas pipeline)
    std::vector<unsigned char> cur = img.rgba;
    int cw = sww, ch = shh;
    // extract crop region first when halving is needed
    if ((cw > size * 2 || ch > size * 2) && (sx0 || sy0 || sww != img.w || shh != img.h)) {
        std::vector<unsigned char> crop((size_t)sww * shh * 4);
        for (int y = 0; y < shh; ++y) std::copy_n(&img.rgba[((size_t)(sy0 + y) * img.w + sx0) * 4], (size_t)sww * 4, &crop[(size_t)y * sww * 4]);
        cur = std::move(crop); sx0 = sy0 = 0;
    }
    int curW = cw, curH = ch;
    const unsigned char* srcPtr = cur.data();
    std::vector<unsigned char> stage;
    while (curW > size * 2 || curH > size * 2) {
        int nw = std::max(size, (curW + 1) / 2), nh = std::max(size, (curH + 1) / 2);
        std::vector<double> tmp;
        bilinear(srcPtr, curW, curH, 0, 0, curW, curH, tmp, nw, nh);
        stage.assign((size_t)nw * nh * 4, 255);
        for (size_t i = 0; i < (size_t)nw * nh; ++i) for (int k = 0; k < 3; ++k) stage[i * 4 + k] = (unsigned char)std::round(std::min(1.0, std::max(0.0, tmp[i * 3 + k])) * 255.0);
        cur = stage; srcPtr = cur.data(); curW = nw; curH = nh;
    }
    std::vector<double> out;
    bilinear(srcPtr, curW, curH, 0, 0, curW, curH, out, size, size);
    for (double& v : out) v = quantize(v);
    return out;
}

// ---- training session ----
bool trainSession(Model& m, std::vector<Sample>& samples, const std::vector<std::vector<double>>& freshVecs,
                  int label, const TrainConfig& cfg, TrainResult& result,
                  const std::function<void(int,int)>& progress) {
    int numClasses = (int)m.classes.size();
    // dedupe + append fresh
    std::set<std::string> known;
    for (auto& s : samples) known.insert(encodeSample(s));
    std::vector<const Sample*> freshPtrs;
    std::vector<Sample> fresh;
    for (auto& x : freshVecs) {
        Sample s; s.x = x; s.y = label;
        if (known.insert(encodeSample(s)).second) fresh.push_back(s);
    }
    std::set<std::string> freshEnc;
    for (auto& s : fresh) freshEnc.insert(encodeSample(s));
    for (auto& s : fresh) samples.push_back(s);
    std::vector<const Sample*> keep;
    for (auto& s : samples) if (freshEnc.count(encodeSample(s))) keep.push_back(&s);
    enforceCap(samples, numClasses, cfg.cap, keep);
    // rebuild fresh list by encoding (some may have been capped out)
    std::vector<Sample> freshKept;
    std::vector<Sample> pool;
    for (auto& s : samples) (freshEnc.count(encodeSample(s)) ? freshKept : pool).push_back(s);
    result.freshCount = (int)freshKept.size();
    result.replayPerEpoch = std::min(cfg.replay, (int)pool.size());

    CudaEngine gpu;
    result.usedCuda = gpu.init(m);
    if (result.usedCuda) result.deviceName = gpu.deviceName();

    for (int e = 0; e < cfg.epochs; ++e) {
        std::vector<Sample> round = freshKept;
        auto rep = pickBalanced(pool, numClasses, cfg.replay);
        round.insert(round.end(), rep.begin(), rep.end());
        std::shuffle(round.begin(), round.end(), rng());
        for (auto& s : round) {
            std::vector<double> x = cfg.aug ? augmentVec(s.x, m.size) : s.x;
            if (result.usedCuda) gpu.trainOne(x.data(), s.y, cfg.lr, cfg.wd);
            else m.trainOneCpu(x, s.y, cfg.lr, cfg.wd);
        }
        if (result.usedCuda) gpu.syncTo(m);
        if (!m.isFinite()) { if (result.usedCuda) gpu.shutdown(); return false; }
        if (progress) progress(e + 1, cfg.epochs);
    }
    if (result.usedCuda) gpu.shutdown();
    // evaluate on stored samples (CPU)
    if (!samples.empty()) {
        double loss = 0; int ok = 0;
        for (auto& s : samples) {
            auto o = m.forwardCpu(s.x);
            loss -= std::log(std::max(o[s.y], 1e-12));
            if (std::max_element(o.begin(), o.end()) - o.begin() == s.y) ++ok;
        }
        result.loss = loss / samples.size();
        result.acc = (double)ok / samples.size();
    }
    return true;
}

std::vector<double> predict(const Model& m, const std::vector<double>& x, bool preferCuda, bool* usedCuda) {
    if (usedCuda) *usedCuda = false;
    if (preferCuda) {
        CudaEngine gpu;
        if (gpu.init(m)) {
            auto o = gpu.forward(x.data());
            gpu.shutdown();
            if (usedCuda) *usedCuda = true;
            return o;
        }
    }
    return m.forwardCpu(x);
}
std::string cudaDeviceName() {
    CudaEngine gpu; return gpu.probe();
}
