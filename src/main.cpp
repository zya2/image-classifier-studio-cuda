// Image Classifier Studio (CUDA) - Win32 GUI port of the HTML version.
// Same model, same training algorithm, same JSON format.
// Training/inference run on the CUDA engine when an NVIDIA GPU is present, else CPU.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <commdlg.h>
#include <shellapi.h>
#include <wincodec.h>
#include <string>
#include <vector>
#include <memory>
#include <thread>
#include <algorithm>
#include <cmath>
#include <cwctype>
#include "model.h"

#pragma comment(lib, "comdlg32.lib")
#pragma comment(lib, "shell32.lib")
#pragma comment(lib, "windowscodecs.lib")
#pragma comment(lib, "ole32.lib")

// ---------- UTF-8 <-> UTF-16 ----------
static std::wstring toWide(const std::string& s) {
    if (s.empty()) return L"";
    int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), nullptr, 0);
    std::wstring w(n, 0);
    MultiByteToWideChar(CP_UTF8, 0, s.data(), (int)s.size(), &w[0], n);
    return w;
}
static std::string toUtf8(const std::wstring& w) {
    if (w.empty()) return "";
    int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), nullptr, 0, nullptr, nullptr);
    std::string s(n, 0);
    WideCharToMultiByte(CP_UTF8, 0, w.data(), (int)w.size(), &s[0], n, nullptr, nullptr);
    return s;
}
static std::wstring trimW(const std::wstring& s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == L' ' || s[a] == L'\t' || s[a] == L'\r' || s[a] == L'\n' || s[a] == L'　')) ++a;
    while (b > a && (s[b - 1] == L' ' || s[b - 1] == L'\t' || s[b - 1] == L'\r' || s[b - 1] == L'\n' || s[b - 1] == L'　')) --b;
    return s.substr(a, b - a);
}

// ---------- globals ----------
static HINSTANCE g_inst = nullptr;
static HWND g_main = nullptr, g_preview = nullptr, g_status = nullptr;
static HFONT g_font = nullptr, g_bigFont = nullptr;
static std::unique_ptr<Model> g_model;
static std::vector<Sample> g_samples;
static std::vector<std::wstring> g_queue;      // selected image paths
static Image g_current; static bool g_hasImage = false;
static std::vector<unsigned char> g_previewBgra; // top-down BGRA of g_current
static std::string g_undoJson;
static bool g_busy = false;
static std::vector<HWND> g_actions;            // controls disabled while training

enum {
    ID_PROFILE = 101, ID_COND, ID_CLASSES, ID_ADDCLASS,
    ID_SIZE, ID_FIT, ID_HIDDEN, ID_ACT,
    ID_LR, ID_EPOCHS, ID_WD, ID_AUG, ID_CAP, ID_REPLAY,
    ID_CREATE, ID_LOADJSON,
    ID_OPENIMG, ID_CLEARIMG, ID_PREDICT, ID_RESULTLIST, ID_CUDAINFO, ID_QUEUEINFO,
    ID_DATASETINFO, ID_UNDO, ID_RESETDS,
    ID_SAVEJSON, ID_COPYJSON, ID_PASTEJSON, ID_CLEARMODEL,
    ID_TRAINBTN0 = 200, // .. +19
};
#define WM_TRAIN_PROGRESS (WM_APP + 1)
#define WM_TRAIN_DONE     (WM_APP + 2)

static HWND Ctl(int id) { return GetDlgItem(g_main, id); }
static std::wstring getText(HWND h) {
    int n = GetWindowTextLengthW(h);
    std::wstring w(n + 1, 0);
    GetWindowTextW(h, &w[0], n + 1);
    w.resize(n);
    return w;
}
static void setText(HWND h, const std::wstring& s) { SetWindowTextW(h, s.c_str()); }
static void setTextU(HWND h, const std::string& s) { setText(h, toWide(s)); }
static double getDouble(int id, double def) {
    try { return std::stod(getText(Ctl(id))); } catch (...) { return def; }
}
static int getInt(int id, int def) {
    try { return std::stoi(getText(Ctl(id))); } catch (...) { return def; }
}
static void setStatus(const std::wstring& s) { setText(g_status, s); }
static void setStatusU(const std::string& s) { setTextU(g_status, s); }

static HWND mk(const wchar_t* cls, const wchar_t* txt, DWORD style, int x, int y, int w, int h, int id, bool action = false) {
    HWND win = CreateWindowExW(0, cls, txt, WS_CHILD | WS_VISIBLE | style, x, y, w, h, g_main, (HMENU)(INT_PTR)id, g_inst, nullptr);
    SendMessageW(win, WM_SETFONT, (WPARAM)g_font, TRUE);
    if (action) g_actions.push_back(win);
    return win;
}
static HWND label(const wchar_t* txt, int x, int y, int w) {
    return mk(L"STATIC", txt, SS_LEFT, x, y, w, 18, 0);
}

// ---------- WIC image loading (JPG/PNG, alpha composited on white) ----------
static bool loadImageWIC(const std::wstring& path, Image& out) {
    IWICImagingFactory* fac = nullptr;
    if (FAILED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&fac)))) return false;
    IWICBitmapDecoder* dec = nullptr;
    bool ok = false;
    if (SUCCEEDED(fac->CreateDecoderFromFilename(path.c_str(), nullptr, GENERIC_READ, WICDecodeMetadataCacheOnLoad, &dec))) {
        IWICBitmapFrameDecode* frame = nullptr;
        if (SUCCEEDED(dec->GetFrame(0, &frame))) {
            IWICFormatConverter* conv = nullptr;
            if (SUCCEEDED(fac->CreateFormatConverter(&conv)) &&
                SUCCEEDED(conv->Initialize(frame, GUID_WICPixelFormat32bppBGRA, WICBitmapDitherTypeNone, nullptr, 0, WICBitmapPaletteTypeCustom))) {
                UINT w = 0, h = 0;
                conv->GetSize(&w, &h);
                std::vector<unsigned char> bgra((size_t)w * h * 4);
                if (w && h && SUCCEEDED(conv->CopyPixels(nullptr, w * 4, (UINT)bgra.size(), bgra.data()))) {
                    out.w = (int)w; out.h = (int)h;
                    out.rgba.assign((size_t)w * h * 4, 255);
                    for (size_t i = 0; i < (size_t)w * h; ++i) {
                        double a = bgra[i * 4 + 3] / 255.0;
                        out.rgba[i * 4 + 0] = (unsigned char)std::round(bgra[i * 4 + 2] * a + 255 * (1 - a));
                        out.rgba[i * 4 + 1] = (unsigned char)std::round(bgra[i * 4 + 1] * a + 255 * (1 - a));
                        out.rgba[i * 4 + 2] = (unsigned char)std::round(bgra[i * 4 + 0] * a + 255 * (1 - a));
                        out.rgba[i * 4 + 3] = 255;
                    }
                    ok = true;
                }
                conv->Release();
            }
            frame->Release();
        }
        dec->Release();
    }
    fac->Release();
    return ok;
}

// ---------- UI state helpers ----------
static std::vector<std::string> uiClassNames() {
    std::wstring all = getText(Ctl(ID_CLASSES));
    std::vector<std::string> out;
    std::wstring line;
    for (size_t i = 0; i <= all.size(); ++i) {
        if (i == all.size() || all[i] == L'\n') {
            std::wstring t = trimW(line);
            if (!t.empty()) out.push_back(toUtf8(t));
            line.clear();
        } else if (all[i] != L'\r') line += all[i];
    }
    return out;
}
static void setUiClassNames(const std::vector<std::string>& names) {
    std::wstring s;
    for (size_t i = 0; i < names.size(); ++i) { if (i) s += L"\r\n"; s += toWide(names[i]); }
    setText(Ctl(ID_CLASSES), s);
}
static std::vector<std::string> outNames() {
    if (g_model) return g_model->classes;
    auto n = uiClassNames();
    return n.empty() ? std::vector<std::string>{"True", "False"} : n;
}
static TrainConfig uiTrainConfig() {
    TrainConfig c;
    c.lr = getDouble(ID_LR, 0.02);
    c.epochs = std::max(1, getInt(ID_EPOCHS, 20));
    c.wd = getDouble(ID_WD, 0.0001);
    c.aug = SendMessageW(Ctl(ID_AUG), CB_GETCURSEL, 0, 0) == 0;
    c.cap = std::max(1, getInt(ID_CAP, 30));
    c.replay = std::max(0, getInt(ID_REPLAY, 20));
    return c;
}
static void applyTrainConfigToUi(const TrainConfig& c) {
    wchar_t buf[64];
    swprintf_s(buf, L"%g", c.lr); setText(Ctl(ID_LR), buf);
    swprintf_s(buf, L"%d", c.epochs); setText(Ctl(ID_EPOCHS), buf);
    swprintf_s(buf, L"%g", c.wd); setText(Ctl(ID_WD), buf);
    SendMessageW(Ctl(ID_AUG), CB_SETCURSEL, c.aug ? 0 : 1, 0);
    swprintf_s(buf, L"%d", c.cap); setText(Ctl(ID_CAP), buf);
    swprintf_s(buf, L"%d", c.replay); setText(Ctl(ID_REPLAY), buf);
}
static void refreshTrainButtons() {
    auto names = outNames();
    for (int i = 0; i < 20; ++i) {
        HWND b = Ctl(ID_TRAINBTN0 + i);
        if (i < (int)names.size()) {
            setTextU(b, names[i]);
            ShowWindow(b, SW_SHOW);
        } else ShowWindow(b, SW_HIDE);
    }
}
static void refreshDatasetInfo() {
    if (!g_model) { setText(Ctl(ID_DATASETINFO), L"モデルがありません"); return; }
    std::vector<int> cnt(g_model->classes.size(), 0);
    for (auto& s : g_samples) if (s.y < (int)cnt.size()) cnt[s.y]++;
    std::wstring msg = L"保存済み " + std::to_wstring(g_samples.size()) + L"枚（上限 " + std::to_wstring(uiTrainConfig().cap) + L"枚/ラベル）\r\n";
    for (size_t i = 0; i < g_model->classes.size(); ++i) {
        if (i) msg += L"  ";
        msg += toWide(g_model->classes[i]) + L":" + std::to_wstring(cnt[i]);
    }
    setText(Ctl(ID_DATASETINFO), msg);
}
static void refreshPreview() {
    g_previewBgra.clear();
    if (g_hasImage) {
        g_previewBgra.assign((size_t)g_current.w * g_current.h * 4, 255);
        for (size_t i = 0; i < (size_t)g_current.w * g_current.h; ++i) {
            g_previewBgra[i * 4 + 0] = g_current.rgba[i * 4 + 2];
            g_previewBgra[i * 4 + 1] = g_current.rgba[i * 4 + 1];
            g_previewBgra[i * 4 + 2] = g_current.rgba[i * 4 + 0];
            g_previewBgra[i * 4 + 3] = 255;
        }
    }
    InvalidateRect(g_preview, nullptr, TRUE);
}
static void setBusy(bool b) {
    g_busy = b;
    for (HWND h : g_actions) EnableWindow(h, !b);
}

// ---------- model JSON ----------
static std::string serializeModel() {
    TrainConfig c = uiTrainConfig();
    g_model->train = c;
    g_model->condition = toUtf8(getText(Ctl(ID_COND)));
    const wchar_t* profs[] = { L"light", L"standard", L"high" };
    int pi = (int)SendMessageW(Ctl(ID_PROFILE), CB_GETCURSEL, 0, 0);
    g_model->profile = pi >= 0 && pi < 3 ? toUtf8(profs[pi]) : "light";
    return jsonStringify(g_model->toJson(g_samples));
}
static bool adoptJson(const std::string& text, std::wstring& err) {
    try {
        Json j = jsonParse(text);
        std::vector<Sample> samples;
        Model m = Model::fromJson(j, &samples);
        g_model.reset(new Model(std::move(m)));
        g_samples = std::move(samples);
        // reflect into UI
        setTextU(Ctl(ID_COND), g_model->condition);
        setUiClassNames(g_model->classes);
        wchar_t buf[64];
        swprintf_s(buf, L"%d", g_model->size); setText(Ctl(ID_SIZE), buf);
        std::wstring hidden;
        for (size_t i = 1; i + 1 < g_model->layers.size(); ++i) { if (i > 1) hidden += L","; hidden += std::to_wstring(g_model->layers[i]); }
        setText(Ctl(ID_HIDDEN), hidden);
        SendMessageW(Ctl(ID_FIT), CB_SETCURSEL, g_model->fit == "crop" ? 0 : 1, 0);
        SendMessageW(Ctl(ID_ACT), CB_SETCURSEL, g_model->act == "relu" ? 0 : 1, 0);
        int pi = g_model->profile == "standard" ? 1 : g_model->profile == "high" ? 2 : 0;
        SendMessageW(Ctl(ID_PROFILE), CB_SETCURSEL, pi, 0);
        applyTrainConfigToUi(g_model->train);
        refreshTrainButtons(); refreshDatasetInfo();
        return true;
    } catch (const std::exception& e) {
        err = toWide(e.what());
        return false;
    }
}

// ---------- actions ----------
static std::vector<int> parseHidden() {
    std::wstring s = getText(Ctl(ID_HIDDEN));
    std::vector<int> out;
    std::wstring part;
    for (size_t i = 0; i <= s.size(); ++i) {
        if (i == s.size() || s[i] == L',') {
            std::wstring t = trimW(part);
            if (t.empty()) return {};
            try { int v = std::stoi(t); if (v <= 0) return {}; out.push_back(v); } catch (...) { return {}; }
            part.clear();
        } else part += s[i];
    }
    return out;
}
static void doCreateModel() {
    auto names = uiClassNames();
    if (names.size() < 2 || names.size() > 20) { setStatus(L"分類ラベルは2〜20件で、すべて異なる名前を入力してください。"); return; }
    { std::vector<std::string> sorted = names; std::sort(sorted.begin(), sorted.end());
      if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) { setStatus(L"分類ラベルに重複があります。"); return; } }
    int size = getInt(ID_SIZE, 0);
    if (size < 4) { setStatus(L"入力サイズには4以上の整数を入力してください。"); return; }
    auto hidden = parseHidden();
    if (hidden.empty()) { setStatus(L"隠れ層のノード数は正の整数をカンマで区切って入力してください。"); return; }
    std::string fit = SendMessageW(Ctl(ID_FIT), CB_GETCURSEL, 0, 0) == 0 ? "crop" : "stretch";
    std::string act = SendMessageW(Ctl(ID_ACT), CB_GETCURSEL, 0, 0) == 0 ? "relu" : "sigmoid";
    if (!g_samples.empty()) {
        bool mismatch = (int)g_samples[0].x.size() != inputDim(size) || (g_model && ((int)g_model->classes.size() != (int)names.size() || g_model->fit != fit));
        if (mismatch) { setStatus(L"記憶したサンプルと構造が合いません。先に「サンプルを削除」を押してください。"); return; }
    }
    if (g_model) {
        if (MessageBoxW(g_main, L"学習済みの重みを初期化します。保存済みのサンプルは引き継がれます。", L"モデルを作成", MB_YESNO | MB_ICONQUESTION) != IDYES) return;
    }
    Model m = Model::create(hidden, act, size, fit, names);
    m.condition = toUtf8(getText(Ctl(ID_COND)));
    m.train = uiTrainConfig();
    const wchar_t* profs[] = { L"light", L"standard", L"high" };
    int pi = (int)SendMessageW(Ctl(ID_PROFILE), CB_GETCURSEL, 0, 0);
    m.profile = pi >= 0 && pi < 3 ? toUtf8(profs[pi]) : "light";
    g_model.reset(new Model(std::move(m)));
    g_undoJson.clear();
    refreshTrainButtons(); refreshDatasetInfo();
    setStatus(L"モデルを作成しました（構造: " + toWide([&] { std::string s; for (size_t i = 0; i < g_model->layers.size(); ++i) { if (i) s += " -> "; s += std::to_string(g_model->layers[i]); } return s; }()) + L"）");
}

static void setImages(const std::vector<std::wstring>& files) {
    if (files.empty()) return;
    Image img;
    size_t firstOk = files.size();
    for (size_t i = 0; i < files.size(); ++i) if (loadImageWIC(files[i], img)) { firstOk = i; break; }
    if (firstOk == files.size()) { setStatus(L"画像を開けませんでした。JPG / PNGで試してください。"); return; }
    g_current = img; g_hasImage = true;
    g_queue.assign(files.begin() + (long)firstOk, files.end());
    if ((int)g_queue.size() > 200) g_queue.resize(200);
    refreshPreview();
    setText(Ctl(ID_QUEUEINFO), L"選択中の画像: " + std::to_wstring(g_queue.size()) + L"枚" + (g_queue.size() > 1 ? L"（判定・プレビューは先頭）" : L""));
    SendMessageW(Ctl(ID_RESULTLIST), LB_RESETCONTENT, 0, 0);
    setStatus(L"画像を読み込みました（" + std::to_wstring(img.w) + L"×" + std::to_wstring(img.h) + L"）");
}
static void doOpenImages() {
    std::vector<wchar_t> buf(65536, 0);
    OPENFILENAMEW ofn{}; ofn.lStructSize = sizeof(ofn); ofn.hwndOwner = g_main;
    ofn.lpstrFilter = L"画像 (*.jpg;*.jpeg;*.png)\0*.jpg;*.jpeg;*.png\0すべてのファイル\0*.*\0";
    ofn.lpstrFile = buf.data(); ofn.nMaxFile = (DWORD)buf.size();
    ofn.Flags = OFN_FILEMUSTEXIST | OFN_ALLOWMULTISELECT | OFN_EXPLORER;
    if (!GetOpenFileNameW(&ofn)) return;
    std::vector<std::wstring> files;
    wchar_t* p = buf.data();
    std::wstring first(p);
    if (p[first.size() + 1] == 0) files.push_back(first);
    else {
        p += first.size() + 1;
        while (*p) { std::wstring name(p); files.push_back(first + L"\\" + name); p += name.size() + 1; }
    }
    setImages(files);
}
static void doPredict() {
    if (!g_model) { setStatus(L"先にモデルを作成するか、JSONを開いてください。"); return; }
    if (!g_hasImage) { setStatus(L"判定する画像を選択してください。"); return; }
    auto x = imageToVector(g_current, g_model->size, g_model->fit);
    bool usedCuda = false;
    auto o = predict(*g_model, x, true, &usedCuda);
    if (o.empty() || o.size() != g_model->classes.size()) { setStatus(L"判定できませんでした。"); return; }
    HWND list = Ctl(ID_RESULTLIST);
    SendMessageW(list, LB_RESETCONTENT, 0, 0);
    int best = (int)(std::max_element(o.begin(), o.end()) - o.begin());
    for (size_t i = 0; i < o.size(); ++i) {
        wchar_t buf[256];
        swprintf_s(buf, L"%s  %.1f%%", toWide(g_model->classes[i]).c_str(), o[i] * 100.0);
        SendMessageW(list, LB_ADDSTRING, 0, (LPARAM)buf);
    }
    setStatus((usedCuda ? L"判定しました（CUDA: " + toWide(cudaDeviceName()) + L"）" : L"判定しました（CPU）"));
    // big result label is the first list item area: reuse status + list selection
    SendMessageW(list, LB_SETCURSEL, best, 0);
}

struct TrainJob {
    int label = 0;
    TrainConfig cfg;
    std::vector<std::vector<double>> vecs;
    std::string snapshotJson;
    std::vector<Sample> snapshotSamples;
    Model snapshotModel;
    bool hasSnapshot = false;
};
static void doTrain(int label) {
    if (!g_model) { setStatus(L"先にモデルを作成してください。"); return; }
    if (g_queue.empty()) { setStatus(L"学習に使う画像を選択してください。"); return; }
    TrainConfig cfg = uiTrainConfig();
    if (!(cfg.lr > 0)) { setStatus(L"学習率は0より大きい数を入れてください。"); return; }
    if (cfg.wd < 0) { setStatus(L"重み減衰は0以上の数を入れてください。"); return; }
    auto job = std::make_shared<TrainJob>();
    job->label = label; job->cfg = cfg;
    job->snapshotJson = serializeModel();
    job->snapshotSamples = g_samples;
    job->snapshotModel = *g_model;
    job->hasSnapshot = true;
    int failed = 0;
    for (auto& path : g_queue) {
        Image img;
        if (loadImageWIC(path, img)) job->vecs.push_back(imageToVector(img, g_model->size, g_model->fit));
        else ++failed;
    }
    if (job->vecs.empty()) { setStatus(L"どの画像も処理できませんでした。JPG / PNGを選び直してください。"); return; }
    std::wstring name = toWide(g_model->classes[label]);
    setBusy(true);
    setStatus(L"学習中… 0/" + std::to_wstring(cfg.epochs) + L"周");
    std::thread([job, name, failed]() {
        TrainResult res;
        bool ok = trainSession(*g_model, g_samples, job->vecs, job->label, job->cfg, res,
            [](int e, int total) { PostMessageW(g_main, WM_TRAIN_PROGRESS, (WPARAM)e, (LPARAM)total); });
        struct Done { std::shared_ptr<TrainJob> job; TrainResult res; bool ok; std::wstring name; int failed; };
        auto* d = new Done{ job, res, ok, name, failed };
        PostMessageW(g_main, WM_TRAIN_DONE, 0, (LPARAM)d);
    }).detach();
}
static void onTrainDone(void* p) {
    struct Done { std::shared_ptr<TrainJob> job; TrainResult res; bool ok; std::wstring name; int failed; };
    std::unique_ptr<Done> d((Done*)p);
    setBusy(false);
    if (!d->ok) {
        *g_model = d->job->snapshotModel;
        g_samples = d->job->snapshotSamples;
        refreshDatasetInfo();
        setStatus(L"計算が不安定になったため、学習を中断して元に戻しました。学習率を下げてください。");
        return;
    }
    g_undoJson = d->job->snapshotJson;
    wchar_t buf[512];
    swprintf_s(buf, L"「%s」を%d枚学習%s／ 記憶サンプルでの損失 %.3f・正解率 %.0f%%（%s）",
        d->name.c_str(), d->res.freshCount, d->failed ? L"（一部除外）" : L"",
        d->res.loss, d->res.acc * 100.0, d->res.usedCuda ? (L"CUDA: " + toWide(d->res.deviceName)).c_str() : L"CPU");
    setStatus(buf);
    refreshDatasetInfo();
    doPredict();
}

// ---------- file / clipboard JSON ----------
static std::string readFileUtf8(const std::wstring& path) {
    FILE* f = nullptr;
    _wfopen_s(&f, path.c_str(), L"rb");
    if (!f) return "";
    std::string out; char buf[8192]; size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) out.append(buf, n);
    fclose(f);
    return out;
}
static bool writeFileUtf8(const std::wstring& path, const std::string& text) {
    FILE* f = nullptr;
    if (_wfopen_s(&f, path.c_str(), L"wb") != 0 || !f) return false;
    fwrite(text.data(), 1, text.size(), f);
    fclose(f);
    return true;
}
static void doLoadJson() {
    wchar_t path[MAX_PATH] = L"";
    OPENFILENAMEW ofn{}; ofn.lStructSize = sizeof(ofn); ofn.hwndOwner = g_main;
    ofn.lpstrFilter = L"モデルJSON (*.json)\0*.json\0すべてのファイル\0*.*\0";
    ofn.lpstrFile = path; ofn.nMaxFile = MAX_PATH; ofn.Flags = OFN_FILEMUSTEXIST;
    if (!GetOpenFileNameW(&ofn)) return;
    std::wstring err;
    if (adoptJson(readFileUtf8(path), err)) { g_undoJson.clear(); setStatus(L"JSONを読み込みました（サンプル " + std::to_wstring(g_samples.size()) + L"枚）"); }
    else setStatus(L"JSONを読み込めませんでした: " + err);
}
static void doSaveJson() {
    if (!g_model) { setStatus(L"保存するモデルがありません。"); return; }
    wchar_t path[MAX_PATH] = L"model.json";
    OPENFILENAMEW ofn{}; ofn.lStructSize = sizeof(ofn); ofn.hwndOwner = g_main;
    ofn.lpstrFilter = L"モデルJSON (*.json)\0*.json\0";
    ofn.lpstrFile = path; ofn.nMaxFile = MAX_PATH; ofn.Flags = OFN_OVERWRITEPROMPT;
    ofn.lpstrDefExt = L"json";
    if (!GetSaveFileNameW(&ofn)) return;
    setStatus(writeFileUtf8(path, serializeModel()) ? L"JSONを保存しました。" : L"保存に失敗しました。");
}
static void doCopyJson() {
    if (!g_model) { setStatus(L"コピーするモデルがありません。"); return; }
    std::wstring w = toWide(serializeModel());
    if (OpenClipboard(g_main)) {
        EmptyClipboard();
        HGLOBAL h = GlobalAlloc(GMEM_MOVEABLE, (w.size() + 1) * sizeof(wchar_t));
        if (h) { memcpy(GlobalLock(h), w.c_str(), (w.size() + 1) * sizeof(wchar_t)); GlobalUnlock(h); SetClipboardData(CF_UNICODETEXT, h); }
        CloseClipboard();
        setStatus(L"モデルのJSONをコピーしました。");
    }
}
static void doPasteJson() {
    if (!OpenClipboard(g_main)) return;
    HANDLE h = GetClipboardData(CF_UNICODETEXT);
    std::wstring text;
    if (h) { const wchar_t* p = (const wchar_t*)GlobalLock(h); if (p) { text = p; GlobalUnlock(h); } }
    CloseClipboard();
    if (text.empty()) { setStatus(L"クリップボードにJSONがありません。"); return; }
    std::wstring err;
    if (adoptJson(toUtf8(text), err)) { g_undoJson.clear(); setStatus(L"クリップボードからモデルを読み込みました。"); }
    else setStatus(L"JSONを読み込めませんでした: " + err);
}

// ---------- preview window ----------
static LRESULT CALLBACK PreviewProc(HWND h, UINT msg, WPARAM wp, LPARAM lp) {
    if (msg == WM_PAINT) {
        PAINTSTRUCT ps; HDC dc = BeginPaint(h, &ps);
        RECT rc; GetClientRect(h, &rc);
        HBRUSH bg = CreateSolidBrush(RGB(14, 18, 32));
        FillRect(dc, &rc, bg); DeleteObject(bg);
        if (g_hasImage && !g_previewBgra.empty()) {
            double scale = std::min((double)(rc.right - 16) / g_current.w, (double)(rc.bottom - 16) / g_current.h);
            int dw = std::max(1, (int)(g_current.w * scale)), dh = std::max(1, (int)(g_current.h * scale));
            BITMAPINFO bi{}; bi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
            bi.bmiHeader.biWidth = g_current.w; bi.bmiHeader.biHeight = -g_current.h;
            bi.bmiHeader.biPlanes = 1; bi.bmiHeader.biBitCount = 32;
            SetStretchBltMode(dc, HALFTONE);
            StretchDIBits(dc, (rc.right - dw) / 2, (rc.bottom - dh) / 2, dw, dh, 0, 0, g_current.w, g_current.h,
                          g_previewBgra.data(), &bi, DIB_RGB_COLORS, SRCCOPY);
        } else {
            SetBkMode(dc, TRANSPARENT); SetTextColor(dc, RGB(170, 182, 204));
            SelectObject(dc, g_font);
            DrawTextW(dc, L"画像をここにドロップ / 「画像を開く」", -1, &rc, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
        }
        EndPaint(h, &ps);
        return 0;
    }
    return DefWindowProcW(h, msg, wp, lp);
}

// ---------- main window ----------
static LRESULT CALLBACK WndProc(HWND h, UINT msg, WPARAM wp, LPARAM lp) {
    switch (msg) {
    case WM_COMMAND: {
        int id = LOWORD(wp);
        if (g_busy && id != ID_TRAINBTN0) { /* controls are disabled anyway */ }
        if (id == ID_CREATE) doCreateModel();
        else if (id == ID_LOADJSON) doLoadJson();
        else if (id == ID_SAVEJSON) doSaveJson();
        else if (id == ID_COPYJSON) doCopyJson();
        else if (id == ID_PASTEJSON) doPasteJson();
        else if (id == ID_OPENIMG) doOpenImages();
        else if (id == ID_PREDICT) doPredict();
        else if (id == ID_CLEARIMG) { g_queue.clear(); g_hasImage = false; refreshPreview(); setText(Ctl(ID_QUEUEINFO), L""); setStatus(L"画像の選択を解除しました。"); }
        else if (id == ID_ADDCLASS) {
            auto names = uiClassNames();
            names.push_back("出力" + std::to_string(names.size() + 1));
            setUiClassNames(names); refreshTrainButtons();
        }
        else if (id == ID_UNDO) {
            if (g_undoJson.empty()) setStatus(L"取り消せる学習がありません。");
            else { std::wstring err; if (adoptJson(g_undoJson, err)) { g_undoJson.clear(); setStatus(L"直前の学習を取り消しました。"); } else setStatus(L"取り消しに失敗しました: " + err); }
        }
        else if (id == ID_RESETDS) {
            if (g_model) { g_samples.clear(); g_undoJson.clear(); refreshDatasetInfo(); setStatus(L"保存済みのサンプルを削除しました。"); }
        }
        else if (id == ID_CLEARMODEL) {
            g_model.reset(); g_samples.clear(); g_undoJson.clear();
            refreshTrainButtons(); refreshDatasetInfo();
            SendMessageW(Ctl(ID_RESULTLIST), LB_RESETCONTENT, 0, 0);
            setStatus(L"モデルと保存済みサンプルを消去しました。");
        }
        else if (id == ID_PROFILE && HIWORD(wp) == CBN_SELCHANGE) {
            struct P { int size; const wchar_t* hidden; int epochs, cap, replay; };
            const P ps[3] = { {12, L"16", 20, 30, 20}, {24, L"64,32", 30, 60, 40}, {48, L"256,128", 50, 200, 100} };
            int i = (int)SendMessageW(Ctl(ID_PROFILE), CB_GETCURSEL, 0, 0);
            if (i >= 0 && i < 3) {
                wchar_t buf[32];
                swprintf_s(buf, L"%d", ps[i].size); setText(Ctl(ID_SIZE), buf);
                setText(Ctl(ID_HIDDEN), ps[i].hidden);
                swprintf_s(buf, L"%d", ps[i].epochs); setText(Ctl(ID_EPOCHS), buf);
                swprintf_s(buf, L"%d", ps[i].cap); setText(Ctl(ID_CAP), buf);
                swprintf_s(buf, L"%d", ps[i].replay); setText(Ctl(ID_REPLAY), buf);
            }
        }
        else if (id >= ID_TRAINBTN0 && id < ID_TRAINBTN0 + 20) doTrain(id - ID_TRAINBTN0);
        return 0;
    }
    case WM_DROPFILES: {
        HDROP drop = (HDROP)wp;
        UINT n = DragQueryFileW(drop, 0xFFFFFFFF, nullptr, 0);
        std::vector<std::wstring> files;
        for (UINT i = 0; i < n; ++i) {
            wchar_t path[MAX_PATH];
            if (DragQueryFileW(drop, i, path, MAX_PATH)) files.push_back(path);
        }
        DragFinish(drop);
        if (!g_busy) setImages(files);
        return 0;
    }
    case WM_TRAIN_PROGRESS:
        setStatus(L"学習中… " + std::to_wstring((int)wp) + L"/" + std::to_wstring((int)lp) + L"周");
        return 0;
    case WM_TRAIN_DONE:
        onTrainDone((void*)lp);
        return 0;
    case WM_DESTROY:
        PostQuitMessage(0);
        return 0;
    }
    return DefWindowProcW(h, msg, wp, lp);
}

int WINAPI wWinMain(HINSTANCE inst, HINSTANCE, LPWSTR, int show) {
    g_inst = inst;
    CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED);
    g_font = CreateFontW(-14, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE, DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY, DEFAULT_PITCH, L"Yu Gothic UI");
    g_bigFont = CreateFontW(-22, 0, 0, 0, FW_BOLD, FALSE, FALSE, FALSE, DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY, DEFAULT_PITCH, L"Yu Gothic UI");

    WNDCLASSW wc{}; wc.lpfnWndProc = WndProc; wc.hInstance = inst; wc.lpszClassName = L"IcsMain";
    wc.hbrBackground = (HBRUSH)(COLOR_WINDOW + 1); wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    RegisterClassW(&wc);
    WNDCLASSW pc{}; pc.lpfnWndProc = PreviewProc; pc.hInstance = inst; pc.lpszClassName = L"IcsPreview";
    pc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    RegisterClassW(&pc);

    g_main = CreateWindowExW(WS_EX_ACCEPTFILES, L"IcsMain", L"画像分類スタジオ｜画像判定AI（CUDA対応）",
        WS_OVERLAPPEDWINDOW, CW_USEDEFAULT, CW_USEDEFAULT, 1210, 780, nullptr, nullptr, inst, nullptr);
    if (!g_main) return 1;
    DragAcceptFiles(g_main, TRUE);

    // left: model settings
    int lx = 14, lw = 292;
    label(L"初期値プロファイル", lx, 12, lw);
    HWND prof = mk(L"COMBOBOX", L"", CBS_DROPDOWNLIST, lx, 32, lw, 120, ID_PROFILE);
    SendMessageW(prof, CB_ADDSTRING, 0, (LPARAM)L"軽量"); SendMessageW(prof, CB_ADDSTRING, 0, (LPARAM)L"標準"); SendMessageW(prof, CB_ADDSTRING, 0, (LPARAM)L"大規模");
    SendMessageW(prof, CB_SETCURSEL, 0, 0);
    label(L"判定条件のメモ", lx, 64, lw);
    mk(L"EDIT", L"", ES_AUTOHSCROLL | WS_BORDER, lx, 84, lw, 24, ID_COND);
    label(L"分類ラベル（1行に1つ、2〜20件）", lx, 116, lw);
    mk(L"EDIT", L"True\r\nFalse", ES_MULTILINE | ES_AUTOVSCROLL | WS_VSCROLL | WS_BORDER, lx, 136, lw, 92, ID_CLASSES, true);
    mk(L"BUTTON", L"＋ ラベルを追加", BS_PUSHBUTTON, lx, 232, 130, 26, ID_ADDCLASS, true);
    label(L"入力サイズ（一辺・px）", lx, 268, 140); label(L"切り取り方", lx + 152, 268, 140);
    mk(L"EDIT", L"12", ES_NUMBER | WS_BORDER, lx, 288, 140, 24, ID_SIZE, true);
    HWND fit = mk(L"COMBOBOX", L"", CBS_DROPDOWNLIST, lx + 152, 288, 140, 120, ID_FIT, true);
    SendMessageW(fit, CB_ADDSTRING, 0, (LPARAM)L"中央を正方形に切り抜く"); SendMessageW(fit, CB_ADDSTRING, 0, (LPARAM)L"全体を正方形に縮める"); SendMessageW(fit, CB_SETCURSEL, 0, 0);
    label(L"隠れ層のノード数（例: 64,32）", lx, 320, lw);
    mk(L"EDIT", L"16", ES_AUTOHSCROLL | WS_BORDER, lx, 340, lw, 24, ID_HIDDEN, true);
    label(L"活性化関数", lx, 372, lw);
    HWND act = mk(L"COMBOBOX", L"", CBS_DROPDOWNLIST, lx, 392, lw, 120, ID_ACT, true);
    SendMessageW(act, CB_ADDSTRING, 0, (LPARAM)L"ReLU（He初期化）"); SendMessageW(act, CB_ADDSTRING, 0, (LPARAM)L"シグモイド（Xavier初期化）"); SendMessageW(act, CB_SETCURSEL, 0, 0);
    label(L"学習率", lx, 424, 140); label(L"学習の周回数", lx + 152, 424, 140);
    mk(L"EDIT", L"0.02", WS_BORDER, lx, 444, 140, 24, ID_LR, true);
    mk(L"EDIT", L"20", ES_NUMBER | WS_BORDER, lx + 152, 444, 140, 24, ID_EPOCHS, true);
    label(L"重み減衰（L2）", lx, 476, 140); label(L"データ拡張", lx + 152, 476, 140);
    mk(L"EDIT", L"0.0001", WS_BORDER, lx, 496, 140, 24, ID_WD, true);
    HWND aug = mk(L"COMBOBOX", L"", CBS_DROPDOWNLIST, lx + 152, 496, 140, 120, ID_AUG, true);
    SendMessageW(aug, CB_ADDSTRING, 0, (LPARAM)L"オン"); SendMessageW(aug, CB_ADDSTRING, 0, (LPARAM)L"オフ"); SendMessageW(aug, CB_SETCURSEL, 0, 0);
    label(L"ラベル別の保存上限", lx, 528, 140); label(L"復習枚数", lx + 152, 528, 140);
    mk(L"EDIT", L"30", ES_NUMBER | WS_BORDER, lx, 548, 140, 24, ID_CAP, true);
    mk(L"EDIT", L"20", ES_NUMBER | WS_BORDER, lx + 152, 548, 140, 24, ID_REPLAY, true);
    mk(L"BUTTON", L"モデルを作成", BS_PUSHBUTTON, lx, 588, 140, 32, ID_CREATE, true);
    mk(L"BUTTON", L"JSONを開く", BS_PUSHBUTTON, lx + 152, 588, 140, 32, ID_LOADJSON, true);

    // middle: image + prediction
    int mx = 322, mw = 430;
    g_preview = CreateWindowExW(WS_EX_CLIENTEDGE, L"IcsPreview", L"", WS_CHILD | WS_VISIBLE, mx, 12, mw, 330, g_main, nullptr, inst, nullptr);
    mk(L"BUTTON", L"画像を開く（複数可）", BS_PUSHBUTTON, mx, 352, 200, 30, ID_OPENIMG, true);
    mk(L"BUTTON", L"選択を解除", BS_PUSHBUTTON, mx + 208, 352, 120, 30, ID_CLEARIMG, true);
    mk(L"STATIC", L"", SS_LEFT, mx, 388, mw, 18, ID_QUEUEINFO);
    mk(L"BUTTON", L"画像を判定", BS_PUSHBUTTON, mx, 412, 160, 34, ID_PREDICT, true);
    mk(L"STATIC", L"", SS_LEFT, mx + 170, 420, mw - 170, 18, ID_CUDAINFO);
    mk(L"LISTBOX", L"", LBS_NOTIFY | WS_VSCROLL | WS_BORDER, mx, 456, mw, 164, ID_RESULTLIST);
    {
        std::string dev = cudaDeviceName();
        setTextU(Ctl(ID_CUDAINFO), dev.empty() ? std::string("CPUで処理します") : "CUDA: " + dev);
    }

    // right: training + data
    int rx = 768, rw = 412;
    label(L"正解ラベルで学習（選択中の画像すべて）", rx, 12, rw);
    for (int i = 0; i < 20; ++i) {
        int col = i % 2, row = i / 2;
        mk(L"BUTTON", L"", BS_PUSHBUTTON, rx + col * 208, 36 + row * 30, 200, 26, ID_TRAINBTN0 + i, true);
    }
    // dataset info sits below the train-button grid area (grid is dynamic; place info lower)
    mk(L"STATIC", L"モデルがありません", SS_LEFT, rx, 356, rw, 40, ID_DATASETINFO);
    mk(L"BUTTON", L"直前の学習を取り消す", BS_PUSHBUTTON, rx, 400, 200, 28, ID_UNDO, true);
    mk(L"BUTTON", L"サンプルを削除", BS_PUSHBUTTON, rx + 208, 400, 200, 28, ID_RESETDS, true);
    label(L"モデルデータ（JSON）— HTML版と互換", rx, 444, rw);
    mk(L"BUTTON", L"JSONを保存", BS_PUSHBUTTON, rx, 468, 200, 30, ID_SAVEJSON, true);
    mk(L"BUTTON", L"JSONをコピー", BS_PUSHBUTTON, rx + 208, 468, 200, 30, ID_COPYJSON, true);
    mk(L"BUTTON", L"JSONを貼り付け", BS_PUSHBUTTON, rx, 504, 200, 30, ID_PASTEJSON, true);
    mk(L"BUTTON", L"モデルを消去", BS_PUSHBUTTON, rx + 208, 504, 200, 30, ID_CLEARMODEL, true);

    g_status = mk(L"STATIC", L"モデルを作成するか、保存済みのJSONを開いてください。", SS_LEFT | SS_SUNKEN, 14, 700, 1166, 24, 0);
    refreshTrainButtons();

    ShowWindow(g_main, show);
    UpdateWindow(g_main);
    MSG m;
    while (GetMessageW(&m, nullptr, 0, 0) > 0) { TranslateMessage(&m); DispatchMessageW(&m); }
    return 0;
}
