// flux-api: PulseX Image as a local AUTOMATIC1111-compatible image server, so other programs can use the NPU.
//
// 2026-11-28 (the idea from nightmare-mobile; our own code). Every picture is
// one run of flux-make.exe (next to this exe, the same chain the window runs); flux-make itself takes a named mutex,
// so the window and this server never put two pictures on the NPU at once. One request is served at a time here too.
//
//   flux-api [--port 7860] [--listen] [--cors <origin>] [--model q8|q4] [--config flux.json]
//     --listen        answer on every network interface (default: this PC only, 127.0.0.1)
//     --cors <origin> send Access-Control-Allow-Origin for browser-based clients (default: none - a page in a
//                     browser could otherwise make pictures on this PC without asking)
//
// Endpoints (A1111 names and shapes):
//   POST /sdapi/v1/txt2img   prompt, width, height, seed, steps, batch_size, n_iter, enable_hr + hr_scale
//   POST /sdapi/v1/img2img   the same + init_images (base64): FLUX.2 klein edits with them as reference pictures
//   GET  /sdapi/v1/progress  the running request: fraction, step, ETA
//   POST /sdapi/v1/interrupt the picture in progress finishes, the rest of a batch is skipped (the NPU is never killed)
//   GET  /sdapi/v1/sd-models, /options (GET + POST sd_model_checkpoint), /samplers, /schedulers, /upscalers,
//        /sd-vae, /loras, /prompt-styles, /embeddings, /cmd-flags, /memory
// What FLUX.2 klein does differently, said in "info" instead of hidden: no negative prompt and no CFG (distilled),
// 4 steps (a client's A1111 default of 20 becomes 4), only the picture sizes whose decoder is compiled (the nearest
// is taken and named), one sampler.

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <cpp-httplib/httplib.h>
#include <nlohmann/json.hpp>
#include <windows.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <random>
#include <regex>
#include <string>
#include <vector>

using json = nlohmann::json;
namespace fs = std::filesystem;

// 11-28: the same server for PulseX Z-Image, built a second time with PULSEX_ZIMAGE (zimage-api.exe, runs zimage-make.exe;
// as the window, flux_gui.cpp). What differs: one model, any size 256..2048 in steps of 16 (no compiled decoders), no
// editing (img2img is refused, saying so), zimage.json with {models}, the steps from its defaults, port 7861 - so both
// windows can have their API on at once.
#ifdef PULSEX_ZIMAGE
static const bool ZIMAGE = true;
#define ENGINE_EXE   "zimage-make.exe"
#define CFG_FILE     "zimage.json"
#define CFG_ENV      "ZIMAGE_CONFIG"
#define API_EXE_NAME "zimage-api"
#define APP_LABEL    "PulseX Z-Image"
#define DEFAULT_PORT 7861
#else
static const bool ZIMAGE = false;
#define ENGINE_EXE   "flux-make.exe"
#define CFG_FILE     "flux.json"
#define CFG_ENV      "FLUX_CONFIG"
#define API_EXE_NAME "flux-api"
#define APP_LABEL    "PulseX Image"
#define DEFAULT_PORT 7860
#endif
#define LOG_TAG "[" API_EXE_NAME "]"

static std::wstring wide(const std::string & s) {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int) s.size(), nullptr, 0);
    std::wstring w(n, 0);
    MultiByteToWideChar(CP_UTF8, 0, s.data(), (int) s.size(), &w[0], n);
    return w;
}
static std::string narrow(const std::wstring & w) {
    if (w.empty()) return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), (int) w.size(), nullptr, 0, nullptr, nullptr);
    std::string s(n, 0);
    WideCharToMultiByte(CP_UTF8, 0, w.data(), (int) w.size(), &s[0], n, nullptr, nullptr);
    return s;
}
static std::string exe_dir() {
    wchar_t b[2048] = { 0 };
    GetModuleFileNameW(nullptr, b, 2048);
    return narrow(fs::path(b).parent_path().wstring());
}
static std::vector<uint8_t> read_bytes(const std::string & p) {
    std::ifstream f(fs::u8path(p), std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}
static bool write_bytes(const std::string & p, const void * d, size_t n) {
    std::ofstream f(fs::u8path(p), std::ios::binary);
    f.write((const char *) d, (std::streamsize) n);
    return (bool) f;
}

// ---- base64 -------------------------------------------------------------------------------------------------------
static const char B64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
static std::string b64_encode(const std::vector<uint8_t> & in) {
    std::string out;
    out.reserve((in.size() + 2) / 3 * 4);
    size_t i = 0;
    for (; i + 2 < in.size(); i += 3) {
        const uint32_t v = (uint32_t) in[i] << 16 | (uint32_t) in[i + 1] << 8 | in[i + 2];
        out += B64[v >> 18]; out += B64[(v >> 12) & 63]; out += B64[(v >> 6) & 63]; out += B64[v & 63];
    }
    if (i + 1 == in.size()) {
        const uint32_t v = (uint32_t) in[i] << 16;
        out += B64[v >> 18]; out += B64[(v >> 12) & 63]; out += "==";
    } else if (i + 2 == in.size()) {
        const uint32_t v = (uint32_t) in[i] << 16 | (uint32_t) in[i + 1] << 8;
        out += B64[v >> 18]; out += B64[(v >> 12) & 63]; out += B64[(v >> 6) & 63]; out += '=';
    }
    return out;
}
static std::vector<uint8_t> b64_decode(std::string s) {
    if (s.compare(0, 5, "data:") == 0) {                          // data:image/png;base64,....
        const size_t c = s.find(',');
        s = c == std::string::npos ? std::string() : s.substr(c + 1);
    }
    int T[256];
    for (int & t : T) t = -1;
    for (int i = 0; i < 64; i++) T[(uint8_t) B64[i]] = i;
    T[(uint8_t) '-'] = 62; T[(uint8_t) '_'] = 63;                 // url-safe alphabet too
    std::vector<uint8_t> out;
    uint32_t v = 0;
    int bits = 0;
    for (unsigned char ch : s) {
        if (T[ch] < 0) continue;                                  // '=', line breaks, spaces
        v = v << 6 | (uint32_t) T[ch];
        bits += 6;
        if (bits >= 8) { bits -= 8; out.push_back((uint8_t) (v >> bits)); }
    }
    return out;
}

// ---- PNG: the A1111 "parameters" text chunk, so a picture says how it was made ------------------------------------
static uint32_t crc32(const uint8_t * d, size_t n, uint32_t c = 0xFFFFFFFFu) {
    for (size_t i = 0; i < n; i++) {
        c ^= d[i];
        for (int k = 0; k < 8; k++) c = c & 1 ? 0xEDB88320u ^ (c >> 1) : c >> 1;
    }
    return c;
}
static std::vector<uint8_t> png_with_text(const std::vector<uint8_t> & png, const std::string & key, const std::string & text) {
    static const uint8_t SIG[8] = { 0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A };
    if (png.size() < 33 || memcmp(png.data(), SIG, 8) != 0) return png;
    const size_t ihdr_end = 8 + 4 + 4 + 13 + 4;                   // signature + IHDR (length, type, 13 bytes, crc)
    std::vector<uint8_t> body(4);
    memcpy(body.data(), "tEXt", 4);
    body.insert(body.end(), key.begin(), key.end());
    body.push_back(0);
    for (unsigned char ch : text) body.push_back(ch < 0x80 ? ch : '?');     // tEXt is Latin-1: keep it ASCII
    std::vector<uint8_t> out(png.begin(), png.begin() + ihdr_end);
    const uint32_t len = (uint32_t) body.size() - 4, crc = crc32(body.data(), body.size()) ^ 0xFFFFFFFFu;
    const uint8_t L[4] = { (uint8_t) (len >> 24), (uint8_t) (len >> 16), (uint8_t) (len >> 8), (uint8_t) len };
    const uint8_t C[4] = { (uint8_t) (crc >> 24), (uint8_t) (crc >> 16), (uint8_t) (crc >> 8), (uint8_t) crc };
    out.insert(out.end(), L, L + 4);
    out.insert(out.end(), body.begin(), body.end());
    out.insert(out.end(), C, C + 4);
    out.insert(out.end(), png.begin() + ihdr_end, png.end());
    return out;
}

// ---- configuration: flux.json, the compiled picture sizes, the two models -----------------------------------------
struct Size { int w, h; };
struct Config {
    std::string cfg_path, bin, make;
    std::vector<Size> dec, enc;                                   // sizes with a compiled decoder / encoder (FLUX)
    bool has_q4 = false, has_q8 = false;
    std::string model = "q8";
    int def_steps = 4;                                            // Z-Image: zimage.json defaults.steps
    std::string zi_stem;                                          // Z-Image: the transformer file's name, without .gguf
};
static Config g_cfg;

static void load_config(const std::string & cfg_path, const std::string & model_arg) {
    Config c;
    c.cfg_path = cfg_path;
    c.bin = exe_dir();
    c.make = c.bin + "\\" ENGINE_EXE;
    const std::vector<uint8_t> raw = read_bytes(cfg_path);
    if (raw.empty()) throw std::runtime_error("cannot read " + cfg_path);
    const json js = json::parse(raw.begin(), raw.end());
    const json & p = js.contains("paths") ? js["paths"] : js;
    const fs::path base = fs::u8path(cfg_path).parent_path();
    auto path_of = [&](const char * key) -> std::string {
        if (!p.contains(key) || !p[key].is_string()) return {};
        std::string s = p[key].get<std::string>();
        const size_t mk = s.find("{models}");                     // zimage.json: {models} = paths.models (as zimage-make reads it)
        if (mk != std::string::npos && p.contains("models") && p["models"].is_string()) s = p["models"].get<std::string>() + s.substr(mk + 8);
        fs::path q = fs::u8path(s);
        if (q.is_relative()) q = base / q;
        return narrow(q.wstring());
    };
    std::error_code ec;
    if (ZIMAGE) {                                                 // one model, any size, no editing
        const std::string dit = path_of("dit");
        if (dit.empty() || !fs::exists(fs::u8path(dit), ec)) throw std::runtime_error("the Z-Image model is not there: " + dit + " (zimage.json paths.dit)");
        c.has_q4 = true;
        c.model = "zimage";
        c.zi_stem = narrow(fs::u8path(dit).stem().wstring());
        if (js.contains("defaults") && js["defaults"].is_object() && js["defaults"].contains("steps") && js["defaults"]["steps"].is_number())
            c.def_steps = std::max(1, js["defaults"]["steps"].get<int>());
        if (!fs::exists(fs::u8path(c.make), ec)) throw std::runtime_error(ENGINE_EXE " is not next to " API_EXE_NAME ".exe (" + c.make + ")");
        g_cfg = c;
        return;
    }
    c.has_q4 = fs::exists(fs::u8path(path_of("transformer_q4")), ec);
    c.has_q8 = fs::exists(fs::u8path(path_of("transformer_q8")), ec);
    c.model  = model_arg.empty() ? js.value("model", std::string("q8")) : model_arg;
    if (c.model != "q4" && c.model != "q8") c.model = "q8";
    if (c.model == "q8" && !c.has_q8 && c.has_q4) c.model = "q4";
    if (c.model == "q4" && !c.has_q4 && c.has_q8) c.model = "q8";
    const std::regex rd("flux2-vae-decoder-(\\d+)x(\\d+)_ctx_qnn\\.bin"), re("flux2-vae-encoder-(\\d+)x(\\d+)_ctx_qnn\\.bin");
    const std::string vq = path_of("vae_qnn");
    if (!vq.empty() && fs::is_directory(fs::u8path(vq), ec)) {
        for (const auto & e : fs::directory_iterator(fs::u8path(vq), ec)) {
            const std::string n = narrow(e.path().filename().wstring());
            std::smatch m;
            if (std::regex_match(n, m, rd)) c.dec.push_back({ std::stoi(m[1]), std::stoi(m[2]) });
            if (std::regex_match(n, m, re)) c.enc.push_back({ std::stoi(m[1]), std::stoi(m[2]) });
        }
    }
    if (c.dec.empty()) throw std::runtime_error("no compiled picture decoder in " + vq + " (flux.json paths.vae_qnn)");
    if (!fs::exists(fs::u8path(c.make), ec)) throw std::runtime_error(ENGINE_EXE " is not next to " API_EXE_NAME ".exe (" + c.make + ")");
    g_cfg = c;
}

// the compiled size nearest to what was asked: aspect first, then area. Z-Image: any size - to steps of 16, 256..2048.
static Size nearest(const std::vector<Size> & have, int w, int h) {
    if (ZIMAGE) {
        auto snap = [](int v) { v = (int) std::lround(v / 16.0) * 16; return std::max(256, std::min(2048, v)); };
        return { snap(w), snap(h) };
    }
    Size best = have[0];
    double bs = 1e30;
    for (const Size & s : have) {
        const double a = std::fabs(std::log((double) w / h) - std::log((double) s.w / s.h));
        const double r = std::fabs(std::log((double) w * h) - std::log((double) s.w * s.h));
        const double score = a * 10.0 + r;     // 11-28: 4 let area win (1000x640 -> 1024x576); the shape decides first
        if (score < bs) { bs = score; best = s; }
    }
    return best;
}

static std::string model_title(const std::string & m) {
    if (ZIMAGE) return "Z-Image-Turbo " + g_cfg.zi_stem + " (NPU)";
    return m == "q4" ? "FLUX.2 klein 9B Q4_0 (NPU)" : "FLUX.2 klein 9B Q8_0 (NPU)";
}
static std::string model_name(const std::string & m) {
    if (ZIMAGE) return g_cfg.zi_stem;
    return m == "q4" ? "flux2-klein-9b-q4_0" : "flux2-klein-9b-q8_0";
}
static const char * model_short() { return ZIMAGE ? "Z-Image-Turbo" : "FLUX.2 klein"; }

// ---- the running request, for /progress ---------------------------------------------------------------------------
struct Progress {
    std::mutex m;
    bool busy = false;
    int job_no = 0, job_count = 0, step = 0, steps = 0;
    double frac = 0.0;
    std::string stage, job_timestamp;
    std::chrono::steady_clock::time_point t0;
};
static Progress g_prog;
static std::mutex g_job;                       // one request at a time
static std::atomic<bool> g_interrupt{ false };

static double stage_frac(const std::string & stage, int step, int steps) {
    if (stage == "waiting") return 0.0;
    if (stage == "text") return 0.05;
    if (stage == "reference") return 0.10;
    if (stage == "step") return 0.15 + 0.75 * (steps > 0 ? (double) step / steps : 0.0);
    if (stage == "picture") return 0.92;
    if (stage == "upscale") return 0.96;
    return 0.0;
}

// one flux-make run; its stdout + stderr come through one pipe, "PROGRESS ..." lines move the progress
static int run_make(const std::vector<std::string> & args, std::string & out) {
    std::wstring cmd;
    for (const std::string & a : args) {
        std::wstring w = wide(a), q = L"\"";
        for (wchar_t ch : w) { if (ch == L'"') q += L'\\'; q += ch; }
        cmd += (cmd.empty() ? L"" : L" ") + q + L"\"";
    }
    SECURITY_ATTRIBUTES sa{ sizeof(sa), nullptr, TRUE };
    HANDLE rd = nullptr, wr = nullptr;
    if (!CreatePipe(&rd, &wr, &sa, 0)) return -1;
    SetHandleInformation(rd, HANDLE_FLAG_INHERIT, 0);
    HANDLE nul = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, 0, nullptr);
    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = nul; si.hStdOutput = wr; si.hStdError = wr;
    PROCESS_INFORMATION pi{};
    // out of the window's job when it allows it: if the window closes (and the job kills flux-api), the picture in
    // progress still finishes - the NPU is never killed in the middle. Not allowed (another job): started inside it.
    const DWORD fl = CREATE_NO_WINDOW | BELOW_NORMAL_PRIORITY_CLASS;
    BOOL ok = CreateProcessW(nullptr, &cmd[0], nullptr, nullptr, TRUE, fl | CREATE_BREAKAWAY_FROM_JOB, nullptr, wide(g_cfg.bin).c_str(), &si, &pi);
    if (!ok) ok = CreateProcessW(nullptr, &cmd[0], nullptr, nullptr, TRUE, fl, nullptr, wide(g_cfg.bin).c_str(), &si, &pi);
    CloseHandle(wr);
    if (nul != INVALID_HANDLE_VALUE) CloseHandle(nul);
    if (!ok) { CloseHandle(rd); return -1; }
    std::string line;
    char buf[4096];
    DWORD n = 0;
    auto take = [&](const std::string & l) {
        if (l.compare(0, 9, "PROGRESS ") != 0) { out += l + "\n"; return; }
        std::lock_guard<std::mutex> lk(g_prog.m);
        const std::string s = l.substr(9);
        int a = 0, b = 0;
        if (sscanf(s.c_str(), "step %d %d", &a, &b) == 2) { g_prog.stage = "step"; g_prog.step = a; g_prog.steps = b; }
        else g_prog.stage = s;
        g_prog.frac = stage_frac(g_prog.stage, g_prog.step, g_prog.steps);
    };
    while (ReadFile(rd, buf, sizeof buf, &n, nullptr) && n > 0) {
        for (DWORD i = 0; i < n; i++) {
            if (buf[i] == '\n') { if (!line.empty() && line.back() == '\r') line.pop_back(); take(line); line.clear(); }
            else line += buf[i];
        }
    }
    if (!line.empty()) take(line);
    CloseHandle(rd);
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD rc = 1;
    GetExitCodeProcess(pi.hProcess, &rc);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return (int) rc;
}

static std::string temp_dir() {
    wchar_t t[MAX_PATH];
    GetTempPathW(MAX_PATH, t);
    fs::path d = fs::path(t) / (L"pulsex_flux_api_" + std::to_wstring(GetCurrentProcessId()));
    std::error_code ec;
    fs::create_directories(d, ec);
    return narrow(d.wstring());
}

static std::string iso_now() {
    const std::time_t t = std::time(nullptr);
    std::tm tm{};
    localtime_s(&tm, &t);
    char b[32];
    strftime(b, sizeof b, "%Y%m%d%H%M%S", &tm);
    return b;
}

// txt2img and img2img: the same chain, img2img with reference pictures
static void generate(const json & rq, bool img2img, httplib::Response & res) {
    std::unique_lock<std::mutex> job(g_job);
    g_interrupt = false;

    const std::string prompt = rq.value("prompt", std::string());
    const std::string neg    = rq.value("negative_prompt", std::string());
    if (prompt.empty()) { res.status = 422; res.set_content(json{ { "error", "prompt is empty" } }.dump(), "application/json"); return; }
    if (img2img && ZIMAGE) {
        res.status = 422;
        res.set_content(json{ { "error", "Z-Image cannot edit pictures (img2img): use txt2img, or PulseX Image (FLUX.2 klein) for editing" } }.dump(), "application/json");
        return;
    }
    std::string model = g_cfg.model;
    if (!ZIMAGE && rq.contains("override_settings") && rq["override_settings"].is_object()) {
        const std::string ck = rq["override_settings"].value("sd_model_checkpoint", std::string());
        if (ck.find("q4") != std::string::npos || ck.find("Q4") != std::string::npos) model = g_cfg.has_q4 ? "q4" : model;
        else if (ck.find("q8") != std::string::npos || ck.find("Q8") != std::string::npos) model = g_cfg.has_q8 ? "q8" : model;
    }
    const int rw = rq.value("width", 512), rh = rq.value("height", 512);
    std::vector<std::string> notes;
    std::vector<std::string> refs;
    if (img2img) {
        if (g_cfg.enc.empty()) { res.status = 422; res.set_content(json{ { "error", "no compiled picture encoder: editing is not set up" } }.dump(), "application/json"); return; }
        if (!rq.contains("init_images") || !rq["init_images"].is_array() || rq["init_images"].empty()) {
            res.status = 422; res.set_content(json{ { "error", "init_images is empty" } }.dump(), "application/json"); return;
        }
    }
    const Size sz = nearest(img2img ? g_cfg.enc : g_cfg.dec, rw > 0 ? rw : 512, rh > 0 ? rh : 512);
    if (sz.w != rw || sz.h != rh)
        notes.push_back("size " + std::to_string(rw) + "x" + std::to_string(rh) + " asked, " + std::to_string(sz.w) + "x" + std::to_string(sz.h) +
                        (ZIMAGE ? " made (256..2048, divisible by 16)" : " made (the nearest compiled picture size)"));
    const int dsteps = g_cfg.def_steps;
    int steps = rq.value("steps", dsteps);
    if (steps < 1 || steps > 8) {
        notes.push_back("steps " + std::to_string(steps) + " asked, " + std::to_string(dsteps) + " used (" + model_short() + " is distilled for few steps)");
        steps = dsteps;
    }
    if (!neg.empty()) notes.push_back(std::string("negative prompt not used (") + model_short() + " has no CFG)");
    int up = 0;
    if (rq.value("enable_hr", false)) {
        const double sc = rq.value("hr_scale", 2.0);
        const int sh = std::min(sz.w, sz.h), want = (int) std::lround(sh * sc);
        up = want >= 1536 ? 2048 : 1024;
        if (up <= sh || up > 4 * sh) up = 0;
        notes.push_back(up ? "hires: QuickSRNet x4 on the NPU to a short side of " + std::to_string(up) : "hires not possible for this size");
    }
    const int batch = std::max(1, std::min(8, rq.value("batch_size", 1))), iters = std::max(1, std::min(8, rq.value("n_iter", 1)));
    const int total = batch * iters;
    long long seed0 = rq.value("seed", -1LL);
    if (seed0 < 0) { std::random_device rdv; seed0 = (long long) (rdv() & 0x7FFFFFFF); }

    const std::string td = temp_dir(), tag = std::to_string(GetTickCount64());
    if (img2img) {
        int i = 0;
        for (const auto & im : rq["init_images"]) {
            if (!im.is_string() || i >= 4) continue;
            const std::vector<uint8_t> b = b64_decode(im.get<std::string>());
            if (b.size() < 16) continue;
            const std::string p = td + "\\ref_" + tag + "_" + std::to_string(i++) + ".img";
            write_bytes(p, b.data(), b.size());
            refs.push_back(p);
        }
        if (refs.empty()) { res.status = 422; res.set_content(json{ { "error", "init_images could not be decoded" } }.dump(), "application/json"); return; }
        if (rq.contains("denoising_strength")) notes.push_back("denoising_strength not used (FLUX.2 klein edits with the picture as a reference)");
    }
    const std::string pf = td + "\\prompt_" + tag + ".txt";
    write_bytes(pf, prompt.data(), prompt.size());

    {
        std::lock_guard<std::mutex> lk(g_prog.m);
        g_prog.busy = true; g_prog.job_no = 0; g_prog.job_count = total; g_prog.step = 0; g_prog.steps = steps;
        g_prog.frac = 0.0; g_prog.stage = "waiting"; g_prog.t0 = std::chrono::steady_clock::now(); g_prog.job_timestamp = iso_now();
    }
    json images = json::array(), seeds = json::array(), infotexts = json::array();
    std::string err;
    const std::string mtitle = model_title(model);
    for (int k = 0; k < total; k++) {
        if (g_interrupt) { notes.push_back("interrupted: " + std::to_string(total - k) + " picture(s) of the batch skipped"); break; }
        { std::lock_guard<std::mutex> lk(g_prog.m); g_prog.job_no = k; g_prog.step = 0; g_prog.stage = "waiting"; }
        const uint32_t seed = (uint32_t) (seed0 + k);
        const std::string png = td + "\\out_" + tag + "_" + std::to_string(k) + ".png";
        std::vector<std::string> a = { g_cfg.make, "--prompt-file", pf, "--size", std::to_string(sz.w) + "x" + std::to_string(sz.h),
                                       "--seed", std::to_string(seed), "--steps", std::to_string(steps), "--out", png, "--progress" };
        if (!ZIMAGE) { a.push_back("--model"); a.push_back(model); }       // zimage-make has one model (and no --model)
        if (!g_cfg.cfg_path.empty()) { a.push_back("--config"); a.push_back(g_cfg.cfg_path); }
        if (up) { a.push_back("--up"); a.push_back(std::to_string(up)); }
        for (const std::string & r : refs) { a.push_back("--image"); a.push_back(r); }
        std::string out;
        const auto t0 = std::chrono::steady_clock::now();
        const int rc = run_make(a, out);
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::vector<uint8_t> bytes = rc == 0 ? read_bytes(png) : std::vector<uint8_t>();
        std::error_code ec;
        fs::remove(fs::u8path(png), ec);
        if (bytes.empty()) { err = ENGINE_EXE " failed (exit " + std::to_string(rc) + "): " + out.substr(out.size() > 1500 ? out.size() - 1500 : 0); break; }
        const int ow = up ? (sz.w <= sz.h ? up : up * sz.w / sz.h) : sz.w, oh = up ? (sz.h <= sz.w ? up : up * sz.h / sz.w) : sz.h;
        const std::string info = prompt + "\nSteps: " + std::to_string(steps) + ", Sampler: Euler, Schedule type: FlowMatch, CFG scale: 1, Seed: " +
                                 std::to_string(seed) + ", Size: " + std::to_string(ow) + "x" + std::to_string(oh) + ", Model: " + mtitle +
                                 ", Version: " APP_LABEL " " API_EXE_NAME;
        bytes = png_with_text(bytes, "parameters", info);
        images.push_back(b64_encode(bytes));
        seeds.push_back(seed);
        infotexts.push_back(info);
        printf(LOG_TAG " %s %d/%d %dx%d seed %u %d steps %s: %.1f s\n", img2img ? "img2img" : "txt2img", k + 1, total, ow, oh, seed, steps,
               model.c_str(), secs);
        fflush(stdout);
    }
    for (const std::string & r : refs) { std::error_code ec; fs::remove(fs::u8path(r), ec); }
    { std::error_code ec; fs::remove(fs::u8path(pf), ec); }
    { std::lock_guard<std::mutex> lk(g_prog.m); g_prog.busy = false; g_prog.frac = 0.0; g_prog.stage.clear(); }

    if (images.empty()) {
        res.status = 500;
        res.set_content(json{ { "error", "generation failed" }, { "detail", err } }.dump(), "application/json");
        fprintf(stderr, LOG_TAG " %s\n", err.c_str());
        return;
    }
    if (!err.empty()) notes.push_back("stopped after " + std::to_string(images.size()) + " picture(s): " + err);
    std::string note;
    for (const std::string & n : notes) note += (note.empty() ? "" : "; ") + n;
    json info = {
        { "prompt", prompt }, { "all_prompts", json::array() }, { "negative_prompt", neg }, { "all_negative_prompts", json::array() },
        { "seed", seeds[0] }, { "all_seeds", seeds }, { "subseed", -1 }, { "all_subseeds", json::array() }, { "subseed_strength", 0 },
        { "width", sz.w }, { "height", sz.h }, { "sampler_name", "Euler" }, { "cfg_scale", 1.0 }, { "steps", steps },
        { "batch_size", batch }, { "restore_faces", false }, { "sd_model_name", model_name(model) }, { "sd_model_hash", nullptr },
        { "sd_vae_name", nullptr }, { "seed_resize_from_w", -1 }, { "seed_resize_from_h", -1 }, { "denoising_strength", 0 },
        { "extra_generation_params", { { "Notes", note } } }, { "index_of_first_image", 0 }, { "infotexts", infotexts },
        { "styles", json::array() }, { "job_timestamp", g_prog.job_timestamp }, { "clip_skip", 1 }, { "is_using_inpainting_conditioning", false },
        { "version", APP_LABEL " " API_EXE_NAME },
    };
    for (size_t i = 0; i < seeds.size(); i++) { info["all_prompts"].push_back(prompt); info["all_negative_prompts"].push_back(neg); }
    json params = rq;
    if (params.contains("init_images")) params["init_images"] = json::array();      // not echoed back (they can be megabytes)
    const json body = { { "images", images }, { "parameters", params }, { "info", info.dump() } };
    res.set_content(body.dump(), "application/json");
}

int main(int argc, char ** argv) {
    SetConsoleOutputCP(CP_UTF8);
    int port = DEFAULT_PORT;
    bool listen_all = false;
    std::string cors, model_arg, cfg_path;
    if (const char * e = getenv(CFG_ENV)) if (*e) cfg_path = e;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto val = [&]() -> std::string { if (i + 1 >= argc) { fprintf(stderr, "%s needs a value\n", a.c_str()); exit(2); } return argv[++i]; };
        if (a == "--port") port = atoi(val().c_str());
        else if (a == "--listen") listen_all = true;
        else if (a == "--cors") cors = val();
        else if (a == "--model" && !ZIMAGE) model_arg = val();
        else if (a == "--config") cfg_path = val();
        else {
            fprintf(stderr, API_EXE_NAME ": what is %s? (" API_EXE_NAME " [--port %d] [--listen] [--cors origin]%s [--config " CFG_FILE "])\n",
                    a.c_str(), DEFAULT_PORT, ZIMAGE ? "" : " [--model q8|q4]");
            return 2;
        }
    }
    if (cfg_path.empty()) {                                       // beside the exe, or (as zimage-make looks) one folder up
        cfg_path = exe_dir() + "\\" CFG_FILE;
        std::error_code ec;
        if (!fs::exists(fs::u8path(cfg_path), ec) && fs::exists(fs::u8path(exe_dir() + "\\..\\" CFG_FILE), ec)) cfg_path = exe_dir() + "\\..\\" CFG_FILE;
    }
    try {
        load_config(cfg_path, model_arg);
    } catch (const std::exception & e) {
        fprintf(stderr, API_EXE_NAME ": %s\n", e.what());
        return 1;
    }

    httplib::Server srv;
    srv.set_payload_max_length((size_t) 64 << 20);
    srv.set_read_timeout(60, 0);
    srv.set_write_timeout(600, 0);
    if (!cors.empty()) {
        srv.set_default_headers({ { "Access-Control-Allow-Origin", cors }, { "Access-Control-Allow-Headers", "Content-Type, Authorization" },
                                  { "Access-Control-Allow-Methods", "GET, POST, OPTIONS" } });
        srv.Options(R"(.*)", [](const httplib::Request &, httplib::Response & res) { res.status = 204; });
    }
    auto send = [](httplib::Response & res, const json & j) { res.set_content(j.dump(), "application/json"); };
    auto parse = [](const httplib::Request & req, httplib::Response & res, json & out) -> bool {
        try { out = req.body.empty() ? json::object() : json::parse(req.body); }
        catch (const std::exception & e) { res.status = 400; res.set_content(json{ { "error", std::string("bad JSON: ") + e.what() } }.dump(), "application/json"); return false; }
        if (!out.is_object()) { res.status = 400; res.set_content(json{ { "error", "the body must be a JSON object" } }.dump(), "application/json"); return false; }
        return true;
    };

    srv.Get("/", [](const httplib::Request &, httplib::Response & res) {
        res.set_content(ZIMAGE ? APP_LABEL " - AUTOMATIC1111-compatible API (POST /sdapi/v1/txt2img)\n"
                               : APP_LABEL " - AUTOMATIC1111-compatible API (POST /sdapi/v1/txt2img, /sdapi/v1/img2img)\n", "text/plain");
    });
    srv.Get("/internal/ping", [&](const httplib::Request &, httplib::Response & res) { send(res, json::object()); });
    // a field of the wrong type (null where a number belongs, ...) is the client's mistake: 422 with what json said
    auto gen = [&](const httplib::Request & req, httplib::Response & res, bool i2i) {
        json j;
        if (!parse(req, res, j)) return;
        try { generate(j, i2i, res); }
        catch (const json::exception & e) {
            { std::lock_guard<std::mutex> lk(g_prog.m); g_prog.busy = false; }
            res.status = 422;
            res.set_content(json{ { "error", std::string("a field has the wrong type: ") + e.what() } }.dump(), "application/json");
        }
    };
    srv.Post("/sdapi/v1/txt2img", [&](const httplib::Request & req, httplib::Response & res) { gen(req, res, false); });
    srv.Post("/sdapi/v1/img2img", [&](const httplib::Request & req, httplib::Response & res) { gen(req, res, true); });
    srv.Get("/sdapi/v1/progress", [&](const httplib::Request &, httplib::Response & res) {
        std::lock_guard<std::mutex> lk(g_prog.m);
        double frac = 0.0, eta = 0.0;
        if (g_prog.busy && g_prog.job_count > 0) {
            frac = (g_prog.job_no + g_prog.frac) / g_prog.job_count;
            const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - g_prog.t0).count();
            eta = frac > 0.02 ? el / frac - el : 0.0;
        }
        send(res, { { "progress", frac }, { "eta_relative", eta },
                    { "state", { { "skipped", false }, { "interrupted", g_interrupt.load() }, { "stopping_generation", false },
                                 { "job", g_prog.busy ? "job(" + std::to_string(g_prog.job_no) + ")" : "" }, { "job_count", g_prog.busy ? g_prog.job_count : 0 },
                                 { "job_timestamp", g_prog.job_timestamp }, { "job_no", g_prog.job_no },
                                 { "sampling_step", g_prog.step }, { "sampling_steps", g_prog.steps } } },
                    { "current_image", nullptr }, { "textinfo", g_prog.busy ? g_prog.stage : "" } });
    });
    srv.Post("/sdapi/v1/interrupt", [&](const httplib::Request &, httplib::Response & res) { g_interrupt = true; send(res, json::object()); });
    srv.Post("/sdapi/v1/skip", [&](const httplib::Request &, httplib::Response & res) { send(res, json::object()); });
    srv.Get("/sdapi/v1/sd-models", [&](const httplib::Request &, httplib::Response & res) {
        json a = json::array();
        for (const char * m : { "q8", "q4" }) {
            if ((std::string(m) == "q8" && !g_cfg.has_q8) || (std::string(m) == "q4" && !g_cfg.has_q4)) continue;
            a.push_back({ { "title", model_title(m) }, { "model_name", model_name(m) }, { "hash", nullptr }, { "sha256", nullptr },
                          { "filename", model_name(m) + ".gguf" }, { "config", nullptr } });
        }
        send(res, a);
    });
    srv.Get("/sdapi/v1/options", [&](const httplib::Request &, httplib::Response & res) {
        send(res, { { "sd_model_checkpoint", model_title(g_cfg.model) }, { "samples_format", "png" }, { "sd_checkpoint_hash", nullptr },
                    { "CLIP_stop_at_last_layers", 1 }, { "sd_vae", "Automatic" } });
    });
    srv.Post("/sdapi/v1/options", [&](const httplib::Request & req, httplib::Response & res) {
        json j;
        if (!parse(req, res, j)) return;
        const std::string ck = j.value("sd_model_checkpoint", std::string());
        if (ZIMAGE) {}                                            // one model: nothing to switch
        else if (ck.find("q4") != std::string::npos || ck.find("Q4") != std::string::npos) { if (g_cfg.has_q4) g_cfg.model = "q4"; }
        else if (ck.find("q8") != std::string::npos || ck.find("Q8") != std::string::npos) { if (g_cfg.has_q8) g_cfg.model = "q8"; }
        send(res, json::object());
    });
    srv.Get("/sdapi/v1/samplers", [&](const httplib::Request &, httplib::Response & res) {
        send(res, json::array({ { { "name", "Euler" }, { "aliases", json::array({ "euler", "flowmatch_euler" }) }, { "options", json::object() } } }));
    });
    srv.Get("/sdapi/v1/schedulers", [&](const httplib::Request &, httplib::Response & res) {
        send(res, json::array({ { { "name", "flowmatch" }, { "label", "FlowMatch" }, { "aliases", nullptr }, { "default_rho", -1 }, { "need_inner_model", false } } }));
    });
    srv.Get("/sdapi/v1/upscalers", [&](const httplib::Request &, httplib::Response & res) {
        send(res, json::array({ { { "name", "QuickSRNet x4 (NPU)" }, { "model_name", "quicksrnet_large" }, { "model_path", nullptr }, { "model_url", nullptr }, { "scale", 4 } } }));
    });
    for (const char * ep : { "/sdapi/v1/sd-vae", "/sdapi/v1/loras", "/sdapi/v1/prompt-styles", "/sdapi/v1/hypernetworks", "/sdapi/v1/face-restorers",
                             "/sdapi/v1/realesrgan-models", "/sdapi/v1/sd-modules" })
        srv.Get(ep, [&](const httplib::Request &, httplib::Response & res) { send(res, json::array()); });
    srv.Get("/sdapi/v1/embeddings", [&](const httplib::Request &, httplib::Response & res) { send(res, { { "loaded", json::object() }, { "skipped", json::object() } }); });
    srv.Get("/sdapi/v1/cmd-flags", [&](const httplib::Request &, httplib::Response & res) { send(res, { { "api", true }, { "listen", false } }); });
    srv.Get("/sdapi/v1/memory", [&](const httplib::Request &, httplib::Response & res) {
        MEMORYSTATUSEX ms{ sizeof(ms) };
        GlobalMemoryStatusEx(&ms);
        send(res, { { "ram", { { "free", ms.ullAvailPhys }, { "used", ms.ullTotalPhys - ms.ullAvailPhys }, { "total", ms.ullTotalPhys } } }, { "cuda", { { "error", "no CUDA: the Snapdragon NPU" } } } });
    });
    srv.Post("/sdapi/v1/refresh-checkpoints", [&](const httplib::Request &, httplib::Response & res) { send(res, json::object()); });

    const std::string host = listen_all ? "0.0.0.0" : "127.0.0.1";
    std::string sizes;
    for (const Size & s : g_cfg.dec) sizes += (sizes.empty() ? "" : ", ") + std::to_string(s.w) + "x" + std::to_string(s.h);
    if (ZIMAGE) sizes = "any 256..2048 in steps of 16";
    printf(LOG_TAG " " APP_LABEL " A1111 API on http://%s:%d  model %s, sizes %s%s, %d steps%s\n", host.c_str(), port,
           ZIMAGE ? g_cfg.zi_stem.c_str() : g_cfg.model.c_str(), sizes.c_str(), g_cfg.enc.empty() ? "" : ", editing (img2img)", g_cfg.def_steps,
           listen_all ? "  - answering on EVERY network interface (--listen)" : "");
    fflush(stdout);
    if (!srv.listen(host, port)) {
        fprintf(stderr, API_EXE_NAME ": cannot listen on %s:%d (is the port taken? --port N)\n", host.c_str(), port);
        return 1;
    }
    return 0;
}
