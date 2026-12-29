// tx1-lora-train: real on-device LoRA trainer for llama-architecture GGUF models.
//
// Why this exists: llama.cpp b5488's llama-finetune trains ALL F32 weights of a
// full model (no LoRA, refuses non-F32 params, writes a whole new model). The
// TX1 runs SmolVLM-500M Q8_0, so this tool instead:
//   * reads the base GGUF directly (Q8_0 / Q4_K / Q5_K / Q6_K / Q4_0 / ... kept quantized),
//   * adds LoRA A/B on attn_q, attn_k, attn_v, attn_output, ffn_gate, ffn_up, ffn_down,
//   * resumes from an existing b5488 LoRA GGUF (the index's current weights),
//   * runs forward + backward through the frozen base, AdamW on A/B only,
//     cross-entropy on the assistant target tokens only,
//   * writes a b5488-compatible LoRA GGUF (general.type=adapter, adapter.type=lora).
//
// Build: g++ -O3 -std=c++11 -fopenmp tx1_lora_train.cpp -o tx1-lora-train
// C++11 only (GCC 8.4 / Ubuntu 18.04 aarch64).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <map>
#include <utility>
#include <string>
#include <sstream>
#include <vector>
#include <fcntl.h>
#include <pthread.h>
#include <utime.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef _OPENMP
#include <omp.h>
#endif

// ------------------------------------------------------------------ fp16
static float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1f;
    uint32_t mant = h & 0x3ff;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 127 - 15 + 1;
            while ((mant & 0x400) == 0) { mant <<= 1; exp--; }
            mant &= 0x3ff;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

// 64 KB lookup table: every fp16 bit pattern -> fp32. Filled once in main()
// before load_model(), so Q8_0/Q4_0/F16 dequant and the fused Q8_0 kernels are
// a single array lookup instead of software bit twiddling.
static float g_fp16_lut[65536];
static void init_fp16_lut() {
    for (int i = 0; i < 65536; i++) g_fp16_lut[i] = fp16_to_fp32((uint16_t)i);
}

static void die(const std::string & msg) {
    fprintf(stderr, "tx1-lora-train: error: %s\n", msg.c_str());
    exit(2);
}

// ------------------------------------------------------------------ GGUF reader
enum {
    GT_F32 = 0, GT_F16 = 1, GT_Q4_0 = 2, GT_Q4_1 = 3, GT_Q5_0 = 6, GT_Q5_1 = 7, GT_Q8_0 = 8,
    GT_Q4_K = 12, GT_Q5_K = 13, GT_Q6_K = 14
};

struct GTensor {
    std::string name;
    int n_dims;
    int64_t ne[4];
    uint32_t type;
    uint64_t offset;
    const uint8_t * data;
};

struct GGUF {
    int fd;
    const uint8_t * base;
    size_t size;
    std::map<std::string, std::string> kv_str;
    std::map<std::string, double> kv_num;
    std::map<std::string, GTensor> tensors;
    std::vector<std::string> order;
};

struct Cursor {
    const uint8_t * p;
    const uint8_t * end;
    void need(size_t n) { if (p + n > end) die("truncated GGUF"); }
    uint32_t u32() { need(4); uint32_t v; memcpy(&v, p, 4); p += 4; return v; }
    uint64_t u64() { need(8); uint64_t v; memcpy(&v, p, 8); p += 8; return v; }
    std::string str() {
        uint64_t n = u64();
        need(n);
        std::string s((const char *)p, (size_t)n);
        p += n;
        return s;
    }
};

static size_t kv_scalar_size(uint32_t t) {
    switch (t) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
    }
    return 0;
}

static double kv_scalar_num(const uint8_t * p, uint32_t t) {
    switch (t) {
        case 0: return *p;
        case 1: return *(const int8_t *)p;
        case 2: { uint16_t v; memcpy(&v, p, 2); return v; }
        case 3: { int16_t v; memcpy(&v, p, 2); return v; }
        case 4: { uint32_t v; memcpy(&v, p, 4); return v; }
        case 5: { int32_t v; memcpy(&v, p, 4); return v; }
        case 6: { float v; memcpy(&v, p, 4); return v; }
        case 7: return *p ? 1 : 0;
        case 10: { uint64_t v; memcpy(&v, p, 8); return (double)v; }
        case 11: { int64_t v; memcpy(&v, p, 8); return (double)v; }
        case 12: { double v; memcpy(&v, p, 8); return v; }
    }
    return 0;
}

static void skip_value(Cursor & c, uint32_t t) {
    if (t == 8) { c.str(); return; }
    if (t == 9) {
        uint32_t et = c.u32();
        uint64_t n = c.u64();
        for (uint64_t i = 0; i < n; i++) skip_value(c, et);
        return;
    }
    size_t s = kv_scalar_size(t);
    if (!s) die("bad GGUF kv type");
    c.need(s);
    c.p += s;
}

static bool gguf_open(GGUF & g, const std::string & path) {
    g.fd = open(path.c_str(), O_RDONLY);
    if (g.fd < 0) return false;
    struct stat st;
    if (fstat(g.fd, &st) != 0) return false;
    g.size = (size_t)st.st_size;
    void * m = mmap(NULL, g.size, PROT_READ, MAP_PRIVATE, g.fd, 0);
    if (m == MAP_FAILED) return false;
    g.base = (const uint8_t *)m;
    Cursor c;
    c.p = g.base;
    c.end = g.base + g.size;
    c.need(4);
    if (memcmp(c.p, "GGUF", 4) != 0) die(path + " is not a GGUF file");
    c.p += 4;
    uint32_t ver = c.u32();
    if (ver < 2 || ver > 3) die("unsupported GGUF version");
    uint64_t nt = c.u64();
    uint64_t nkv = c.u64();
    uint64_t alignment = 32;
    for (uint64_t i = 0; i < nkv; i++) {
        std::string key = c.str();
        uint32_t t = c.u32();
        if (t == 8) {
            g.kv_str[key] = c.str();
        } else if (t != 9 && kv_scalar_size(t)) {
            g.kv_num[key] = kv_scalar_num(c.p, t);
            c.p += kv_scalar_size(t);
            if (key == "general.alignment") alignment = (uint64_t)g.kv_num[key];
        } else {
            skip_value(c, t);
        }
    }
    std::vector<GTensor> ts;
    for (uint64_t i = 0; i < nt; i++) {
        GTensor t;
        t.name = c.str();
        t.n_dims = (int)c.u32();
        for (int d = 0; d < 4; d++) t.ne[d] = 1;
        for (int d = 0; d < t.n_dims; d++) t.ne[d] = (int64_t)c.u64();
        t.type = c.u32();
        t.offset = c.u64();
        t.data = NULL;
        ts.push_back(t);
    }
    uint64_t pos = (uint64_t)(c.p - g.base);
    uint64_t data0 = (pos + alignment - 1) / alignment * alignment;
    for (size_t i = 0; i < ts.size(); i++) {
        ts[i].data = g.base + data0 + ts[i].offset;
        g.tensors[ts[i].name] = ts[i];
        g.order.push_back(ts[i].name);
    }
    return true;
}

static std::string kv_s(GGUF & g, const std::string & k, const std::string & def) {
    std::map<std::string, std::string>::iterator it = g.kv_str.find(k);
    return it == g.kv_str.end() ? def : it->second;
}
static double kv_n(GGUF & g, const std::string & k, double def) {
    std::map<std::string, double>::iterator it = g.kv_num.find(k);
    return it == g.kv_num.end() ? def : it->second;
}

// ------------------------------------------------------------------ dequant
static void get_scale_min_k4(int j, const uint8_t * q, uint8_t * d, uint8_t * m) {
    if (j < 4) {
        *d = q[j] & 63; *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
    }
}

// Dequantize n elements (one row) of the given type.
static void dequant_row(uint32_t type, const uint8_t * src, float * y, int64_t n) {
    int64_t i, j;
    switch (type) {
    case GT_F32:
        memcpy(y, src, sizeof(float) * n);
        return;
    case GT_F16:
        for (i = 0; i < n; i++) { uint16_t h; memcpy(&h, src + 2 * i, 2); y[i] = g_fp16_lut[h]; }
        return;
    case GT_Q8_0: {
        int64_t nb = n / 32;
        for (i = 0; i < nb; i++) {
            const uint8_t * b = src + i * 34;
            uint16_t h; memcpy(&h, b, 2);
            float d = g_fp16_lut[h];
            const int8_t * q = (const int8_t *)(b + 2);
            for (j = 0; j < 32; j++) y[i * 32 + j] = q[j] * d;
        }
        return;
    }
    case GT_Q4_0: {
        int64_t nb = n / 32;
        for (i = 0; i < nb; i++) {
            const uint8_t * b = src + i * 18;
            uint16_t h; memcpy(&h, b, 2);
            float d = g_fp16_lut[h];
            for (j = 0; j < 16; j++) {
                y[i * 32 + j] = ((b[2 + j] & 0xF) - 8) * d;
                y[i * 32 + j + 16] = ((b[2 + j] >> 4) - 8) * d;
            }
        }
        return;
    }
    case GT_Q4_1: {
        int64_t nb = n / 32;
        for (i = 0; i < nb; i++) {
            const uint8_t * b = src + i * 20;
            uint16_t h; memcpy(&h, b, 2); float d = g_fp16_lut[h];
            memcpy(&h, b + 2, 2); float m = g_fp16_lut[h];
            for (j = 0; j < 16; j++) {
                y[i * 32 + j] = (b[4 + j] & 0xF) * d + m;
                y[i * 32 + j + 16] = (b[4 + j] >> 4) * d + m;
            }
        }
        return;
    }
    case GT_Q5_0: {
        int64_t nb = n / 32;
        for (i = 0; i < nb; i++) {
            const uint8_t * b = src + i * 22;
            uint16_t h; memcpy(&h, b, 2); float d = g_fp16_lut[h];
            uint32_t qh; memcpy(&qh, b + 2, 4);
            const uint8_t * qs = b + 6;
            for (j = 0; j < 16; j++) {
                uint8_t xh0 = ((qh >> (j + 0)) << 4) & 0x10;
                uint8_t xh1 = ((qh >> (j + 12))) & 0x10;
                y[i * 32 + j] = (((qs[j] & 0xF) | xh0) - 16) * d;
                y[i * 32 + j + 16] = (((qs[j] >> 4) | xh1) - 16) * d;
            }
        }
        return;
    }
    case GT_Q5_1: {
        int64_t nb = n / 32;
        for (i = 0; i < nb; i++) {
            const uint8_t * b = src + i * 24;
            uint16_t h; memcpy(&h, b, 2); float d = g_fp16_lut[h];
            memcpy(&h, b + 2, 2); float m = g_fp16_lut[h];
            uint32_t qh; memcpy(&qh, b + 4, 4);
            const uint8_t * qs = b + 8;
            for (j = 0; j < 16; j++) {
                uint8_t xh0 = ((qh >> (j + 0)) << 4) & 0x10;
                uint8_t xh1 = ((qh >> (j + 12))) & 0x10;
                y[i * 32 + j] = ((qs[j] & 0xF) | xh0) * d + m;
                y[i * 32 + j + 16] = ((qs[j] >> 4) | xh1) * d + m;
            }
        }
        return;
    }
    case GT_Q4_K: {
        int64_t nb = n / 256;
        for (i = 0; i < nb; i++) {
            const uint8_t * b = src + i * 144;
            uint16_t h; memcpy(&h, b, 2); float d = g_fp16_lut[h];
            memcpy(&h, b + 2, 2); float mn = g_fp16_lut[h];
            const uint8_t * scales = b + 4;
            const uint8_t * q = b + 16;
            float * yy = y + i * 256;
            int is = 0;
            uint8_t sc, m;
            for (j = 0; j < 256; j += 64) {
                get_scale_min_k4(is + 0, scales, &sc, &m);
                float d1 = d * sc, m1 = mn * m;
                get_scale_min_k4(is + 1, scales, &sc, &m);
                float d2 = d * sc, m2 = mn * m;
                for (int l = 0; l < 32; l++) *yy++ = d1 * (q[l] & 0xF) - m1;
                for (int l = 0; l < 32; l++) *yy++ = d2 * (q[l] >> 4) - m2;
                q += 32; is += 2;
            }
        }
        return;
    }
    case GT_Q5_K: {
        int64_t nb = n / 256;
        for (i = 0; i < nb; i++) {
            const uint8_t * b = src + i * 176;
            uint16_t h; memcpy(&h, b, 2); float d = g_fp16_lut[h];
            memcpy(&h, b + 2, 2); float mn = g_fp16_lut[h];
            const uint8_t * scales = b + 4;
            const uint8_t * qh = b + 16;
            const uint8_t * ql = b + 48;
            float * yy = y + i * 256;
            int is = 0;
            uint8_t sc, m;
            uint8_t u1 = 1, u2 = 2;
            for (j = 0; j < 256; j += 64) {
                get_scale_min_k4(is + 0, scales, &sc, &m);
                float d1 = d * sc, m1 = mn * m;
                get_scale_min_k4(is + 1, scales, &sc, &m);
                float d2 = d * sc, m2 = mn * m;
                for (int l = 0; l < 32; l++) *yy++ = d1 * ((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1;
                for (int l = 0; l < 32; l++) *yy++ = d2 * ((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
                ql += 32; is += 2;
                u1 <<= 2; u2 <<= 2;
            }
        }
        return;
    }
    case GT_Q6_K: {
        int64_t nb = n / 256;
        for (i = 0; i < nb; i++) {
            const uint8_t * b = src + i * 210;
            const uint8_t * ql = b;
            const uint8_t * qh = b + 128;
            const int8_t * sc = (const int8_t *)(b + 192);
            uint16_t h; memcpy(&h, b + 208, 2); float d = g_fp16_lut[h];
            float * yy = y + i * 256;
            for (int nn = 0; nn < 256; nn += 128) {
                for (int l = 0; l < 32; l++) {
                    int is = l / 16;
                    int8_t q1 = (int8_t)((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    int8_t q3 = (int8_t)((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                    int8_t q4 = (int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                    yy[l + 0] = d * sc[is + 0] * q1;
                    yy[l + 32] = d * sc[is + 2] * q2;
                    yy[l + 64] = d * sc[is + 4] * q3;
                    yy[l + 96] = d * sc[is + 6] * q4;
                }
                yy += 128; ql += 64; qh += 32; sc += 8;
            }
        }
        return;
    }
    }
    die("unsupported tensor type " + std::to_string(type));
}

static size_t row_bytes(uint32_t type, int64_t n) {
    switch (type) {
        case GT_F32: return 4 * n;
        case GT_F16: return 2 * n;
        case GT_Q8_0: return 34 * (n / 32);
        case GT_Q4_0: return 18 * (n / 32);
        case GT_Q4_1: return 20 * (n / 32);
        case GT_Q5_0: return 22 * (n / 32);
        case GT_Q5_1: return 24 * (n / 32);
        case GT_Q4_K: return 144 * (n / 256);
        case GT_Q5_K: return 176 * (n / 256);
        case GT_Q6_K: return 210 * (n / 256);
    }
    die("unsupported tensor type " + std::to_string(type));
    return 0;
}

// ------------------------------------------------------------------ model
struct Weight {
    const GTensor * t;
    int64_t in, out;
    const float * bias; // optional, owned
};

struct LoRA {
    std::string name;   // base tensor name, e.g. blk.0.attn_q.weight
    int64_t in, out, r;
    std::vector<float> A, B;       // A: [r][in], B: [out][r]
    std::vector<float> gA, gB, mA, vA, mB, vB;
    std::vector<float> h;          // [T][r] saved from forward
};

struct Layer {
    const float * attn_norm;
    const float * ffn_norm;
    Weight q, k, v, o, gate, up, down;
    int lq, lk, lv, lo, lg, lu, ld; // LoRA indices or -1
    // activations
    std::vector<float> x_in;     // [T][n_embd] residual input
    std::vector<float> xn;       // [T][n_embd] attn rmsnorm out
    std::vector<float> qh, kh, vh; // after proj (+rope for q,k)
    std::vector<float> att;      // [n_head][T][T] probs
    std::vector<float> ao;       // [T][n_embd] attention concat
    std::vector<float> x_mid;    // [T][n_embd] after attn residual
    std::vector<float> fn;       // ffn rmsnorm out
    std::vector<float> g_pre, u_pre, hid; // [T][n_ff]
};

struct Model {
    GGUF g;
    std::string arch;
    int n_layer, n_embd, n_ff, n_head, n_head_kv, head_dim;
    int n_vocab;
    float eps, freq_base;
    bool rope_neox;
    const GTensor * tok_embd;
    const GTensor * output;
    std::vector<float> output_norm;
    std::vector<Layer> layers;
    std::vector<std::vector<float> > owned; // norm/bias storage
    std::vector<LoRA> loras;
    float lora_scale;
    int rank;
    int min_lora_layer; // lowest layer index that has any LoRA adapter
};

static const float * load_f32_vec(Model & m, const std::string & name, int64_t expect) {
    std::map<std::string, GTensor>::iterator it = m.g.tensors.find(name);
    if (it == m.g.tensors.end()) return NULL;
    const GTensor & t = it->second;
    int64_t n = t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3];
    if (expect > 0 && n != expect) die(name + " has unexpected size");
    std::vector<float> v(n);
    dequant_row(t.type, t.data, &v[0], n);
    m.owned.push_back(v);
    return &m.owned.back()[0];
}

static Weight load_weight(Model & m, const std::string & name, bool required) {
    Weight w;
    w.t = NULL; w.bias = NULL; w.in = w.out = 0;
    std::map<std::string, GTensor>::iterator it = m.g.tensors.find(name);
    if (it == m.g.tensors.end()) {
        if (required) die("missing tensor " + name);
        return w;
    }
    w.t = &it->second;
    w.in = w.t->ne[0];
    w.out = w.t->ne[1];
    std::string bn = name.substr(0, name.size() - 7) + ".bias";
    if (name.size() > 7 && name.substr(name.size() - 7) == ".weight")
        w.bias = load_f32_vec(m, bn, w.out);
    return w;
}

static void load_model(Model & m, const std::string & path) {
    if (!gguf_open(m.g, path)) die("cannot open base model " + path);
    m.arch = kv_s(m.g, "general.architecture", "");
    if (m.arch != "llama" && m.arch != "qwen2") die("unsupported architecture '" + m.arch + "' (need llama or qwen2)");
    std::string p = m.arch + ".";
    m.n_layer = (int)kv_n(m.g, p + "block_count", 0);
    m.n_embd = (int)kv_n(m.g, p + "embedding_length", 0);
    m.n_ff = (int)kv_n(m.g, p + "feed_forward_length", 0);
    m.n_head = (int)kv_n(m.g, p + "attention.head_count", 0);
    m.n_head_kv = (int)kv_n(m.g, p + "attention.head_count_kv", m.n_head);
    m.head_dim = m.n_embd / m.n_head;
    m.eps = (float)kv_n(m.g, p + "attention.layer_norm_rms_epsilon", 1e-5);
    m.freq_base = (float)kv_n(m.g, p + "rope.freq_base", 10000.0);
    m.rope_neox = (m.arch == "qwen2");
    if (kv_n(m.g, p + "rope.scaling.type", 0) != 0) { /* ignore */ }
    if (m.g.kv_str.count(p + "rope.scaling.type")) die("rope scaling is not supported by the trainer");
    m.min_lora_layer = 0;
    m.tok_embd = &m.g.tensors["token_embd.weight"];
    m.n_vocab = (int)m.tok_embd->ne[1];
    if (m.g.tensors.count("output.weight")) m.output = &m.g.tensors["output.weight"];
    else m.output = m.tok_embd;
    const float * on = load_f32_vec(m, "output_norm.weight", m.n_embd);
    m.output_norm.assign(on, on + m.n_embd);
    for (int il = 0; il < m.n_layer; il++) {
        char buf[64];
        snprintf(buf, sizeof(buf), "blk.%d.", il);
        std::string b = buf;
        Layer L;
        L.attn_norm = load_f32_vec(m, b + "attn_norm.weight", m.n_embd);
        L.ffn_norm = load_f32_vec(m, b + "ffn_norm.weight", m.n_embd);
        L.q = load_weight(m, b + "attn_q.weight", true);
        L.k = load_weight(m, b + "attn_k.weight", true);
        L.v = load_weight(m, b + "attn_v.weight", true);
        L.o = load_weight(m, b + "attn_output.weight", true);
        L.gate = load_weight(m, b + "ffn_gate.weight", true);
        L.up = load_weight(m, b + "ffn_up.weight", true);
        L.down = load_weight(m, b + "ffn_down.weight", true);
        L.lq = L.lk = L.lv = L.lo = L.lg = L.lu = L.ld = -1;
        m.layers.push_back(L);
    }
}

// ------------------------------------------------------------------ math
static inline float dot(const float * a, const float * b, int64_t n) {
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    int64_t i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    for (; i < n; i++) s0 += a[i] * b[i];
    return (s0 + s1) + (s2 + s3);
}

// Fused Q8_0 dot: s = sum_blocks d_b * sum_j q[j] * x[j]. No temporary float row.
// Inner 32-wide loop is auto-vectorized by GCC -O3 -march=native -ffast-math
// (SSE/AVX on x86, NEON on ARM Cortex-A57).
static inline float dot_q8_0(const uint8_t * qrow, const float * x, int64_t n) {
    int64_t nb = n / 32;
    float s = 0.f;
    for (int64_t b = 0; b < nb; b++) {
        const uint8_t * blk = qrow + b * 34;
        uint16_t h;
        memcpy(&h, blk, 2);
        float d = g_fp16_lut[h];
        const int8_t * q = (const int8_t *)(blk + 2);
        const float * xb = x + b * 32;
        float sum = 0.f;
        for (int j = 0; j < 32; j++) sum += (float)q[j] * xb[j];
        s += d * sum;
    }
    return s;
}

// Fused Q8_0 axpy: acc[i] += g * d_b * q[i]
static inline void axpy_q8_0(const uint8_t * qrow, float g, float * acc, int64_t n) {
    int64_t nb = n / 32;
    for (int64_t b = 0; b < nb; b++) {
        const uint8_t * blk = qrow + b * 34;
        uint16_t h;
        memcpy(&h, blk, 2);
        float gd = g * g_fp16_lut[h];
        const int8_t * q = (const int8_t *)(blk + 2);
        float * ab = acc + b * 32;
        for (int j = 0; j < 32; j++) ab[j] += gd * (float)q[j];
    }
}

static std::vector<float> g_rowbuf;

// Y[t][o] = X[t] . W[o] (+ bias) + lora
static void linear_fwd(const Weight & w, LoRA * lo, float scale, const float * X, float * Y, int T) {
    int64_t in = w.in, out = w.out;
    size_t rb = row_bytes(w.t->type, in);
    #pragma omp parallel
    {
        std::vector<float> row(in);
        // Fused Q8_0 avoids the float row entirely, which wins for a single
        // token; for T > 1 dequantizing the row once and reusing it across all
        // T tokens is cheaper than decoding the int8 weights T times.
        bool q8 = (w.t->type == GT_Q8_0) && T == 1;
        #pragma omp for schedule(static)
        for (int64_t o = 0; o < out; o++) {
            const uint8_t * wr = w.t->data + rb * o;
            if (!q8) dequant_row(w.t->type, wr, &row[0], in);
            for (int t = 0; t < T; t++) {
                float s = q8 ? dot_q8_0(wr, X + (int64_t)t * in, in)
                             : dot(&row[0], X + (int64_t)t * in, in);
                if (w.bias) s += w.bias[o];
                Y[(int64_t)t * out + o] = s;
            }
        }
    }
    if (lo) {
        int64_t r = lo->r;
        lo->h.assign((size_t)T * r, 0.f);
        for (int t = 0; t < T; t++)
            for (int64_t k = 0; k < r; k++)
                lo->h[(int64_t)t * r + k] = dot(&lo->A[k * in], X + (int64_t)t * in, in);
        #pragma omp parallel for schedule(static)
        for (int64_t o = 0; o < out; o++) {
            for (int t = 0; t < T; t++) {
                float s = 0;
                for (int64_t k = 0; k < r; k++) s += lo->h[(int64_t)t * r + k] * lo->B[o * r + k];
                Y[(int64_t)t * out + o] += scale * s;
            }
        }
    }
}

// dX[t][i] (+)= sum_o dY[t][o] W[o][i] (+ lora). accumulate if add.
static void linear_bwd_dx(const Weight & w, LoRA * lo, float scale, const float * dY, float * dX, int T, bool add) {
    int64_t in = w.in, out = w.out;
    size_t rb = row_bytes(w.t->type, in);
    #pragma omp parallel
    {
        std::vector<float> row(in);
        std::vector<float> acc((size_t)T * in, 0.f);
        bool q8 = (w.t->type == GT_Q8_0) && T == 1;
        #pragma omp for schedule(static)
        for (int64_t o = 0; o < out; o++) {
            const uint8_t * wr = w.t->data + rb * o;
            if (!q8) dequant_row(w.t->type, wr, &row[0], in);
            for (int t = 0; t < T; t++) {
                float g = dY[(int64_t)t * out + o];
                if (g == 0.f) continue;
                float * a = &acc[(int64_t)t * in];
                if (q8) {
                    axpy_q8_0(wr, g, a, in);
                } else {
                    for (int64_t i = 0; i < in; i++) a[i] += g * row[i];
                }
            }
        }
        #pragma omp critical
        {
            for (size_t i = 0; i < acc.size(); i++) {
                if (add) dX[i] += acc[i]; else dX[i] = acc[i];
            }
            add = true;
        }
    }
    if (lo) {
        int64_t r = lo->r;
        // dh = scale * dY B ; dX += dh A
        for (int t = 0; t < T; t++) {
            for (int64_t k = 0; k < r; k++) {
                float dh = 0;
                for (int64_t o = 0; o < out; o++) dh += dY[(int64_t)t * out + o] * lo->B[o * r + k];
                dh *= scale;
                float * dx = dX + (int64_t)t * in;
                const float * a = &lo->A[k * in];
                for (int64_t i = 0; i < in; i++) dx[i] += dh * a[i];
            }
        }
        // grads
        for (int t = 0; t < T; t++) {
            const float * x = NULL; // filled by caller via separate function
            (void)x;
        }
    }
}

static void lora_grads(LoRA * lo, float scale, const float * X, const float * dY, int T) {
    if (!lo) return;
    int64_t r = lo->r, in = lo->in, out = lo->out;
    for (int t = 0; t < T; t++) {
        // dB[o][k] += scale * dY[t][o] * h[t][k]
        for (int64_t o = 0; o < out; o++) {
            float g = scale * dY[(int64_t)t * out + o];
            if (g == 0.f) continue;
            for (int64_t k = 0; k < r; k++) lo->gB[o * r + k] += g * lo->h[(int64_t)t * r + k];
        }
        for (int64_t k = 0; k < r; k++) {
            float dh = 0;
            for (int64_t o = 0; o < out; o++) dh += dY[(int64_t)t * out + o] * lo->B[o * r + k];
            dh *= scale;
            const float * x = X + (int64_t)t * in;
            float * ga = &lo->gA[k * in];
            for (int64_t i = 0; i < in; i++) ga[i] += dh * x[i];
        }
    }
}

static void rmsnorm_fwd(const float * x, const float * w, float * y, int n, float eps) {
    double ss = 0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * x[i];
    float inv = 1.0f / sqrtf((float)(ss / n) + eps);
    for (int i = 0; i < n; i++) y[i] = x[i] * inv * w[i];
}

// dx += d(rmsnorm)/dx
static void rmsnorm_bwd(const float * x, const float * w, const float * dy, float * dx, int n, float eps) {
    double ss = 0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * x[i];
    float inv = 1.0f / sqrtf((float)(ss / n) + eps);
    double s = 0;
    for (int i = 0; i < n; i++) s += (double)(dy[i] * w[i]) * (x[i] * inv);
    float mean = (float)(s / n);
    for (int i = 0; i < n; i++) {
        float nhat = x[i] * inv;
        dx[i] += (dy[i] * w[i] - nhat * mean) * inv;
    }
}

static inline float silu(float x) { return x / (1.0f + expf(-x)); }
static inline float silu_grad(float x) {
    float s = 1.0f / (1.0f + expf(-x));
    return s * (1.0f + x * (1.0f - s));
}

// ------------------------------------------------------------------ rope
static void rope_apply(Model & m, float * v, int pos, bool backward) {
    int hd = m.head_dim;
    int half = hd / 2;
    for (int i = 0; i < half; i++) {
        float freq = powf(m.freq_base, -2.0f * i / hd);
        float theta = pos * freq;
        float c = cosf(theta), s = sinf(theta);
        if (backward) s = -s;
        int i0, i1;
        if (m.rope_neox) { i0 = i; i1 = i + half; }
        else { i0 = 2 * i; i1 = 2 * i + 1; }
        float x0 = v[i0], x1 = v[i1];
        v[i0] = x0 * c - x1 * s;
        v[i1] = x0 * s + x1 * c;
    }
}

static LoRA * LP(Model & m, int idx) { return idx < 0 ? NULL : &m.loras[idx]; }

// ------------------------------------------------------------------ forward
// Stands for one row of image_emb in the tokens of a sample with several pictures.
static const int PICTURE_TOKEN = -1;

struct Run {
    std::vector<float> x;       // [T][n_embd]
    std::vector<float> xf;      // final norm
    int T;
};

// What enters the lowest layer with an adapter is the same every time for a sample, because the layers below never change.
// It is kept in RAM and on disk, so that only the first pass ever computes those layers.
struct Frozen {
    std::string dir;
    uint64_t salt;              // the model and the layer
    size_t ram_left;
    std::map<uint64_t, std::vector<float> > ram;
    bool on;
    int hits, misses;
    Frozen() : salt(0), ram_left(0), on(false), hits(0), misses(0) {}
};
static Frozen g_frozen;

static uint64_t fnv(uint64_t h, const void * p, size_t n) {
    const unsigned char * c = (const unsigned char *)p;
    for (size_t i = 0; i < n; i++) h = (h ^ c[i]) * 1099511628211ULL;
    return h;
}
static uint64_t words_hash(uint64_t h, const float * p, size_t n) {
    for (size_t i = 0; i < n; i++) {
        uint32_t w;
        memcpy(&w, p + i, 4);
        h = (h ^ w) * 1099511628211ULL;
        h ^= h >> 29;
    }
    return h;
}
static std::string frozen_file(uint64_t key) {
    char b[32];
    snprintf(b, sizeof(b), "/%016llx.act", (unsigned long long)key);
    return g_frozen.dir + b;
}
static bool frozen_get(uint64_t key, std::vector<float> & x) {
    std::map<uint64_t, std::vector<float> >::iterator it = g_frozen.ram.find(key);
    if (it != g_frozen.ram.end()) {
        if (it->second.size() != x.size()) return false;
        x = it->second;
        return true;
    }
    if (g_frozen.dir.empty()) return false;
    std::string path = frozen_file(key);
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) return false;
    std::vector<float> got(x.size());
    uint64_t sum = 0;
    bool ok = fread(&got[0], sizeof(float), got.size(), f) == got.size() && fread(&sum, sizeof(sum), 1, f) == 1 && fgetc(f) == EOF;
    fclose(f);
    if (!ok || sum != words_hash(key, &got[0], got.size())) return false;       // cut off by a power failure
    utime(path.c_str(), NULL);                                                  // used just now, see frozen_tidy() in lora_trainer.py
    x.swap(got);
    return true;
}
static void frozen_ram(uint64_t key, const std::vector<float> & x) {
    size_t n = x.size() * sizeof(float);
    if (n > g_frozen.ram_left || g_frozen.ram.count(key)) return;
    g_frozen.ram_left -= n;
    g_frozen.ram[key] = x;
}
static void frozen_put(uint64_t key, const std::vector<float> & x) {
    frozen_ram(key, x);
    if (g_frozen.dir.empty()) return;
    std::string path = frozen_file(key), tmp = path + ".tmp";
    FILE * f = fopen(tmp.c_str(), "wb");
    if (!f) return;
    uint64_t sum = words_hash(key, &x[0], x.size());
    bool ok = fwrite(&x[0], sizeof(float), x.size(), f) == x.size() && fwrite(&sum, sizeof(sum), 1, f) == 1;
    ok = fclose(f) == 0 && ok;
    if (!ok || rename(tmp.c_str(), path.c_str()) != 0) unlink(tmp.c_str());
}

static void forward(Model & m, const std::vector<int> & toks, Run & run,
                    const float * img_emb = NULL, int n_img = 0, int img_pos = 0, const std::vector<int> * after = NULL) {
    int NT = (int)toks.size();
    int V = (img_emb && n_img > 0) ? n_img : 0;
    int ipos = V > 0 ? img_pos : 0;
    if (ipos < 0) ipos = 0;
    if (ipos > NT) ipos = NT;
    int T = NT + V;
    int E = m.n_embd;
    run.T = T;
    run.x.assign((size_t)T * E, 0.f);
    size_t erb = row_bytes(m.tok_embd->type, E);
    for (int t = 0; t < ipos; t++) {
        int id = toks[t];
        if (id < 0 || id >= m.n_vocab) die("token id out of range");
        dequant_row(m.tok_embd->type, m.tok_embd->data + erb * id, &run.x[(size_t)t * E], E);
    }
    if (V > 0) {
        memcpy(&run.x[(size_t)ipos * E], img_emb, (size_t)V * E * sizeof(float));
    }
    const float * next_row = V > 0 ? NULL : img_emb;
    for (int t = ipos; t < NT; t++) {
        int id = toks[t];
        if (id == PICTURE_TOKEN && next_row) {      // the next row of the sample's pictures
            memcpy(&run.x[(size_t)(t + V) * E], next_row, (size_t)E * sizeof(float));
            next_row += E;
            continue;
        }
        if (id < 0 || id >= m.n_vocab) die("token id out of range");
        dequant_row(m.tok_embd->type, m.tok_embd->data + erb * id, &run.x[(size_t)(t + V) * E], E);
    }
    // Several endings of one text: each of the last tokens says which token it follows, and sees only that one's past.
    int tail = after ? (int)after->size() : 0, trunk = T - tail;
    std::vector<int> place(T);
    std::vector<char> sees((size_t)tail * tail, 0);
    for (int t = 0; t < T; t++) place[t] = t;
    for (int i = 0; i < tail; i++) {
        int p = (*after)[i] + V;
        if (p < trunk - 1 || p >= trunk + i) die("a token must follow the end of the text or an earlier ending");
        place[trunk + i] = place[p] + 1;
        if (p >= trunk) for (int j = 0; j < i; j++) sees[(size_t)i * tail + j] = sees[(size_t)(p - trunk) * tail + j];
        sees[(size_t)i * tail + i] = 1;
    }
    int HD = m.head_dim;
    int NH = m.n_head, NKV = m.n_head_kv;
    int QD = NH * HD, KVD = NKV * HD;
    int grp = NH / NKV;
    float ascale = 1.0f / sqrtf((float)HD);
    bool frozen = g_frozen.on && m.min_lora_layer > 0;
    uint64_t fkey = 0;
    int first_layer = 0;
    if (frozen) {
        fkey = words_hash(g_frozen.salt ^ (uint64_t)T, &run.x[0], run.x.size());
        if (tail) fkey = fnv(fkey, &(*after)[0], tail * sizeof(int));
        if (frozen_get(fkey, run.x)) { first_layer = m.min_lora_layer; g_frozen.hits++; frozen_ram(fkey, run.x); }
        else g_frozen.misses++;
    }
    for (int il = first_layer; il < m.n_layer; il++) {
        if (frozen && il == m.min_lora_layer && first_layer == 0) frozen_put(fkey, run.x);
        Layer & L = m.layers[il];
        // Layers below the lowest LoRA layer are frozen and never reached by
        // backward(), so their activations are not needed. Compute into scratch
        // buffers that are dropped at the end of the layer instead of keeping
        // per-layer copies (saves RAM on the 4 GB TX1).
        bool keep = il >= m.min_lora_layer;
        std::vector<float> s_xn, s_qh, s_kh, s_vh, s_att, s_ao, s_fn, s_g, s_u;
        if (keep) L.x_in = run.x;
        std::vector<float> & xn = keep ? L.xn : s_xn;
        std::vector<float> & qh = keep ? L.qh : s_qh;
        std::vector<float> & kh = keep ? L.kh : s_kh;
        std::vector<float> & vh = keep ? L.vh : s_vh;
        std::vector<float> & att = keep ? L.att : s_att;
        std::vector<float> & ao = keep ? L.ao : s_ao;
        xn.assign((size_t)T * E, 0.f);
        for (int t = 0; t < T; t++) rmsnorm_fwd(&run.x[(size_t)t * E], L.attn_norm, &xn[(size_t)t * E], E, m.eps);
        qh.assign((size_t)T * QD, 0.f);
        kh.assign((size_t)T * KVD, 0.f);
        vh.assign((size_t)T * KVD, 0.f);
        linear_fwd(L.q, LP(m, L.lq), m.lora_scale, &xn[0], &qh[0], T);
        linear_fwd(L.k, LP(m, L.lk), m.lora_scale, &xn[0], &kh[0], T);
        linear_fwd(L.v, LP(m, L.lv), m.lora_scale, &xn[0], &vh[0], T);
        for (int t = 0; t < T; t++) {
            for (int h = 0; h < NH; h++) rope_apply(m, &qh[((size_t)t * QD) + h * HD], place[t], false);
            for (int h = 0; h < NKV; h++) rope_apply(m, &kh[((size_t)t * KVD) + h * HD], place[t], false);
        }
        att.assign((size_t)NH * T * T, 0.f);
        ao.assign((size_t)T * QD, 0.f);
        #pragma omp parallel for schedule(static)
        for (int h = 0; h < NH; h++) {
            int kvh = h / grp;
            for (int t = 0; t < T; t++) {
                float * p = &att[((size_t)h * T + t) * T];
                const float * qv = &qh[(size_t)t * QD + h * HD];
                float mx = -1e30f;
                for (int s = 0; s <= t; s++) {
                    float sc = dot(qv, &kh[(size_t)s * KVD + kvh * HD], HD) * ascale;
                    p[s] = sc;
                    if (sc > mx && (s < trunk || sees[(size_t)(t - trunk) * tail + s - trunk])) mx = sc;
                }
                float sum = 0;
                for (int s = 0; s <= t; s++) {
                    p[s] = s < trunk || sees[(size_t)(t - trunk) * tail + s - trunk] ? expf(p[s] - mx) : 0.f;
                    sum += p[s];
                }
                for (int s = 0; s <= t; s++) p[s] /= sum;
                for (int s = t + 1; s < T; s++) p[s] = 0;
                float * o = &ao[(size_t)t * QD + h * HD];
                for (int d = 0; d < HD; d++) o[d] = 0;
                for (int s = 0; s <= t; s++) {
                    float a = p[s];
                    const float * vv = &vh[(size_t)s * KVD + kvh * HD];
                    for (int d = 0; d < HD; d++) o[d] += a * vv[d];
                }
            }
        }
        std::vector<float> proj((size_t)T * E);
        linear_fwd(L.o, LP(m, L.lo), m.lora_scale, &ao[0], &proj[0], T);
        std::vector<float> x_mid((size_t)T * E);
        for (size_t i = 0; i < x_mid.size(); i++) x_mid[i] = run.x[i] + proj[i];
        if (keep) L.x_mid = x_mid;
        std::vector<float> & fn = keep ? L.fn : s_fn;
        fn.assign((size_t)T * E, 0.f);
        for (int t = 0; t < T; t++) rmsnorm_fwd(&x_mid[(size_t)t * E], L.ffn_norm, &fn[(size_t)t * E], E, m.eps);
        int FF = m.n_ff;
        std::vector<float> & g_pre = keep ? L.g_pre : s_g;
        std::vector<float> & u_pre = keep ? L.u_pre : s_u;
        g_pre.assign((size_t)T * FF, 0.f);
        u_pre.assign((size_t)T * FF, 0.f);
        linear_fwd(L.gate, LP(m, L.lg), m.lora_scale, &fn[0], &g_pre[0], T);
        linear_fwd(L.up, LP(m, L.lu), m.lora_scale, &fn[0], &u_pre[0], T);
        std::vector<float> hid((size_t)T * FF);
        for (size_t i = 0; i < hid.size(); i++) hid[i] = silu(g_pre[i]) * u_pre[i];
        if (keep) L.hid = hid;
        std::vector<float> dn((size_t)T * E);
        linear_fwd(L.down, LP(m, L.ld), m.lora_scale, &hid[0], &dn[0], T);
        for (size_t i = 0; i < run.x.size(); i++) run.x[i] = x_mid[i] + dn[i];
        if (!keep) {
            // make sure nothing stale from an earlier configuration is retained
            L.x_in.clear(); L.xn.clear(); L.qh.clear(); L.kh.clear(); L.vh.clear();
            L.att.clear(); L.ao.clear(); L.x_mid.clear(); L.fn.clear();
            L.g_pre.clear(); L.u_pre.clear(); L.hid.clear();
        }
    }
    run.xf.assign((size_t)T * E, 0.f);
    for (int t = 0; t < T; t++) rmsnorm_fwd(&run.x[(size_t)t * E], &m.output_norm[0], &run.xf[(size_t)t * E], E, m.eps);
}

// logits for one position
static void logits_at(Model & m, const float * xf, float * logits) {
    int E = m.n_embd;
    size_t rb = row_bytes(m.output->type, E);
    bool q8 = (m.output->type == GT_Q8_0);
    #pragma omp parallel
    {
        std::vector<float> row(E); // once per thread, outside the vocab loop
        #pragma omp for schedule(static)
        for (int v = 0; v < m.n_vocab; v++) {
            const uint8_t * wr = m.output->data + rb * v;
            if (q8) {
                logits[v] = dot_q8_0(wr, xf, E);
            } else {
                dequant_row(m.output->type, wr, &row[0], E);
                logits[v] = dot(&row[0], xf, E);
            }
        }
    }
}

// ------------------------------------------------------------------ backward
static void backward(Model & m, const std::vector<int> & toks, int loss_from, Run & run, double * loss_out, int * nloss_out, int n_img = 0) {
    int T = run.T;
    int E = m.n_embd;
    int FF = m.n_ff;
    int HD = m.head_dim, NH = m.n_head, NKV = m.n_head_kv;
    int QD = NH * HD, KVD = NKV * HD;
    int grp = NH / NKV;
    float ascale = 1.0f / sqrtf((float)HD);

    int eff_loss_from = loss_from + n_img;
    std::vector<int> pos;
    for (int t = 0; t + 1 < T; t++) if (t + 1 >= eff_loss_from) pos.push_back(t);
    int NP = (int)pos.size();
    if (NP == 0) die("sample has no target tokens");

    std::vector<float> dxf((size_t)T * E, 0.f);
    std::vector<double> losses(NP, 0.0);
    size_t rb = row_bytes(m.output->type, E);
    bool q8 = (m.output->type == GT_Q8_0);
    int n_vocab = m.n_vocab;
    // Batched LM head: each vocab row is read/dequantized once per chunk of up
    // to 64 target positions (forward), and once more for the backward pass,
    // instead of twice per target token. lg_all holds at most 64 * n_vocab
    // floats (~12.6 MB for a 49,280 vocab).
    const int CHUNK = 64;
    int Cmax = NP < CHUNK ? NP : CHUNK;
    std::vector<float> lg_all((size_t)Cmax * n_vocab);
    for (int p0 = 0; p0 < NP; p0 += CHUNK) {
        int C = NP - p0;
        if (C > CHUNK) C = CHUNK;

        // forward: logits for all C positions in this chunk
        #pragma omp parallel
        {
            std::vector<float> row(E);
            #pragma omp for schedule(static)
            for (int v = 0; v < n_vocab; v++) {
                const uint8_t * wr = m.output->data + rb * v;
                if (q8 && C == 1) {
                    lg_all[v] = dot_q8_0(wr, &run.xf[(size_t)pos[p0] * E], E);
                    continue;
                }
                dequant_row(m.output->type, wr, &row[0], E); // once per row for the whole chunk
                for (int ci = 0; ci < C; ci++) {
                    int t = pos[p0 + ci];
                    const float * xf = &run.xf[(size_t)t * E];
                    lg_all[(size_t)ci * n_vocab + v] = dot(&row[0], xf, E);
                }
            }
        }

        // softmax, loss, dlogits (in place) for each position in the chunk
        for (int ci = 0; ci < C; ci++) {
            int pi = p0 + ci;
            int t = pos[pi];
            int target = toks[(t + 1) - n_img];
            float * lg = &lg_all[(size_t)ci * n_vocab];
            float mx = lg[0];
            for (int v = 1; v < n_vocab; v++) if (lg[v] > mx) mx = lg[v];
            double sum = 0;
            for (int v = 0; v < n_vocab; v++) { lg[v] = expf(lg[v] - mx); sum += lg[v]; }
            losses[pi] = -(log((double)lg[target]) - log(sum));
            float inv = (float)(1.0 / sum) / NP;
            for (int v = 0; v < n_vocab; v++) lg[v] = lg[v] * inv - (v == target ? 1.0f / NP : 0.0f);
        }

        // backward: dxf[t_ci] += W^T dlogits_ci, dequantizing each row once
        #pragma omp parallel
        {
            std::vector<float> row(E);
            std::vector<float> acc((size_t)C * E, 0.f);
            #pragma omp for schedule(static)
            for (int v = 0; v < n_vocab; v++) {
                const uint8_t * wr = m.output->data + rb * v;
                if (q8 && C == 1) {
                    float g = lg_all[v];
                    if (fabsf(g) > 1e-12f) axpy_q8_0(wr, g, &acc[0], E);
                    continue;
                }
                bool have_row = false;
                for (int ci = 0; ci < C; ci++) {
                    float g = lg_all[(size_t)ci * n_vocab + v];
                    if (fabsf(g) <= 1e-12f) continue;
                    if (!have_row) { dequant_row(m.output->type, wr, &row[0], E); have_row = true; } // once per row
                    float * a = &acc[(size_t)ci * E];
                    for (int i = 0; i < E; i++) a[i] += g * row[i];
                }
            }
            #pragma omp critical
            {
                for (int ci = 0; ci < C; ci++) {
                    float * dx = &dxf[(size_t)pos[p0 + ci] * E];
                    const float * a = &acc[(size_t)ci * E];
                    for (int i = 0; i < E; i++) dx[i] += a[i];
                }
            }
        }
    }
    double loss = 0;
    for (int pi = 0; pi < NP; pi++) loss += losses[pi];
    *loss_out = loss / NP;
    *nloss_out = NP;

    std::vector<float> dx((size_t)T * E, 0.f);
    for (int t = 0; t < T; t++)
        rmsnorm_bwd(&run.x[(size_t)t * E], &m.output_norm[0], &dxf[(size_t)t * E], &dx[(size_t)t * E], E, m.eps);

    // Layers below min_lora_layer have no trainable weights, so there is no
    // need to propagate dx through them.
    int stop_layer = m.min_lora_layer;
    if (stop_layer < 0) stop_layer = 0;
    for (int il = m.n_layer - 1; il >= stop_layer; il--) {
        Layer & L = m.layers[il];
        // dx is gradient wrt layer output (x_mid + down)
        std::vector<float> dmid = dx; // residual path
        // down
        std::vector<float> dhid((size_t)T * FF, 0.f);
        linear_bwd_dx(L.down, LP(m, L.ld), m.lora_scale, &dx[0], &dhid[0], T, false);
        lora_grads(LP(m, L.ld), m.lora_scale, &L.hid[0], &dx[0], T);
        std::vector<float> dg(dhid.size()), du(dhid.size());
        for (size_t i = 0; i < dhid.size(); i++) {
            dg[i] = dhid[i] * L.u_pre[i] * silu_grad(L.g_pre[i]);
            du[i] = dhid[i] * silu(L.g_pre[i]);
        }
        std::vector<float> dfn((size_t)T * E, 0.f);
        linear_bwd_dx(L.gate, LP(m, L.lg), m.lora_scale, &dg[0], &dfn[0], T, false);
        lora_grads(LP(m, L.lg), m.lora_scale, &L.fn[0], &dg[0], T);
        linear_bwd_dx(L.up, LP(m, L.lu), m.lora_scale, &du[0], &dfn[0], T, true);
        lora_grads(LP(m, L.lu), m.lora_scale, &L.fn[0], &du[0], T);
        for (int t = 0; t < T; t++)
            rmsnorm_bwd(&L.x_mid[(size_t)t * E], L.ffn_norm, &dfn[(size_t)t * E], &dmid[(size_t)t * E], E, m.eps);

        // attention output projection
        std::vector<float> dao((size_t)T * QD, 0.f);
        linear_bwd_dx(L.o, LP(m, L.lo), m.lora_scale, &dmid[0], &dao[0], T, false);
        lora_grads(LP(m, L.lo), m.lora_scale, &L.ao[0], &dmid[0], T);

        std::vector<float> dq((size_t)T * QD, 0.f), dk((size_t)T * KVD, 0.f), dv((size_t)T * KVD, 0.f);
        #pragma omp parallel for schedule(static)
        for (int h = 0; h < NH; h++) {
            int kvh = h / grp;
            std::vector<float> dp(T);
            for (int t = 0; t < T; t++) {
                const float * p = &L.att[((size_t)h * T + t) * T];
                const float * dao_t = &dao[(size_t)t * QD + h * HD];
                // dp[s] = dao_t . v_s ; dv_s += p[s] * dao_t
                float sum = 0;
                for (int s = 0; s <= t; s++) {
                    float d = dot(dao_t, &L.vh[(size_t)s * KVD + kvh * HD], HD);
                    dp[s] = d;
                    sum += p[s] * d;
                }
                const float * qv = &L.qh[(size_t)t * QD + h * HD];
                for (int s = 0; s <= t; s++) {
                    float ds = p[s] * (dp[s] - sum) * ascale;
                    const float * ks = &L.kh[(size_t)s * KVD + kvh * HD];
                    float * dqt = &dq[(size_t)t * QD + h * HD];
                    for (int d = 0; d < HD; d++) dqt[d] += ds * ks[d];
                    // dk shared across group: race? heads in group processed by different threads.
                }
            }
        }
        // The above has races on dk/dv because grouped heads share kv. Do serial per kv head instead.
        std::fill(dq.begin(), dq.end(), 0.f);
        for (int kvh = 0; kvh < NKV; kvh++) {
            for (int h = kvh * grp; h < (kvh + 1) * grp; h++) {
                std::vector<float> dp(T);
                for (int t = 0; t < T; t++) {
                    const float * p = &L.att[((size_t)h * T + t) * T];
                    const float * dao_t = &dao[(size_t)t * QD + h * HD];
                    float sum = 0;
                    for (int s = 0; s <= t; s++) {
                        float d = dot(dao_t, &L.vh[(size_t)s * KVD + kvh * HD], HD);
                        dp[s] = d;
                        sum += p[s] * d;
                        float * dvs = &dv[(size_t)s * KVD + kvh * HD];
                        for (int d = 0; d < HD; d++) dvs[d] += p[s] * dao_t[d];
                    }
                    const float * qv = &L.qh[(size_t)t * QD + h * HD];
                    for (int s = 0; s <= t; s++) {
                        float ds = p[s] * (dp[s] - sum) * ascale;
                        const float * ks = &L.kh[(size_t)s * KVD + kvh * HD];
                        float * dqt = &dq[(size_t)t * QD + h * HD];
                        for (int d = 0; d < HD; d++) dqt[d] += ds * ks[d];
                        float * dks = &dk[(size_t)s * KVD + kvh * HD];
                        for (int d = 0; d < HD; d++) dks[d] += ds * qv[d];
                    }
                }
            }
        }
        // rope backward
        for (int t = 0; t < T; t++) {
            for (int h = 0; h < NH; h++) rope_apply(m, &dq[(size_t)t * QD + h * HD], t, true);
            for (int h = 0; h < NKV; h++) rope_apply(m, &dk[(size_t)t * KVD + h * HD], t, true);
        }
        std::vector<float> dxn((size_t)T * E, 0.f);
        linear_bwd_dx(L.q, LP(m, L.lq), m.lora_scale, &dq[0], &dxn[0], T, false);
        lora_grads(LP(m, L.lq), m.lora_scale, &L.xn[0], &dq[0], T);
        linear_bwd_dx(L.k, LP(m, L.lk), m.lora_scale, &dk[0], &dxn[0], T, true);
        lora_grads(LP(m, L.lk), m.lora_scale, &L.xn[0], &dk[0], T);
        linear_bwd_dx(L.v, LP(m, L.lv), m.lora_scale, &dv[0], &dxn[0], T, true);
        lora_grads(LP(m, L.lv), m.lora_scale, &L.xn[0], &dv[0], T);

        std::vector<float> dxin = dmid;
        for (int t = 0; t < T; t++)
            rmsnorm_bwd(&L.x_in[(size_t)t * E], L.attn_norm, &dxn[(size_t)t * E], &dxin[(size_t)t * E], E, m.eps);
        dx.swap(dxin);
    }
}

// ------------------------------------------------------------------ LoRA setup
static uint64_t rng_state = 0x9E3779B97F4A7C15ULL;
static float frand() {
    rng_state ^= rng_state << 13; rng_state ^= rng_state >> 7; rng_state ^= rng_state << 17;
    return (float)((rng_state >> 11) * (1.0 / 9007199254740992.0));
}

static int add_lora(Model & m, const std::string & wname, const Weight & w, int rank) {
    LoRA lo;
    lo.name = wname;
    lo.in = w.in;
    lo.out = w.out;
    lo.r = rank;
    lo.A.resize((size_t)rank * w.in);
    lo.B.assign((size_t)w.out * rank, 0.f);
    // Kaiming-uniform like PEFT: bound = 1/sqrt(in)
    float bound = 1.0f / sqrtf((float)w.in);
    for (size_t i = 0; i < lo.A.size(); i++) lo.A[i] = (frand() * 2 - 1) * bound;
    lo.gA.assign(lo.A.size(), 0.f); lo.gB.assign(lo.B.size(), 0.f);
    lo.mA.assign(lo.A.size(), 0.f); lo.vA.assign(lo.A.size(), 0.f);
    lo.mB.assign(lo.B.size(), 0.f); lo.vB.assign(lo.B.size(), 0.f);
    m.loras.push_back(lo);
    return (int)m.loras.size() - 1;
}

static std::string lora_base_name(const LoRA & lo) {
    // "blk.3.attn_q.weight" -> "blk.3.attn_q"
    std::string n = lo.name;
    if (n.size() > 7 && n.substr(n.size() - 7) == ".weight") n = n.substr(0, n.size() - 7);
    return n;
}

// returns rank of existing adapter, sets alpha
static int load_existing_lora(Model & m, const std::string & path, float * alpha_out) {
    GGUF g;
    if (!gguf_open(g, path)) die("cannot open existing LoRA " + path);
    if (kv_s(g, "general.type", "") != "adapter") die("existing LoRA: general.type is not adapter");
    if (kv_s(g, "adapter.type", "") != "lora") die("existing LoRA: adapter.type is not lora");
    std::string arch = kv_s(g, "general.architecture", "");
    if (arch != m.arch) die("existing LoRA architecture mismatch");
    *alpha_out = (float)kv_n(g, "adapter.lora.alpha", 0);
    int rank = -1;
    std::map<std::string, int> by_base;
    for (size_t i = 0; i < m.loras.size(); i++) by_base[m.loras[i].name] = (int)i;
    for (size_t i = 0; i < g.order.size(); i++) {
        const GTensor & t = g.tensors[g.order[i]];
        std::string n = t.name;
        bool is_a = n.size() > 7 && n.substr(n.size() - 7) == ".lora_a";
        bool is_b = n.size() > 7 && n.substr(n.size() - 7) == ".lora_b";
        if (!is_a && !is_b) continue;
        std::string base = n.substr(0, n.size() - 7);
        if (!by_base.count(base)) {
            fprintf(stderr, "tx1-lora-train: note: existing LoRA tensor %s is not a trained target; kept only if re-saved\n", n.c_str());
            continue;
        }
        LoRA & lo = m.loras[by_base[base]];
        if (t.type != GT_F32 && t.type != GT_F16) die("existing LoRA tensor is not F32/F16");
        int64_t n0 = t.ne[0], n1 = t.ne[1];
        int64_t cnt = n0 * n1;
        std::vector<float> vals(cnt);
        dequant_row(t.type, t.data, &vals[0], cnt);
        if (is_a) {
            if (n0 != lo.in) die("existing LoRA lora_a shape mismatch for " + base);
            if (rank < 0) rank = (int)n1;
            if ((int)n1 != rank) die("existing LoRA rank mismatch");
            lo.r = rank;
            lo.A = vals;
        } else {
            if (n1 != lo.out) die("existing LoRA lora_b shape mismatch for " + base);
            if (rank < 0) rank = (int)n0;
            if ((int)n0 != rank) die("existing LoRA rank mismatch");
            lo.r = rank;
            lo.B = vals;
        }
    }
    if (rank < 0) die("existing LoRA contains no usable tensors");
    for (size_t i = 0; i < m.loras.size(); i++) {
        LoRA & lo = m.loras[i];
        if (lo.r != rank) die("existing LoRA is missing target " + lo.name);
        lo.gA.assign(lo.A.size(), 0.f); lo.gB.assign(lo.B.size(), 0.f);
        lo.mA.assign(lo.A.size(), 0.f); lo.vA.assign(lo.A.size(), 0.f);
        lo.mB.assign(lo.B.size(), 0.f); lo.vB.assign(lo.B.size(), 0.f);
    }
    return rank;
}

// ------------------------------------------------------------------ GGUF writer
struct Writer {
    std::vector<uint8_t> b;
    void raw(const void * p, size_t n) { const uint8_t * q = (const uint8_t *)p; b.insert(b.end(), q, q + n); }
    void u32(uint32_t v) { raw(&v, 4); }
    void u64(uint64_t v) { raw(&v, 8); }
    void str(const std::string & s) { u64(s.size()); raw(s.data(), s.size()); }
    void pad(size_t a) { while (b.size() % a) b.push_back(0); }
};

static void write_lora(Model & m, const std::string & path, float alpha) {
    Writer w;
    w.raw("GGUF", 4);
    w.u32(3);
    w.u64(m.loras.size() * 2);
    w.u64(4);
    w.str("general.type"); w.u32(8); w.str("adapter");
    w.str("general.architecture"); w.u32(8); w.str(m.arch);
    w.str("adapter.type"); w.u32(8); w.str("lora");
    w.str("adapter.lora.alpha"); w.u32(6); w.raw(&alpha, 4);
    uint64_t off = 0;
    for (size_t i = 0; i < m.loras.size(); i++) {
        LoRA & lo = m.loras[i];
        std::string base = lora_base_name(lo);
        // lora_a ne = [in, r]
        w.str(base + ".weight.lora_a"); w.u32(2); w.u64(lo.in); w.u64(lo.r); w.u32(GT_F32); w.u64(off);
        off += (uint64_t)lo.A.size() * 4;
        off = (off + 31) / 32 * 32;
        // lora_b ne = [r, out]
        w.str(base + ".weight.lora_b"); w.u32(2); w.u64(lo.r); w.u64(lo.out); w.u32(GT_F32); w.u64(off);
        off += (uint64_t)lo.B.size() * 4;
        off = (off + 31) / 32 * 32;
    }
    w.pad(32);
    for (size_t i = 0; i < m.loras.size(); i++) {
        LoRA & lo = m.loras[i];
        w.raw(&lo.A[0], lo.A.size() * 4);
        w.pad(32);
        w.raw(&lo.B[0], lo.B.size() * 4);
        w.pad(32);
    }
    std::string tmp = path + ".tmp";
    FILE * f = fopen(tmp.c_str(), "wb");
    if (!f) die("cannot write " + tmp);
    if (fwrite(&w.b[0], 1, w.b.size(), f) != w.b.size()) die("short write");
    fflush(f);
    fsync(fileno(f));
    fclose(f);
    if (rename(tmp.c_str(), path.c_str()) != 0) die("cannot rename " + tmp);
}

// ------------------------------------------------------------------ samples (JSON written by lora_trainer.py)
struct Sample {
    std::vector<int> toks;
    int loss_from;
    std::vector<float> img_emb;
    int n_img;
    int img_pos;
    std::vector<int> ask_at, ask_tok;   // how likely is this token at this place?
    std::vector<int> after;             // the token that each of the last ones follows, if the text has several endings
    Sample() : loss_from(0), n_img(0), img_pos(0) {}
};

// The numbers of "key": [1, 2, 3] between two places of the samples file
static std::vector<int> int_list(const std::string & s, const char * key, size_t from, size_t to) {
    std::vector<int> out;
    size_t p = s.find(key, from);
    if (p == std::string::npos || p > to) return out;
    p = s.find('[', p);
    size_t e = s.find(']', p);
    while (p < e) {
        p++;
        while (p < e && (s[p] == ' ' || s[p] == ',' || s[p] == '\n')) p++;
        if (p < e) out.push_back(atoi(s.c_str() + p));
        while (p < e && s[p] != ',') p++;
    }
    return out;
}

static std::string read_file(const std::string & p) {
    FILE * f = fopen(p.c_str(), "rb");
    if (!f) die("cannot open " + p);
    std::string s;
    char buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), f)) > 0) s.append(buf, n);
    fclose(f);
    return s;
}

static std::string parse_json_string(const std::string & s, size_t start, size_t limit) {
    size_t q1 = s.find('"', start);
    if (q1 == std::string::npos || q1 >= limit) return "";
    std::string out;
    for (size_t i = q1 + 1; i < limit; i++) {
        char c = s[i];
        if (c == '\\' && i + 1 < limit) {
            char nxt = s[++i];
            if (nxt == 'n') out += '\n';
            else if (nxt == 't') out += '\t';
            else if (nxt == 'r') out += '\r';
            else out += nxt;
        } else if (c == '"') {
            break;
        } else {
            out += c;
        }
    }
    return out;
}

// Appends the rows of one picture.
static void load_img_emb(const std::string & emb_path, int n_embd, std::vector<float> & out, int & n_img) {
    FILE * f = fopen(emb_path.c_str(), "rb");
    if (!f) die("cannot open image_emb " + emb_path);
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    size_t row_sz = (size_t)n_embd * sizeof(float);
    if (sz <= 0 || ((size_t)sz % row_sz) != 0) {
        fclose(f);
        die("image_emb size is not a multiple of n_embd*4: " + emb_path);
    }
    size_t had = out.size();
    n_img += (int)((size_t)sz / row_sz);
    out.resize((size_t)n_img * n_embd);
    if (fread(&out[had], 1, (size_t)sz, f) != (size_t)sz) {
        fclose(f);
        die("short read on image_emb " + emb_path);
    }
    fclose(f);
}

static std::vector<Sample> load_samples(const std::string & path, int max_tokens, int n_embd) {
    std::string s = read_file(path);
    std::vector<Sample> out;
    // Minimal parser for {"samples":[{"tokens":[1,2],"loss_from":3,"image_emb":"...","image_pos":0}, ...]}
    size_t p = s.find("\"samples\"");
    if (p == std::string::npos) die("samples file missing \"samples\"");
    p = s.find('[', p);
    if (p == std::string::npos) die("bad samples file");
    p++;
    while (p < s.size()) {
        size_t obj = s.find('{', p);
        size_t endarr = s.find(']', p);
        if (obj == std::string::npos) break;
        if (endarr != std::string::npos && endarr < obj) break;
        size_t objend = s.find('}', obj);
        if (objend == std::string::npos) break;
        size_t tp = s.find("\"tokens\"", obj);
        size_t lp = s.find("\"loss_from\"", obj);
        size_t ep = s.find("\"image_emb\"", obj);
        size_t pp = s.find("\"image_pos\"", obj);
        size_t sp = s.find("\"sys_len\"", obj);
        if (tp == std::string::npos || tp > objend) die("sample missing tokens");
        size_t a = s.find('[', tp);
        size_t b = s.find(']', a);
        Sample sm;
        sm.loss_from = 0;
        sm.n_img = 0;
        sm.img_pos = 0;
        size_t q = a + 1;
        while (q < b) {
            while (q < b && (s[q] == ' ' || s[q] == ',' || s[q] == '\n' || s[q] == '\r' || s[q] == '\t')) q++;
            if (q >= b) break;
            sm.toks.push_back(atoi(s.c_str() + q));
            while (q < b && s[q] != ',') q++;
        }
        sm.ask_at = int_list(s, "\"ask_at\"", obj, objend);
        sm.ask_tok = int_list(s, "\"ask_tok\"", obj, objend);
        sm.after = int_list(s, "\"after\"", obj, objend);
        if (sm.after.size() >= sm.toks.size()) die("more endings than text");
        if (sm.ask_at.size() != sm.ask_tok.size()) die("ask_at and ask_tok differ in length");
        if (lp != std::string::npos && lp < objend) {
            size_t c = s.find(':', lp);
            if (c != std::string::npos && c < objend) sm.loss_from = atoi(s.c_str() + c + 1);
        }
        if (sm.loss_from < 1) sm.loss_from = 1;
        if (ep != std::string::npos && ep < objend) {
            size_t c = s.find(':', ep);
            if (c != std::string::npos && c < objend) {
                // One path for each picture, separated by line breaks
                std::stringstream paths(parse_json_string(s, c + 1, objend));
                std::string emb_path;
                while (std::getline(paths, emb_path)) {
                    if (!emb_path.empty()) load_img_emb(emb_path, n_embd, sm.img_emb, sm.n_img);
                }
            }
        }
        if (pp != std::string::npos && pp < objend) {
            size_t c = s.find(':', pp);
            if (c != std::string::npos && c < objend) sm.img_pos = atoi(s.c_str() + c + 1);
        }
        int inline_rows = (int)std::count(sm.toks.begin(), sm.toks.end(), PICTURE_TOKEN);
        if (inline_rows) {
            if (inline_rows != sm.n_img) die("picture tokens do not match image_emb");
            if ((int)sm.toks.size() > max_tokens) die("a sample with picture tokens is longer than --max-tokens");
            sm.n_img = 0;       // already counted in the tokens
            sm.img_pos = 0;
        }
        int sys_len = 0;
        if (sp != std::string::npos && sp < objend) {
            size_t c = s.find(':', sp);
            if (c != std::string::npos && c < objend) sys_len = atoi(s.c_str() + c + 1);
        }
        if (sys_len < 0) sys_len = 0;
        if (sm.img_pos < 0) sm.img_pos = 0;
        if (sm.img_pos > sm.loss_from) sm.img_pos = sm.loss_from;
        if (sys_len > sm.loss_from) sys_len = sm.loss_from;

        // Safe truncation: preserve the system prompt [0..protect_end) and the full
        // visual embedding span; trim user-prompt body first, then reply tail.
        int total_len = (int)sm.toks.size() + sm.n_img;
        if (total_len > max_tokens) {
            sm.ask_at.clear();          // the places are no longer right
            sm.ask_tok.clear();
            sm.after.clear();
            int excess = total_len - max_tokens;
            int protect_end = sys_len > sm.img_pos ? sys_len : sm.img_pos;
            // Keep at least 4 boundary tokens before loss_from (e.g. <end_of_utterance>\nAssistant:)
            int trim_end = sm.loss_from - 4;
            if (trim_end > protect_end) {
                int avail = trim_end - protect_end;
                int drop_u = excess < avail ? excess : avail;
                if (drop_u > 0) {
                    sm.toks.erase(sm.toks.begin() + protect_end, sm.toks.begin() + protect_end + drop_u);
                    sm.loss_from -= drop_u;
                    excess -= drop_u;
                }
            }
            // Next trim tail reply tokens while keeping at least 4 target tokens
            if (excess > 0 && (int)sm.toks.size() > sm.loss_from + 4) {
                int avail_r = (int)sm.toks.size() - (sm.loss_from + 4);
                int drop_r = excess < avail_r ? excess : avail_r;
                if (drop_r > 0) {
                    sm.toks.resize((size_t)((int)sm.toks.size() - drop_r));
                    excess -= drop_r;
                }
            }
            // Only trim image tokens as a last resort if n_img alone overflows max_tokens
            if (excess > 0 && sm.n_img > 0 && (int)sm.toks.size() + sm.n_img > max_tokens) {
                int keep_img = max_tokens - (int)sm.toks.size();
                if (keep_img < 0) keep_img = 0;
                sm.n_img = keep_img;
                sm.img_emb.resize((size_t)sm.n_img * n_embd);
            }
        }
        if ((int)sm.toks.size() > sm.loss_from) out.push_back(sm);
        p = objend + 1;
    }
    return out;
}

static void print_top(Model & m, std::vector<Sample> & samples) {
    for (size_t si = 0; si < samples.size() && si < 2; si++) {
        Sample & sm = samples[si];
        std::vector<int> prefix(sm.toks.begin(), sm.toks.begin() + sm.loss_from);
        Run run;
        forward(m, prefix, run, sm.img_emb.empty() ? NULL : &sm.img_emb[0], sm.n_img, sm.img_pos);
        std::vector<float> lg(m.n_vocab);
        logits_at(m, &run.xf[(size_t)(run.T - 1) * m.n_embd], &lg[0]);
        float mx = lg[0];
        for (int v = 1; v < m.n_vocab; v++) if (lg[v] > mx) mx = lg[v];
        double sum = 0;
        for (int v = 0; v < m.n_vocab; v++) sum += exp((double)lg[v] - mx);
        std::vector<int> ids(m.n_vocab);
        for (int v = 0; v < m.n_vocab; v++) ids[v] = v;
        std::partial_sort(ids.begin(), ids.begin() + 5, ids.end(), [&](int a, int b) { return lg[a] > lg[b]; });
        fprintf(stderr, "top for sample %zu:", si);
        for (int k = 0; k < 5; k++) fprintf(stderr, " %d:%.4f", ids[k], (lg[ids[k]] - mx) - log(sum));
        fprintf(stderr, "\n");
    }
}

// ------------------------------------------------------------------ AdamW
static void adamw(std::vector<float> & p, std::vector<float> & g, std::vector<float> & mm, std::vector<float> & vv,
                  float lr, float b1, float b2, float eps, float wd, int step) {
    float bc1 = 1.0f - powf(b1, (float)step);
    float bc2 = 1.0f - powf(b2, (float)step);
    for (size_t i = 0; i < p.size(); i++) {
        float gi = g[i];
        mm[i] = b1 * mm[i] + (1 - b1) * gi;
        vv[i] = b2 * vv[i] + (1 - b2) * gi * gi;
        float mh = mm[i] / bc1;
        float vh = vv[i] / bc2;
        p[i] -= lr * (mh / (sqrtf(vh) + eps) + wd * p[i]);
        g[i] = 0;
    }
}

// -ffast-math takes isnan() away
static bool is_number(double v) {
    uint64_t b;
    memcpy(&b, &v, 8);
    return ((b >> 52) & 0x7ff) != 0x7ff;
}
// exact: whether he would answer exactly this, word for word, if he always takes the likeliest one
static double eval_loss(Model & m, std::vector<Sample> & samples, std::vector<double> & each, std::vector<int> * exact = NULL, std::vector<std::vector<double> > * asked = NULL) {
    double tot = 0;
    int n = 0;
    for (size_t i = 0; i < samples.size(); i++) {
        Run run;
        const Sample & sm = samples[i];
        forward(m, sm.toks, run, sm.img_emb.empty() ? NULL : &sm.img_emb[0], sm.n_img, sm.img_pos, sm.after.empty() ? NULL : &sm.after);
        int T = run.T;
        int eff_lf = sm.loss_from + sm.n_img;
        std::vector<float> lg(m.n_vocab);
        if (!sm.after.empty()) {            // only what is asked: the endings together are no text
            std::vector<double> odds(sm.ask_at.size(), -1e9);
            for (int t = eff_lf - 1; t < T; t++) {
                bool any = false;
                for (size_t k = 0; k < odds.size(); k++) if (sm.ask_at[k] == t + 1 - sm.n_img) any = true;
                if (!any || t < 0) continue;
                logits_at(m, &run.xf[(size_t)t * m.n_embd], &lg[0]);
                float mx = lg[0];
                for (int v = 1; v < m.n_vocab; v++) if (lg[v] > mx) mx = lg[v];
                double sum = 0;
                for (int v = 0; v < m.n_vocab; v++) sum += exp((double)lg[v] - mx);
                for (size_t k = 0; k < odds.size(); k++)
                    if (sm.ask_at[k] == t + 1 - sm.n_img && sm.ask_tok[k] >= 0 && sm.ask_tok[k] < m.n_vocab) odds[k] = ((double)lg[sm.ask_tok[k]] - mx) - log(sum);
            }
            if (asked) asked->push_back(odds);
            each.push_back(0);
            if (exact) exact->push_back(0);
            continue;
        }
        double tot0 = tot;
        int n0 = n;
        bool all = true;
        std::vector<double> odds(sm.ask_at.size(), -1e9);
        for (int t = 0; t + 1 < T; t++) {
            if (t + 1 < eff_lf) continue;
            logits_at(m, &run.xf[(size_t)t * m.n_embd], &lg[0]);
            float mx = lg[0];
            for (int v = 1; v < m.n_vocab; v++) if (lg[v] > mx) mx = lg[v];
            double sum = 0;
            for (int v = 0; v < m.n_vocab; v++) sum += exp((double)lg[v] - mx);
            if (lg[sm.toks[(t + 1) - sm.n_img]] < mx) all = false;
            tot += -(((double)lg[sm.toks[(t + 1) - sm.n_img]] - mx) - log(sum));
            for (size_t k = 0; k < odds.size(); k++)
                if (sm.ask_at[k] == t + 1 - sm.n_img && sm.ask_tok[k] >= 0 && sm.ask_tok[k] < m.n_vocab) odds[k] = ((double)lg[sm.ask_tok[k]] - mx) - log(sum);
            n++;
        }
        if (asked) asked->push_back(odds);
        each.push_back(n > n0 ? (tot - tot0) / (n - n0) : 0);
        if (exact) exact->push_back(all ? 1 : 0);
    }
    return n ? tot / n : 0;
}

static std::string json_escape(const std::string & s) {
    std::string o;
    for (size_t i = 0; i < s.size(); i++) {
        char c = s[i];
        if (c == '"' || c == '\\') { o += '\\'; o += c; }
        else if (c == '\n') o += "\\n";
        else o += c;
    }
    return o;
}

static void usage() {
    fprintf(stderr,
        "usage: tx1-lora-train --model BASE.gguf --samples samples.json --out LORA.gguf [options]\n"
        "  samples may have ask_at and ask_tok: with --eval-only, how likely each token is at that place\n"
        "  and several-endings: after lists, for each of the last tokens, which token it follows\n"
        "  --init LORA.gguf     resume from existing LoRA (current weights)\n"
        "  --rank N             LoRA rank for a fresh adapter (default 8)\n"
        "  --alpha F            LoRA alpha (default = rank)\n"
        "  --lr F               AdamW learning rate (default 2e-4)\n"
        "  --steps N            optimizer steps (default 12)\n"
        "  --accum N            samples per optimizer step (default 4)\n"
        "  --max-tokens N       truncate samples to N tokens (default 256)\n"
        "                       a sample's tokens can hold picture tokens (-1), one for each row of image_emb\n"
        "  --targets LIST       comma list of q,k,v,o,gate,up,down (default q,k,v,o)\n"
        "  --threads N          OpenMP threads\n"
        "  --lora-layers N      train LoRA only on the top N layers (default 0 = all layers)\n"
        "  --shuffle            shuffle sample order each pass (default on)\n"
        "  --no-shuffle         keep fixed sample order\n"
        "  --seed N\n"
        "  --progress FILE      write JSON progress after each step\n"
        "  --state FILE         on SIGTERM save the last finished step here and exit 75;\n"
        "                       continue from it if it exists\n"
        "  --cache DIR          remember there what enters the lowest layer with an adapter (never changes)\n"
        "  --cache-mb N         and up to N MB of it in RAM (default 128)\n"
        "  --aside FILE         samples not to train on: keep the last weights that are not worse on them,\n"
        "                       and stop when they got worse twice in a row\n"
        "  --watch N            look at them every N steps\n"
        "  --enough F           stop after a pass with an average loss of at most F\n"
        "  --grow N             give the existing LoRA rank N without changing what it does\n"
        "  --eval-only          only report the loss with the given weights, in all and of each sample\n");
}

// Layer index encoded in a LoRA base name ("blk.12.attn_q.weight"), or -1.
static int lora_layer_index(const std::string & base) {
    if (base.compare(0, 4, "blk.") != 0) return -1;
    return atoi(base.c_str() + 4);
}

// Which (layer, target) pairs an existing LoRA GGUF actually contains.
// targets are short names: q,k,v,o,gate,up,down.
static void scan_existing_lora(const std::string & path, std::vector<std::pair<int, std::string> > & found) {
    GGUF g;
    if (!gguf_open(g, path)) die("cannot open existing LoRA " + path);
    static const char * long_names[7] = {"attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"};
    static const char * short_names[7] = {"q", "k", "v", "o", "gate", "up", "down"};
    for (size_t i = 0; i < g.order.size(); i++) {
        const std::string & n = g.order[i];
        bool is_a = n.size() > 7 && n.substr(n.size() - 7) == ".lora_a";
        bool is_b = n.size() > 7 && n.substr(n.size() - 7) == ".lora_b";
        if (!is_a && !is_b) continue;
        std::string base = n.substr(0, n.size() - 7); // blk.<il>.<target>.weight
        int il = lora_layer_index(base);
        if (il < 0) continue;
        for (int k = 0; k < 7; k++) {
            std::string want = std::string(".") + long_names[k] + ".weight";
            if (base.size() > want.size() && base.compare(base.size() - want.size(), want.size(), want) == 0) {
                std::pair<int, std::string> pr(il, std::string(short_names[k]));
                bool dup = false;
                for (size_t j = 0; j < found.size(); j++) if (found[j] == pr) dup = true;
                if (!dup) found.push_back(pr);
                break;
            }
        }
    }
}

static void write_progress(const std::string & path, const std::string & body) {
    if (path.empty()) return;
    std::string tmp = path + ".tmp";
    FILE * f = fopen(tmp.c_str(), "w");
    if (!f) return;
    fputs(body.c_str(), f);
    fclose(f);
    rename(tmp.c_str(), path.c_str());
}

// ------------------------------------------------------------------ stop and continue
// Everything the training loop needs to continue after step `step`.
struct TrainState {
    int step;
    double loss_start, last_loss, pass_sum, prev_pass_avg, pass1_avg;
    int pass_count, pass_cur;
    long elapsed;
    double aside_start, aside_low, aside_good;
    int good_step, bad_looks, looked;
};

static const int EXIT_STOPPED = 75;

static struct {
    pthread_mutex_t lock;     // held while weights, optimizer state and st change together
    std::string path;
    uint64_t key;             // identifies the run; a state from another run is ignored
    Model * m;                // NULL until there is something to save
    TrainState st;
    time_t t0;
    sigset_t sigs;
} g_stop = { PTHREAD_MUTEX_INITIALIZER, "", 0, NULL, TrainState(), 0, sigset_t() };

static void state_vectors(Model & m, std::vector<std::vector<float> *> & v) {
    for (size_t i = 0; i < m.loras.size(); i++) {
        LoRA & lo = m.loras[i];
        v.push_back(&lo.A); v.push_back(&lo.B);
        v.push_back(&lo.mA); v.push_back(&lo.vA);
        v.push_back(&lo.mB); v.push_back(&lo.vB);
    }
}

static bool save_state() {
    std::string tmp = g_stop.path + ".tmp";
    FILE * f = fopen(tmp.c_str(), "wb");
    if (!f) return false;
    TrainState st = g_stop.st;
    st.elapsed = (long)(time(NULL) - g_stop.t0);
    bool ok = fwrite("TX1STAT2", 1, 8, f) == 8 && fwrite(&g_stop.key, sizeof(g_stop.key), 1, f) == 1 &&
              fwrite(&st, sizeof(st), 1, f) == 1;
    std::vector<std::vector<float> *> v;
    state_vectors(*g_stop.m, v);
    for (size_t i = 0; ok && i < v.size(); i++) ok = fwrite(&(*v[i])[0], sizeof(float), v[i]->size(), f) == v[i]->size();
    ok = fclose(f) == 0 && ok;
    return ok && rename(tmp.c_str(), g_stop.path.c_str()) == 0;
}

// Returns false, leaving m unchanged, unless the file is complete and from this run.
static bool load_state(Model & m, const std::string & path, uint64_t key, TrainState & st) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) return false;
    char magic[8];
    uint64_t k = 0;
    TrainState got;
    bool ok = fread(magic, 1, 8, f) == 8 && memcmp(magic, "TX1STAT2", 8) == 0 &&
              fread(&k, sizeof(k), 1, f) == 1 && k == key && fread(&got, sizeof(got), 1, f) == 1;
    std::vector<std::vector<float> *> v;
    state_vectors(m, v);
    std::vector<std::vector<float> > data(v.size());
    for (size_t i = 0; ok && i < v.size(); i++) {
        data[i].resize(v[i]->size());
        ok = fread(&data[i][0], sizeof(float), data[i].size(), f) == data[i].size();
    }
    ok = ok && fgetc(f) == EOF;
    fclose(f);
    if (!ok) return false;
    for (size_t i = 0; i < v.size(); i++) v[i]->swap(data[i]);
    st = got;
    return true;
}

// Waits for SIGTERM. The step in progress is dropped, so this takes milliseconds.
static void * stop_thread(void *) {
    int sig = 0;
    sigwait(&g_stop.sigs, &sig);
    pthread_mutex_lock(&g_stop.lock);
    if (g_stop.m && g_stop.st.step > 0 && !save_state()) {
        fprintf(stderr, "tx1-lora-train: could not save %s\n", g_stop.path.c_str());
        _exit(1);
    }
    _exit(EXIT_STOPPED);
}

// More room for what it can learn: the adapter does exactly the same as before, and the new part starts at nothing.
static void grow_lora(Model & m, int rank, int more) {
    for (size_t i = 0; i < m.loras.size(); i++) {
        LoRA & lo = m.loras[i];
        float bound = 1.0f / sqrtf((float)lo.in);
        size_t had = lo.A.size();
        lo.A.resize((size_t)more * lo.in);
        for (size_t j = had; j < lo.A.size(); j++) lo.A[j] = (frand() * 2 - 1) * bound;
        std::vector<float> B((size_t)lo.out * more, 0.f);
        for (int64_t o = 0; o < lo.out; o++) memcpy(&B[(size_t)o * more], &lo.B[(size_t)o * rank], (size_t)rank * sizeof(float));
        lo.B.swap(B);
        lo.r = more;
        lo.gA.assign(lo.A.size(), 0.f); lo.gB.assign(lo.B.size(), 0.f);
        lo.mA.assign(lo.A.size(), 0.f); lo.vA.assign(lo.A.size(), 0.f);
        lo.mB.assign(lo.B.size(), 0.f); lo.vB.assign(lo.B.size(), 0.f);
    }
}

int main(int argc, char ** argv) {
    std::string model, samples_path, out, init, progress, state_path, targets = "q,k,v,o";
    int rank = 8, steps = 12, accum = 4, max_tokens = 256, threads = 0, lora_layers = 0;
    float alpha = -1, lr = 2e-4f;
    bool eval_only = false;
    std::string aside_path;
    int watch = 0, grow = 0, cache_mb = 128;
    float enough = 0;
    bool top = false;
    bool shuffle_samples = true;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        std::string v = (i + 1 < argc) ? argv[i + 1] : "";
        if (a == "--model") { model = v; i++; }
        else if (a == "--samples") { samples_path = v; i++; }
        else if (a == "--out") { out = v; i++; }
        else if (a == "--init") { init = v; i++; }
        else if (a == "--rank") { rank = atoi(v.c_str()); i++; }
        else if (a == "--alpha") { alpha = (float)atof(v.c_str()); i++; }
        else if (a == "--lr") { lr = (float)atof(v.c_str()); i++; }
        else if (a == "--steps") { steps = atoi(v.c_str()); i++; }
        else if (a == "--accum") { accum = atoi(v.c_str()); i++; }
        else if (a == "--max-tokens") { max_tokens = atoi(v.c_str()); i++; }
        else if (a == "--targets") { targets = v; i++; }
        else if (a == "--threads") { threads = atoi(v.c_str()); i++; }
        else if (a == "--lora-layers") { lora_layers = atoi(v.c_str()); i++; }
        else if (a == "--seed") { rng_state = (uint64_t)atoll(v.c_str()) | 1; i++; }
        else if (a == "--progress") { progress = v; i++; }
        else if (a == "--state") { state_path = v; i++; }
        else if (a == "--aside") { aside_path = v; i++; }
        else if (a == "--watch") { watch = atoi(v.c_str()); i++; }
        else if (a == "--enough") { enough = (float)atof(v.c_str()); i++; }
        else if (a == "--grow") { grow = atoi(v.c_str()); i++; }
        else if (a == "--cache") { g_frozen.dir = v; g_frozen.on = true; i++; }
        else if (a == "--cache-mb") { cache_mb = atoi(v.c_str()); i++; }
        else if (a == "--shuffle") { shuffle_samples = true; }
        else if (a == "--no-shuffle") { shuffle_samples = false; }
        else if (a == "--eval-only") { eval_only = true; }
        else if (a == "--top") { top = true; }
        else { usage(); return 1; }
    }
    if (model.empty() || samples_path.empty() || (!eval_only && out.empty())) { usage(); return 1; }
    if (!state_path.empty()) {
        // Before any other thread exists, so that all of them inherit the blocked SIGTERM.
        g_stop.path = state_path;
        sigemptyset(&g_stop.sigs);
        sigaddset(&g_stop.sigs, SIGTERM);
        pthread_sigmask(SIG_BLOCK, &g_stop.sigs, NULL);
        pthread_t th;
        if (pthread_create(&th, NULL, stop_thread, NULL) != 0) die("cannot start the stop thread");
    }
#ifdef _OPENMP
    if (threads > 0) omp_set_num_threads(threads);
#endif
    if (rank < 1 || rank > 64) die("rank must be 1..64");
    if (steps < 1) steps = 1;
    if (accum < 1) accum = 1;

    init_fp16_lut();
    Model m;
    load_model(m, model);
    fprintf(stderr, "tx1-lora-train: base %s arch=%s layers=%d embd=%d heads=%d/%d vocab=%d\n",
            model.c_str(), m.arch.c_str(), m.n_layer, m.n_embd, m.n_head, m.n_head_kv, m.n_vocab);

    std::string tl = "," + targets + ",";
    bool resumed = false;
    float init_alpha = 0;
    // create fresh loras first (shapes), then overwrite if resuming.
    // --lora-layers N (fresh adapter): only the top N layers get adapters.
    // --init: the existing adapter decides which layers/targets are trained, so
    // resuming a full 32-layer adapter or a top-N adapter both work.
    int start_layer = 0;
    if (lora_layers > 0 && lora_layers < m.n_layer) start_layer = m.n_layer - lora_layers;
    std::vector<std::pair<int, std::string> > existing;
    if (!init.empty()) scan_existing_lora(init, existing);
    for (int il = 0; il < m.n_layer; il++) {
        Layer & L = m.layers[il];
        char buf[64];
        snprintf(buf, sizeof(buf), "blk.%d.", il);
        std::string b = buf;
        std::string lt = tl;
        if (!init.empty()) {
            lt = ",";
            for (size_t j = 0; j < existing.size(); j++)
                if (existing[j].first == il) lt += existing[j].second + ",";
        } else if (il < start_layer) {
            continue;
        }
        if (lt.find(",q,") != std::string::npos) L.lq = add_lora(m, b + "attn_q.weight", L.q, rank);
        if (lt.find(",k,") != std::string::npos) L.lk = add_lora(m, b + "attn_k.weight", L.k, rank);
        if (lt.find(",v,") != std::string::npos) L.lv = add_lora(m, b + "attn_v.weight", L.v, rank);
        if (lt.find(",o,") != std::string::npos) L.lo = add_lora(m, b + "attn_output.weight", L.o, rank);
        if (lt.find(",gate,") != std::string::npos) L.lg = add_lora(m, b + "ffn_gate.weight", L.gate, rank);
        if (lt.find(",up,") != std::string::npos) L.lu = add_lora(m, b + "ffn_up.weight", L.up, rank);
        if (lt.find(",down,") != std::string::npos) L.ld = add_lora(m, b + "ffn_down.weight", L.down, rank);
    }
    if (m.loras.empty()) die("no LoRA targets selected");
    if (!init.empty()) {
        rank = load_existing_lora(m, init, &init_alpha);
        resumed = true;
        if (init_alpha > 0) alpha = init_alpha;
        if (alpha <= 0) alpha = (float)rank;
        if (grow > rank && grow <= 64) {
            grow_lora(m, rank, grow);
            alpha = alpha * grow / rank;            // the scale, alpha / rank, stays
            fprintf(stderr, "tx1-lora-train: rank %d -> %d\n", rank, grow);
            rank = grow;
        }
    }
    if (alpha <= 0) alpha = (float)rank;
    m.rank = rank;
    m.lora_scale = alpha / (float)rank;
    m.min_lora_layer = m.n_layer;
    for (size_t i = 0; i < m.loras.size(); i++) {
        int il = lora_layer_index(m.loras[i].name);
        if (il >= 0 && il < m.min_lora_layer) m.min_lora_layer = il;
    }
    if (m.min_lora_layer >= m.n_layer) m.min_lora_layer = 0;
    {
        int hi = -1;
        for (size_t i = 0; i < m.loras.size(); i++) {
            int il = lora_layer_index(m.loras[i].name);
            if (il > hi) hi = il;
        }
        fprintf(stderr, "tx1-lora-train: LoRA on %zu tensors, layers %d..%d of %d\n",
                m.loras.size(), m.min_lora_layer, hi, m.n_layer);
    }

    if (g_frozen.on) {
        struct stat st;
        memset(&st, 0, sizeof(st));
        stat(model.c_str(), &st);
        long long what[4] = {(long long)st.st_size, (long long)st.st_mtime, m.min_lora_layer, m.n_embd};
        g_frozen.salt = fnv(14695981039346656037ULL, what, sizeof(what));
        g_frozen.ram_left = (size_t)(cache_mb > 0 ? cache_mb : 0) * 1048576;
        if (!g_frozen.dir.empty()) mkdir(g_frozen.dir.c_str(), 0755);
    }
    std::vector<Sample> samples = load_samples(samples_path, max_tokens, m.n_embd);
    if (samples.empty()) die("no usable training samples");
    fprintf(stderr, "tx1-lora-train: %zu samples, rank=%d alpha=%.2f lr=%g steps=%d resumed=%s targets=%s\n",
            samples.size(), rank, alpha, lr, steps, resumed ? "yes" : "no", targets.c_str());

    if (top) { print_top(m, samples); return 0; }
    if (eval_only) {
        std::vector<double> each;
        std::vector<int> exact;
        std::vector<std::vector<double> > asked;
        double ev = eval_loss(m, samples, each, &exact, &asked);
        printf("{\"loss\": %.5f, \"samples\": %zu, \"resumed\": %s, \"losses\": [", ev, samples.size(), resumed ? "true" : "false");
        for (size_t i = 0; i < each.size(); i++) printf(i ? ", %.4f" : "%.4f", each[i]);
        printf("], \"exact\": [");
        for (size_t i = 0; i < exact.size(); i++) printf(i ? ", %d" : "%d", exact[i]);
        printf("], \"asked\": [");
        for (size_t i = 0; i < asked.size(); i++) {
            printf(i ? ", [" : "[");
            for (size_t k = 0; k < asked[i].size(); k++) printf(k ? ", %.5f" : "%.5f", asked[i][k]);
            printf("]");
        }
        printf("]}\n");
        return 0;
    }

    // Lessons that he does not train on are looked at now and then. The weights are kept only as long as those don't suffer.
    std::vector<Sample> aside;
    if (!aside_path.empty()) aside = load_samples(aside_path, max_tokens, m.n_embd);
    if (watch < 1) watch = 1;
    const char * ended = "";
    double loss_start = -1.0;
    double last_loss = 0.0;
    char pb[1024];
    // Per-pass (epoch) statistics for the Training Monitor panel.
    double pass_sum = 0.0;
    int pass_count = 0;
    int pass_cur = 1;
    double prev_pass_avg = -1.0;
    double pass1_avg = -1.0;
    double aside_start = -1.0, aside_low = -1.0, aside_good = -1.0;
    int good_step = 0, bad_looks = 0, looked = 0;
    std::vector<size_t> order(samples.size());
    for (size_t i = 0; i < samples.size(); i++) order[i] = i;
    uint64_t shuf_seed = rng_state;
    auto shuffle_pass = [&](size_t pass_idx) {
        for (size_t i = 0; i < order.size(); i++) order[i] = i;
        if (!shuffle_samples || order.size() <= 1) return;
        uint64_t st = shuf_seed ^ ((uint64_t)(pass_idx + 1) * 0x9e3779b97f4a7c15ULL);
        for (size_t i = order.size() - 1; i > 0; i--) {
            st = st * 6364136223846793005ULL + 1442695040888963407ULL;
            size_t j = (size_t)((st >> 33) % (i + 1));
            size_t tmp = order[i];
            order[i] = order[j];
            order[j] = tmp;
        }
    };
    size_t shuffled_pass_idx = (size_t)-1;
    size_t last_sample_idx = 0;
    int step = 0;
    size_t cursor = 0;
    time_t t0 = time(NULL);
    int first_step = 1;
    if (!state_path.empty()) {
        uint64_t key = 14695981039346656037ULL;
        std::string all = read_file(samples_path) + model + "|" + init + (aside_path.empty() ? "" : read_file(aside_path));
        for (size_t i = 0; i < m.loras.size(); i++) all += "|" + m.loras[i].name;
        key = fnv(key, all.data(), all.size());
        int ints[6] = {rank, steps, accum, max_tokens, shuffle_samples ? 1 : 0, watch};
        float floats[3] = {alpha, lr, enough};
        key = fnv(fnv(key, ints, sizeof(ints)), floats, sizeof(floats));
        TrainState st = TrainState();
        st.aside_start = st.aside_low = st.aside_good = -1.0;
        if (load_state(m, state_path, key, st)) {
            first_step = st.step + 1;
            cursor = (size_t)st.step * (size_t)accum;
            loss_start = st.loss_start; last_loss = st.last_loss;
            pass_sum = st.pass_sum; pass_count = st.pass_count; pass_cur = st.pass_cur;
            prev_pass_avg = st.prev_pass_avg; pass1_avg = st.pass1_avg;
            aside_start = st.aside_start; aside_low = st.aside_low; aside_good = st.aside_good;
            good_step = st.good_step; bad_looks = st.bad_looks; looked = st.looked;
            t0 -= st.elapsed;
            fprintf(stderr, "tx1-lora-train: continuing after step %d/%d\n", st.step, steps);
        }
        pthread_mutex_lock(&g_stop.lock);
        g_stop.key = key; g_stop.t0 = t0; g_stop.st = st; g_stop.m = &m;
        pthread_mutex_unlock(&g_stop.lock);
    }
    if (!aside.empty() && aside_start < 0) {
        std::vector<double> each;
        aside_start = aside_low = aside_good = eval_loss(m, aside, each);
        fprintf(stderr, "tx1-lora-train: %zu lessons set aside, loss %.4f\n", aside.size(), aside_start);
        pthread_mutex_lock(&g_stop.lock);
        g_stop.st.aside_start = aside_start; g_stop.st.aside_low = aside_low; g_stop.st.aside_good = aside_good;
        pthread_mutex_unlock(&g_stop.lock);
    }
    // Returns false when training should end, because it got worse twice in a row.
    auto look = [&](int at) {
        std::vector<double> each;
        double now = eval_loss(m, aside, each);
        bool good = is_number(now) && now <= aside_low * 1.03 + 0.01;
        if (good) {
            write_lora(m, out, alpha);                      // the last good one, also if it is stopped after this
            good_step = at; aside_good = now; bad_looks = 0;
            if (now < aside_low) aside_low = now;
        } else bad_looks++;
        looked = at;
        fprintf(stderr, "tx1-lora-train: set aside: loss %.4f after step %d, %s\n", now, at, good ? "kept" : "worse");
        pthread_mutex_lock(&g_stop.lock);
        g_stop.st.aside_low = aside_low; g_stop.st.aside_good = aside_good; g_stop.st.good_step = good_step; g_stop.st.bad_looks = bad_looks; g_stop.st.looked = looked;
        pthread_mutex_unlock(&g_stop.lock);
        return bad_looks < 2;
    };
    for (step = first_step; step <= steps; step++) {
        double step_loss = 0;
        for (int a = 0; a < accum; a++) {
            size_t cur_pass = cursor / samples.size();
            if (cur_pass != shuffled_pass_idx) {
                shuffle_pass(cur_pass);
                shuffled_pass_idx = cur_pass;
            }
            last_sample_idx = order[cursor % samples.size()];
            Sample & sm = samples[last_sample_idx];
            cursor++;
            Run run;
            forward(m, sm.toks, run, sm.img_emb.empty() ? NULL : &sm.img_emb[0], sm.n_img, sm.img_pos);
            double l = 0;
            int nl = 0;
            backward(m, sm.toks, sm.loss_from, run, &l, &nl, sm.n_img);
            step_loss += l;
        }
        if (accum > 1) {
            for (size_t i = 0; i < m.loras.size(); i++) {
                for (size_t j = 0; j < m.loras[i].gA.size(); j++) m.loras[i].gA[j] /= accum;
                for (size_t j = 0; j < m.loras[i].gB.size(); j++) m.loras[i].gB[j] /= accum;
            }
        }
        // gradient clipping
        double gn = 0;
        for (size_t i = 0; i < m.loras.size(); i++) {
            for (size_t j = 0; j < m.loras[i].gA.size(); j++) gn += (double)m.loras[i].gA[j] * m.loras[i].gA[j];
            for (size_t j = 0; j < m.loras[i].gB.size(); j++) gn += (double)m.loras[i].gB[j] * m.loras[i].gB[j];
        }
        gn = sqrt(gn);
        if (gn > 1.0) {
            float f = (float)(1.0 / gn);
            for (size_t i = 0; i < m.loras.size(); i++) {
                for (size_t j = 0; j < m.loras[i].gA.size(); j++) m.loras[i].gA[j] *= f;
                for (size_t j = 0; j < m.loras[i].gB.size(); j++) m.loras[i].gB[j] *= f;
            }
        }
        pthread_mutex_lock(&g_stop.lock);
        for (size_t i = 0; i < m.loras.size(); i++) {
            LoRA & lo = m.loras[i];
            adamw(lo.A, lo.gA, lo.mA, lo.vA, lr, 0.9f, 0.999f, 1e-8f, 0.0f, step);
            adamw(lo.B, lo.gB, lo.mB, lo.vB, lr, 0.9f, 0.999f, 1e-8f, 0.0f, step);
        }
        last_loss = step_loss / accum;
        if (loss_start < 0.0) loss_start = last_loss;
        {
            int pass_now = (int)((cursor - 1) / samples.size()) + 1;
            if (pass_now != pass_cur) {
                if (pass_count > 0) {
                    prev_pass_avg = pass_sum / pass_count;
                    if (pass_cur == 1) pass1_avg = prev_pass_avg;
                }
                pass_cur = pass_now;
                pass_sum = 0.0;
                pass_count = 0;
            }
            pass_sum += last_loss;
            pass_count += 1;
            if (cursor % samples.size() == 0 && pass_count > 0) {
                // This step finished a full pass over the dataset.
                prev_pass_avg = pass_sum / pass_count;
                if (pass_cur == 1) pass1_avg = prev_pass_avg;
            }
        }
        g_stop.st.step = step;
        g_stop.st.loss_start = loss_start; g_stop.st.last_loss = last_loss;
        g_stop.st.pass_sum = pass_sum; g_stop.st.pass_count = pass_count; g_stop.st.pass_cur = pass_cur;
        g_stop.st.prev_pass_avg = prev_pass_avg; g_stop.st.pass1_avg = pass1_avg;
        pthread_mutex_unlock(&g_stop.lock);
        fprintf(stderr, "tx1-lora-train: step %d/%d loss %.4f grad_norm %.4f elapsed %lds\n",
                step, steps, last_loss, gn, (long)(time(NULL) - t0));
        fflush(stderr);
        snprintf(pb, sizeof(pb),
                 "{\"step\": %d, \"steps\": %d, \"loss\": %.5f, \"loss_start\": %.5f, "
                 "\"sample_idx\": %zu, \"num_samples\": %zu, \"pass\": %d, \"pass_avg\": %.5f, "
                 "\"prev_pass_avg\": %.5f, \"pass1_avg\": %.5f, \"grad_norm\": %.5f, \"lr\": %g, "
                 "\"rank\": %d, \"alpha\": %.3f, \"elapsed_s\": %ld}\n",
                 step, steps, last_loss, loss_start,
                 last_sample_idx + 1, samples.size(), pass_cur, pass_count > 0 ? pass_sum / pass_count : last_loss,
                 prev_pass_avg, pass1_avg, gn, lr,
                 rank, alpha, (long)(time(NULL) - t0));
        write_progress(progress, pb);
        bool learned = enough > 0 && cursor / samples.size() > (cursor - accum) / samples.size() && prev_pass_avg >= 0 && prev_pass_avg <= enough;
        if (!aside.empty() && (step % watch == 0 || step == steps || learned) && !look(step)) { ended = "aside"; break; }
        if (learned) { ended = "enough"; break; }
    }
    double loss_end = last_loss;
    if (step > steps) step = steps;
    if (!aside.empty() && !*ended && looked < step) look(step);      // it was stopped during the last look
    if (aside.empty()) { write_lora(m, out, alpha); good_step = step; }
    fprintf(stderr, "tx1-lora-train: lower layers computed %d times, remembered %d times\n", g_frozen.misses, g_frozen.hits);
    printf("{\"ok\": true, \"out\": \"%s\", \"steps\": %d, \"rank\": %d, \"alpha\": %.3f, \"lr\": %g, "
           "\"samples\": %zu, \"resumed\": %s, \"loss_start\": %.5f, \"loss_end\": %.5f, \"seconds\": %ld, \"lora_tensors\": %zu, "
           "\"aside\": %zu, \"aside_start\": %.5f, \"aside_end\": %.5f, \"good_step\": %d, \"ended\": \"%s\"}\n",
           json_escape(out).c_str(), step, rank, alpha, lr, samples.size(), resumed ? "true" : "false",
           loss_start, loss_end, (long)(time(NULL) - t0), m.loras.size() * 2, aside.size(), aside_start, aside_good, good_step, ended);
    return 0;
}
