// tx1_img_embed.cpp - Standalone image -> float32 visual embedding extractor
// for Jetson TX1 (llama.cpp b5488 libmtmd + mmproj).
//
// Encodes an image through the frozen mmproj vision encoder into raw float32
// embeddings [n_img_tokens, n_embd] in the language model's embedding space,
// ready to be spliced into tx1-lora-train via "image_emb" / "image_pos".
//
// Usage:
//   tx1-img-embed --model <base.gguf> --mmproj <mmproj.gguf> --image <img.jpg> --out <emb.bin> [--threads 4]

#include "ggml-backend.h"
#include "llama.h"
#include "mtmd.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static void die(const std::string & msg) {
    fprintf(stderr, "tx1-img-embed error: %s\n", msg.c_str());
    exit(1);
}

static std::string json_esc(const std::string & s) {
    std::string o;
    for (size_t i = 0; i < s.size(); i++) {
        char c = s[i];
        if (c == '"' || c == '\\') { o += '\\'; o += c; }
        else if (c == '\n') o += "\\n";
        else o += c;
    }
    return o;
}

int main(int argc, char ** argv) {
    std::string model_path;
    std::string mmproj_path;
    std::string image_path;
    std::string out_path;
    int threads = 4;
    bool use_gpu = false;

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto need = [&](const char * name) -> std::string {
            if (i + 1 >= argc) die(std::string("missing value for ") + name);
            return argv[++i];
        };
        if (a == "--model") model_path = need("--model");
        else if (a == "--mmproj") mmproj_path = need("--mmproj");
        else if (a == "--image") image_path = need("--image");
        else if (a == "--out") out_path = need("--out");
        else if (a == "--threads") threads = atoi(need("--threads").c_str());
        else if (a == "--use-gpu") use_gpu = true;
        else if (a == "-h" || a == "--help") {
            fprintf(stderr, "Usage: tx1-img-embed --model <base.gguf> --mmproj <mmproj.gguf> --image <img.jpg> --out <emb.bin> [--threads 4]\n");
            return 0;
        }
    }

    if (model_path.empty() || mmproj_path.empty() || image_path.empty() || out_path.empty()) {
        die("required: --model, --mmproj, --image, --out");
    }
    if (threads < 1) threads = 1;

    llama_backend_init();

    // Not vocab_only: b5488 then leaves out n_embd as well, and mtmd needs it. With mmap the weights stay
    // on disk, as nothing here reads them: plain CPU buffers, not a copy arranged for speed, and no GPU.
    ggml_backend_dev_t no_devices[1] = { nullptr };
    llama_model_tensor_buft_override plain[2] = { { ".*", ggml_backend_cpu_buffer_type() }, { nullptr, nullptr } };
    llama_model_params mparams = llama_model_default_params();
    mparams.use_mmap = true;
    mparams.use_mlock = false;
    mparams.n_gpu_layers = 0;
    mparams.devices = no_devices;
    mparams.tensor_buft_overrides = plain;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        die("failed to load base model metadata from " + model_path);
    }

    int n_embd = llama_model_n_embd(model);
    if (n_embd <= 0) {
        llama_model_free(model);
        die("invalid n_embd from base model");
    }

    mtmd_context_params cparams = mtmd_context_params_default();
    cparams.use_gpu = use_gpu;
    cparams.print_timings = false;
    cparams.n_threads = threads;
    cparams.verbosity = GGML_LOG_LEVEL_ERROR;

    mtmd_context * mctx = mtmd_init_from_file(mmproj_path.c_str(), model, cparams);
    if (!mctx) {
        llama_model_free(model);
        die("failed to load mmproj from " + mmproj_path);
    }

    mtmd_bitmap * bmp = mtmd_helper_bitmap_init_from_file(image_path.c_str());
    if (!bmp) {
        mtmd_free(mctx);
        llama_model_free(model);
        die("failed to decode image " + image_path);
    }

    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    mtmd_input_text inp;
    inp.text = mtmd_default_marker();
    inp.add_special = false;
    inp.parse_special = true;

    const mtmd_bitmap * bmps[1] = { bmp };
    int32_t res = mtmd_tokenize(mctx, chunks, &inp, bmps, 1);
    if (res != 0) {
        mtmd_input_chunks_free(chunks);
        mtmd_bitmap_free(bmp);
        mtmd_free(mctx);
        llama_model_free(model);
        die("mtmd_tokenize failed");
    }

    std::vector<float> all_embd;
    size_t total_tokens = 0;
    size_t n_chunks = mtmd_input_chunks_size(chunks);
    for (size_t i = 0; i < n_chunks; i++) {
        const mtmd_input_chunk * ch = mtmd_input_chunks_get(chunks, i);
        if (mtmd_input_chunk_get_type(ch) != MTMD_INPUT_CHUNK_TYPE_IMAGE) continue;
        if (mtmd_encode_chunk(mctx, ch) != 0) {
            mtmd_input_chunks_free(chunks);
            mtmd_bitmap_free(bmp);
            mtmd_free(mctx);
            llama_model_free(model);
            die("mtmd_encode_chunk failed");
        }
        const float * emb = mtmd_get_output_embd(mctx);
        size_t nt = mtmd_input_chunk_get_n_tokens(ch);
        if (!emb || nt == 0) continue;
        size_t off = all_embd.size();
        all_embd.resize(off + nt * (size_t)n_embd);
        memcpy(&all_embd[off], emb, nt * (size_t)n_embd * sizeof(float));
        total_tokens += nt;
    }

    mtmd_input_chunks_free(chunks);
    mtmd_bitmap_free(bmp);
    mtmd_free(mctx);
    llama_model_free(model);
    llama_backend_free();

    if (total_tokens == 0) {
        die("no image embeddings produced");
    }

    FILE * f = fopen(out_path.c_str(), "wb");
    if (!f) die("cannot open output file " + out_path);
    size_t n_bytes = all_embd.size() * sizeof(float);
    if (fwrite(&all_embd[0], 1, n_bytes, f) != n_bytes) {
        fclose(f);
        die("failed to write embeddings to " + out_path);
    }
    fclose(f);

    printf("{\"ok\":true,\"n_tokens\":%zu,\"n_embd\":%d,\"bytes\":%zu,\"out\":\"%s\"}\n",
           total_tokens, n_embd, n_bytes, json_esc(out_path).c_str());
    return 0;
}
