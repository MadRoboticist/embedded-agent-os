/* Turns sentences of speech into words with a better model than Vosk's small one. Built by hearing.py on the robot, against sherpa-onnx.
   A program of its own, so that a crash in there doesn't take him down.
   hear FOLDER HOTWORDS|- THREADS    reads: 4 bytes n, then n samples of 16 bit at 16 kHz. Writes one line of JSON for each. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "c-api.h"

#define MOST (16000 * 40)

static char *in(const char *folder, const char *name) {
    char *p = malloc(strlen(folder) + strlen(name) + 2);
    sprintf(p, "%s/%s", folder, name);
    return p;
}

int main(int argc, char **argv) {
    if (argc != 4) return 2;
    SherpaOnnxOfflineRecognizerConfig c;
    memset(&c, 0, sizeof(c));
    c.feat_config.sample_rate = 16000;
    c.feat_config.feature_dim = 80;
    c.model_config.transducer.encoder = in(argv[1], "encoder.onnx");
    c.model_config.transducer.decoder = in(argv[1], "decoder.onnx");
    c.model_config.transducer.joiner = in(argv[1], "joiner.onnx");
    c.model_config.tokens = in(argv[1], "tokens.txt");
    c.model_config.num_threads = atoi(argv[3]);
    c.model_config.provider = "cpu";
    c.decoding_method = "modified_beam_search";
    c.max_active_paths = 4;
    if (strcmp(argv[2], "-")) {
        c.model_config.modeling_unit = "bpe";
        c.model_config.bpe_vocab = in(argv[1], "bpe.vocab");
        c.hotwords_file = argv[2];
        c.hotwords_score = 3.5f;
    }
    const SherpaOnnxOfflineRecognizer *r = SherpaOnnxCreateOfflineRecognizer(&c);
    if (!r) return 3;
    int16_t *raw = malloc(MOST * sizeof(int16_t));
    float *x = malloc(MOST * sizeof(float));
    int32_t n, i;
    if (!raw || !x) return 4;
    puts("{\"ready\": true}");
    fflush(stdout);
    while (fread(&n, 4, 1, stdin) == 1) {
        if (n < 0 || n > MOST || fread(raw, 2, n, stdin) != (size_t)n) return 5;
        for (i = 0; i < n; i++) x[i] = raw[i] / 32768.0f;
        const SherpaOnnxOfflineStream *s = SherpaOnnxCreateOfflineStream(r);
        SherpaOnnxAcceptWaveformOffline(s, 16000, x, n);
        SherpaOnnxDecodeOfflineStream(r, s);
        const char *out = SherpaOnnxGetOfflineStreamResultAsJson(s);
        puts(out ? out : "{}");
        fflush(stdout);
        if (out) SherpaOnnxDestroyOfflineStreamResultJson(out);
        SherpaOnnxDestroyOfflineStream(s);
    }
    return 0;
}
