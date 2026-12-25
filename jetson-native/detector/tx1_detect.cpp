// tx1-detect: on-demand TensorRT YOLOv5n detector for Jetson TX1.
//
// TensorRT 8.2 (JetPack 4.6) classic bindings API, CUDA 10.2, C++11, OpenCV 4.1.
// One process = one frame: load engine, infer once, print one JSON line, exit.
// Nothing stays resident in RAM/GPU after the process exits.
//
//   tx1-detect --engine PATH --image PATH [--conf 0.25] [--iou 0.45] [--max-det 20]
//   tx1-detect --help | --version

#include <NvInfer.h>
#include <cuda_runtime_api.h>

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

static const char* kVersion = "tx1-detect 1.0 (TensorRT 8.2 bindings API, YOLOv5n COCO)";
static const int kInputW = 640;
static const int kInputH = 640;

static const char* kCoco[80] = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush"};

static std::string jsonEscape(const std::string& s) {
    std::string o;
    for (size_t i = 0; i < s.size(); ++i) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    o += buf;
                } else {
                    o += static_cast<char>(c);
                }
        }
    }
    return o;
}

static int fail(const std::string& msg) {
    std::cout << "{\"ok\": false, \"error\": \"" << jsonEscape(msg) << "\", \"detections\": []}" << std::endl;
    return 1;
}

class Logger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING && msg) {
            std::fprintf(stderr, "[TensorRT] %s\n", msg);
        }
    }
};

struct Det {
    float x1, y1, x2, y2;  // letterboxed network pixels
    float score;
    int cls;
};

static float iouOf(const Det& a, const Det& b) {
    float xx1 = std::max(a.x1, b.x1);
    float yy1 = std::max(a.y1, b.y1);
    float xx2 = std::min(a.x2, b.x2);
    float yy2 = std::min(a.y2, b.y2);
    float w = std::max(0.0f, xx2 - xx1);
    float h = std::max(0.0f, yy2 - yy1);
    float inter = w * h;
    float areaA = std::max(0.0f, a.x2 - a.x1) * std::max(0.0f, a.y2 - a.y1);
    float areaB = std::max(0.0f, b.x2 - b.x1) * std::max(0.0f, b.y2 - b.y1);
    float uni = areaA + areaB - inter;
    return uni > 1e-6f ? inter / uni : 0.0f;
}

static size_t dtypeSize(nvinfer1::DataType t) {
    switch (t) {
        case nvinfer1::DataType::kFLOAT: return 4;
        case nvinfer1::DataType::kHALF: return 2;
        case nvinfer1::DataType::kINT8: return 1;
        case nvinfer1::DataType::kINT32: return 4;
        default: return 0;
    }
}

static float halfToFloat(uint16_t h) {
    uint32_t sign = (h >> 15) & 0x1;
    uint32_t exp = (h >> 10) & 0x1f;
    uint32_t mant = h & 0x3ff;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign << 31;
        } else {
            exp = 127 - 15 + 1;
            while ((mant & 0x400) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x3ff;
            f = (sign << 31) | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = (sign << 31) | (0xffu << 23) | (mant << 13);
    } else {
        f = (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

static uint16_t floatToHalf(float value) {
    uint32_t f;
    std::memcpy(&f, &value, sizeof(f));
    uint32_t sign = (f >> 16) & 0x8000;
    int32_t exp = static_cast<int32_t>((f >> 23) & 0xff) - 127 + 15;
    uint32_t mant = f & 0x7fffff;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000;
        uint32_t shift = static_cast<uint32_t>(14 - exp);
        uint32_t half = mant >> shift;
        if ((mant >> (shift - 1)) & 1) half++;
        return static_cast<uint16_t>(sign | half);
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7c00);
    uint32_t half = sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
    if (mant & 0x1000) half++;
    return static_cast<uint16_t>(half);
}

static int64_t volume(const nvinfer1::Dims& d) {
    if (d.nbDims <= 0) return -1;
    int64_t v = 1;
    for (int i = 0; i < d.nbDims; ++i) {
        if (d.d[i] < 0) return -1;
        v *= d.d[i];
    }
    return v;
}

static std::string dimsStr(const nvinfer1::Dims& d) {
    std::ostringstream os;
    os << "[";
    for (int i = 0; i < d.nbDims; ++i) {
        if (i) os << ", ";
        os << d.d[i];
    }
    os << "]";
    return os.str();
}

static void usage() {
    std::cout << "Usage: tx1-detect --engine PATH --image PATH [--conf 0.25] [--iou 0.45] [--max-det 20]\n"
              << "       tx1-detect --help | --version\n"
              << "Runs YOLOv5n once on one image with TensorRT and prints one JSON line." << std::endl;
}

static bool parseFloat(const char* s, float& out) {
    if (!s || !*s) return false;
    char* end = NULL;
    double v = std::strtod(s, &end);
    if (end == s || *end != '\0') return false;
    out = static_cast<float>(v);
    return true;
}

int main(int argc, char** argv) {
    std::string enginePath, imagePath;
    float conf = 0.25f, iouThr = 0.45f;
    int maxDet = 20;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--help" || a == "-h") {
            usage();
            return 0;
        }
        if (a == "--version") {
            std::cout << kVersion << std::endl;
            return 0;
        }
        if (i + 1 >= argc) return fail("missing value for " + a);
        const char* v = argv[++i];
        if (a == "--engine") {
            enginePath = v;
        } else if (a == "--image") {
            imagePath = v;
        } else if (a == "--conf") {
            if (!parseFloat(v, conf)) return fail("bad --conf value");
        } else if (a == "--iou") {
            if (!parseFloat(v, iouThr)) return fail("bad --iou value");
        } else if (a == "--max-det") {
            float m = 0;
            if (!parseFloat(v, m)) return fail("bad --max-det value");
            maxDet = static_cast<int>(m);
        } else {
            return fail("unknown argument " + a);
        }
    }
    if (enginePath.empty()) return fail("--engine PATH is required");
    if (imagePath.empty()) return fail("--image PATH is required");
    if (conf < 0.0f) conf = 0.0f;
    if (conf > 1.0f) conf = 1.0f;
    if (iouThr < 0.0f) iouThr = 0.0f;
    if (iouThr > 1.0f) iouThr = 1.0f;
    if (maxDet < 1) maxDet = 1;
    if (maxDet > 300) maxDet = 300;

    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();

    cv::Mat img = cv::imread(imagePath, cv::IMREAD_COLOR);
    if (img.empty()) return fail("could not read image: " + imagePath);
    const int origW = img.cols;
    const int origH = img.rows;

    // Letterbox to 640x640, pad 114, BGR->RGB, /255, CHW float32.
    float r = std::min(static_cast<float>(kInputW) / origW, static_cast<float>(kInputH) / origH);
    int nw = static_cast<int>(std::lround(origW * r));
    int nh = static_cast<int>(std::lround(origH * r));
    nw = std::max(1, std::min(kInputW, nw));
    nh = std::max(1, std::min(kInputH, nh));
    cv::Mat resized;
    cv::resize(img, resized, cv::Size(nw, nh), 0, 0, cv::INTER_LINEAR);
    int dw = (kInputW - nw) / 2;
    int dh = (kInputH - nh) / 2;
    cv::Mat canvas(kInputH, kInputW, CV_8UC3, cv::Scalar(114, 114, 114));
    resized.copyTo(canvas(cv::Rect(dw, dh, nw, nh)));
    cv::Mat rgb;
    cv::cvtColor(canvas, rgb, cv::COLOR_BGR2RGB);
    std::vector<float> input(static_cast<size_t>(3 * kInputW * kInputH));
    const int plane = kInputW * kInputH;
    for (int y = 0; y < kInputH; ++y) {
        const cv::Vec3b* row = rgb.ptr<cv::Vec3b>(y);
        for (int x = 0; x < kInputW; ++x) {
            int idx = y * kInputW + x;
            input[idx] = row[x][0] / 255.0f;
            input[plane + idx] = row[x][1] / 255.0f;
            input[2 * plane + idx] = row[x][2] / 255.0f;
        }
    }

    std::vector<char> engineData;
    {
        std::ifstream f(enginePath.c_str(), std::ios::binary);
        if (!f) return fail("could not open engine: " + enginePath);
        f.seekg(0, std::ios::end);
        std::streamoff len = f.tellg();
        f.seekg(0, std::ios::beg);
        if (len <= 0) return fail("engine file is empty: " + enginePath);
        engineData.resize(static_cast<size_t>(len));
        f.read(&engineData[0], len);
        if (!f) return fail("could not read engine: " + enginePath);
    }

    Logger logger;
    nvinfer1::IRuntime* runtime = nvinfer1::createInferRuntime(logger);
    if (!runtime) return fail("createInferRuntime failed");
    nvinfer1::ICudaEngine* engine = runtime->deserializeCudaEngine(engineData.data(), engineData.size(), NULL);
    if (!engine) {
        runtime->destroy();
        return fail("could not deserialize engine (built with a different TensorRT version?)");
    }
    nvinfer1::IExecutionContext* context = engine->createExecutionContext();
    if (!context) {
        engine->destroy();
        runtime->destroy();
        return fail("createExecutionContext failed");
    }

    std::string error;
    cudaStream_t stream = NULL;
    std::vector<void*> buffers;
    std::vector<float> output;
    nvinfer1::Dims outDims;
    outDims.nbDims = 0;
    int outIndex = -1;
    int inputIndex = -1;

    do {
        const int nb = engine->getNbBindings();
        buffers.assign(static_cast<size_t>(nb), static_cast<void*>(NULL));
        for (int i = 0; i < nb; ++i) {
            if (engine->bindingIsInput(i) && inputIndex < 0) inputIndex = i;
        }
        if (inputIndex < 0) { error = "engine has no input binding"; break; }

        nvinfer1::Dims inDims = engine->getBindingDimensions(inputIndex);
        bool dynamicIn = false;
        for (int i = 0; i < inDims.nbDims; ++i) {
            if (inDims.d[i] < 0) dynamicIn = true;
        }
        if (dynamicIn) {
            nvinfer1::Dims4 want(1, 3, kInputH, kInputW);
            if (!context->setBindingDimensions(inputIndex, want)) {
                error = "could not set dynamic input shape to 1x3x640x640";
                break;
            }
        }
        inDims = context->getBindingDimensions(inputIndex);
        if (inDims.nbDims != 4 || inDims.d[1] != 3) {
            error = "unexpected input shape " + dimsStr(inDims);
            break;
        }
        int netH = inDims.d[2] > 0 ? inDims.d[2] : kInputH;
        int netW = inDims.d[3] > 0 ? inDims.d[3] : kInputW;
        if (netH != kInputH || netW != kInputW) {
            std::ostringstream os;
            os << "engine input is " << netW << "x" << netH << ", expected 640x640";
            error = os.str();
            break;
        }

        // Pick the decoded detection output: prefer a tensor whose last or
        // middle dim is 85 (YOLOv5) or 84 (YOLOv8), else the largest 3-D output.
        int64_t bestScore = -1;
        for (int i = 0; i < nb; ++i) {
            if (engine->bindingIsInput(i)) continue;
            nvinfer1::Dims d = context->getBindingDimensions(i);
            if (d.nbDims < 2) continue;
            int64_t score = 0;
            int last = d.d[d.nbDims - 1];
            int mid = d.nbDims >= 3 ? d.d[d.nbDims - 2] : -1;
            if (last == 85 || mid == 85) score = 3;
            else if (last == 84 || mid == 84) score = 2;
            else if (last == 6 || mid == 6) score = 1;
            const char* nm = engine->getBindingName(i);
            if (nm && std::strcmp(nm, "output") == 0) score += 1;
            if (score > bestScore) {
                bestScore = score;
                outIndex = i;
            }
        }
        if (outIndex < 0) { error = "engine has no output binding"; break; }
        outDims = context->getBindingDimensions(outIndex);

        if (cudaStreamCreate(&stream) != cudaSuccess) { error = "cudaStreamCreate failed"; break; }

        bool allocOk = true;
        for (int i = 0; i < nb && allocOk; ++i) {
            nvinfer1::Dims d = context->getBindingDimensions(i);
            int64_t vol = volume(d);
            size_t esz = dtypeSize(engine->getBindingDataType(i));
            if (vol <= 0 || esz == 0) {
                error = "unsupported binding shape/type at index " + std::to_string(i) + " " + dimsStr(d);
                allocOk = false;
                break;
            }
            if (cudaMalloc(&buffers[static_cast<size_t>(i)], static_cast<size_t>(vol) * esz) != cudaSuccess) {
                error = "cudaMalloc failed (GPU memory busy?)";
                allocOk = false;
                break;
            }
        }
        if (!allocOk) break;

        nvinfer1::DataType inType = engine->getBindingDataType(inputIndex);
        size_t inCount = input.size();
        if (inType == nvinfer1::DataType::kFLOAT) {
            if (cudaMemcpyAsync(buffers[static_cast<size_t>(inputIndex)], &input[0], inCount * sizeof(float),
                                cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                error = "input copy to GPU failed";
                break;
            }
        } else if (inType == nvinfer1::DataType::kHALF) {
            std::vector<uint16_t> half(inCount);
            for (size_t i = 0; i < inCount; ++i) half[i] = floatToHalf(input[i]);
            if (cudaMemcpyAsync(buffers[static_cast<size_t>(inputIndex)], &half[0], inCount * sizeof(uint16_t),
                                cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                error = "input copy to GPU failed";
                break;
            }
        } else {
            error = "unsupported input data type";
            break;
        }

        if (!context->enqueueV2(&buffers[0], stream, NULL)) {
            error = "TensorRT enqueueV2 failed";
            break;
        }

        int64_t outVol = volume(outDims);
        nvinfer1::DataType outType = engine->getBindingDataType(outIndex);
        size_t outEsz = dtypeSize(outType);
        if (outVol <= 0 || outEsz == 0) { error = "bad output shape " + dimsStr(outDims); break; }
        std::vector<unsigned char> raw(static_cast<size_t>(outVol) * outEsz);
        if (cudaMemcpyAsync(&raw[0], buffers[static_cast<size_t>(outIndex)], raw.size(),
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
            error = "output copy from GPU failed";
            break;
        }
        if (cudaStreamSynchronize(stream) != cudaSuccess) {
            error = "cudaStreamSynchronize failed";
            break;
        }
        output.resize(static_cast<size_t>(outVol));
        if (outType == nvinfer1::DataType::kFLOAT) {
            std::memcpy(&output[0], &raw[0], raw.size());
        } else if (outType == nvinfer1::DataType::kHALF) {
            for (size_t i = 0; i < output.size(); ++i) {
                uint16_t h;
                std::memcpy(&h, &raw[i * 2], 2);
                output[i] = halfToFloat(h);
            }
        } else {
            error = "unsupported output data type";
            break;
        }
    } while (false);

    for (size_t i = 0; i < buffers.size(); ++i) {
        if (buffers[i]) cudaFree(buffers[i]);
    }
    if (stream) cudaStreamDestroy(stream);
    context->destroy();
    engine->destroy();
    runtime->destroy();
    if (!error.empty()) return fail(error);

    // Decode. Supported layouts (batch squeezed):
    //   [N, 85] YOLOv5 (cx, cy, w, h, obj, 80 cls)
    //   [N, 84] YOLOv8 (cx, cy, w, h, 80 cls)
    //   [85, N] / [84, N] channel-first
    //   [N, 6]  (x1, y1, x2, y2, score, cls) with NMS already applied
    int d0 = 0, d1 = 0;
    if (outDims.nbDims == 3) {
        d0 = outDims.d[1];
        d1 = outDims.d[2];
    } else if (outDims.nbDims == 2) {
        d0 = outDims.d[0];
        d1 = outDims.d[1];
    } else {
        return fail("unexpected output rank " + dimsStr(outDims));
    }
    int rows = 0, cols = 0;
    bool transposed = false;
    if (d1 == 85 || d1 == 84 || d1 == 6) {
        rows = d0; cols = d1; transposed = false;
    } else if (d0 == 85 || d0 == 84 || d0 == 6) {
        rows = d1; cols = d0; transposed = true;
    } else if (d0 >= d1) {
        rows = d0; cols = d1; transposed = false;
    } else {
        rows = d1; cols = d0; transposed = true;
    }
    if (rows <= 0 || cols < 6) return fail("unexpected output shape " + dimsStr(outDims));
    if (static_cast<int64_t>(rows) * cols > static_cast<int64_t>(output.size())) {
        return fail("output buffer smaller than declared shape");
    }

    std::vector<Det> dets;
    for (int i = 0; i < rows; ++i) {
        float v[6 + 80];
        int ncol = std::min(cols, 86);
        for (int c = 0; c < ncol; ++c) {
            size_t idx = transposed ? (static_cast<size_t>(c) * rows + i) : (static_cast<size_t>(i) * cols + c);
            v[c] = output[idx];
        }
        Det d;
        if (cols == 6) {
            if (v[4] < conf) continue;
            d.x1 = v[0]; d.y1 = v[1]; d.x2 = v[2]; d.y2 = v[3];
            d.score = v[4];
            d.cls = static_cast<int>(std::lround(v[5]));
        } else {
            int clsStart = (cols >= 85) ? 5 : 4;
            float obj = (cols >= 85) ? v[4] : 1.0f;
            int ncls = std::min(ncol - clsStart, 80);
            if (ncls <= 0) continue;
            int best = 0;
            float bestS = v[clsStart];
            for (int c = 1; c < ncls; ++c) {
                if (v[clsStart + c] > bestS) { bestS = v[clsStart + c]; best = c; }
            }
            float score = obj * bestS;
            if (!(score >= conf)) continue;
            float cx = v[0], cy = v[1], w = v[2], h = v[3];
            // Some exports emit normalized 0..1 boxes.
            if (cx <= 1.5f && cy <= 1.5f && w <= 1.5f && h <= 1.5f && (w > 0.0f || h > 0.0f)) {
                cx *= kInputW; w *= kInputW; cy *= kInputH; h *= kInputH;
            }
            d.x1 = cx - w / 2.0f; d.y1 = cy - h / 2.0f;
            d.x2 = cx + w / 2.0f; d.y2 = cy + h / 2.0f;
            d.score = score;
            d.cls = best;
        }
        dets.push_back(d);
    }

    std::sort(dets.begin(), dets.end(), [](const Det& a, const Det& b) { return a.score > b.score; });
    std::vector<Det> kept;
    for (size_t i = 0; i < dets.size(); ++i) {
        bool drop = false;
        for (size_t j = 0; j < kept.size(); ++j) {
            if (kept[j].cls == dets[i].cls && iouOf(kept[j], dets[i]) > iouThr) { drop = true; break; }
        }
        if (!drop) kept.push_back(dets[i]);
        if (static_cast<int>(kept.size()) >= maxDet) break;
    }

    std::ostringstream js;
    js.setf(std::ios::fixed);
    double elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    js << "{\"ok\": true, \"width\": " << origW << ", \"height\": " << origH << ", \"elapsed_ms\": ";
    js.precision(1);
    js << elapsed << ", \"detections\": [";
    bool first = true;
    for (size_t i = 0; i < kept.size(); ++i) {
        const Det& d = kept[i];
        float x1 = (d.x1 - dw) / r;
        float y1 = (d.y1 - dh) / r;
        float x2 = (d.x2 - dw) / r;
        float y2 = (d.y2 - dh) / r;
        auto pct = [](float v, int total) {
            float p = total > 0 ? v / static_cast<float>(total) * 100.0f : 0.0f;
            if (p < 0.0f) p = 0.0f;
            if (p > 100.0f) p = 100.0f;
            return p;
        };
        float xp1 = pct(x1, origW), yp1 = pct(y1, origH), xp2 = pct(x2, origW), yp2 = pct(y2, origH);
        if (xp2 <= xp1 || yp2 <= yp1) continue;
        std::string label = (d.cls >= 0 && d.cls < 80) ? kCoco[d.cls] : ("class_" + std::to_string(d.cls));
        if (!first) js << ", ";
        first = false;
        js.precision(1);
        js << "{\"label\": \"" << jsonEscape(label) << "\", \"class_id\": " << d.cls << ", \"conf\": ";
        js.precision(3);
        js << d.score;
        js.precision(1);
        js << ", \"box\": [" << xp1 << ", " << yp1 << ", " << (xp2 - xp1) << ", " << (yp2 - yp1) << "]}";
    }
    js << "]}";
    std::cout << js.str() << std::endl;
    return 0;
}
