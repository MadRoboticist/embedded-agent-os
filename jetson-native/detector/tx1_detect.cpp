// tx1-detect: on-demand TensorRT YOLOv5n detector for Jetson TX1.
//
// TensorRT 8.2 (JetPack 4.6) classic bindings API, CUDA 10.2, C++11, OpenCV 4.1.
// One process = one frame: load engine, infer once, print one JSON line, exit.
// Nothing stays resident in RAM/GPU after the process exits.
//
//   tx1-detect --engine PATH (--image PATH | --daemon) [--conf 0.25] [--iou 0.45] [--max-det 20]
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

static const char* kVersion = "tx1-detect 1.2 (TensorRT 8.2 bindings API, YOLOv5n COCO, --daemon, input size from the engine)";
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


static std::string jsonError(const std::string& msg) {
    return std::string("{\"ok\": false, \"error\": \"") + jsonEscape(msg) + "\", \"detections\": []}";
}

// Minimal JSON field extractors for daemon request lines like:
//   {"image": "/tmp/frame.jpg", "conf": 0.25, "iou": 0.45, "max_det": 20}
static bool extractJsonString(const std::string& line, const std::string& key, std::string& out) {
    std::string needle = "\"" + key + "\"";
    size_t k = line.find(needle);
    if (k == std::string::npos) return false;
    size_t c = line.find(':', k + needle.size());
    if (c == std::string::npos) return false;
    size_t q1 = line.find('"', c + 1);
    if (q1 == std::string::npos) return false;
    std::string val;
    for (size_t i = q1 + 1; i < line.size(); ++i) {
        if (line[i] == '\\' && i + 1 < line.size()) {
            char nx = line[++i];
            if (nx == 'n') val += '\n';
            else if (nx == 't') val += '\t';
            else if (nx == 'r') val += '\r';
            else val += nx;
        } else if (line[i] == '"') {
            out = val;
            return true;
        } else {
            val += line[i];
        }
    }
    return false;
}

static bool extractJsonFloat(const std::string& line, const std::string& key, float& out) {
    std::string needle = "\"" + key + "\"";
    size_t k = line.find(needle);
    if (k == std::string::npos) return false;
    size_t c = line.find(':', k + needle.size());
    if (c == std::string::npos) return false;
    size_t p = c + 1;
    while (p < line.size() && (line[p] == ' ' || line[p] == '\t')) ++p;
    if (p >= line.size()) return false;
    char* end = NULL;
    float v = std::strtof(line.c_str() + p, &end);
    if (end == line.c_str() + p) return false;
    out = v;
    return true;
}

class TrtSession {
public:
    TrtSession()
        : runtime_(NULL), engine_(NULL), context_(NULL), stream_(NULL),
          inputIndex_(-1), netW_(kInputW), netH_(kInputH), outIndex_(-1),
          inType_(nvinfer1::DataType::kFLOAT), outType_(nvinfer1::DataType::kFLOAT),
          outVol_(0) {
        outDims_.nbDims = 0;
    }

    ~TrtSession() {
        release();
    }

    void release() {
        for (size_t i = 0; i < buffers_.size(); ++i) {
            if (buffers_[i]) cudaFree(buffers_[i]);
        }
        buffers_.clear();
        if (stream_) { cudaStreamDestroy(stream_); stream_ = NULL; }
        if (context_) { context_->destroy(); context_ = NULL; }
        if (engine_) { engine_->destroy(); engine_ = NULL; }
        if (runtime_) { runtime_->destroy(); runtime_ = NULL; }
    }

    bool init(const std::string& enginePath, std::string& error) {
        release();
        std::vector<char> engineData;
        {
            std::ifstream f(enginePath.c_str(), std::ios::binary);
            if (!f) { error = "could not open engine: " + enginePath; return false; }
            f.seekg(0, std::ios::end);
            std::streamoff len = f.tellg();
            f.seekg(0, std::ios::beg);
            if (len <= 0) { error = "engine file is empty: " + enginePath; return false; }
            engineData.resize(static_cast<size_t>(len));
            f.read(&engineData[0], len);
            if (!f) { error = "could not read engine: " + enginePath; return false; }
        }

        runtime_ = nvinfer1::createInferRuntime(logger_);
        if (!runtime_) { error = "createInferRuntime failed"; return false; }
        engine_ = runtime_->deserializeCudaEngine(engineData.data(), engineData.size(), NULL);
        if (!engine_) {
            error = "could not deserialize engine (built with a different TensorRT version?)";
            release();
            return false;
        }
        context_ = engine_->createExecutionContext();
        if (!context_) {
            error = "createExecutionContext failed";
            release();
            return false;
        }

        const int nb = engine_->getNbBindings();
        buffers_.assign(static_cast<size_t>(nb), static_cast<void*>(NULL));
        inputIndex_ = -1;
        for (int i = 0; i < nb; ++i) {
            if (engine_->bindingIsInput(i) && inputIndex_ < 0) inputIndex_ = i;
        }
        if (inputIndex_ < 0) { error = "engine has no input binding"; release(); return false; }

        nvinfer1::Dims inDims = engine_->getBindingDimensions(inputIndex_);
        bool dynamicIn = false;
        for (int i = 0; i < inDims.nbDims; ++i) {
            if (inDims.d[i] < 0) dynamicIn = true;
        }
        if (dynamicIn) {
            nvinfer1::Dims4 want(1, 3, kInputH, kInputW);
            if (!context_->setBindingDimensions(inputIndex_, want)) {
                error = "could not set dynamic input shape to 1x3x640x640";
                release();
                return false;
            }
        }
        inDims = context_->getBindingDimensions(inputIndex_);
        if (inDims.nbDims != 4 || inDims.d[1] != 3) {
            error = "unexpected input shape " + dimsStr(inDims);
            release();
            return false;
        }
        int netH = inDims.d[2] > 0 ? inDims.d[2] : netH_;
        int netW = inDims.d[3] > 0 ? inDims.d[3] : netW_;
        if (netH < 32 || netW < 32 || netH > 1280 || netW > 1280 || netH % 32 != 0 || netW % 32 != 0) {
            std::ostringstream os;
            os << "engine input is " << netW << "x" << netH << ", which this detector can't use";
            error = os.str();
            release();
            return false;
        }
        netW_ = netW;
        netH_ = netH;

        int64_t bestScore = -1;
        outIndex_ = -1;
        for (int i = 0; i < nb; ++i) {
            if (engine_->bindingIsInput(i)) continue;
            nvinfer1::Dims d = context_->getBindingDimensions(i);
            if (d.nbDims < 2) continue;
            int64_t score = 0;
            int last = d.d[d.nbDims - 1];
            int mid = d.nbDims >= 3 ? d.d[d.nbDims - 2] : -1;
            if (last == 85 || mid == 85) score = 3;
            else if (last == 84 || mid == 84) score = 2;
            else if (last == 6 || mid == 6) score = 1;
            const char* nm = engine_->getBindingName(i);
            if (nm && std::strcmp(nm, "output") == 0) score += 1;
            if (score > bestScore) {
                bestScore = score;
                outIndex_ = i;
            }
        }
        if (outIndex_ < 0) { error = "engine has no output binding"; release(); return false; }
        outDims_ = context_->getBindingDimensions(outIndex_);
        inType_ = engine_->getBindingDataType(inputIndex_);
        outType_ = engine_->getBindingDataType(outIndex_);
        outVol_ = volume(outDims_);
        if (outVol_ <= 0 || dtypeSize(outType_) == 0) {
            error = "bad output shape " + dimsStr(outDims_);
            release();
            return false;
        }

        if (cudaStreamCreate(&stream_) != cudaSuccess) {
            error = "cudaStreamCreate failed";
            release();
            return false;
        }
        for (int i = 0; i < nb; ++i) {
            nvinfer1::Dims d = context_->getBindingDimensions(i);
            int64_t vol = volume(d);
            size_t esz = dtypeSize(engine_->getBindingDataType(i));
            if (vol <= 0 || esz == 0) {
                error = "unsupported binding shape/type at index " + std::to_string(i) + " " + dimsStr(d);
                release();
                return false;
            }
            if (cudaMalloc(&buffers_[static_cast<size_t>(i)], static_cast<size_t>(vol) * esz) != cudaSuccess) {
                error = "cudaMalloc failed (GPU memory busy?)";
                release();
                return false;
            }
        }
        inputBuf_.resize(static_cast<size_t>(3 * netW_ * netH_));
        rawOut_.resize(static_cast<size_t>(outVol_) * dtypeSize(outType_));
        outputBuf_.resize(static_cast<size_t>(outVol_));
        return true;
    }

    std::string inferFile(const std::string& imagePath, float conf, float iouThr, int maxDet, bool& okOut) {
        okOut = false;
        if (conf < 0.0f) conf = 0.0f;
        if (conf > 1.0f) conf = 1.0f;
        if (iouThr < 0.0f) iouThr = 0.0f;
        if (iouThr > 1.0f) iouThr = 1.0f;
        if (maxDet < 1) maxDet = 1;
        if (maxDet > 300) maxDet = 300;

        std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
        cv::Mat img = cv::imread(imagePath, cv::IMREAD_COLOR);
        if (img.empty()) return jsonError("could not read image: " + imagePath);
        const int origW = img.cols;
        const int origH = img.rows;

        // Letterbox to 640x640, pad 114, BGR->RGB, /255, CHW float32.
        float r = std::min(static_cast<float>(netW_) / origW, static_cast<float>(netH_) / origH);
        int nw = static_cast<int>(std::lround(origW * r));
        int nh = static_cast<int>(std::lround(origH * r));
        nw = std::max(1, std::min(netW_, nw));
        nh = std::max(1, std::min(netH_, nh));
        cv::Mat resized;
        cv::resize(img, resized, cv::Size(nw, nh), 0, 0, cv::INTER_LINEAR);
        int dw = (netW_ - nw) / 2;
        int dh = (netH_ - nh) / 2;
        cv::Mat canvas(netH_, netW_, CV_8UC3, cv::Scalar(114, 114, 114));
        resized.copyTo(canvas(cv::Rect(dw, dh, nw, nh)));
        cv::Mat rgb;
        cv::cvtColor(canvas, rgb, cv::COLOR_BGR2RGB);

        const int plane = netW_ * netH_;
        for (int y = 0; y < netH_; ++y) {
            const cv::Vec3b* row = rgb.ptr<cv::Vec3b>(y);
            for (int x = 0; x < netW_; ++x) {
                int idx = y * netW_ + x;
                inputBuf_[idx] = row[x][0] / 255.0f;
                inputBuf_[plane + idx] = row[x][1] / 255.0f;
                inputBuf_[2 * plane + idx] = row[x][2] / 255.0f;
            }
        }

        size_t inCount = inputBuf_.size();
        if (inType_ == nvinfer1::DataType::kFLOAT) {
            if (cudaMemcpyAsync(buffers_[static_cast<size_t>(inputIndex_)], &inputBuf_[0], inCount * sizeof(float),
                                cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
                return jsonError("input copy to GPU failed");
            }
        } else if (inType_ == nvinfer1::DataType::kHALF) {
            halfIn_.resize(inCount);
            for (size_t i = 0; i < inCount; ++i) halfIn_[i] = floatToHalf(inputBuf_[i]);
            if (cudaMemcpyAsync(buffers_[static_cast<size_t>(inputIndex_)], &halfIn_[0], inCount * sizeof(uint16_t),
                                cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
                return jsonError("input copy to GPU failed");
            }
        } else {
            return jsonError("unsupported input data type");
        }

        if (!context_->enqueueV2(&buffers_[0], stream_, NULL)) {
            return jsonError("TensorRT enqueueV2 failed");
        }
        if (cudaMemcpyAsync(&rawOut_[0], buffers_[static_cast<size_t>(outIndex_)], rawOut_.size(),
                            cudaMemcpyDeviceToHost, stream_) != cudaSuccess) {
            return jsonError("output copy from GPU failed");
        }
        if (cudaStreamSynchronize(stream_) != cudaSuccess) {
            return jsonError("cudaStreamSynchronize failed");
        }

        if (outType_ == nvinfer1::DataType::kFLOAT) {
            std::memcpy(&outputBuf_[0], &rawOut_[0], rawOut_.size());
        } else if (outType_ == nvinfer1::DataType::kHALF) {
            for (size_t i = 0; i < outputBuf_.size(); ++i) {
                uint16_t h;
                std::memcpy(&h, &rawOut_[i * 2], 2);
                outputBuf_[i] = halfToFloat(h);
            }
        } else {
            return jsonError("unsupported output data type");
        }

        int d0 = 0, d1 = 0;
        if (outDims_.nbDims == 3) {
            d0 = outDims_.d[1];
            d1 = outDims_.d[2];
        } else if (outDims_.nbDims == 2) {
            d0 = outDims_.d[0];
            d1 = outDims_.d[1];
        } else {
            return jsonError("unexpected output rank " + dimsStr(outDims_));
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
        if (rows <= 0 || cols < 6) return jsonError("unexpected output shape " + dimsStr(outDims_));
        if (static_cast<int64_t>(rows) * cols > static_cast<int64_t>(outputBuf_.size())) {
            return jsonError("output buffer smaller than declared shape");
        }

        std::vector<Det> dets;
        for (int i = 0; i < rows; ++i) {
            float v[6 + 80];
            int ncol = std::min(cols, 86);
            for (int c = 0; c < ncol; ++c) {
                size_t idx = transposed ? (static_cast<size_t>(c) * rows + i) : (static_cast<size_t>(i) * cols + c);
                v[c] = outputBuf_[idx];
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
                if (cx <= 1.5f && cy <= 1.5f && w <= 1.5f && h <= 1.5f && (w > 0.0f || h > 0.0f)) {
                    cx *= netW_; w *= netW_; cy *= netH_; h *= netH_;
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
        okOut = true;
        return js.str();
    }

private:
    Logger logger_;
    nvinfer1::IRuntime* runtime_;
    nvinfer1::ICudaEngine* engine_;
    nvinfer1::IExecutionContext* context_;
    cudaStream_t stream_;
    std::vector<void*> buffers_;
    int inputIndex_;
    int netW_;
    int netH_;
    int outIndex_;
    nvinfer1::Dims outDims_;
    nvinfer1::DataType inType_;
    nvinfer1::DataType outType_;
    int64_t outVol_;
    std::vector<float> inputBuf_;
    std::vector<uint16_t> halfIn_;
    std::vector<unsigned char> rawOut_;
    std::vector<float> outputBuf_;
};

int main(int argc, char** argv) {
    std::string enginePath;
    std::string imagePath;
    bool daemonMode = false;
    float conf = 0.25f;
    float iouThr = 0.45f;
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
        if (a == "--daemon") {
            daemonMode = true;
            continue;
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
    if (!daemonMode && imagePath.empty()) return fail("--image PATH or --daemon is required");

    TrtSession session;
    std::string err;
    if (!session.init(enginePath, err)) {
        return fail(err);
    }

    if (!daemonMode) {
        bool ok = false;
        std::string js = session.inferFile(imagePath, conf, iouThr, maxDet, ok);
        std::cout << js << std::endl;
        return ok ? 0 : 1;
    }

    // Persistent daemon mode: one request per stdin line, one JSON line per stdout.
    std::cout << "{\"ready\": true, \"version\": \"" << jsonEscape(kVersion) << "\"}" << std::endl;
    std::string line;
    while (std::getline(std::cin, line)) {
        while (!line.empty() && (line[line.size() - 1] == '\r' || line[line.size() - 1] == ' ' || line[line.size() - 1] == '\t')) {
            line.erase(line.size() - 1);
        }
        size_t start = 0;
        while (start < line.size() && (line[start] == ' ' || line[start] == '\t')) ++start;
        if (start > 0) line.erase(0, start);
        if (line.empty()) continue;
        if (line == "QUIT" || line == "EXIT" || line == "quit" || line == "exit") break;

        std::string reqImg = line;
        float reqConf = conf;
        float reqIou = iouThr;
        int reqMaxDet = maxDet;
        if (!line.empty() && line[0] == '{') {
            reqImg.clear();
            extractJsonString(line, "image", reqImg);
            extractJsonFloat(line, "conf", reqConf);
            extractJsonFloat(line, "iou", reqIou);
            float md = static_cast<float>(reqMaxDet);
            if (extractJsonFloat(line, "max_det", md)) reqMaxDet = static_cast<int>(md);
        }
        if (reqImg.empty()) {
            std::cout << jsonError("missing image path in daemon request") << std::endl;
            continue;
        }
        bool ok = false;
        std::string js = session.inferFile(reqImg, reqConf, reqIou, reqMaxDet, ok);
        std::cout << js << std::endl;
    }
    return 0;
}
