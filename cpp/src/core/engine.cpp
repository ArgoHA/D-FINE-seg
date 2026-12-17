#include "engine.h"

#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>

#include "common.h"

void TrtLogger::log(Severity s, const char* m) noexcept {
  if (s <= Severity::kWARNING) LOG("[TRT] %s", m);
}

// TensorRT keeps the first logger it gets for the whole process (and warns about later ones),
// so one per engine would dangle once the first engine is closed: one, never destroyed.
static TrtLogger& trt_logger() {
  static TrtLogger* logger = new TrtLogger();
  return *logger;
}

static size_t dtype_size(nvinfer1::DataType t) {
  switch (t) {
    case nvinfer1::DataType::kINT64: return 8;
    case nvinfer1::DataType::kFLOAT: case nvinfer1::DataType::kINT32: return 4;
    case nvinfer1::DataType::kHALF: return 2;
    default: return 1;
  }
}

TrtEngine::TrtEngine(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open engine " + path);
  std::vector<char> blob((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  runtime_.reset(nvinfer1::createInferRuntime(trt_logger()));
  engine_.reset(runtime_->deserializeCudaEngine(blob.data(), blob.size()));
  if (!engine_) throw std::runtime_error("deserialize failed: " + path);
  for (int i = 0; i < engine_->getNbIOTensors(); ++i) {
    const char* n = engine_->getIOTensorName(i);
    auto d = engine_->getTensorShape(n);
    if (engine_->getTensorIOMode(n) == nvinfer1::TensorIOMode::kINPUT) {
      if (d.nbDims != 4 || d.d[0] != 1)
        throw std::runtime_error("expected static batch-1 NCHW input");
      if (d.d[1] != 3)  // the NV12 preprocess kernel writes exactly 3 planes
        throw std::runtime_error("expected a 3-channel input, engine wants " +
                                 std::to_string(d.d[1]));
      in_c = d.d[1]; in_h = d.d[2]; in_w = d.d[3];
      continue;
    }
    std::string s = n;
    if (s == "labels") { k = d.d[1]; labels_i64 = engine_->getTensorDataType(n) == nvinfer1::DataType::kINT64; }
    if (s == "masks" && d.nbDims == 4) { has_masks = true; mask_h = d.d[2]; mask_w = d.d[3]; }
    if (s == "kpts" && d.nbDims == 4 && d.d[3] == 4) n_kpts = d.d[2];
    // sem_seg: fused-argmax label map, plus the softmax when exported with sem_seg_probs.
    if (s == "sem_seg" && d.nbDims == 3 && engine_->getTensorDataType(n) == nvinfer1::DataType::kINT32) {
      sem_seg = true; sem_h = d.d[1]; sem_w = d.d[2];
    }
    if (s == "sem_seg_probs" && d.nbDims == 4 && engine_->getTensorDataType(n) == nvinfer1::DataType::kFLOAT) {
      probs_c = d.d[1]; probs_h = d.d[2]; probs_w = d.d[3];
    }
  }
  if (!sem_seg && k == 0) throw std::runtime_error("unexpected engine IO: no labels output");
  if (!sem_seg && (engine_->getTensorDataType("boxes") != nvinfer1::DataType::kFLOAT ||
                   engine_->getTensorDataType("scores") != nvinfer1::DataType::kFLOAT))
    throw std::runtime_error("boxes and scores outputs must be fp32");
  if (has_masks && engine_->getTensorDataType("masks") != nvinfer1::DataType::kFLOAT)
    throw std::runtime_error("masks output must be fp32");
  if (n_kpts && engine_->getTensorDataType("kpts") != nvinfer1::DataType::kFLOAT)
    throw std::runtime_error("kpts output must be fp32");
}

TrtContext::TrtContext(TrtEngine& eng, cudaStream_t s) {
  auto* e = eng.engine();
  ctx_.reset(e->createExecutionContext());
  if (!ctx_) throw std::runtime_error("createExecutionContext failed");
  for (int i = 0; i < e->getNbIOTensors(); ++i) {
    const char* n = e->getIOTensorName(i);
    auto d = e->getTensorShape(n);
    size_t el = 1;
    for (int j = 0; j < d.nbDims; ++j) el *= (size_t)d.d[j];
    void* p = nullptr;
    CK(cudaMalloc(&p, el * dtype_size(e->getTensorDataType(n))));
    CK(cudaMemset(p, 0, el * dtype_size(e->getTensorDataType(n))));
    bufs_.push_back(p);
    ctx_->setTensorAddress(n, p);
    std::string name = n;
    if (e->getTensorIOMode(n) == nvinfer1::TensorIOMode::kINPUT) input = (float*)p;
    else if (name == "labels") labels = p;
    else if (name == "boxes") boxes = (float*)p;
    else if (name == "scores") scores = (float*)p;
    else if (name == "masks") masks = (float*)p;
    else if (name == "sem_seg") sem = (int32_t*)p;
    else if (name == "kpts") kpts = (float*)p;
    else if (name == "sem_seg_probs" && eng.probs_c) probs = (float*)p;
  }
  if (!input || (eng.sem_seg ? !sem
                             : (!labels || !boxes || !scores || (eng.has_masks && !masks) ||
                                (eng.n_kpts && !kpts))))
    throw std::runtime_error("unexpected engine IO");
  for (int i = 0; i < 3; ++i)  // warm-up so kernels/algos are selected before capture
    if (!ctx_->enqueueV3(s)) throw std::runtime_error("enqueueV3 failed");
  CK(cudaStreamSynchronize(s));
  cudaGraph_t g = nullptr;
  bool ok = cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal) == cudaSuccess;
  if (ok) {
    ok = ctx_->enqueueV3(s);
    // Always end a capture that began: a stream left in capture mode fails every later launch
    // on it, including the enqueueV3 fallback below.
    if (cudaStreamEndCapture(s, &g) != cudaSuccess || !g) ok = false;
    if (ok) ok = cudaGraphInstantiate(&graph_, g, 0) == cudaSuccess;
    if (g) cudaGraphDestroy(g);
  }
  if (!ok) {
    graph_ = nullptr;
    cudaGetLastError();
    LOG("[TRT] CUDA graph capture failed, using enqueueV3");
  }
}

TrtContext::~TrtContext() {
  if (graph_) cudaGraphExecDestroy(graph_);
  for (void* p : bufs_) cudaFree(p);
}

void TrtContext::enqueue(cudaStream_t s) {
  if (!ctx_->enqueueV3(s)) throw std::runtime_error("enqueueV3 failed");
}

void TrtContext::run(cudaStream_t s) {
  if (graph_) CK(cudaGraphLaunch(graph_, s));
  else if (!ctx_->enqueueV3(s)) throw std::runtime_error("enqueueV3 failed");
}
