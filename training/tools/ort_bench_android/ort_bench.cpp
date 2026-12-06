// Per-tile ONNX Runtime latency on an Android phone (the on-device half of
// training/cli/device_bench.py, which times full 8K frames on desktops).
//
// Runs one model on a zero input of its (or the given) shape and prints one JSON line:
// median/min run ms and peak RSS (VmHWM). Execution providers: cpu, xnnpack, nnapi,
// nnapi-fp16, webgpu.
//
// Build (NDK r28+, ORT Android AAR unpacked into $ORT: headers/ + jni/arm64-v8a/):
//   $NDK/toolchains/llvm/prebuilt/windows-x86_64/bin/aarch64-linux-android29-clang++ \
//     -O2 -std=c++17 -I$ORT/headers ort_bench.cpp -L$ORT/jni/arm64-v8a -lonnxruntime -o ort_bench
// Run:
//   adb push ort_bench libonnxruntime.so model.onnx /data/local/tmp/ortb/
//   adb shell "cd /data/local/tmp/ortb && LD_LIBRARY_PATH=. ./ort_bench model.onnx xnnpack 4 20 [H W]"

#include <onnxruntime_cxx_api.h>
#include <nnapi_provider_factory.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

static long vm_hwm_kb() {
  std::ifstream f("/proc/self/status");
  std::string line;
  while (std::getline(f, line))
    if (line.rfind("VmHWM:", 0) == 0) return std::atol(line.c_str() + 6);
  return -1;
}

int main(int argc, char** argv) {
  if (argc < 5) {
    std::fprintf(stderr, "usage: ort_bench model.onnx cpu|xnnpack|nnapi|nnapi-fp16|webgpu threads iters [H W]\n");
    return 2;
  }
  const std::string model = argv[1], ep = argv[2];
  const int threads = std::atoi(argv[3]), iters = std::atoi(argv[4]);
  const int64_t dynH = argc > 6 ? std::atoll(argv[5]) : 0, dynW = argc > 6 ? std::atoll(argv[6]) : 0;

  Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "ort_bench");
  Ort::SessionOptions so;
  so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
  if (ep == "xnnpack") {
    // XNNPACK owns its thread pool; keep ORT's own pool at 1 so they don't compete.
    so.SetIntraOpNumThreads(1);
    so.AddConfigEntry("session.intra_op.allow_spinning", "0");
    so.AppendExecutionProvider("XNNPACK", {{"intra_op_num_threads", std::to_string(threads)}});
  } else {
    so.SetIntraOpNumThreads(threads);
    if (ep == "nnapi" || ep == "nnapi-fp16") {
      uint32_t flags = ep == "nnapi-fp16" ? NNAPI_FLAG_USE_FP16 : 0;
      Ort::ThrowOnError(OrtSessionOptionsAppendExecutionProvider_Nnapi(so, flags));
    } else if (ep == "webgpu") {
      so.AppendExecutionProvider("WebGPU", {});
    } else if (ep != "cpu") {
      std::fprintf(stderr, "unknown ep %s\n", ep.c_str());
      return 2;
    }
  }

  auto t0 = std::chrono::steady_clock::now();
  Ort::Session sess(env, model.c_str(), so);
  double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  Ort::AllocatorWithDefaultOptions alloc;
  auto in_name = sess.GetInputNameAllocated(0, alloc);
  std::vector<int64_t> shape = sess.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
  if (shape[0] < 1) shape[0] = 1;
  if (shape.size() == 4 && shape[2] < 1) shape[2] = dynH;
  if (shape.size() == 4 && shape[3] < 1) shape[3] = dynW;
  size_t n = 1;
  for (auto d : shape) n *= static_cast<size_t>(d);
  std::vector<float> x(n, 0.0f);
  auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  Ort::Value in = Ort::Value::CreateTensor<float>(mem, x.data(), n, shape.data(), shape.size());

  std::vector<std::string> out_names_s;
  for (size_t i = 0; i < sess.GetOutputCount(); ++i)
    out_names_s.emplace_back(sess.GetOutputNameAllocated(i, alloc).get());
  std::vector<const char*> out_names;
  for (auto& s : out_names_s) out_names.push_back(s.c_str());
  const char* in_names[] = {in_name.get()};

  for (int i = 0; i < 3; ++i)
    sess.Run(Ort::RunOptions{nullptr}, in_names, &in, 1, out_names.data(), out_names.size());
  std::vector<double> ms;
  for (int i = 0; i < iters; ++i) {
    auto t = std::chrono::steady_clock::now();
    sess.Run(Ort::RunOptions{nullptr}, in_names, &in, 1, out_names.data(), out_names.size());
    ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count());
  }
  std::sort(ms.begin(), ms.end());
  std::printf(
      "{\"model\": \"%s\", \"ep\": \"%s\", \"threads\": %d, \"input\": [%lld, %lld, %lld, %lld], "
      "\"tile_ms_median\": %.2f, \"tile_ms_min\": %.2f, \"session_load_s\": %.2f, \"peak_mb\": %ld}\n",
      model.c_str(), ep.c_str(), threads, (long long)shape[0], (long long)shape[1],
      (long long)(shape.size() > 2 ? shape[2] : 0), (long long)(shape.size() > 3 ? shape[3] : 0),
      ms[ms.size() / 2], ms[0], load_s, vm_hwm_kb() / 1024);
  return 0;
}
