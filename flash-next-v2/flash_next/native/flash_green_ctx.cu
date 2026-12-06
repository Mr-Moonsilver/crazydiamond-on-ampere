// Flash-Next v2 multi-arch CUDA green-context helper.
// Preserves the proven ABI-1 contract from flash_s5_green.cu while adding
// s5_device_info() for arch-aware SM discovery (sm_86, sm_89, sm_90, sm_100+).
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <algorithm>
#include <vector>

#define FLASH_GREEN_CTX_ABI 1

struct Pair {
  CUgreenCtx d{}, p{};
  CUstream ds{}, ps{};
  int dc{}, pc{};
  std::vector<CUstream> aux;   // decode-green auxiliary streams
  std::vector<CUstream> paux;  // prefill-green auxiliary streams
};

extern "C" int s5_abi(void) { return FLASH_GREEN_CTX_ABI; }

extern "C" int s5_device_info(int dev, int *total_sms, int *cc_major, int *cc_minor) {
  if (!total_sms || !cc_major || !cc_minor) return CUDA_ERROR_INVALID_VALUE;
  CUdevResource whole{};
  CUresult r = cuDeviceGetDevResource(dev, &whole, CU_DEV_RESOURCE_TYPE_SM);
  if (r) return r;
  int maj = 0, min = 0;
  if ((r = cuDeviceGetAttribute(&maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev))) return r;
  if ((r = cuDeviceGetAttribute(&min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev))) return r;
  *total_sms = static_cast<int>(whole.sm.smCount);
  *cc_major = maj;
  *cc_minor = min;
  return CUDA_SUCCESS;
}

// Split device SMs: at least `requested` for decode (driver rounds up to arch
// granularity: 2 on sm_86/89, 8 on sm_90+), remainder for prefill.
extern "C" int s5_create(int dev, unsigned requested, void **handle,
                          uint64_t *ds, uint64_t *ps, int *dc, int *pc,
                          uint64_t *dctx, uint64_t *pctx) {
  CUdevResource whole{}, group{}, rest{};
  unsigned n = 1;
  CUresult r;
  if ((r = cuDeviceGetDevResource(dev, &whole, CU_DEV_RESOURCE_TYPE_SM))) return r;
  if ((r = cuDevSmResourceSplitByCount(&group, &n, &whole, &rest, 0, requested))) return r;
  if (n != 1 || group.sm.smCount < requested || !rest.sm.smCount ||
      group.sm.smCount + rest.sm.smCount != whole.sm.smCount) return CUDA_ERROR_INVALID_VALUE;
  Pair *p = new Pair;
  CUdevResourceDesc dd{}, pd{};
  if ((r = cuDevResourceGenerateDesc(&dd, &group, 1))) { delete p; return r; }
  if ((r = cuDevResourceGenerateDesc(&pd, &rest, 1))) { delete p; return r; }
  if ((r = cuGreenCtxCreate(&p->d, dd, dev, CU_GREEN_CTX_DEFAULT_STREAM))) { delete p; return r; }
  if ((r = cuGreenCtxCreate(&p->p, pd, dev, CU_GREEN_CTX_DEFAULT_STREAM))) {
    cuGreenCtxDestroy(p->d); delete p; return r;
  }
  if ((r = cuGreenCtxStreamCreate(&p->ds, p->d, CU_STREAM_NON_BLOCKING, 0)) ||
      (r = cuGreenCtxStreamCreate(&p->ps, p->p, CU_STREAM_NON_BLOCKING, 0))) {
    if (p->ds) cuStreamDestroy(p->ds);
    cuGreenCtxDestroy(p->p); cuGreenCtxDestroy(p->d); delete p; return r;
  }
  *dc = static_cast<int>(group.sm.smCount);
  *pc = static_cast<int>(rest.sm.smCount);
  *ds = reinterpret_cast<uint64_t>(p->ds);
  *ps = reinterpret_cast<uint64_t>(p->ps);
  *dctx = reinterpret_cast<uint64_t>(p->d);
  *pctx = reinterpret_cast<uint64_t>(p->p);
  *handle = p;
  return CUDA_SUCCESS;
}

extern "C" int s5_decode_aux_create(void *handle, uint64_t *out) {
  if (!handle || !out) return CUDA_ERROR_INVALID_VALUE;
  Pair *p = static_cast<Pair*>(handle);
  if (p->aux.size() >= 8) return CUDA_ERROR_OUT_OF_MEMORY;
  CUstream stream{};
  CUresult r = cuGreenCtxStreamCreate(&stream, p->d, CU_STREAM_NON_BLOCKING, 0);
  if (r) return r;
  try { p->aux.push_back(stream); }
  catch (...) { cuStreamDestroy(stream); return CUDA_ERROR_OUT_OF_MEMORY; }
  *out = reinterpret_cast<uint64_t>(stream);
  return CUDA_SUCCESS;
}

extern "C" int s5_decode_stream_check(void *handle, uint64_t token) {
  if (!handle || !token) return CUDA_ERROR_INVALID_VALUE;
  Pair *p = static_cast<Pair*>(handle);
  CUcontext primary{};
  CUgreenCtx green{};
  CUresult r = cuStreamGetCtx_v2(reinterpret_cast<CUstream>(token), &primary, &green);
  if (r) return r;
  return primary && green == p->d ? CUDA_SUCCESS : CUDA_ERROR_INVALID_CONTEXT;
}

extern "C" int s5_decode_aux_destroy(void *handle, uint64_t token) {
  if (!handle || !token) return CUDA_ERROR_INVALID_VALUE;
  Pair *p = static_cast<Pair*>(handle);
  CUstream stream = reinterpret_cast<CUstream>(token);
  auto it = std::find(p->aux.begin(), p->aux.end(), stream);
  if (it == p->aux.end()) return CUDA_ERROR_INVALID_VALUE;
  CUresult r = cuStreamSynchronize(stream); if (r) return r;
  r = cuStreamDestroy(stream); if (r) return r;
  p->aux.erase(it);
  return CUDA_SUCCESS;
}

extern "C" int s5_prefill_aux_create(void *handle, uint64_t *out) {
  if (!handle || !out) return CUDA_ERROR_INVALID_VALUE;
  Pair *p = static_cast<Pair*>(handle);
  if (p->paux.size() >= 8) return CUDA_ERROR_OUT_OF_MEMORY;
  CUstream stream{};
  CUresult r = cuGreenCtxStreamCreate(&stream, p->p, CU_STREAM_NON_BLOCKING, 0);
  if (r) return r;
  try { p->paux.push_back(stream); }
  catch (...) { cuStreamDestroy(stream); return CUDA_ERROR_OUT_OF_MEMORY; }
  *out = reinterpret_cast<uint64_t>(stream);
  return CUDA_SUCCESS;
}

extern "C" int s5_prefill_stream_check(void *handle, uint64_t token) {
  if (!handle || !token) return CUDA_ERROR_INVALID_VALUE;
  Pair *p = static_cast<Pair*>(handle);
  CUcontext primary{};
  CUgreenCtx green{};
  CUresult r = cuStreamGetCtx_v2(reinterpret_cast<CUstream>(token), &primary, &green);
  if (r) return r;
  return primary && green == p->p ? CUDA_SUCCESS : CUDA_ERROR_INVALID_CONTEXT;
}

extern "C" int s5_prefill_aux_destroy(void *handle, uint64_t token) {
  if (!handle || !token) return CUDA_ERROR_INVALID_VALUE;
  Pair *p = static_cast<Pair*>(handle);
  CUstream stream = reinterpret_cast<CUstream>(token);
  auto it = std::find(p->paux.begin(), p->paux.end(), stream);
  if (it == p->paux.end()) return CUDA_ERROR_INVALID_VALUE;
  CUresult r = cuStreamSynchronize(stream); if (r) return r;
  r = cuStreamDestroy(stream); if (r) return r;
  p->paux.erase(it);
  return CUDA_SUCCESS;
}

extern "C" int s5_close(void *handle) {
  Pair *p = static_cast<Pair*>(handle);
  if (!p || !p->aux.empty() || !p->paux.empty()) return CUDA_ERROR_INVALID_VALUE;
  CUresult r = cuStreamSynchronize(p->ds); if (r) return r;
  r = cuStreamSynchronize(p->ps); if (r) return r;
  r = cuStreamDestroy(p->ds); if (r) return r;
  r = cuStreamDestroy(p->ps); if (r) return r;
  r = cuGreenCtxDestroy(p->d); if (r) return r;
  r = cuGreenCtxDestroy(p->p); if (r) return r;
  delete p;
  return CUDA_SUCCESS;
}

__global__ void sm_probe(int *out, unsigned long long cycles) {
  unsigned sm;
  asm("mov.u32 %0, %%smid;" : "=r"(sm));
  unsigned long long begin = clock64();
  while (clock64() - begin < cycles) asm volatile("");
  out[blockIdx.x] = static_cast<int>(sm);
}

extern "C" int s5_probe(uint64_t ptr, int blocks, uint64_t stream, uint64_t cycles) {
  sm_probe<<<blocks, 1, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      reinterpret_cast<int*>(ptr), cycles);
  return static_cast<int>(cudaPeekAtLastError());
}

extern "C" int s5_pci_bus_id(int dev, char *out, int len) {
  return static_cast<int>(cuDeviceGetPCIBusId(out, len, dev));
}

extern "C" int s5_runtime(int *runtime, int *driver, int *device) {
  cudaError_t r = cudaRuntimeGetVersion(runtime); if (r) return r;
  r = cudaDriverGetVersion(driver); if (r) return r;
  return static_cast<int>(cudaGetDevice(device));
}
