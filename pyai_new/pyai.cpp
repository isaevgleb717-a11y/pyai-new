// pyai.cpp - движок pyai-new 0.6.0: CPU, GPU через CUDA или OpenCL. C-интерфейс используется из engine.py.
//
// Сборка (CUDA и OpenCL не линкуются при сборке: драйверы и NVRTC загружаются во время работы):
//   MinGW:  g++ -std=c++17 -O2 -shared -static -static-libgcc -static-libstdc++ -o pyai_new/pyai.dll pyai_new/pyai.cpp
//   MSVC:   cl /std:c++17 /O2 /EHsc /MT /LD pyai_new\pyai.cpp /Fe:pyai_new\pyai.dll
//   Linux:  g++ -std=c++17 -O2 -shared -fPIC -o pyai_new/libpyai.so pyai_new/pyai.cpp -ldl
//
// Поддержка GPU ограничена набором 0.4: MSE, SGD без L2, без dropout, без softmax/leaky_relu/gelu, батч 1.
// Остальное работает на CPU.

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <map>
#include <iomanip>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#define PYAI_API extern "C" __declspec(dllexport)
#define EXT_CALL __stdcall
#else
#include <dlfcn.h>
#define PYAI_API extern "C" __attribute__((visibility("default")))
#define EXT_CALL
#endif

using std::string;
using std::vector;

static const char MAGIC_V1[8] = {'p', 'y', 'a', 'i', '-', 'n', 'e', 'w'};
static const char MAGIC_V2[8] = {'p', 'y', 'a', 'i', '-', 'v', '2', '\0'};
static const size_t OUT_BUF_SIZE = 512;

// Версия интерфейса между pyai.cpp и engine.py (EXPECTED_ABI). Увеличивать при изменении сигнатур или формата.
static const int PYAI_ABI_VERSION = 9;

// Все экспортируемые функции работают с общим состоянием. recursive_mutex: вызовы вложены.
static std::recursive_mutex g_mu;
#define PYAI_LOCK std::lock_guard<std::recursive_mutex> pyai_guard(g_mu)

static string g_last_error;
static void set_error(const string& s) { g_last_error = s; }

enum ActCode { ACT_LINEAR = 0, ACT_RELU = 1, ACT_SIGMOID = 2, ACT_TANH = 3, ACT_SOFTMAX = 4, ACT_LEAKY = 5, ACT_GELU = 6 };
enum LossCode { LOSS_MSE = 0, LOSS_CE = 1 };
enum OptCode { OPT_SGD = 0, OPT_MOMENTUM = 1, OPT_ADAM = 2, OPT_NESTEROV = 3, OPT_ADAMW = 4, OPT_AMSGRAD = 5 };
enum Backend { BK_NONE = 0, BK_OPENCL = 1, BK_CUDA = 2 };

static const float LEAKY_ALPHA = 0.01f;
static const float PROB_EPS = 1e-12f;

typedef void* DynLib;

static void* sym_of(DynLib h, const char* name) {
#ifdef _WIN32
    return reinterpret_cast<void*>(GetProcAddress(reinterpret_cast<HMODULE>(h), name));
#else
    return dlsym(h, name);
#endif
}

#define LOAD_FN(api, h, fn, failret)                                              \
    do {                                                                          \
        api.fn = reinterpret_cast<decltype(api.fn)>(sym_of(h, #fn));              \
        if (!api.fn) { set_error("в библиотеке нет функции " #fn); return failret; } \
    } while (0)

// ==========================================
// OpenCL без заголовков
// ==========================================
typedef int32_t cl_int;
typedef uint32_t cl_uint;
typedef uint32_t cl_bool;
typedef uint64_t cl_bitfield;
typedef cl_bitfield cl_device_type;
typedef cl_bitfield cl_mem_flags;
typedef cl_bitfield cl_command_queue_properties;
typedef intptr_t cl_context_properties;
typedef void* cl_platform_id;
typedef void* cl_device_id;
typedef void* cl_context;
typedef void* cl_command_queue;
typedef void* cl_mem;
typedef void* cl_program;
typedef void* cl_kernel;
typedef void* cl_event;

static const cl_int CL_SUCCESS = 0;
static const cl_bool CL_TRUE_FLAG = 1;
static const cl_device_type CL_DEVICE_TYPE_GPU_FLAG = 1ULL << 2;
static const cl_mem_flags CL_MEM_READ_WRITE_FLAG = 1ULL << 0;
static const cl_uint CL_DEVICE_NAME_PARAM = 0x102B;
static const cl_uint CL_PROGRAM_BUILD_LOG_PARAM = 0x1183;

struct CLApi {
    cl_int (EXT_CALL *clGetPlatformIDs)(cl_uint, cl_platform_id*, cl_uint*);
    cl_int (EXT_CALL *clGetDeviceIDs)(cl_platform_id, cl_device_type, cl_uint, cl_device_id*, cl_uint*);
    cl_int (EXT_CALL *clGetDeviceInfo)(cl_device_id, cl_uint, size_t, void*, size_t*);
    cl_context (EXT_CALL *clCreateContext)(const cl_context_properties*, cl_uint, const cl_device_id*, void*, void*, cl_int*);
    cl_command_queue (EXT_CALL *clCreateCommandQueue)(cl_context, cl_device_id, cl_command_queue_properties, cl_int*);
    cl_mem (EXT_CALL *clCreateBuffer)(cl_context, cl_mem_flags, size_t, void*, cl_int*);
    cl_program (EXT_CALL *clCreateProgramWithSource)(cl_context, cl_uint, const char**, const size_t*, cl_int*);
    cl_int (EXT_CALL *clBuildProgram)(cl_program, cl_uint, const cl_device_id*, const char*, void*, void*);
    cl_int (EXT_CALL *clGetProgramBuildInfo)(cl_program, cl_device_id, cl_uint, size_t, void*, size_t*);
    cl_kernel (EXT_CALL *clCreateKernel)(cl_program, const char*, cl_int*);
    cl_int (EXT_CALL *clSetKernelArg)(cl_kernel, cl_uint, size_t, const void*);
    cl_int (EXT_CALL *clEnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const size_t*, const size_t*,
                                              const size_t*, cl_uint, const cl_event*, cl_event*);
    cl_int (EXT_CALL *clEnqueueReadBuffer)(cl_command_queue, cl_mem, cl_bool, size_t, size_t, void*, cl_uint,
                                           const cl_event*, cl_event*);
    cl_int (EXT_CALL *clEnqueueWriteBuffer)(cl_command_queue, cl_mem, cl_bool, size_t, size_t, const void*, cl_uint,
                                            const cl_event*, cl_event*);
    cl_int (EXT_CALL *clFinish)(cl_command_queue);
    cl_int (EXT_CALL *clReleaseMemObject)(cl_mem);
};

static DynLib open_opencl() {
#ifdef _WIN32
    return reinterpret_cast<DynLib>(LoadLibraryA("OpenCL.dll"));
#else
    void* h = dlopen("libOpenCL.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!h) h = dlopen("libOpenCL.so", RTLD_NOW | RTLD_LOCAL);
    return h;
#endif
}

static bool load_cl_api(CLApi& api) {
    DynLib h = open_opencl();
    if (!h) { set_error("библиотека OpenCL не найдена (нужен драйвер видеокарты)"); return false; }
    LOAD_FN(api, h, clGetPlatformIDs, false);
    LOAD_FN(api, h, clGetDeviceIDs, false);
    LOAD_FN(api, h, clGetDeviceInfo, false);
    LOAD_FN(api, h, clCreateContext, false);
    LOAD_FN(api, h, clCreateCommandQueue, false);
    LOAD_FN(api, h, clCreateBuffer, false);
    LOAD_FN(api, h, clCreateProgramWithSource, false);
    LOAD_FN(api, h, clBuildProgram, false);
    LOAD_FN(api, h, clGetProgramBuildInfo, false);
    LOAD_FN(api, h, clCreateKernel, false);
    LOAD_FN(api, h, clSetKernelArg, false);
    LOAD_FN(api, h, clEnqueueNDRangeKernel, false);
    LOAD_FN(api, h, clEnqueueReadBuffer, false);
    LOAD_FN(api, h, clEnqueueWriteBuffer, false);
    LOAD_FN(api, h, clFinish, false);
    LOAD_FN(api, h, clReleaseMemObject, false);
    return true;
}

// ==========================================
// CUDA без заголовков: драйвер nvcuda.dll (libcuda.so.1) и NVRTC из CUDA Toolkit
// ==========================================
typedef int CUresult;
typedef int CUdevice;
typedef void* CUcontext;
typedef void* CUmodule;
typedef void* CUfunction;
typedef unsigned long long CUdeviceptr;
static const int CU_DEVICE_ATTRIBUTE_CC_MAJOR = 75;
static const int CU_DEVICE_ATTRIBUTE_CC_MINOR = 76;

struct CudaApi {
    CUresult (EXT_CALL *cuInit)(unsigned int);
    CUresult (EXT_CALL *cuDeviceGetCount)(int*);
    CUresult (EXT_CALL *cuDeviceGet)(CUdevice*, int);
    CUresult (EXT_CALL *cuDeviceGetName)(char*, int, CUdevice);
    CUresult (EXT_CALL *cuDeviceGetAttribute)(int*, int, CUdevice);
    CUresult (EXT_CALL *cuCtxCreate_v2)(CUcontext*, unsigned int, CUdevice);
    CUresult (EXT_CALL *cuModuleLoadData)(CUmodule*, const void*);
    CUresult (EXT_CALL *cuModuleGetFunction)(CUfunction*, CUmodule, const char*);
    CUresult (EXT_CALL *cuMemAlloc_v2)(CUdeviceptr*, size_t);
    CUresult (EXT_CALL *cuMemFree_v2)(CUdeviceptr);
    CUresult (EXT_CALL *cuMemcpyHtoD_v2)(CUdeviceptr, const void*, size_t);
    CUresult (EXT_CALL *cuMemcpyDtoH_v2)(void*, CUdeviceptr, size_t);
    CUresult (EXT_CALL *cuLaunchKernel)(CUfunction, unsigned int, unsigned int, unsigned int, unsigned int,
                                        unsigned int, unsigned int, unsigned int, void*, void**, void**);
    CUresult (EXT_CALL *cuCtxSynchronize)(void);
};

struct NvrtcApi {
    int (EXT_CALL *nvrtcCreateProgram)(void**, const char*, const char*, int, const char**, const char**);
    int (EXT_CALL *nvrtcCompileProgram)(void*, int, const char**);
    int (EXT_CALL *nvrtcGetProgramLogSize)(void*, size_t*);
    int (EXT_CALL *nvrtcGetProgramLog)(void*, char*);
    int (EXT_CALL *nvrtcGetPTXSize)(void*, size_t*);
    int (EXT_CALL *nvrtcGetPTX)(void*, char*);
    int (EXT_CALL *nvrtcDestroyProgram)(void**);
};

static DynLib open_cuda_driver() {
#ifdef _WIN32
    return reinterpret_cast<DynLib>(LoadLibraryA("nvcuda.dll"));
#else
    return dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
#endif
}

// NVRTC ищем в CUDA_PATH\bin (любая версия nvrtc64_*.dll), затем в PATH
static DynLib open_nvrtc() {
#ifdef _WIN32
    const char* cp = std::getenv("CUDA_PATH");
    if (cp && *cp) {
        string dir = string(cp) + "\\bin\\";
        WIN32_FIND_DATAA fd;
        HANDLE hf = FindFirstFileA((dir + "nvrtc64_*.dll").c_str(), &fd);
        if (hf != INVALID_HANDLE_VALUE) {
            string full = dir + fd.cFileName;
            FindClose(hf);
            HMODULE m = LoadLibraryA(full.c_str());
            if (m) return reinterpret_cast<DynLib>(m);
        }
    }
    for (const char* name : {"nvrtc64_120_0.dll", "nvrtc64_118_0.dll", "nvrtc64_112_0.dll", "nvrtc64_110_0.dll"}) {
        HMODULE m = LoadLibraryA(name);
        if (m) return reinterpret_cast<DynLib>(m);
    }
    return nullptr;
#else
    void* h = dlopen("libnvrtc.so", RTLD_NOW | RTLD_LOCAL);
    if (!h) h = dlopen("libnvrtc.so.11.0", RTLD_NOW | RTLD_LOCAL);
    return h;
#endif
}

// Ядра OpenCL C: один work-item = один нейрон (или один вес). Набор 0.4.
static const char* KERNEL_CL_SRC = R"CLC(
inline float act_fn(float x, int t) {
    if (t == 1) return x > 0.0f ? x : 0.0f;
    if (t == 2) return 1.0f / (1.0f + exp(-x));
    if (t == 3) return tanh(x);
    return x;
}
inline float act_deriv(float a, int t) {
    if (t == 1) return a > 0.0f ? 1.0f : 0.0f;
    if (t == 2) return a * (1.0f - a);
    if (t == 3) return 1.0f - a * a;
    return 1.0f;
}
__kernel void dense_forward(__global const float* in_a, __global float* out_a,
                            __global const float* W, __global const float* B,
                            int in_n, int out_n, int act) {
    int j = get_global_id(0);
    if (j >= out_n) return;
    float s = B[j];
    for (int k = 0; k < in_n; k++) s += in_a[k] * W[k * out_n + j];
    out_a[j] = act_fn(s, act);
}
__kernel void output_delta(__global const float* a, __global const float* target,
                           __global float* d, int n, int act) {
    int j = get_global_id(0);
    if (j >= n) return;
    d[j] = (a[j] - target[j]) * act_deriv(a[j], act);
}
__kernel void hidden_delta(__global const float* d_next, __global const float* W_next,
                           __global const float* a_cur, __global float* d_cur,
                           int n_cur, int n_next, int act) {
    int j = get_global_id(0);
    if (j >= n_cur) return;
    float e = 0.0f;
    for (int k = 0; k < n_next; k++) e += d_next[k] * W_next[j * n_next + k];
    d_cur[j] = e * act_deriv(a_cur[j], act);
}
__kernel void update_layer(__global const float* a_in, __global const float* d_out,
                           __global float* W, __global float* B,
                           int in_n, int out_n, float lr) {
    int j = get_global_id(0);
    int k = get_global_id(1);
    if (j >= out_n || k >= in_n) return;
    W[k * out_n + j] -= lr * d_out[j] * a_in[k];
    if (k == 0) B[j] -= lr * d_out[j];
}
)CLC";

// Те же ядра для CUDA (NVRTC). Индексы: 1D - blockIdx.x * blockDim.x + threadIdx.x; update_layer - 2D.
static const char* KERNEL_CUDA_SRC = R"CUDA(
__device__ float act_fn(float x, int t) {
    if (t == 1) return x > 0.0f ? x : 0.0f;
    if (t == 2) return 1.0f / (1.0f + expf(-x));
    if (t == 3) return tanhf(x);
    return x;
}
__device__ float act_deriv(float a, int t) {
    if (t == 1) return a > 0.0f ? 1.0f : 0.0f;
    if (t == 2) return a * (1.0f - a);
    if (t == 3) return 1.0f - a * a;
    return 1.0f;
}
extern "C" __global__ void dense_forward(const float* in_a, float* out_a, const float* W, const float* B,
                                         int in_n, int out_n, int act) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= out_n) return;
    float s = B[j];
    for (int k = 0; k < in_n; k++) s += in_a[k] * W[k * out_n + j];
    out_a[j] = act_fn(s, act);
}
extern "C" __global__ void output_delta(const float* a, const float* target, float* d, int n, int act) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    d[j] = (a[j] - target[j]) * act_deriv(a[j], act);
}
extern "C" __global__ void hidden_delta(const float* d_next, const float* W_next, const float* a_cur, float* d_cur,
                                        int n_cur, int n_next, int act) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n_cur) return;
    float e = 0.0f;
    for (int k = 0; k < n_next; k++) e += d_next[k] * W_next[j * n_next + k];
    d_cur[j] = e * act_deriv(a_cur[j], act);
}
extern "C" __global__ void update_layer(const float* a_in, const float* d_out, float* W, float* B,
                                        int in_n, int out_n, float lr) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int k = blockIdx.y * blockDim.y + threadIdx.y;
    if (j >= out_n || k >= in_n) return;
    W[k * out_n + j] -= lr * d_out[j] * a_in[k];
    if (k == 0) B[j] -= lr * d_out[j];
}
)CUDA";

// ==========================================
// Состояние бэкендов (инициализация один раз, ошибка сохраняется для диагностики)
// ==========================================
struct OclState {
    bool tried = false, ok = false;
    CLApi api{};
    cl_device_id device = nullptr;
    cl_context ctx = nullptr;
    cl_command_queue queue = nullptr;
    cl_program program = nullptr;
    cl_kernel k[4] = {nullptr, nullptr, nullptr, nullptr};
    string name, error;
};
static OclState g_ocl;

struct CudaState {
    bool tried = false, ok = false;
    CudaApi api{};
    NvrtcApi nv{};
    CUcontext ctx = nullptr;
    CUmodule mod = nullptr;
    CUfunction fn[4] = {nullptr, nullptr, nullptr, nullptr};
    string name, error;
    int cc_major = 0, cc_minor = 0;
};
static CudaState g_cuda;

static bool ocl_fail(const char* what, cl_int err) {
    g_ocl.error = string(what) + ": код OpenCL " + std::to_string(err);
    set_error(g_ocl.error);
    return false;
}

static bool ocl_init() {
    OclState& G = g_ocl;
    if (G.tried) return G.ok;
    G.tried = true;
    if (!load_cl_api(G.api)) { G.error = g_last_error; return false; }
    CLApi& A = G.api;

    cl_uint nplat = 0;
    if (A.clGetPlatformIDs(0, nullptr, &nplat) != CL_SUCCESS || nplat == 0) {
        G.error = "OpenCL-платформы не найдены (нет драйвера видеокарты)";
        set_error(G.error);
        return false;
    }
    vector<cl_platform_id> plats(nplat);
    A.clGetPlatformIDs(nplat, plats.data(), nullptr);
    for (cl_platform_id p : plats) {
        cl_uint nd = 0;
        if (A.clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU_FLAG, 0, nullptr, &nd) != CL_SUCCESS || nd == 0) continue;
        vector<cl_device_id> devs(nd);
        A.clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU_FLAG, nd, devs.data(), nullptr);
        G.device = devs[0];
        break;
    }
    if (!G.device) { G.error = "GPU не найден среди OpenCL-устройств"; set_error(G.error); return false; }

    char name[256] = {0};
    size_t name_len = 0;
    A.clGetDeviceInfo(G.device, CL_DEVICE_NAME_PARAM, sizeof(name) - 1, name, &name_len);
    G.name = name;

    cl_int err = CL_SUCCESS;
    G.ctx = A.clCreateContext(nullptr, 1, &G.device, nullptr, nullptr, &err);
    if (err != CL_SUCCESS) return ocl_fail("clCreateContext", err);
    G.queue = A.clCreateCommandQueue(G.ctx, G.device, 0, &err);
    if (err != CL_SUCCESS) return ocl_fail("clCreateCommandQueue", err);

    const char* src = KERNEL_CL_SRC;
    size_t src_len = std::strlen(src);
    G.program = A.clCreateProgramWithSource(G.ctx, 1, &src, &src_len, &err);
    if (err != CL_SUCCESS) return ocl_fail("clCreateProgramWithSource", err);
    err = A.clBuildProgram(G.program, 1, &G.device, "", nullptr, nullptr);
    if (err != CL_SUCCESS) {
        char log[8192] = {0};
        size_t log_len = 0;
        A.clGetProgramBuildInfo(G.program, G.device, CL_PROGRAM_BUILD_LOG_PARAM, sizeof(log) - 1, log, &log_len);
        G.error = string("ошибка компиляции ядер OpenCL: ") + log;
        set_error(G.error);
        return false;
    }
    const char* names[4] = {"dense_forward", "output_delta", "hidden_delta", "update_layer"};
    for (int i = 0; i < 4; i++) {
        G.k[i] = A.clCreateKernel(G.program, names[i], &err);
        if (err != CL_SUCCESS) return ocl_fail("clCreateKernel", err);
    }
    G.ok = true;
    return true;
}

static bool cu_fail(const char* what, CUresult r) {
    g_cuda.error = string(what) + ": код CUDA " + std::to_string(r);
    set_error(g_cuda.error);
    return false;
}

static bool cuda_init() {
    CudaState& C = g_cuda;
    if (C.tried) return C.ok;
    C.tried = true;

    DynLib h = open_cuda_driver();
    if (!h) { C.error = "драйвер CUDA не найден (нужна видеокарта NVIDIA и драйвер)"; set_error(C.error); return false; }
    CudaApi& A = C.api;
    LOAD_FN(A, h, cuInit, false);
    LOAD_FN(A, h, cuDeviceGetCount, false);
    LOAD_FN(A, h, cuDeviceGet, false);
    LOAD_FN(A, h, cuDeviceGetName, false);
    LOAD_FN(A, h, cuDeviceGetAttribute, false);
    LOAD_FN(A, h, cuCtxCreate_v2, false);
    LOAD_FN(A, h, cuModuleLoadData, false);
    LOAD_FN(A, h, cuModuleGetFunction, false);
    LOAD_FN(A, h, cuMemAlloc_v2, false);
    LOAD_FN(A, h, cuMemFree_v2, false);
    LOAD_FN(A, h, cuMemcpyHtoD_v2, false);
    LOAD_FN(A, h, cuMemcpyDtoH_v2, false);
    LOAD_FN(A, h, cuLaunchKernel, false);
    LOAD_FN(A, h, cuCtxSynchronize, false);

    CUresult r = A.cuInit(0);
    if (r != 0) return cu_fail("cuInit", r);
    int n = 0;
    if (A.cuDeviceGetCount(&n) != 0 || n == 0) { C.error = "CUDA-устройств не найдено"; set_error(C.error); return false; }
    CUdevice dev = 0;
    A.cuDeviceGet(&dev, 0);
    char name[256] = {0};
    A.cuDeviceGetName(name, sizeof(name) - 1, dev);
    C.name = name;
    A.cuDeviceGetAttribute(&C.cc_major, CU_DEVICE_ATTRIBUTE_CC_MAJOR, dev);
    A.cuDeviceGetAttribute(&C.cc_minor, CU_DEVICE_ATTRIBUTE_CC_MINOR, dev);
    r = A.cuCtxCreate_v2(&C.ctx, 0, dev);
    if (r != 0) return cu_fail("cuCtxCreate", r);

    // Компиляция ядер в PTX под compute capability этой карты
    DynLib nh = open_nvrtc();
    if (!nh) {
        C.error = "NVRTC не найден: установите CUDA Toolkit (нужна версия, поддерживающая вашу карту, для GT 730 - 11.x)";
        set_error(C.error);
        return false;
    }
    NvrtcApi& NV = C.nv;
    LOAD_FN(NV, nh, nvrtcCreateProgram, false);
    LOAD_FN(NV, nh, nvrtcCompileProgram, false);
    LOAD_FN(NV, nh, nvrtcGetProgramLogSize, false);
    LOAD_FN(NV, nh, nvrtcGetProgramLog, false);
    LOAD_FN(NV, nh, nvrtcGetPTXSize, false);
    LOAD_FN(NV, nh, nvrtcGetPTX, false);
    LOAD_FN(NV, nh, nvrtcDestroyProgram, false);

    void* prog = nullptr;
    if (NV.nvrtcCreateProgram(&prog, KERNEL_CUDA_SRC, "pyai_kernels.cu", 0, nullptr, nullptr) != 0) {
        C.error = "NVRTC: не удалось создать программу ядер";
        set_error(C.error);
        return false;
    }
    string arch = "--gpu-architecture=compute_" + std::to_string(C.cc_major) + std::to_string(C.cc_minor);
    const char* opts[1] = {arch.c_str()};
    int cr = NV.nvrtcCompileProgram(prog, 1, opts);
    size_t logsz = 0;
    NV.nvrtcGetProgramLogSize(prog, &logsz);
    string log(logsz, '\0');
    if (logsz > 0) NV.nvrtcGetProgramLog(prog, &log[0]);
    if (cr != 0) {
        C.error = "компиляция ядер CUDA (" + arch + ") не удалась:\n" + log;
        set_error(C.error);
        NV.nvrtcDestroyProgram(&prog);
        return false;
    }
    size_t ptxsz = 0;
    NV.nvrtcGetPTXSize(prog, &ptxsz);
    vector<char> ptx(ptxsz);
    NV.nvrtcGetPTX(prog, ptx.data());
    NV.nvrtcDestroyProgram(&prog);

    r = A.cuModuleLoadData(&C.mod, ptx.data());
    if (r != 0) {
        C.error = "cuModuleLoadData не принял PTX (версия Toolkit может не поддерживать эту видеокарту: код " +
                  std::to_string(r) + ")";
        set_error(C.error);
        return false;
    }
    const char* names[4] = {"dense_forward", "output_delta", "hidden_delta", "update_layer"};
    for (int i = 0; i < 4; i++) {
        r = A.cuModuleGetFunction(&C.fn[i], C.mod, names[i]);
        if (r != 0) return cu_fail("cuModuleGetFunction", r);
    }
    C.ok = true;
    return true;
}

// ==========================================
// Сети
// ==========================================
struct NetConfig {
    int32_t loss;        // LossCode
    int32_t optimizer;   // OptCode
    float lr;
    float l2;
    float beta1;
    float beta2;
    float eps;
    float momentum;
    uint32_t seed;
};

struct Layer {
    int size;
    int activation;  // ActCode
    float dropout;   // только скрытые слои
};

// Буферы GPU одной сети. Хэндлы: cl_mem (OpenCL) или CUdeviceptr (CUDA), хранятся как void*.
struct GpuNet {
    vector<void*> w, b, a, d;
    void* target = nullptr;
    int gb = BK_NONE;   // бэкенд, на котором лежат буферы
};

struct Network {
    NetConfig cfg{};
    vector<Layer> layers;
    vector<vector<float>> weights;
    vector<vector<float>> biases;
    vector<vector<float>> gW, gB;
    vector<vector<float>> mW, vW, mB, vB;
    vector<vector<float>> vmaxW, vmaxB;     // максимум второго момента (AMSGrad)
    long long step = 0;
    vector<vector<float>> pre;
    vector<vector<float>> act_out;
    vector<vector<float>> a_values;
    vector<vector<float>> masks;
    vector<vector<float>> delta;
    std::mt19937 rng;
    bool on_gpu = false;
    GpuNet gnet;
};

static vector<Network*> networks;

static Network* get_net(int id) {
    if (id < 0 || id >= static_cast<int>(networks.size())) return nullptr;
    return networks[id];
}

// ==========================================
// Математика CPU
// ==========================================
static float gelu_cdf(float z) { return 0.5f * (1.0f + std::erf(z * 0.70710678f)); }
static float gelu_pdf(float z) { return 0.39894228f * std::exp(-0.5f * z * z); }

static float act_scalar(float z, int t) {
    switch (t) {
        case ACT_RELU:    return z > 0.0f ? z : 0.0f;
        case ACT_SIGMOID: return 1.0f / (1.0f + std::exp(-z));
        case ACT_TANH:    return std::tanh(z);
        case ACT_LEAKY:   return z > 0.0f ? z : LEAKY_ALPHA * z;
        case ACT_GELU:    return z * gelu_cdf(z);
        default:          return z;
    }
}

static float act_deriv(float z, float a, int t) {
    switch (t) {
        case ACT_RELU:    return z > 0.0f ? 1.0f : 0.0f;
        case ACT_SIGMOID: return a * (1.0f - a);
        case ACT_TANH:    return 1.0f - a * a;
        case ACT_LEAKY:   return z > 0.0f ? 1.0f : LEAKY_ALPHA;
        case ACT_GELU:    return gelu_cdf(z) + z * gelu_pdf(z);
        default:          return 1.0f;
    }
}

static void softmax_inplace(vector<float>& v) {
    float m = v[0];
    for (float x : v) m = std::max(m, x);
    float s = 0.0f;
    for (float& x : v) { x = std::exp(x - m); s += x; }
    for (float& x : v) x /= s;
}

static float uniform01(std::mt19937& rng) {
    return std::uniform_real_distribution<float>(0.0f, 1.0f)(rng);
}

static size_t param_count(const Network* net) {
    size_t total = 0;
    for (size_t i = 0; i + 1 < net->layers.size(); i++) {
        total += static_cast<size_t>(net->layers[i].size) * net->layers[i + 1].size + net->layers[i + 1].size;
    }
    return total;
}

static void forward_core(Network* net, const float* x, bool training) {
    size_t L = net->layers.size();
    net->pre.resize(L);
    net->act_out.resize(L);
    net->a_values.resize(L);
    net->masks.resize(L);

    net->a_values[0].assign(x, x + net->layers[0].size);
    net->act_out[0] = net->a_values[0];
    net->pre[0] = net->a_values[0];
    net->masks[0].assign(net->layers[0].size, 1.0f);

    for (size_t l = 1; l < L; l++) {
        size_t n_in = net->layers[l - 1].size;
        size_t n = net->layers[l].size;
        const vector<float>& W = net->weights[l - 1];
        const vector<float>& B = net->biases[l - 1];
        const vector<float>& a_in = net->a_values[l - 1];

        vector<float>& z = net->pre[l];
        z.assign(n, 0.0f);
        for (size_t j = 0; j < n; j++) {
            float s = B[j];
            for (size_t k = 0; k < n_in; k++) s += a_in[k] * W[k * n + j];
            z[j] = s;
        }

        int act = net->layers[l].activation;
        vector<float>& ao = net->act_out[l];
        if (act == ACT_SOFTMAX) {
            ao = z;
            softmax_inplace(ao);
        } else {
            ao.resize(n);
            for (size_t j = 0; j < n; j++) ao[j] = act_scalar(z[j], act);
        }

        vector<float>& m = net->masks[l];
        m.assign(n, 1.0f);
        float p = net->layers[l].dropout;
        if (training && p > 0.0f) {
            for (size_t j = 0; j < n; j++) m[j] = (uniform01(net->rng) < p) ? 0.0f : 1.0f / (1.0f - p);
        }

        net->a_values[l].resize(n);
        for (size_t j = 0; j < n; j++) net->a_values[l][j] = ao[j] * m[j];
    }
}

static float loss_from_output(const Network* net, const float* a, const float* t) {
    size_t n = net->layers.back().size;
    int out_act = net->layers.back().activation;
    float s = 0.0f;
    if (net->cfg.loss == LOSS_CE) {
        if (out_act == ACT_SOFTMAX) {
            for (size_t j = 0; j < n; j++) s -= t[j] * std::log(std::max(a[j], PROB_EPS));
        } else {
            for (size_t j = 0; j < n; j++) {
                float p = std::min(std::max(a[j], PROB_EPS), 1.0f - PROB_EPS);
                s -= t[j] * std::log(p) + (1.0f - t[j]) * std::log(1.0f - p);
            }
        }
        return s;
    }
    for (size_t j = 0; j < n; j++) {
        float d = a[j] - t[j];
        s += d * d;
    }
    return s / static_cast<float>(n);
}

static void compute_deltas(Network* net, const float* t) {
    size_t L = net->layers.size();
    net->delta.assign(L, vector<float>());

    size_t n = net->layers[L - 1].size;
    const vector<float>& a = net->act_out[L - 1];
    const vector<float>& z = net->pre[L - 1];
    int out_act = net->layers[L - 1].activation;
    vector<float>& d = net->delta[L - 1];
    d.assign(n, 0.0f);
    if (net->cfg.loss == LOSS_CE) {
        for (size_t j = 0; j < n; j++) d[j] = a[j] - t[j];
    } else if (out_act == ACT_SOFTMAX) {
        float dot = 0.0f;
        for (size_t k = 0; k < n; k++) dot += (a[k] - t[k]) * a[k];
        for (size_t j = 0; j < n; j++) d[j] = a[j] * ((a[j] - t[j]) - dot);
    } else {
        for (size_t j = 0; j < n; j++) d[j] = (a[j] - t[j]) * act_deriv(z[j], a[j], out_act);
    }

    for (size_t l = L - 2; l >= 1; --l) {
        size_t n_cur = net->layers[l].size;
        size_t n_next = net->layers[l + 1].size;
        const vector<float>& W = net->weights[l];
        const vector<float>& dn = net->delta[l + 1];
        vector<float>& dc = net->delta[l];
        dc.assign(n_cur, 0.0f);
        for (size_t j = 0; j < n_cur; j++) {
            float e = 0.0f;
            for (size_t k = 0; k < n_next; k++) e += dn[k] * W[j * n_next + k];
            e *= net->masks[l][j];
            dc[j] = e * act_deriv(net->pre[l][j], net->act_out[l][j], net->layers[l].activation);
        }
    }
}

static void accumulate_gradients(Network* net) {
    size_t L = net->layers.size();
    for (size_t i = 0; i + 1 < L; i++) {
        size_t n_in = net->layers[i].size;
        size_t n_out = net->layers[i + 1].size;
        const vector<float>& a_in = net->a_values[i];
        const vector<float>& d = net->delta[i + 1];
        for (size_t j = 0; j < n_out; j++) {
            net->gB[i][j] += d[j];
            for (size_t k = 0; k < n_in; k++) net->gW[i][k * n_out + j] += d[j] * a_in[k];
        }
    }
}

// Обновление одного параметра. Формулы повторяют torch/optim (sgd.py, adam.py, adamw.py).
// m - буфер momentum (SGD, Nesterov) или первый момент (Adam); v - второй момент; vmax - максимум v (AMSGrad).
// Скорость m хранит -lr * (накопленный градиент), поэтому w += m эквивалентно w -= lr * buf из PyTorch.
static void update_param(float& w, float g, float& m, float& v, float& vmax, const NetConfig& c, float b1t, float b2t) {
    switch (c.optimizer) {
        case OPT_MOMENTUM:
            m = c.momentum * m - c.lr * g;
            w += m;
            break;
        case OPT_NESTEROV:
            m = c.momentum * m - c.lr * g;
            w += c.momentum * m - c.lr * g;
            break;
        case OPT_ADAM:
        case OPT_ADAMW:
            m = c.beta1 * m + (1.0f - c.beta1) * g;
            v = c.beta2 * v + (1.0f - c.beta2) * g * g;
            w -= c.lr * (m / b1t) / (std::sqrt(v / b2t) + c.eps);
            break;
        case OPT_AMSGRAD:
            m = c.beta1 * m + (1.0f - c.beta1) * g;
            v = c.beta2 * v + (1.0f - c.beta2) * g * g;
            vmax = std::max(vmax, v);
            w -= c.lr * (m / b1t) / (std::sqrt(vmax / b2t) + c.eps);
            break;
        default:
            w -= c.lr * g;
            break;
    }
}

static void apply_update(Network* net, float inv_batch) {
    const NetConfig& c = net->cfg;
    net->step++;
    float b1t = 1.0f, b2t = 1.0f;
    if (c.optimizer == OPT_ADAM || c.optimizer == OPT_ADAMW || c.optimizer == OPT_AMSGRAD) {
        b1t = 1.0f - std::pow(c.beta1, static_cast<float>(net->step));
        b2t = 1.0f - std::pow(c.beta2, static_cast<float>(net->step));
    }
    // AdamW: decoupled weight decay до шага Adam, в градиент не добавляется
    const bool decoupled = c.optimizer == OPT_ADAMW;
    // Остальные: weight decay как L2 в градиент, для весов и смещений (как в PyTorch)
    const float l2 = decoupled ? 0.0f : c.l2;
    const float decay = 1.0f - c.lr * c.l2;
    size_t L = net->layers.size();
    for (size_t i = 0; i + 1 < L; i++) {
        vector<float>& W = net->weights[i];
        vector<float>& gw = net->gW[i];
        if (decoupled && c.l2 != 0.0f) for (float& w : W) w *= decay;
        for (size_t idx = 0; idx < W.size(); idx++) {
            float g = gw[idx] * inv_batch + l2 * W[idx];
            update_param(W[idx], g, net->mW[i][idx], net->vW[i][idx], net->vmaxW[i][idx], c, b1t, b2t);
            gw[idx] = 0.0f;
        }
        vector<float>& B = net->biases[i];
        vector<float>& gb = net->gB[i];
        if (decoupled && c.l2 != 0.0f) for (float& b : B) b *= decay;
        for (size_t j = 0; j < B.size(); j++) {
            float g = gb[j] * inv_batch + l2 * B[j];
            update_param(B[j], g, net->mB[i][j], net->vB[i][j], net->vmaxB[i][j], c, b1t, b2t);
            gb[j] = 0.0f;
        }
    }
}

static float cpu_train_batch(Network* net, const float* X, const float* T, int batch, int in_n, int out_n) {
    float total = 0.0f;
    for (int s = 0; s < batch; s++) {
        const float* x = X + static_cast<size_t>(s) * in_n;
        const float* t = T + static_cast<size_t>(s) * out_n;
        forward_core(net, x, true);
        total += loss_from_output(net, net->act_out.back().data(), t);
        compute_deltas(net, t);
        accumulate_gradients(net);
    }
    apply_update(net, 1.0f / static_cast<float>(batch));
    return total / static_cast<float>(batch);
}

static float cpu_eval(Network* net, const float* X, const float* T, int n, int in_n, int out_n) {
    float total = 0.0f;
    for (int s = 0; s < n; s++) {
        forward_core(net, X + static_cast<size_t>(s) * in_n, false);
        total += loss_from_output(net, net->act_out.back().data(), T + static_cast<size_t>(s) * out_n);
    }
    return total / static_cast<float>(n);
}

// ==========================================
// Квантование и файлы
// ==========================================
static void split_ext_path(const string& path, string& stem, string& ext) {
    stem = path;
    ext.clear();
    size_t slash = path.find_last_of("/\\");
    size_t dot = path.find_last_of('.');
    if (dot == string::npos || (slash != string::npos && dot < slash) || dot + 1 >= path.size()) return;
    for (size_t i = dot + 1; i < path.size(); i++) {
        if (!std::isalnum(static_cast<unsigned char>(path[i]))) return;
    }
    stem = path.substr(0, dot);
    ext = path.substr(dot);
}

static float max_abs(const vector<float>& w) {
    float m = 0.0001f;
    for (float v : w) m = std::max(m, std::fabs(v));
    return m;
}

static long clamp_long(long v, long lo, long hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static void write_quant(std::ofstream& f, const vector<float>& w, int q) {
    if (q == 32) {
        f.write(reinterpret_cast<const char*>(w.data()), w.size() * sizeof(float));
        return;
    }
    float levels = (q == 8) ? 127.0f : (q == 4) ? 7.0f : 1.0f;
    float scale = max_abs(w) / levels;
    f.write(reinterpret_cast<const char*>(&scale), sizeof(float));

    if (q == 8) {
        for (float v : w) {
            int8_t qv = static_cast<int8_t>(clamp_long(std::lround(v / scale), -127, 127));
            f.write(reinterpret_cast<const char*>(&qv), 1);
        }
    } else if (q == 4) {
        for (size_t j = 0; j < w.size(); j += 2) {
            int q1 = static_cast<int>(clamp_long(std::lround(w[j] / scale), -7, 7));
            int q2 = 0;
            if (j + 1 < w.size()) q2 = static_cast<int>(clamp_long(std::lround(w[j + 1] / scale), -7, 7));
            uint8_t packed = static_cast<uint8_t>((q1 & 0x0F) | ((q2 & 0x0F) << 4));
            f.write(reinterpret_cast<const char*>(&packed), 1);
        }
    } else {
        for (size_t j = 0; j < w.size(); j += 4) {
            uint8_t packed = 0;
            for (int k = 0; k < 4; k++) {
                size_t idx = j + k;
                int qv = 0;
                if (idx < w.size()) qv = static_cast<int>(clamp_long(std::lround(w[idx] / scale), -1, 1));
                packed |= static_cast<uint8_t>((qv & 0x03) << (2 * k));
            }
            f.write(reinterpret_cast<const char*>(&packed), 1);
        }
    }
}

static bool read_quant(std::ifstream& f, vector<float>& w, int q) {
    if (q == 32) {
        f.read(reinterpret_cast<char*>(w.data()), w.size() * sizeof(float));
        return static_cast<bool>(f);
    }
    float scale = 0.0f;
    f.read(reinterpret_cast<char*>(&scale), sizeof(float));
    if (!f) return false;

    if (q == 8) {
        for (size_t j = 0; j < w.size(); j++) {
            int8_t qv = 0;
            f.read(reinterpret_cast<char*>(&qv), 1);
            w[j] = qv * scale;
        }
    } else if (q == 4) {
        for (size_t j = 0; j < w.size(); j += 2) {
            uint8_t p = 0;
            f.read(reinterpret_cast<char*>(&p), 1);
            int lo = p & 0x0F;
            int hi = (p >> 4) & 0x0F;
            if (lo > 7) lo -= 16;
            if (hi > 7) hi -= 16;
            w[j] = lo * scale;
            if (j + 1 < w.size()) w[j + 1] = hi * scale;
        }
    } else {
        for (size_t j = 0; j < w.size(); j += 4) {
            uint8_t p = 0;
            f.read(reinterpret_cast<char*>(&p), 1);
            for (int k = 0; k < 4; k++) {
                size_t idx = j + k;
                int v = (p >> (2 * k)) & 0x03;
                if (v >= 2) v -= 4;
                if (idx < w.size()) w[idx] = v * scale;
            }
        }
    }
    return static_cast<bool>(f);
}

template <typename T>
static void put(std::ofstream& f, T v) {
    f.write(reinterpret_cast<const char*>(&v), sizeof(T));
}

template <typename T>
static bool get(std::ifstream& f, T& v) {
    f.read(reinterpret_cast<char*>(&v), sizeof(T));
    return static_cast<bool>(f);
}

// ==========================================
// GPU: общий слой для CUDA и OpenCL
// ==========================================
struct GArg {
    int kind;      // 0 - буфер, 1 - int, 2 - float
    void* mem;
    int i;
    float f;
};
static GArg AM(void* m) { GArg a{0, m, 0, 0.0f}; return a; }
static GArg AI(int v) { GArg a{1, nullptr, v, 0.0f}; return a; }
static GArg AF(float v) { GArg a{2, nullptr, 0, v}; return a; }

enum KId { K_FORWARD = 0, K_OUT_DELTA = 1, K_HIDDEN_DELTA = 2, K_UPDATE = 3 };

static bool gpu_compatible(const Network* net) {
    if (net->cfg.loss != LOSS_MSE || net->cfg.optimizer != OPT_SGD || net->cfg.l2 != 0.0f) return false;
    for (const Layer& l : net->layers) {
        if (l.activation > ACT_TANH || l.dropout > 0.0f) return false;
    }
    return true;
}

static bool dev_init(int b) {
    if (b == BK_OPENCL) return ocl_init();
    if (b == BK_CUDA) return cuda_init();
    set_error("неизвестный бэкенд");
    return false;
}

static bool dev_alloc(int b, size_t bytes, void** out) {
    *out = nullptr;
    if (b == BK_OPENCL) {
        cl_int err = CL_SUCCESS;
        *out = g_ocl.api.clCreateBuffer(g_ocl.ctx, CL_MEM_READ_WRITE_FLAG, bytes, nullptr, &err);
        return err == CL_SUCCESS && *out != nullptr;
    }
    if (b == BK_CUDA) {
        CUdeviceptr p = 0;
        if (g_cuda.api.cuMemAlloc_v2(&p, bytes) != 0) return false;
        *out = reinterpret_cast<void*>(static_cast<uintptr_t>(p));
        return true;
    }
    return false;
}

static void dev_free(int b, void* h) {
    if (!h) return;
    if (b == BK_OPENCL) g_ocl.api.clReleaseMemObject(h);
    else if (b == BK_CUDA) g_cuda.api.cuMemFree_v2(static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(h)));
}

static bool dev_write(int b, void* h, const void* src, size_t bytes) {
    if (b == BK_OPENCL) {
        return g_ocl.api.clEnqueueWriteBuffer(g_ocl.queue, h, CL_TRUE_FLAG, 0, bytes, src, 0, nullptr, nullptr)
               == CL_SUCCESS;
    }
    if (b == BK_CUDA) {
        return g_cuda.api.cuMemcpyHtoD_v2(static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(h)), src, bytes) == 0;
    }
    return false;
}

static bool dev_read(int b, void* h, void* dst, size_t bytes) {
    if (b == BK_OPENCL) {
        return g_ocl.api.clEnqueueReadBuffer(g_ocl.queue, h, CL_TRUE_FLAG, 0, bytes, dst, 0, nullptr, nullptr)
               == CL_SUCCESS;
    }
    if (b == BK_CUDA) {
        return g_cuda.api.cuMemcpyDtoH_v2(dst, static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(h)), bytes) == 0;
    }
    return false;
}

static bool dev_launch(int b, int kid, size_t g0, size_t g1, const vector<GArg>& args) {
    if (b == BK_OPENCL) {
        cl_kernel k = g_ocl.k[kid];
        for (size_t i = 0; i < args.size(); i++) {
            const GArg& a = args[i];
            cl_int e = CL_SUCCESS;
            if (a.kind == 0) e = g_ocl.api.clSetKernelArg(k, static_cast<cl_uint>(i), sizeof(cl_mem), &a.mem);
            else if (a.kind == 1) e = g_ocl.api.clSetKernelArg(k, static_cast<cl_uint>(i), sizeof(cl_int), &a.i);
            else e = g_ocl.api.clSetKernelArg(k, static_cast<cl_uint>(i), sizeof(float), &a.f);
            if (e != CL_SUCCESS) { set_error("clSetKernelArg, код " + std::to_string(e)); return false; }
        }
        size_t gs[2] = {g0, g1};
        cl_uint dims = g1 == 0 ? 1 : 2;
        cl_int e = g_ocl.api.clEnqueueNDRangeKernel(g_ocl.queue, k, dims, nullptr, gs, nullptr, 0, nullptr, nullptr);
        if (e != CL_SUCCESS) { set_error("запуск ядра OpenCL, код " + std::to_string(e)); return false; }
        return true;
    }
    if (b == BK_CUDA) {
        size_t n = args.size();
        vector<CUdeviceptr> mems(n);
        vector<int> ints(n);
        vector<float> flts(n);
        vector<void*> params(n);
        for (size_t i = 0; i < n; i++) {
            const GArg& a = args[i];
            if (a.kind == 0) {
                mems[i] = static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(a.mem));
                params[i] = &mems[i];
            } else if (a.kind == 1) {
                ints[i] = a.i;
                params[i] = &ints[i];
            } else {
                flts[i] = a.f;
                params[i] = &flts[i];
            }
        }
        unsigned int gx, gy = 1, bx, by = 1;
        if (g1 == 0) {
            bx = 128;
            gx = static_cast<unsigned int>((g0 + bx - 1) / bx);
        } else {
            bx = 16;
            by = 16;
            gx = static_cast<unsigned int>((g0 + bx - 1) / bx);
            gy = static_cast<unsigned int>((g1 + by - 1) / by);
        }
        CUresult r = g_cuda.api.cuLaunchKernel(g_cuda.fn[kid], gx, gy, 1, bx, by, 1, 0, nullptr, params.data(), nullptr);
        if (r != 0) { set_error("запуск ядра CUDA, код " + std::to_string(r)); return false; }
        return true;
    }
    return false;
}

static bool dev_finish(int b) {
    if (b == BK_OPENCL) return g_ocl.api.clFinish(g_ocl.queue) == CL_SUCCESS;
    if (b == BK_CUDA) return g_cuda.api.cuCtxSynchronize() == 0;
    return false;
}

static void gpu_release(Network* net) {
    GpuNet& g = net->gnet;
    int b = g.gb;
    if (b != BK_NONE) {
        for (void* h : g.w) dev_free(b, h);
        for (void* h : g.b) dev_free(b, h);
        for (void* h : g.a) dev_free(b, h);
        for (void* h : g.d) dev_free(b, h);
        dev_free(b, g.target);
    }
    g.w.clear();
    g.b.clear();
    g.a.clear();
    g.d.clear();
    g.target = nullptr;
    g.gb = BK_NONE;
    net->on_gpu = false;
}

static bool gpu_write_weights(Network* net) {
    GpuNet& g = net->gnet;
    for (size_t i = 0; i + 1 < net->layers.size(); i++) {
        size_t in_n = static_cast<size_t>(net->layers[i].size);
        size_t out_n = static_cast<size_t>(net->layers[i + 1].size);
        if (!dev_write(g.gb, g.w[i], net->weights[i].data(), in_n * out_n * sizeof(float)) ||
            !dev_write(g.gb, g.b[i], net->biases[i].data(), out_n * sizeof(float))) {
            set_error("запись весов на GPU");
            return false;
        }
    }
    return true;
}

static bool gpu_upload(Network* net, int b) {
    if (!dev_init(b)) return false;
    GpuNet& g = net->gnet;
    size_t L = net->layers.size();
    g.gb = b;
    g.w.assign(L - 1, nullptr);
    g.b.assign(L - 1, nullptr);
    g.a.assign(L, nullptr);
    g.d.assign(L, nullptr);

    bool ok = true;
    for (size_t l = 0; l < L && ok; l++) {
        size_t n = static_cast<size_t>(net->layers[l].size);
        ok = dev_alloc(b, n * sizeof(float), &g.a[l]) && dev_alloc(b, n * sizeof(float), &g.d[l]);
    }
    for (size_t i = 0; i + 1 < L && ok; i++) {
        size_t in_n = static_cast<size_t>(net->layers[i].size);
        size_t out_n = static_cast<size_t>(net->layers[i + 1].size);
        ok = dev_alloc(b, in_n * out_n * sizeof(float), &g.w[i]) &&
             dev_alloc(b, out_n * sizeof(float), &g.b[i]);
    }
    if (ok) ok = dev_alloc(b, static_cast<size_t>(net->layers.back().size) * sizeof(float), &g.target);
    if (!ok) {
        set_error("не удалось выделить память на GPU");
        gpu_release(net);
        return false;
    }
    if (!gpu_write_weights(net)) {
        gpu_release(net);
        return false;
    }
    net->on_gpu = true;
    return true;
}

static bool gpu_download(Network* net) {
    GpuNet& g = net->gnet;
    for (size_t i = 0; i + 1 < net->layers.size(); i++) {
        size_t in_n = static_cast<size_t>(net->layers[i].size);
        size_t out_n = static_cast<size_t>(net->layers[i + 1].size);
        if (!dev_read(g.gb, g.w[i], net->weights[i].data(), in_n * out_n * sizeof(float)) ||
            !dev_read(g.gb, g.b[i], net->biases[i].data(), out_n * sizeof(float))) {
            set_error("чтение весов с GPU");
            return false;
        }
    }
    return true;
}

static bool gpu_forward(Network* net, const float* input, float* output) {
    GpuNet& g = net->gnet;
    size_t L = net->layers.size();
    size_t in0 = static_cast<size_t>(net->layers[0].size);
    if (!dev_write(g.gb, g.a[0], input, in0 * sizeof(float))) { set_error("запись входа на GPU"); return false; }

    for (size_t i = 0; i + 1 < L; i++) {
        int in_n = net->layers[i].size;
        int out_n = net->layers[i + 1].size;
        int act = net->layers[i + 1].activation;
        vector<GArg> args = {AM(g.a[i]), AM(g.a[i + 1]), AM(g.w[i]), AM(g.b[i]), AI(in_n), AI(out_n), AI(act)};
        if (!dev_launch(g.gb, K_FORWARD, static_cast<size_t>(out_n), 0, args)) return false;
    }

    size_t out_n = static_cast<size_t>(net->layers.back().size);
    if (!dev_read(g.gb, g.a[L - 1], output, out_n * sizeof(float))) { set_error("чтение выхода с GPU"); return false; }
    return true;
}

// Шаг обучения на GPU (батч 1). Возвращает MSE или -1 при ошибке.
static float gpu_train(Network* net, const float* input, const float* target) {
    GpuNet& g = net->gnet;
    size_t L = net->layers.size();
    size_t out_n = static_cast<size_t>(net->layers.back().size);

    vector<float> output(out_n);
    if (!gpu_forward(net, input, output.data())) return -1.0f;
    if (!dev_write(g.gb, g.target, target, out_n * sizeof(float))) { set_error("запись цели на GPU"); return -1.0f; }

    int n_out = static_cast<int>(out_n);
    int act_out = net->layers[L - 1].activation;
    vector<GArg> a_out = {AM(g.a[L - 1]), AM(g.target), AM(g.d[L - 1]), AI(n_out), AI(act_out)};
    if (!dev_launch(g.gb, K_OUT_DELTA, out_n, 0, a_out)) return -1.0f;

    for (size_t l = L - 2; l >= 1; --l) {
        int n_cur = net->layers[l].size;
        int n_next = net->layers[l + 1].size;
        int act = net->layers[l].activation;
        vector<GArg> a = {AM(g.d[l + 1]), AM(g.w[l]), AM(g.a[l]), AM(g.d[l]), AI(n_cur), AI(n_next), AI(act)};
        if (!dev_launch(g.gb, K_HIDDEN_DELTA, static_cast<size_t>(n_cur), 0, a)) return -1.0f;
    }

    float lr = net->cfg.lr;
    for (size_t i = 0; i + 1 < L; i++) {
        int in_n = net->layers[i].size;
        int o_n = net->layers[i + 1].size;
        vector<GArg> a = {AM(g.a[i]), AM(g.d[i + 1]), AM(g.w[i]), AM(g.b[i]), AI(in_n), AI(o_n), AF(lr)};
        if (!dev_launch(g.gb, K_UPDATE, static_cast<size_t>(o_n), static_cast<size_t>(in_n), a)) return -1.0f;
    }
    if (!dev_finish(g.gb)) { set_error("синхронизация GPU"); return -1.0f; }

    return loss_from_output(net, output.data(), target);
}

static void copy_text(const string& s, char* buf, int size) {
    int n = std::min(static_cast<int>(s.size()), size - 1);
    std::memcpy(buf, s.data(), static_cast<size_t>(n));
    buf[n] = '\0';
}

// ==========================================
// Создание сети
// ==========================================
static int build_network(const vector<int>& sizes, const vector<int>& acts, const vector<float>& drops,
                         const NetConfig& cfg) {
    size_t L = sizes.size();
    if (L < 2) { set_error("нужно минимум два слоя"); return -1; }
    for (size_t l = 0; l < L; l++) {
        if (sizes[l] <= 0) { set_error("размеры слоёв должны быть больше нуля"); return -1; }
        if (acts[l] < ACT_LINEAR || acts[l] > ACT_GELU) { set_error("неизвестная функция активации"); return -1; }
        if (acts[l] == ACT_SOFTMAX && l != L - 1) { set_error("softmax допустим только на выходном слое"); return -1; }
        if (!(drops[l] >= 0.0f && drops[l] < 1.0f)) { set_error("dropout должен быть в диапазоне [0, 1)"); return -1; }
        if (drops[l] > 0.0f && (l == 0 || l == L - 1)) { set_error("dropout допустим только на скрытых слоях"); return -1; }
    }
    int out_act = acts[L - 1];
    if (cfg.loss != LOSS_MSE && cfg.loss != LOSS_CE) { set_error("неизвестная функция потерь"); return -1; }
    if (cfg.loss == LOSS_CE && out_act != ACT_SIGMOID && out_act != ACT_SOFTMAX) {
        set_error("cross_entropy требует sigmoid или softmax на выходном слое");
        return -1;
    }
    if (cfg.optimizer < OPT_SGD || cfg.optimizer > OPT_AMSGRAD) { set_error("неизвестный оптимизатор"); return -1; }
    if (!(cfg.lr > 0.0f) || !std::isfinite(cfg.lr)) { set_error("lr должен быть больше нуля"); return -1; }
    if (!(cfg.l2 >= 0.0f)) { set_error("l2 не может быть отрицательным"); return -1; }
    if ((cfg.optimizer == OPT_MOMENTUM || cfg.optimizer == OPT_NESTEROV) && !(cfg.momentum >= 0.0f && cfg.momentum < 1.0f)) {
        set_error("momentum должен быть в диапазоне [0, 1)");
        return -1;
    }
    if ((cfg.optimizer == OPT_ADAM || cfg.optimizer == OPT_ADAMW || cfg.optimizer == OPT_AMSGRAD) &&
        !(cfg.beta1 > 0.0f && cfg.beta1 < 1.0f && cfg.beta2 > 0.0f && cfg.beta2 < 1.0f && cfg.eps > 0.0f)) {
        set_error("для adam нужны beta1, beta2 в (0, 1) и eps > 0");
        return -1;
    }

    Network* net = new Network();
    net->cfg = cfg;
    net->rng.seed(cfg.seed);
    for (size_t l = 0; l < L; l++) net->layers.push_back({sizes[l], acts[l], drops[l]});

    for (size_t i = 0; i + 1 < L; i++) {
        size_t in_n = static_cast<size_t>(sizes[i]);
        size_t out_n = static_cast<size_t>(sizes[i + 1]);
        float limit = std::sqrt(6.0f / static_cast<float>(in_n + out_n));
        vector<float> w(in_n * out_n);
        std::uniform_real_distribution<float> dist(-limit, limit);
        for (auto& v : w) v = dist(net->rng);
        net->weights.push_back(w);
        net->biases.push_back(vector<float>(out_n, 0.0f));
        net->gW.push_back(vector<float>(in_n * out_n, 0.0f));
        net->gB.push_back(vector<float>(out_n, 0.0f));
        net->mW.push_back(vector<float>(in_n * out_n, 0.0f));
        net->vW.push_back(vector<float>(in_n * out_n, 0.0f));
        net->mB.push_back(vector<float>(out_n, 0.0f));
        net->vB.push_back(vector<float>(out_n, 0.0f));
        net->vmaxW.push_back(vector<float>(in_n * out_n, 0.0f));
        net->vmaxB.push_back(vector<float>(out_n, 0.0f));
    }

    networks.push_back(net);
    return static_cast<int>(networks.size()) - 1;
}

// ==========================================
// Экспорт
// ==========================================
PYAI_API int pyai_abi_version() {
    return PYAI_ABI_VERSION;
}

PYAI_API int pyai_create(const int* sizes, const int* acts, const float* dropouts, int num_layers,
                         const NetConfig* cfg) {
    PYAI_LOCK;
    if (!sizes || !acts || !cfg || num_layers < 2) { set_error("неверные параметры создания сети"); return -1; }
    vector<int> s(sizes, sizes + num_layers);
    vector<int> a(acts, acts + num_layers);
    vector<float> d(static_cast<size_t>(num_layers), 0.0f);
    if (dropouts) for (int i = 0; i < num_layers; i++) d[i] = dropouts[i];
    return build_network(s, a, d, *cfg);
}

PYAI_API int free_network(int net_id) {
    PYAI_LOCK;
    Network* net = get_net(net_id);
    if (!net) return -1;
    if (net->on_gpu) gpu_release(net);
    delete net;
    networks[net_id] = nullptr;
    return 0;
}

// device: 0 - CPU, 1 - OpenCL, 2 - CUDA.
// 0 успех; -1 неверный id или устройство; -2 бэкенд недоступен; -3 ошибка GPU; -4 конфигурация не для GPU
PYAI_API int pyai_move_net(int net_id, int device) {
    PYAI_LOCK;
    Network* net = get_net(net_id);
    if (!net) { set_error("неверный идентификатор сети"); return -1; }
    if (device == 0) {
        if (net->on_gpu) {
            if (!gpu_download(net)) return -3;
            gpu_release(net);
        }
        return 0;
    }
    if (device != BK_OPENCL && device != BK_CUDA) { set_error("неизвестное устройство"); return -1; }
    if (net->on_gpu && net->gnet.gb != device) {
        if (!gpu_download(net)) return -3;
        gpu_release(net);
    }
    if (net->on_gpu) return 0;
    if (!gpu_compatible(net)) {
        set_error("конфигурация сети не поддерживается на GPU (нужны MSE, SGD без L2, без dropout, без softmax/leaky_relu/gelu)");
        return -4;
    }
    if (!dev_init(device)) return -2;
    if (!gpu_upload(net, device)) return -3;
    return 0;
}

// 0 - CPU, 1 - OpenCL, 2 - CUDA, -1 - неверный id
PYAI_API int pyai_net_device(int net_id) {
    PYAI_LOCK;
    Network* net = get_net(net_id);
    if (!net) return -1;
    return net->on_gpu ? net->gnet.gb : 0;
}

// Список доступных бэкендов через запятую (cuda, opencl). Возвращает длину строки.
PYAI_API int pyai_available_backends(char* buf, int size) {
    PYAI_LOCK;
    if (!buf || size <= 0) return -1;
    string out;
    if (cuda_init()) out += "cuda";
    if (ocl_init()) { if (!out.empty()) out += ","; out += "opencl"; }
    copy_text(out, buf, size);
    return static_cast<int>(out.size());
}

// Ошибка конкретного бэкенда (1 - OpenCL, 2 - CUDA). Возвращает длину строки.
PYAI_API int pyai_backend_error(int backend, char* buf, int size) {
    PYAI_LOCK;
    if (!buf || size <= 0) return -1;
    const string& e = backend == BK_CUDA ? g_cuda.error : g_ocl.error;
    copy_text(e, buf, size);
    return static_cast<int>(e.size());
}

PYAI_API int pyai_gpu_name(char* buf, int size) {
    PYAI_LOCK;
    if (!buf || size <= 0) return -1;
    if (cuda_init()) { copy_text(g_cuda.name, buf, size); return static_cast<int>(g_cuda.name.size()); }
    if (ocl_init()) { copy_text(g_ocl.name, buf, size); return static_cast<int>(g_ocl.name.size()); }
    return -1;
}

PYAI_API int pyai_has_gpu() {
    PYAI_LOCK;
    return (cuda_init() || ocl_init()) ? 1 : 0;
}

PYAI_API int pyai_last_error(char* buf, int size) {
    PYAI_LOCK;
    if (!buf || size <= 0) return -1;
    copy_text(g_last_error, buf, size);
    return static_cast<int>(g_last_error.size());
}

// Блочное умножение матриц C = A (m x k) * B (k x n), все матрицы row-major
PYAI_API int pyai_matmul(const float* A, const float* B, float* C, int m, int k, int n) {
    if (!A || !B || !C || m <= 0 || k <= 0 || n <= 0) return -1;
    const int BS = 64;
    std::fill(C, C + static_cast<size_t>(m) * n, 0.0f);
    for (int i0 = 0; i0 < m; i0 += BS) {
        for (int p0 = 0; p0 < k; p0 += BS) {
            for (int j0 = 0; j0 < n; j0 += BS) {
                int i1 = std::min(i0 + BS, m), p1 = std::min(p0 + BS, k), j1 = std::min(j0 + BS, n);
                for (int i = i0; i < i1; i++) {
                    float* c = C + static_cast<size_t>(i) * n;
                    for (int p = p0; p < p1; p++) {
                        float a = A[static_cast<size_t>(i) * k + p];
                        const float* b = B + static_cast<size_t>(p) * n;
                        for (int j = j0; j < j1; j++) c[j] += a * b[j];
                    }
                }
            }
        }
    }
    return 0;
}

// 0 при успехе, -1 неверные параметры, -3 ошибка GPU
PYAI_API int forward_pass(int net_id, const float* input, float* output) {
    PYAI_LOCK;
    Network* net = get_net(net_id);
    if (!net || !input || !output) return -1;
    if (net->on_gpu) return gpu_forward(net, input, output) ? 0 : -3;
    forward_core(net, input, false);
    const vector<float>& out = net->act_out.back();
    for (size_t i = 0; i < out.size(); i++) output[i] = out[i];
    return 0;
}

PYAI_API float pyai_train_batch(int net_id, const float* X, const float* T, int batch, int in_n, int out_n) {
    PYAI_LOCK;
    Network* net = get_net(net_id);
    if (!net || !X || !T || batch <= 0) { set_error("неверные параметры обучения"); return -1.0f; }
    if (in_n != net->layers[0].size || out_n != net->layers.back().size) {
        set_error("размеры данных не совпадают с сетью");
        return -1.0f;
    }
    if (net->on_gpu) {
        if (batch != 1) { set_error("батч больше 1 поддерживается только на CPU"); return -4.0f; }
        return gpu_train(net, X, T);
    }
    return cpu_train_batch(net, X, T, batch, in_n, out_n);
}

PYAI_API float pyai_eval_loss(int net_id, const float* X, const float* T, int n, int in_n, int out_n) {
    PYAI_LOCK;
    Network* net = get_net(net_id);
    if (!net || !X || !T || n <= 0) { set_error("неверные параметры оценки"); return -1.0f; }
    if (in_n != net->layers[0].size || out_n != net->layers.back().size) {
        set_error("размеры данных не совпадают с сетью");
        return -1.0f;
    }
    if (!net->on_gpu) return cpu_eval(net, X, T, n, in_n, out_n);
    float total = 0.0f;
    vector<float> out(static_cast<size_t>(out_n));
    for (int s = 0; s < n; s++) {
        if (!gpu_forward(net, X + static_cast<size_t>(s) * in_n, out.data())) return -1.0f;
        total += loss_from_output(net, out.data(), T + static_cast<size_t>(s) * out_n);
    }
    return total / static_cast<float>(n);
}

PYAI_API int pyai_param_count(int net_id) {
    PYAI_LOCK;
    Network* net = get_net(net_id);
    if (!net) return -1;
    return static_cast<int>(param_count(net));
}

PYAI_API int pyai_get_weights(int net_id, float* buf, int count) {
    PYAI_LOCK;
    Network* net = get_net(net_id);
    if (!net || !buf) { set_error("неверные параметры"); return -1; }
    if (count != static_cast<int>(param_count(net))) { set_error("неверный размер буфера весов"); return -1; }
    if (net->on_gpu && !gpu_download(net)) return -3;
    size_t pos = 0;
    for (size_t i = 0; i + 1 < net->layers.size(); i++) {
        for (float v : net->weights[i]) buf[pos++] = v;
        for (float v : net->biases[i]) buf[pos++] = v;
    }
    return count;
}

PYAI_API int pyai_set_weights(int net_id, const float* buf, int count) {
    PYAI_LOCK;
    Network* net = get_net(net_id);
    if (!net || !buf) { set_error("неверные параметры"); return -1; }
    if (count != static_cast<int>(param_count(net))) { set_error("неверный размер буфера весов"); return -1; }
    size_t pos = 0;
    for (size_t i = 0; i + 1 < net->layers.size(); i++) {
        for (float& v : net->weights[i]) v = buf[pos++];
        for (float& v : net->biases[i]) v = buf[pos++];
    }
    if (net->on_gpu && !gpu_write_weights(net)) return -3;
    return count;
}

PYAI_API int save_model_custom(int model_id, const char* base_filename, int quant_level, char* out_filename) {
    PYAI_LOCK;
    Network* net = get_net(model_id);
    if (!net || !base_filename || !out_filename) return -1;
    if (quant_level != 32 && quant_level != 8 && quant_level != 4 && quant_level != 2) return -1;
    if (net->on_gpu && !gpu_download(net)) return -3;

    int num_layers = static_cast<int>(net->layers.size());
    long long total_params = static_cast<long long>(param_count(net));

    string p_suffix;
    double p_val = static_cast<double>(total_params);
    if (total_params >= 1000000000000LL)      { p_val /= 1e12; p_suffix = "T"; }
    else if (total_params >= 1000000000LL)    { p_val /= 1e9;  p_suffix = "B"; }
    else if (total_params >= 1000000LL)       { p_val /= 1e6;  p_suffix = "M"; }
    else if (total_params >= 1000LL)          { p_val /= 1e3;  p_suffix = "K"; }

    std::stringstream ss;
    ss << std::fixed << std::setprecision(1) << p_val << p_suffix;
    string param_str = ss.str();

    string q_str = "F32";
    if (quant_level == 8) q_str = "Q8";
    else if (quant_level == 4) q_str = "Q4";
    else if (quant_level == 2) q_str = "Q2";

    string ext = ".houf";
    if (total_params >= 250000000000LL)     ext = ".qwuf";
    else if (total_params >= 5000000000LL)  ext = ".hoer";
    else if (total_params >= 50000000LL)    ext = ".qwer";

    string base, ignored_ext;
    split_ext_path(base_filename, base, ignored_ext);

    string final_name = base + "_" + param_str + "_" + q_str + ext;
    if (final_name.size() >= OUT_BUF_SIZE) return -2;
    std::memcpy(out_filename, final_name.c_str(), final_name.size() + 1);

    std::ofstream file(final_name, std::ios::binary | std::ios::trunc);
    if (!file) return -3;

    file.write(MAGIC_V2, sizeof(MAGIC_V2));
    uint8_t ext_len = static_cast<uint8_t>(ext.size());
    put<uint8_t>(file, ext_len);
    file.write(ext.data(), ext_len);
    put<int32_t>(file, quant_level);
    put<int32_t>(file, net->cfg.loss);
    put<int32_t>(file, net->cfg.optimizer);
    put<float>(file, net->cfg.lr);
    put<float>(file, net->cfg.l2);
    put<float>(file, net->cfg.beta1);
    put<float>(file, net->cfg.beta2);
    put<float>(file, net->cfg.eps);
    put<float>(file, net->cfg.momentum);
    put<uint32_t>(file, net->cfg.seed);
    put<int32_t>(file, num_layers);
    for (int l = 0; l < num_layers; l++) {
        put<int32_t>(file, net->layers[l].size);
        put<int32_t>(file, net->layers[l].activation);
        put<float>(file, net->layers[l].dropout);
    }
    for (int i = 0; i < num_layers - 1; i++) {
        write_quant(file, net->weights[i], quant_level);
        file.write(reinterpret_cast<const char*>(net->biases[i].data()), net->biases[i].size() * sizeof(float));
    }

    file.flush();
    bool ok = static_cast<bool>(file);
    file.close();
    return ok ? 0 : -3;
}

PYAI_API int load_model_custom(const char* filename, char* expected_filename) {
    PYAI_LOCK;
    if (!filename || !expected_filename) return -1;

    std::ifstream file(filename, std::ios::binary);
    if (!file) return -1;

    char magic[8];
    file.read(magic, sizeof(magic));
    if (!file) return -1;
    bool v2;
    if (std::memcmp(magic, MAGIC_V2, sizeof(MAGIC_V2)) == 0) v2 = true;
    else if (std::memcmp(magic, MAGIC_V1, sizeof(MAGIC_V1)) == 0) v2 = false;
    else return -1;

    uint8_t ext_len = 0;
    if (!get(file, ext_len)) return -1;
    string stored_ext(ext_len, '\0');
    if (ext_len > 0) file.read(&stored_ext[0], ext_len);

    int32_t quant = 0;
    if (!get(file, quant)) return -1;
    if (quant != 32 && quant != 8 && quant != 4 && quant != 2) return -1;

    NetConfig cfg{};
    cfg.loss = LOSS_MSE;
    cfg.optimizer = OPT_SGD;
    cfg.lr = 0.01f;
    cfg.l2 = 0.0f;
    cfg.beta1 = 0.9f;
    cfg.beta2 = 0.999f;
    cfg.eps = 1e-8f;
    cfg.momentum = 0.9f;
    cfg.seed = 0;

    if (v2) {
        int32_t loss = 0, opt = 0;
        if (!get(file, loss) || !get(file, opt)) return -1;
        cfg.loss = loss;
        cfg.optimizer = opt;
        if (!get(file, cfg.lr) || !get(file, cfg.l2) || !get(file, cfg.beta1) || !get(file, cfg.beta2) ||
            !get(file, cfg.eps) || !get(file, cfg.momentum) || !get(file, cfg.seed)) {
            return -1;
        }
    }

    int32_t num_layers = 0;
    if (!get(file, num_layers)) return -1;
    if (num_layers < 2 || num_layers > 10000) return -1;

    string stem, real_ext;
    split_ext_path(filename, stem, real_ext);
    if (real_ext != stored_ext) {
        bool stem_has_ext = stem.size() >= stored_ext.size() &&
                            stem.compare(stem.size() - stored_ext.size(), stored_ext.size(), stored_ext) == 0;
        string expected = stem_has_ext ? stem : stem + stored_ext;
        if (expected.size() >= OUT_BUF_SIZE) return -1;
        std::memcpy(expected_filename, expected.c_str(), expected.size() + 1);
        return -2;
    }

    vector<int> sizes(num_layers), acts(num_layers);
    vector<float> drops(num_layers, 0.0f);
    for (int i = 0; i < num_layers; i++) {
        if (!get(file, sizes[i]) || !get(file, acts[i])) return -1;
        if (v2 && !get(file, drops[i])) return -1;
    }

    int model_id = build_network(sizes, acts, drops, cfg);
    if (model_id < 0) return -1;
    Network* m = get_net(model_id);

    for (int i = 0; i < num_layers - 1; i++) {
        if (!read_quant(file, m->weights[i], quant)) { free_network(model_id); return -1; }
        file.read(reinterpret_cast<char*>(m->biases[i].data()), m->biases[i].size() * sizeof(float));
        if (!file) { free_network(model_id); return -1; }
    }
    return model_id;
}


// ==========================================
// GGUF: чтение версии 3. Типы F32, F16, Q4_0, Q8_0.
// Формат - docs/gguf.md. Деквантование - по ggml-quants.c (dequantize_row_q4_0 / q8_0).
// Данные читаются little-endian (порядок байт хоста, на x86 и ARM это так).
// ==========================================
static const uint32_t GGUF_T_F32 = 0;
static const uint32_t GGUF_T_F16 = 1;
static const uint32_t GGUF_T_Q4_0 = 2;
static const uint32_t GGUF_T_Q8_0 = 8;
static const uint32_t GGUF_MAX_DIMS = 4;
static const uint64_t GGUF_MAX_NAME = 64;
static const uint64_t GGUF_MAX_KEY = 65535;
static const uint64_t GGUF_MAX_ELEMENTS = 1ULL << 40;
static const uint64_t QK_BLOCK = 32;       // элементов в блоке Q4_0 и Q8_0
static const uint64_t Q4_0_BLOCK_BYTES = 18; // fp16 масштаб + 16 байт нибблов
static const uint64_t Q8_0_BLOCK_BYTES = 34; // fp16 масштаб + 32 int8

struct GgufTensor {
    string name;
    uint32_t type = 0;
    uint32_t ndims = 0;
    uint64_t dims[4] = {1, 1, 1, 1};   // ne[0] - самая внутренняя ось
    uint64_t offset = 0;               // относительно начала данных тензоров
    uint64_t elements = 0;
    uint64_t nbytes = 0;
    bool supported = false;
};

struct GgufFile {
    string path;
    uint64_t alignment = 32;
    uint64_t data_offset = 0;
    uint64_t file_size = 0;
    std::map<string, string> strs;
    std::map<string, int64_t> ints;
    std::map<string, double> floats;
    vector<GgufTensor> tensors;
};

static vector<GgufFile*> g_gguf;

static GgufFile* get_gguf(int h) {
    if (h < 0 || h >= static_cast<int>(g_gguf.size())) return nullptr;
    return g_gguf[h];
}

static float fp16_to_fp32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            // субнормальное число: нормализуем мантиссу
            int e = 1;
            while ((mant & 0x400) == 0) { mant <<= 1; e--; }
            mant &= 0x3FF;
            bits = sign | (static_cast<uint32_t>(e + 112) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

static uint16_t rd16(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

static void dequant_q8_0(const uint8_t* src, uint64_t nblocks, float* dst) {
    for (uint64_t b = 0; b < nblocks; b++) {
        const uint8_t* blk = src + b * Q8_0_BLOCK_BYTES;
        float d = fp16_to_fp32(rd16(blk));
        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
        for (uint64_t j = 0; j < QK_BLOCK; j++) dst[b * QK_BLOCK + j] = qs[j] * d;
    }
}

static void dequant_q4_0(const uint8_t* src, uint64_t nblocks, float* dst) {
    for (uint64_t b = 0; b < nblocks; b++) {
        const uint8_t* blk = src + b * Q4_0_BLOCK_BYTES;
        float d = fp16_to_fp32(rd16(blk));
        const uint8_t* qs = blk + 2;
        for (uint64_t j = 0; j < QK_BLOCK / 2; j++) {
            int x0 = (qs[j] & 0x0F) - 8;
            int x1 = (qs[j] >> 4) - 8;
            dst[b * QK_BLOCK + j] = x0 * d;
            dst[b * QK_BLOCK + j + QK_BLOCK / 2] = x1 * d;
        }
    }
}

// Поток чтения с проверкой конца файла
struct GgufStream {
    std::ifstream& f;
    bool ok = true;
    template <typename T>
    bool get(T& v) {
        f.read(reinterpret_cast<char*>(&v), sizeof(T));
        if (!f) ok = false;
        return ok;
    }
    bool bytes(string& s, uint64_t n) {
        s.resize(static_cast<size_t>(n));
        if (n) f.read(&s[0], static_cast<std::streamsize>(n));
        if (!f) ok = false;
        return ok;
    }
};

static bool gguf_read_string(GgufStream& s, string& out, uint64_t maxlen, uint64_t file_size, string& err) {
    uint64_t n = 0;
    if (!s.get(n)) { err = "обрыв файла в строке"; return false; }
    if (n > maxlen || n > file_size) { err = "слишком длинная строка в GGUF"; return false; }
    if (!s.bytes(out, n)) { err = "обрыв файла в строке"; return false; }
    return true;
}

// Значение метаданных любого типа. Скалярные целые и строки сохраняются, если key не пуст.
static bool gguf_read_value(GgufStream& s, uint32_t type, const string& key, GgufFile& g, int depth, string& err) {
    if (depth > 4) { err = "слишком глубокая вложенность массивов"; return false; }
    switch (type) {
        case 0: { uint8_t v; if (!s.get(v)) break; if (!key.empty()) g.ints[key] = v; return true; }
        case 1: { int8_t v; if (!s.get(v)) break; if (!key.empty()) g.ints[key] = v; return true; }
        case 2: { uint16_t v; if (!s.get(v)) break; if (!key.empty()) g.ints[key] = v; return true; }
        case 3: { int16_t v; if (!s.get(v)) break; if (!key.empty()) g.ints[key] = v; return true; }
        case 4: { uint32_t v; if (!s.get(v)) break; if (!key.empty()) g.ints[key] = v; return true; }
        case 5: { int32_t v; if (!s.get(v)) break; if (!key.empty()) g.ints[key] = v; return true; }
        case 6: { float v; if (!s.get(v)) break; if (!key.empty()) g.floats[key] = v; return true; }
        case 7: {
            uint8_t v;
            if (!s.get(v)) break;
            if (v > 1) { err = "некорректное значение bool"; return false; }
            if (!key.empty()) g.ints[key] = v;
            return true;
        }
        case 8: {
            string str;
            if (!gguf_read_string(s, str, g.file_size, g.file_size, err)) return false;
            if (!key.empty()) g.strs[key] = str;
            return true;
        }
        case 9: {
            uint32_t etype = 0;
            uint64_t count = 0;
            if (!s.get(etype) || !s.get(count)) break;
            if (count > g.file_size) { err = "слишком большой массив в метаданных"; return false; }
            for (uint64_t i = 0; i < count; i++) {
                if (!gguf_read_value(s, etype, string(), g, depth + 1, err)) return false;
            }
            return true;
        }
        case 10: { uint64_t v; if (!s.get(v)) break; if (!key.empty()) g.ints[key] = static_cast<int64_t>(v); return true; }
        case 11: { int64_t v; if (!s.get(v)) break; if (!key.empty()) g.ints[key] = v; return true; }
        case 12: { double v; if (!s.get(v)) break; if (!key.empty()) g.floats[key] = v; return true; }
        default: err = "неизвестный тип метаданных GGUF"; return false;
    }
    err = "обрыв файла в метаданных";
    return false;
}

static bool gguf_parse(const string& path, GgufFile& g, string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "файл не открывается"; return false; }
    f.seekg(0, std::ios::end);
    g.file_size = static_cast<uint64_t>(f.tellg());
    f.seekg(0, std::ios::beg);
    GgufStream s{f};

    char magic[4] = {0, 0, 0, 0};
    f.read(magic, 4);
    if (!f || std::memcmp(magic, "GGUF", 4) != 0) { err = "нет сигнатуры GGUF"; return false; }
    uint32_t version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!s.get(version) || !s.get(n_tensors) || !s.get(n_kv)) { err = "обрыв заголовка GGUF"; return false; }
    if (version != 3) { err = "поддерживается только GGUF версии 3"; return false; }
    if (n_kv > g.file_size || n_tensors > g.file_size) { err = "некорректное число записей в GGUF"; return false; }

    for (uint64_t i = 0; i < n_kv; i++) {
        string key;
        uint32_t vtype = 0;
        if (!gguf_read_string(s, key, GGUF_MAX_KEY, g.file_size, err)) return false;
        if (!s.get(vtype)) { err = "обрыв файла в метаданных"; return false; }
        if (!gguf_read_value(s, vtype, key, g, 0, err)) return false;
    }
    auto it = g.ints.find("general.alignment");
    if (it != g.ints.end()) {
        if (it->second <= 0) { err = "general.alignment должен быть больше нуля"; return false; }
        g.alignment = static_cast<uint64_t>(it->second);
    }

    g.tensors.resize(static_cast<size_t>(n_tensors));
    for (uint64_t i = 0; i < n_tensors; i++) {
        GgufTensor& t = g.tensors[static_cast<size_t>(i)];
        if (!gguf_read_string(s, t.name, GGUF_MAX_NAME, g.file_size, err)) return false;
        uint32_t ndims = 0;
        if (!s.get(ndims)) { err = "обрыв файла в описании тензора"; return false; }
        if (ndims < 1 || ndims > GGUF_MAX_DIMS) { err = "неверное число измерений тензора " + t.name; return false; }
        t.ndims = ndims;
        for (uint32_t d = 0; d < ndims; d++) {
            if (!s.get(t.dims[d])) { err = "обрыв файла в размерах тензора"; return false; }
            if (t.dims[d] == 0) { err = "нулевой размер тензора " + t.name; return false; }
        }
        if (!s.get(t.type) || !s.get(t.offset)) { err = "обрыв файла в описании тензора"; return false; }
    }

    // данные начинаются с выравнивания после описаний тензоров
    uint64_t pos = static_cast<uint64_t>(f.tellg());
    uint64_t pad = (g.alignment - pos % g.alignment) % g.alignment;
    g.data_offset = pos + pad;

    for (GgufTensor& t : g.tensors) {
        long double n = 1.0L;
        for (uint32_t d = 0; d < t.ndims; d++) n *= static_cast<long double>(t.dims[d]);
        if (n > static_cast<long double>(GGUF_MAX_ELEMENTS)) { err = "слишком много элементов в " + t.name; return false; }
        t.elements = static_cast<uint64_t>(n);
        switch (t.type) {
            case GGUF_T_F32: t.nbytes = t.elements * 4; t.supported = true; break;
            case GGUF_T_F16: t.nbytes = t.elements * 2; t.supported = true; break;
            case GGUF_T_Q4_0:
            case GGUF_T_Q8_0: {
                if (t.elements % QK_BLOCK != 0) { err = "число элементов квантованного тензора " + t.name + " не кратно 32"; return false; }
                uint64_t bb = t.type == GGUF_T_Q4_0 ? Q4_0_BLOCK_BYTES : Q8_0_BLOCK_BYTES;
                t.nbytes = (t.elements / QK_BLOCK) * bb;
                t.supported = true;
                break;
            }
            default:
                t.nbytes = 0;
                t.supported = false;
                break;
        }
        if (t.supported) {
            if (t.offset % g.alignment != 0) { err = "смещение тензора " + t.name + " не выровнено"; return false; }
            if (g.data_offset + t.offset + t.nbytes > g.file_size) { err = "файл обрезан: данные тензора " + t.name; return false; }
        }
    }
    return true;
}

PYAI_API int pyai_gguf_open(const char* path) {
    PYAI_LOCK;
    if (!path) { set_error("пустой путь к GGUF"); return -1; }
    GgufFile* g = new GgufFile();
    g->path = path;
    string err;
    if (!gguf_parse(path, *g, err)) {
        delete g;
        set_error("GGUF: " + err);
        return -1;
    }
    g_gguf.push_back(g);
    return static_cast<int>(g_gguf.size()) - 1;
}

PYAI_API int pyai_gguf_close(int h) {
    PYAI_LOCK;
    GgufFile* g = get_gguf(h);
    if (!g) return -1;
    delete g;
    g_gguf[h] = nullptr;
    return 0;
}

PYAI_API int pyai_gguf_num_tensors(int h) {
    PYAI_LOCK;
    GgufFile* g = get_gguf(h);
    if (!g) return -1;
    return static_cast<int>(g->tensors.size());
}

// Описание тензора: имя, тип (код GGML), число измерений, размеры (4 значения). Возвращает 0 или -1.
PYAI_API int pyai_gguf_tensor_info(int h, int idx, char* name, int name_size, int* type, int* ndims,
                                   long long* dims) {
    PYAI_LOCK;
    GgufFile* g = get_gguf(h);
    if (!g || idx < 0 || idx >= static_cast<int>(g->tensors.size())) { set_error("неверный номер тензора"); return -1; }
    const GgufTensor& t = g->tensors[idx];
    if (name && name_size > 0) copy_text(t.name, name, name_size);
    if (type) *type = static_cast<int>(t.type);
    if (ndims) *ndims = static_cast<int>(t.ndims);
    if (dims) for (int d = 0; d < 4; d++) dims[d] = static_cast<long long>(t.dims[d]);
    return 0;
}

// Деквантование тензора в float (порядок элементов как в файле, ne[0] быстрее всех).
// Возвращает число элементов или отрицательный код: -1 неверный дескриптор/номер,
// -2 тип не поддерживается, -3 буфер мал, -4 ошибка чтения файла.
// Декодирование тензора в float. Возвращает число элементов или -1 (ошибка уже записана в set_error).
static long long gguf_decode(GgufFile* g, int idx, float* out) {
    const GgufTensor& t = g->tensors[idx];
    std::ifstream f(g->path, std::ios::binary);
    if (!f) { set_error("GGUF: файл недоступен"); return -1; }
    f.seekg(static_cast<std::streamoff>(g->data_offset + t.offset));
    vector<uint8_t> raw(static_cast<size_t>(t.nbytes));
    if (t.nbytes) f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(t.nbytes));
    if (!f) { set_error("GGUF: обрыв чтения тензора " + t.name); return -1; }
    switch (t.type) {
        case GGUF_T_F32:
            std::memcpy(out, raw.data(), static_cast<size_t>(t.nbytes));
            break;
        case GGUF_T_F16:
            for (uint64_t i = 0; i < t.elements; i++) out[i] = fp16_to_fp32(rd16(raw.data() + 2 * i));
            break;
        case GGUF_T_Q4_0:
            dequant_q4_0(raw.data(), t.elements / QK_BLOCK, out);
            break;
        case GGUF_T_Q8_0:
            dequant_q8_0(raw.data(), t.elements / QK_BLOCK, out);
            break;
        default:
            set_error("тип тензора не поддерживается");
            return -1;
    }
    return static_cast<long long>(t.elements);
}

PYAI_API long long pyai_gguf_read_f32(int h, int idx, float* out, long long capacity) {
    PYAI_LOCK;
    GgufFile* g = get_gguf(h);
    if (!g || idx < 0 || idx >= static_cast<int>(g->tensors.size())) { set_error("неверный дескриптор или номер тензора"); return -1; }
    const GgufTensor& t = g->tensors[idx];
    if (!t.supported) { set_error("тип тензора " + std::to_string(t.type) + " не поддерживается (нужны F32, F16, Q4_0, Q8_0)"); return -2; }
    if (!out || capacity < static_cast<long long>(t.elements)) { set_error("буфер для тензора слишком мал"); return -3; }
    long long r = gguf_decode(g, idx, out);
    return r < 0 ? -4 : r;
}

PYAI_API int pyai_gguf_meta_float(int h, const char* key, double* out) {
    PYAI_LOCK;
    GgufFile* g = get_gguf(h);
    if (!g || !key || !out) return -1;
    auto it = g->floats.find(key);
    if (it == g->floats.end()) return -1;
    *out = it->second;
    return 0;
}

// Строковые метаданные. Возвращает длину строки или -1, если ключа нет.
PYAI_API int pyai_gguf_meta_str(int h, const char* key, char* buf, int size) {
    PYAI_LOCK;
    GgufFile* g = get_gguf(h);
    if (!g || !key) return -1;
    auto it = g->strs.find(key);
    if (it == g->strs.end()) return -1;
    if (buf && size > 0) copy_text(it->second, buf, size);
    return static_cast<int>(it->second.size());
}

// Целые метаданные. Возвращает 0 при успехе, -1, если ключа нет.
PYAI_API int pyai_gguf_meta_int(int h, const char* key, long long* out) {
    PYAI_LOCK;
    GgufFile* g = get_gguf(h);
    if (!g || !key || !out) return -1;
    auto it = g->ints.find(key);
    if (it == g->ints.end()) return -1;
    *out = static_cast<long long>(it->second);
    return 0;
}


// ==========================================
// LLaMA: инференс по одному токену с KV-кэшем. Архитектура "llama" из GGUF.
// Вычисления в float32. Порядок весов: строки - выходы, столбцы - входы (как в read_matrix).
// RoPE - пары соседних элементов (2i, 2i+1), как у LLaMA в ggml. Поддерживаются GQA (head_count_kv).
// Генерация жадная (argmax) - сэмплирование и токенизатор в следующих версиях.
// ==========================================
struct LlamaLayer {
    vector<float> attn_norm, ffn_norm;
    vector<float> wq, wk, wv, wo;   // wq, wo: [dim][dim]; wk, wv: [kv_dim][dim]
    vector<float> w_gate, w_up;     // [ff][dim]
    vector<float> w_down;           // [dim][ff]
};

struct LlamaModel {
    int n_vocab = 0, dim = 0, n_layer = 0, n_head = 0, n_head_kv = 0, head_dim = 0, n_ff = 0, n_ctx = 0;
    float eps = 1e-5f;
    float rope_base = 10000.0f;
    vector<float> tok_emb, out_norm, out_w;
    vector<LlamaLayer> layers;
    int pos = 0;
    vector<vector<float>> kc, vc;   // [слой][позиция * kv_dim + ...]
};

static vector<LlamaModel*> g_llama;

static LlamaModel* get_llama(int h) {
    if (h < 0 || h >= static_cast<int>(g_llama.size())) return nullptr;
    return g_llama[h];
}

static const GgufTensor* find_tensor(const GgufFile* g, const string& name) {
    for (const GgufTensor& t : g->tensors) if (t.name == name) return &t;
    return nullptr;
}

static int find_tensor_index(const GgufFile* g, const string& name) {
    for (size_t i = 0; i < g->tensors.size(); i++) if (g->tensors[i].name == name) return static_cast<int>(i);
    return -1;
}

static bool llama_int(const GgufFile* g, const string& key, int64_t& v) {
    auto it = g->ints.find(key);
    if (it == g->ints.end()) return false;
    v = it->second;
    return true;
}

static bool llama_load_matrix(GgufFile* g, const string& name, size_t rows, size_t cols, vector<float>& out, string& err) {
    int idx = find_tensor_index(g, name);
    if (idx < 0) { err = "нет тензора " + name; return false; }
    const GgufTensor& t = g->tensors[idx];
    if (!t.supported) { err = "тип тензора " + name + " не поддерживается"; return false; }
    if (t.elements != rows * cols) { err = "неверный размер тензора " + name; return false; }
    out.resize(t.elements);
    if (gguf_decode(g, idx, out.data()) < 0) { err = "не удалось прочитать " + name; return false; }
    return true;
}

static void llama_matvec(const float* W, int rows, int cols, const float* x, float* y) {
    for (int r = 0; r < rows; r++) {
        const float* row = W + static_cast<size_t>(r) * cols;
        float s = 0.0f;
        for (int c = 0; c < cols; c++) s += row[c] * x[c];
        y[r] = s;
    }
}

static void llama_rms_norm(const float* x, const float* w, float* out, int n, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float scale = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
    for (int i = 0; i < n; i++) out[i] = x[i] * scale * w[i];
}

static void llama_rope(float* x, int nheads, int hd, int pos, float base) {
    for (int h = 0; h < nheads; h++) {
        float* p = x + static_cast<size_t>(h) * hd;
        for (int i = 0; i < hd / 2; i++) {
            float freq = std::pow(base, -2.0f * i / static_cast<float>(hd));
            float ang = static_cast<float>(pos) * freq;
            float c = std::cos(ang), s = std::sin(ang);
            float x0 = p[2 * i], x1 = p[2 * i + 1];
            p[2 * i] = x0 * c - x1 * s;
            p[2 * i + 1] = x0 * s + x1 * c;
        }
    }
}

static void llama_forward_one(LlamaModel& m, int token, float* logits) {
    const int D = m.dim, HD = m.head_dim, H = m.n_head, KVH = m.n_head_kv, KVD = KVH * HD, FF = m.n_ff;
    const int pos = m.pos;
    vector<float> x(D), h(D), q(D), k(KVD), v(KVD), att(D, 0.0f), tmp(D), g(FF), u(FF), ffo(D);
    vector<float> scores(static_cast<size_t>(pos) + 1);
    std::copy(m.tok_emb.begin() + static_cast<size_t>(token) * D,
              m.tok_emb.begin() + static_cast<size_t>(token) * D + D, x.begin());
    const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(HD));
    const int group = H / KVH;

    for (int l = 0; l < m.n_layer; l++) {
        const LlamaLayer& L = m.layers[l];
        llama_rms_norm(x.data(), L.attn_norm.data(), h.data(), D, m.eps);
        llama_matvec(L.wq.data(), D, D, h.data(), q.data());
        llama_matvec(L.wk.data(), KVD, D, h.data(), k.data());
        llama_matvec(L.wv.data(), KVD, D, h.data(), v.data());
        llama_rope(q.data(), H, HD, pos, m.rope_base);
        llama_rope(k.data(), KVH, HD, pos, m.rope_base);
        std::copy(k.begin(), k.end(), m.kc[l].begin() + static_cast<size_t>(pos) * KVD);
        std::copy(v.begin(), v.end(), m.vc[l].begin() + static_cast<size_t>(pos) * KVD);

        for (int hd = 0; hd < H; hd++) {
            const float* qh = q.data() + static_cast<size_t>(hd) * HD;
            const int kvh = hd / group;
            for (int t = 0; t <= pos; t++) {
                const float* kt = m.kc[l].data() + static_cast<size_t>(t) * KVD + static_cast<size_t>(kvh) * HD;
                float s = 0.0f;
                for (int d = 0; d < HD; d++) s += qh[d] * kt[d];
                scores[t] = s * inv_sqrt;
            }
            float mx = scores[0];
            for (int t = 1; t <= pos; t++) mx = std::max(mx, scores[t]);
            float sum = 0.0f;
            for (int t = 0; t <= pos; t++) { scores[t] = std::exp(scores[t] - mx); sum += scores[t]; }
            float* oh = att.data() + static_cast<size_t>(hd) * HD;
            for (int d = 0; d < HD; d++) oh[d] = 0.0f;
            for (int t = 0; t <= pos; t++) {
                const float w = scores[t] / sum;
                const float* vt = m.vc[l].data() + static_cast<size_t>(t) * KVD + static_cast<size_t>(kvh) * HD;
                for (int d = 0; d < HD; d++) oh[d] += w * vt[d];
            }
        }
        llama_matvec(L.wo.data(), D, D, att.data(), tmp.data());
        for (int i = 0; i < D; i++) x[i] += tmp[i];

        llama_rms_norm(x.data(), L.ffn_norm.data(), h.data(), D, m.eps);
        llama_matvec(L.w_gate.data(), FF, D, h.data(), g.data());
        llama_matvec(L.w_up.data(), FF, D, h.data(), u.data());
        for (int i = 0; i < FF; i++) {
            float gi = g[i];
            g[i] = (gi / (1.0f + std::exp(-gi))) * u[i];
        }
        llama_matvec(L.w_down.data(), D, FF, g.data(), ffo.data());
        for (int i = 0; i < D; i++) x[i] += ffo[i];
    }
    llama_rms_norm(x.data(), m.out_norm.data(), h.data(), D, m.eps);
    llama_matvec(m.out_w.data(), m.n_vocab, D, h.data(), logits);
}

// 0..: индекс модели; -1 ошибка (текст в pyai_last_error)
PYAI_API int pyai_llama_open(int gh) {
    PYAI_LOCK;
    GgufFile* g = get_gguf(gh);
    if (!g) { set_error("неверный дескриптор GGUF"); return -1; }
    auto arch = g->strs.find("general.architecture");
    if (arch == g->strs.end() || arch->second != "llama") { set_error("архитектура модели не llama"); return -1; }

    string err;
    int64_t v = 0;
    LlamaModel* m = new LlamaModel();
    auto fail = [&](const string& what) -> int { delete m; set_error("LLaMA: " + what); return -1; };

    if (!llama_int(g, "llama.embedding_length", v) || v <= 0) return fail("нет llama.embedding_length");
    m->dim = static_cast<int>(v);
    if (!llama_int(g, "llama.block_count", v) || v <= 0) return fail("нет llama.block_count");
    m->n_layer = static_cast<int>(v);
    if (!llama_int(g, "llama.attention.head_count", v) || v <= 0) return fail("нет llama.attention.head_count");
    m->n_head = static_cast<int>(v);
    m->n_head_kv = llama_int(g, "llama.attention.head_count_kv", v) && v > 0 ? static_cast<int>(v) : m->n_head;
    if (!llama_int(g, "llama.feed_forward_length", v) || v <= 0) return fail("нет llama.feed_forward_length");
    m->n_ff = static_cast<int>(v);
    m->n_ctx = llama_int(g, "llama.context_length", v) && v > 0 ? static_cast<int>(v) : 2048;
    auto eps = g->floats.find("llama.attention.layer_norm_rms_epsilon");
    if (eps != g->floats.end()) m->eps = static_cast<float>(eps->second);
    auto base = g->floats.find("llama.rope.freq_base");
    if (base != g->floats.end()) m->rope_base = static_cast<float>(base->second);

    if (m->dim % m->n_head != 0) return fail("dim не делится на число голов");
    if (m->n_head % m->n_head_kv != 0) return fail("число голов не делится на число KV-голов");
    m->head_dim = m->dim / m->n_head;
    if (m->head_dim % 2 != 0) return fail("размер головы должен быть чётным");
    const int KVD = m->n_head_kv * m->head_dim;

    const GgufTensor* emb = find_tensor(g, "token_embd.weight");
    if (!emb || emb->ndims < 2 || static_cast<int>(emb->dims[0]) != m->dim) return fail("нет token_embd.weight нужной формы");
    m->n_vocab = static_cast<int>(emb->dims[1]);
    if (!llama_load_matrix(g, "token_embd.weight", m->n_vocab, m->dim, m->tok_emb, err)) return fail(err);
    if (!llama_load_matrix(g, "output_norm.weight", 1, m->dim, m->out_norm, err)) return fail(err);
    if (find_tensor(g, "output.weight")) {
        if (!llama_load_matrix(g, "output.weight", m->n_vocab, m->dim, m->out_w, err)) return fail(err);
    } else {
        m->out_w = m->tok_emb;   // связанные эмбеддинги
    }

    m->layers.resize(m->n_layer);
    for (int l = 0; l < m->n_layer; l++) {
        const string p = "blk." + std::to_string(l) + ".";
        LlamaLayer& L = m->layers[l];
        if (!llama_load_matrix(g, p + "attn_norm.weight", 1, m->dim, L.attn_norm, err) ||
            !llama_load_matrix(g, p + "ffn_norm.weight", 1, m->dim, L.ffn_norm, err) ||
            !llama_load_matrix(g, p + "attn_q.weight", m->dim, m->dim, L.wq, err) ||
            !llama_load_matrix(g, p + "attn_k.weight", KVD, m->dim, L.wk, err) ||
            !llama_load_matrix(g, p + "attn_v.weight", KVD, m->dim, L.wv, err) ||
            !llama_load_matrix(g, p + "attn_output.weight", m->dim, m->dim, L.wo, err) ||
            !llama_load_matrix(g, p + "ffn_gate.weight", m->n_ff, m->dim, L.w_gate, err) ||
            !llama_load_matrix(g, p + "ffn_up.weight", m->n_ff, m->dim, L.w_up, err) ||
            !llama_load_matrix(g, p + "ffn_down.weight", m->dim, m->n_ff, L.w_down, err)) {
            return fail(err);
        }
    }

    const int KVDfull = KVD;
    m->kc.assign(m->n_layer, vector<float>(static_cast<size_t>(m->n_ctx) * KVDfull, 0.0f));
    m->vc.assign(m->n_layer, vector<float>(static_cast<size_t>(m->n_ctx) * KVDfull, 0.0f));
    g_llama.push_back(m);
    return static_cast<int>(g_llama.size()) - 1;
}

PYAI_API int pyai_llama_close(int mh) {
    PYAI_LOCK;
    LlamaModel* m = get_llama(mh);
    if (!m) return -1;
    delete m;
    g_llama[mh] = nullptr;
    return 0;
}

// Размеры модели. Возвращает 0 или -1.
PYAI_API int pyai_llama_info(int mh, int* vocab, int* dim, int* n_layer, int* n_ctx) {
    PYAI_LOCK;
    LlamaModel* m = get_llama(mh);
    if (!m) return -1;
    if (vocab) *vocab = m->n_vocab;
    if (dim) *dim = m->dim;
    if (n_layer) *n_layer = m->n_layer;
    if (n_ctx) *n_ctx = m->n_ctx;
    return 0;
}

PYAI_API int pyai_llama_reset(int mh) {
    PYAI_LOCK;
    LlamaModel* m = get_llama(mh);
    if (!m) return -1;
    m->pos = 0;
    return 0;
}

// Добавляет токен в контекст и записывает логиты следующего токена.
// Возвращает размер словаря или код ошибки: -1 модель, -2 токен вне словаря, -3 буфер мал, -4 контекст полон.
PYAI_API int pyai_llama_step(int mh, int token, float* logits, int capacity) {
    PYAI_LOCK;
    LlamaModel* m = get_llama(mh);
    if (!m) { set_error("неверная модель LLaMA"); return -1; }
    if (token < 0 || token >= m->n_vocab) { set_error("токен вне словаря"); return -2; }
    if (!logits || capacity < m->n_vocab) { set_error("буфер логитов мал"); return -3; }
    if (m->pos >= m->n_ctx) { set_error("контекст переполнен, вызовите reset"); return -4; }
    llama_forward_one(*m, token, logits);
    m->pos++;
    return m->n_vocab;
}
