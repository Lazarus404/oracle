/* SPDX-License-Identifier: BSD-3-Clause */
/**
 * @file oracle.c
 * @brief ONNX Runtime inference for Jello.
 *
 * A session is a handle whose payload holds an ONNX Runtime session; it stays in the process
 * that opened it, so its class has no `retain`. Opening and running are blocking exports: they
 * read files and do the inference on a thread of the VM's blocking pool.
 *
 * Tensors cross the border in one encoding, the wire format, used for a run's inputs and its
 * outputs alike. All numbers are little-endian, and every field starts at a multiple of 4 bytes:
 *
 *   u32 count                      the number of tensors, then for each:
 *   u32 name_len, name             the name's bytes, then zero bytes to a multiple of 4
 *   u32 dtype                      ORACLE_DTYPE_*
 *   u32 rank, i32 dims[rank]       the shape
 *   u32 data_len, data             the elements, packed, then zero bytes to a multiple of 4
 *
 * A run answers a u32 status first: RUN_OK and the outputs in the wire format, or RUN_ERROR and
 * the message saying why ONNX Runtime refused the inputs, for the Jello side to throw.
 */

#include <jello/jdll.h>

#include <onnxruntime_c_api.h>

#if defined(__APPLE__) && defined(__has_include)
#if __has_include(<coreml_provider_factory.h>)
#include <coreml_provider_factory.h>
#define ORACLE_HAVE_COREML 1
#endif
#endif

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#include <windows.h>
#else
#include <pthread.h>
#endif

/** Element types, as the wire format and oracle.Tensor number them; 0 is any other. */
enum {
  ORACLE_DTYPE_OTHER = 0,
  ORACLE_DTYPE_F32 = 1,
  ORACLE_DTYPE_F64 = 2,
  ORACLE_DTYPE_I32 = 3,
  ORACLE_DTYPE_I64 = 4,
  ORACLE_DTYPE_U8 = 5,
};

/** Execution providers, as oracle.Session numbers them. */
enum { PROVIDER_CPU = 0, PROVIDER_CUDA = 1, PROVIDER_COREML = 2 };

/** The status that starts a run's answer. */
enum { RUN_OK = 0, RUN_ERROR = 1 };

/* ---------------------------------------------------------------------------------------------
 * ONNX Runtime, started once per process
 * ------------------------------------------------------------------------------------------- */

static const OrtApi* ort;
static OrtEnv* env;
static char start_error[256];

/**
 * Finds the API and makes the one environment; on failure, says why in start_error. ONNX
 * Runtime logs only fatal errors: every other error comes back to the caller, which throws it.
 */
static void start(void) {
  const OrtApiBase* base = OrtGetApiBase();
  ort = base ? base->GetApi(ORT_API_VERSION) : NULL;
  if (!ort) {
    snprintf(start_error, sizeof start_error,
             "ONNX Runtime %s does not offer the API this library was built for",
             base ? base->GetVersionString() : "(unknown)");
    return;
  }
  OrtStatus* status = ort->CreateEnv(ORT_LOGGING_LEVEL_FATAL, "oracle", &env);
  if (status) {
    snprintf(start_error, sizeof start_error, "cannot start ONNX Runtime: %s",
             ort->GetErrorMessage(status));
    ort->ReleaseStatus(status);
    env = NULL;
  }
}

#if defined(_WIN32)
static INIT_ONCE started = INIT_ONCE_STATIC_INIT;

static BOOL CALLBACK start_once(PINIT_ONCE once, PVOID param, PVOID* context) {
  (void)once;
  (void)param;
  (void)context;
  start();
  return TRUE;
}
#else
static pthread_once_t started = PTHREAD_ONCE_INIT;
#endif

/** Starts ONNX Runtime if no call has yet; 0, failing the call, when it cannot start. */
static int ready(jdlo_ctx* c) {
#if defined(_WIN32)
  InitOnceExecuteOnce(&started, start_once, NULL, NULL);
#else
  pthread_once(&started, start);
#endif
  if (!env) {
    jdl_fail(c, start_error);
    return 0;
  }
  return 1;
}

/* ---------------------------------------------------------------------------------------------
 * Little-endian numbers and a growing buffer
 * ------------------------------------------------------------------------------------------- */

static uint32_t read_u32(const uint8_t* p) {
  return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}

/** Bytes written in order, which grow as needed; `failed` once memory runs out. */
typedef struct buffer {
  uint8_t* data;
  size_t len;
  size_t cap;
  int failed;
} buffer;

/** Room for N more bytes; NULL once memory has run out. */
static uint8_t* buffer_grow(buffer* b, size_t n) {
  if (b->failed) return NULL;
  if (b->len + n > b->cap) {
    size_t cap = b->cap ? b->cap : 256;
    while (cap < b->len + n) cap *= 2;
    uint8_t* data = realloc(b->data, cap);
    if (!data) {
      b->failed = 1;
      return NULL;
    }
    b->data = data;
    b->cap = cap;
  }
  uint8_t* at = b->data + b->len;
  b->len += n;
  return at;
}

static void put_u32(buffer* b, uint32_t v) {
  uint8_t* p = buffer_grow(b, 4);
  if (!p) return;
  for (int i = 0; i < 4; i++) p[i] = (uint8_t)(v >> (8 * i));
}

static void put_bytes(buffer* b, const void* data, size_t len) {
  uint8_t* p = buffer_grow(b, len);
  if (p && len) memcpy(p, data, len);
}

/** Zero bytes up to the next multiple of 4. */
static void put_pad(buffer* b) {
  static const uint8_t zeros[4] = {0};
  put_bytes(b, zeros, (4 - b->len % 4) % 4);
}

/** Returns the buffer as Bytes, failing the call when memory ran out or it is too long. */
static void return_buffer(jdlo_ctx* c, buffer* b) {
  if (b->failed) {
    jdl_fail(c, "out of memory");
  } else if (b->len > UINT32_MAX) {
    jdl_fail(c, "the answer is over 4 GiB");
  } else {
    jdl_return_bytes_copy(c, b->data, (uint32_t)b->len);
  }
  free(b->data);
}

/* ---------------------------------------------------------------------------------------------
 * Element types
 * ------------------------------------------------------------------------------------------- */

static ONNXTensorElementDataType ort_type(uint32_t dtype) {
  switch (dtype) {
    case ORACLE_DTYPE_F32: return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    case ORACLE_DTYPE_F64: return ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE;
    case ORACLE_DTYPE_I32: return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32;
    case ORACLE_DTYPE_I64: return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
    case ORACLE_DTYPE_U8: return ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
    default: return ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
  }
}

static uint32_t oracle_type(ONNXTensorElementDataType type) {
  switch (type) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT: return ORACLE_DTYPE_F32;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE: return ORACLE_DTYPE_F64;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32: return ORACLE_DTYPE_I32;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64: return ORACLE_DTYPE_I64;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8: return ORACLE_DTYPE_U8;
    default: return ORACLE_DTYPE_OTHER;
  }
}

/** The bytes of one element; 0 for a type oracle does not pass. */
static size_t element_size(uint32_t dtype) {
  switch (dtype) {
    case ORACLE_DTYPE_F32: case ORACLE_DTYPE_I32: return 4;
    case ORACLE_DTYPE_F64: case ORACLE_DTYPE_I64: return 8;
    case ORACLE_DTYPE_U8: return 1;
    default: return 0;
  }
}

/** A dimension as the wire format holds it: -1 for one the model leaves open. */
static int32_t wire_dim(int64_t dim) {
  return dim < 0 ? -1 : dim > INT32_MAX ? INT32_MAX : (int32_t)dim;
}

/* ---------------------------------------------------------------------------------------------
 * Sessions
 * ------------------------------------------------------------------------------------------- */

/** An ONNX Runtime session; `session` is NULL once it is closed. */
typedef struct oracle_session {
  OrtSession* session;
} oracle_session;

/** Frees a session's payload, when no handle holds it any more. */
static void session_finalize(void* payload) {
  oracle_session* s = payload;
  if (s->session) ort->ReleaseSession(s->session);
  free(s);
}

static const jello_jdll_handle_class SESSION = {"oracle session", session_finalize, NULL};

/** The open session of argument 0, or NULL once the call has failed. */
static oracle_session* arg_session(jdlo_ctx* c) {
  oracle_session* s = jdl_arg_handle(c, 0, &SESSION);
  if (s && !s->session) {
    jdl_fail(c, "the session is closed");
    return NULL;
  }
  return s;
}

/** Whether STATUS is success; frees it when it is not. */
static int succeeded(OrtStatus* status) {
  if (!status) return 1;
  ort->ReleaseStatus(status);
  return 0;
}

/** Returns STATUS's message, after WHAT, as Bytes for the Jello side to throw; frees STATUS. */
static void return_error(jdlo_ctx* c, const char* what, OrtStatus* status) {
  char text[1024];
  snprintf(text, sizeof text, "%s: %s", what, ort->GetErrorMessage(status));
  ort->ReleaseStatus(status);
  jdl_return_bytes_copy(c, (const uint8_t*)text, (uint32_t)strlen(text));
}

/** Returns MESSAGE as Bytes for the Jello side to throw. */
static void return_message(jdlo_ctx* c, const char* message) {
  jdl_return_bytes_copy(c, (const uint8_t*)message, (uint32_t)strlen(message));
}

/**
 * Session options for a provider and a number of threads, 0 leaving the choice to ONNX
 * Runtime; NULL, having returned the reason, when the provider cannot be had.
 */
static OrtSessionOptions* make_options(jdlo_ctx* c, int32_t provider, int32_t threads) {
  OrtSessionOptions* options = NULL;
  OrtStatus* status = ort->CreateSessionOptions(&options);
  if (!status) status = ort->SetIntraOpNumThreads(options, threads < 0 ? 0 : threads);
  if (status) {
    if (options) ort->ReleaseSessionOptions(options);
    return_error(c, "cannot make session options", status);
    return NULL;
  }
  if (provider == PROVIDER_CUDA) {
    OrtCUDAProviderOptions cuda;
    memset(&cuda, 0, sizeof cuda);
    status = ort->SessionOptionsAppendExecutionProvider_CUDA(options, &cuda);
  } else if (provider == PROVIDER_COREML) {
#ifdef ORACLE_HAVE_COREML
    status = OrtSessionOptionsAppendExecutionProvider_CoreML(options, COREML_FLAG_USE_NONE);
#else
    ort->ReleaseSessionOptions(options);
    return_message(c, "the CoreML provider is not available here");
    return NULL;
#endif
  }
  if (status) {
    ort->ReleaseSessionOptions(options);
    return_error(c, "the provider is not available", status);
    return NULL;
  }
  return options;
}

/** The size of the file at PATH, for the collector's estimate; 0 when it cannot be read. */
static uint32_t file_size(const char* path) {
  FILE* f = fopen(path, "rb");
  if (!f) return 0;
  long size = fseek(f, 0, SEEK_END) == 0 ? ftell(f) : 0;
  fclose(f);
  return size <= 0 ? 0 : size > (long)UINT32_MAX ? UINT32_MAX : (uint32_t)size;
}

/** Returns SESSION as a handle, or fails the call when memory runs out. */
static void return_session(jdlo_ctx* c, OrtSession* session, uint32_t size) {
  oracle_session* s = malloc(sizeof *s);
  if (!s) {
    ort->ReleaseSession(session);
    jdl_fail(c, "out of memory");
    return;
  }
  s->session = session;
  jdl_return_handle(c, &SESSION, s, (uint32_t)sizeof *s + size);
}

/**
 * Opens the model at a path: arguments are the path, the provider and the number of threads.
 * A session, or Bytes saying why the model will not open.
 */
static void session_open(jdlo_ctx* c) {
  if (!ready(c)) return;
  const uint8_t* data = jdl_arg_bytes_data(c, 0);
  uint32_t len = jdl_arg_bytes_len(c, 0);
  if (len == 0 || memchr(data, 0, len)) {
    return_message(c, "the path is empty or holds a zero byte");
    return;
  }
  char* path = malloc((size_t)len + 1);
  if (!path) {
    jdl_fail(c, "out of memory");
    return;
  }
  memcpy(path, data, len);
  path[len] = 0;
  OrtSessionOptions* options = make_options(c, jdl_arg_i32(c, 1), jdl_arg_i32(c, 2));
  if (!options) {
    free(path);
    return;
  }
  OrtSession* session = NULL;
  OrtStatus* status;
#if defined(_WIN32)
  int wide_len = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, NULL, 0);
  wchar_t* wide = wide_len > 0 ? malloc((size_t)wide_len * sizeof *wide) : NULL;
  if (!wide) {
    free(path);
    ort->ReleaseSessionOptions(options);
    return_message(c, "the path is not UTF-8");
    return;
  }
  MultiByteToWideChar(CP_UTF8, 0, path, -1, wide, wide_len);
  status = ort->CreateSession(env, wide, options, &session);
  free(wide);
#else
  status = ort->CreateSession(env, path, options, &session);
#endif
  ort->ReleaseSessionOptions(options);
  if (status) {
    free(path);
    return_error(c, "cannot load the model", status);
    return;
  }
  uint32_t size = file_size(path);
  free(path);
  return_session(c, session, size);
}

/**
 * Opens a model held in Bytes: arguments are the model, the provider and the number of
 * threads. A session, or Bytes saying why the model will not open.
 */
static void session_open_bytes(jdlo_ctx* c) {
  if (!ready(c)) return;
  const uint8_t* model = jdl_arg_bytes_data(c, 0);
  uint32_t len = jdl_arg_bytes_len(c, 0);
  OrtSessionOptions* options = make_options(c, jdl_arg_i32(c, 1), jdl_arg_i32(c, 2));
  if (!options) return;
  OrtSession* session = NULL;
  OrtStatus* status = ort->CreateSessionFromArray(env, model, len, options, &session);
  ort->ReleaseSessionOptions(options);
  if (status) {
    return_error(c, "cannot load the model", status);
    return;
  }
  return_session(c, session, len);
}

/** Frees a session now, rather than when its handle is collected. */
static void session_close(jdlo_ctx* c) {
  oracle_session* s = jdl_arg_handle(c, 0, &SESSION);
  if (s && s->session) {
    ort->ReleaseSession(s->session);
    s->session = NULL;
  }
}

/** Puts the name, type and shape of input or output I of a session; 0 when ONNX Runtime fails. */
static int put_info(buffer* b, OrtSession* session, OrtAllocator* alloc, int input, size_t i) {
  char* name = NULL;
  OrtTypeInfo* info = NULL;
  OrtStatus* status = input ? ort->SessionGetInputName(session, i, alloc, &name)
                            : ort->SessionGetOutputName(session, i, alloc, &name);
  if (!status) {
    status = input ? ort->SessionGetInputTypeInfo(session, i, &info)
                   : ort->SessionGetOutputTypeInfo(session, i, &info);
  }
  if (status) {
    ort->ReleaseStatus(status);
    if (name) alloc->Free(alloc, name);
    return 0;
  }
  put_u32(b, (uint32_t)strlen(name));
  put_bytes(b, name, strlen(name));
  alloc->Free(alloc, name);

  /* A sequence or a map has no tensor info: it is another type, with no shape. */
  const OrtTensorTypeAndShapeInfo* tensor = NULL;
  ONNXTensorElementDataType type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
  size_t rank = 0;
  int64_t dims[64];
  int ok = 1;
  if (succeeded(ort->CastTypeInfoToTensorInfo(info, &tensor)) && tensor) {
    ok = succeeded(ort->GetTensorElementType(tensor, &type)) &&
         succeeded(ort->GetDimensionsCount(tensor, &rank)) && rank <= 64 &&
         succeeded(ort->GetDimensions(tensor, dims, rank));
  }
  ort->ReleaseTypeInfo(info);
  if (!ok) return 0;
  put_u32(b, oracle_type(type));
  put_u32(b, (uint32_t)rank);
  for (size_t d = 0; d < rank; d++) put_u32(b, (uint32_t)wire_dim(dims[d]));
  return ok;
}

/**
 * A session's inputs and then its outputs: u32 inputs, u32 outputs, and for each a u32 name
 * length, the name, a u32 dtype and a u32 rank with that many i32 dimensions, -1 for one the
 * model leaves open; nothing is padded.
 */
static void session_info(jdlo_ctx* c) {
  oracle_session* s = arg_session(c);
  if (!s) return;
  OrtAllocator* alloc = NULL;
  size_t inputs = 0, outputs = 0;
  OrtStatus* status = ort->GetAllocatorWithDefaultOptions(&alloc);
  if (!status) status = ort->SessionGetInputCount(s->session, &inputs);
  if (!status) status = ort->SessionGetOutputCount(s->session, &outputs);
  if (status) {
    ort->ReleaseStatus(status);
    jdl_fail(c, "cannot read the model's inputs and outputs");
    return;
  }
  buffer b = {0};
  put_u32(&b, (uint32_t)inputs);
  put_u32(&b, (uint32_t)outputs);
  int ok = 1;
  for (size_t i = 0; ok && i < inputs + outputs; i++) {
    ok = put_info(&b, s->session, alloc, i < inputs, i < inputs ? i : i - inputs);
  }
  if (!ok) {
    free(b.data);
    jdl_fail(c, "cannot read the model's inputs and outputs");
    return;
  }
  return_buffer(c, &b);
}

/** The tensors of a run: their names, NUL-terminated, and values, which it owns. */
typedef struct tensors {
  size_t count;
  char** names;
  OrtValue** values;
} tensors;

static int tensors_make(tensors* t, size_t count) {
  t->count = count;
  t->names = calloc(count ? count : 1, sizeof *t->names);
  t->values = calloc(count ? count : 1, sizeof *t->values);
  return t->names && t->values;
}

static void tensors_free(tensors* t) {
  for (size_t i = 0; t->names && t->values && i < t->count; i++) {
    free(t->names[i]);
    if (t->values[i]) ort->ReleaseValue(t->values[i]);
  }
  free(t->names);
  free(t->values);
}

/** A copy of LEN bytes at DATA with a NUL after them; NULL when memory runs out. */
static char* copy_name(const uint8_t* data, size_t len) {
  char* name = malloc(len + 1);
  if (name) {
    memcpy(name, data, len);
    name[len] = 0;
  }
  return name;
}

/**
 * Reads a run's inputs, in the wire format, into tensors that ONNX Runtime owns the memory of.
 * 0, having failed the call, when the request is malformed, which only a bug makes it; 0, having
 * returned the reason, when ONNX Runtime refuses a tensor.
 */
static int read_inputs(jdlo_ctx* c, const uint8_t* req, size_t len, OrtAllocator* alloc,
                       tensors* in) {
  size_t count = len < 4 ? 0 : read_u32(req), at = 4, i = 0;
  if (len < 4 || count > len / 4) {
    jdl_fail(c, "the run request is malformed");
    return 0;
  }
  if (!tensors_make(in, count)) {
    jdl_fail(c, "out of memory");
    return 0;
  }
  for (; i < count; i++) {
    if (at + 4 > len) break;
    size_t name_len = read_u32(req + at);
    at += 4;
    if (name_len > len - at) break;
    if (!(in->names[i] = copy_name(req + at, name_len))) {
      jdl_fail(c, "out of memory");
      return 0;
    }
    at += (name_len + 3) / 4 * 4;
    if (at + 8 > len) break;
    uint32_t dtype = read_u32(req + at), rank = read_u32(req + at + 4);
    at += 8;
    if (element_size(dtype) == 0 || rank > 64 || at + 4 * (size_t)rank + 4 > len) break;
    int64_t dims[64];
    size_t elements = 1;
    int bad = 0;
    for (uint32_t d = 0; d < rank; d++) {
      int32_t dim = (int32_t)read_u32(req + at + 4 * d);
      bad |= dim < 0 || (dim > 0 && elements > SIZE_MAX / (size_t)dim);
      dims[d] = dim;
      if (!bad) elements *= (size_t)dim;
    }
    at += 4 * (size_t)rank;
    size_t data_len = read_u32(req + at);
    at += 4;
    if (bad || data_len > len - at || data_len != elements * element_size(dtype)) break;
    OrtStatus* status = ort->CreateTensorAsOrtValue(alloc, dims, rank, ort_type(dtype),
                                                    &in->values[i]);
    void* data = NULL;
    if (!status) status = ort->GetTensorMutableData(in->values[i], &data);
    if (status) {
      return_error(c, "cannot make an input tensor", status);
      return 0;
    }
    if (data_len) memcpy(data, req + at, data_len);
    at += (data_len + 3) / 4 * 4;
  }
  if (i < count || at != len) {
    jdl_fail(c, "the run request is malformed");
    return 0;
  }
  return 1;
}

/** Puts output tensor VALUE named NAME in the wire format; a message when it cannot be read. */
static const char* put_output(buffer* b, const char* name, OrtValue* value) {
  OrtTensorTypeAndShapeInfo* info = NULL;
  OrtStatus* status = ort->GetTensorTypeAndShape(value, &info);
  if (status) {
    ort->ReleaseStatus(status);
    return "an output is not a tensor, which oracle cannot read";
  }
  ONNXTensorElementDataType type = ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
  size_t rank = 0, elements = 0;
  int64_t dims[64];
  void* data = NULL;
  int ok = succeeded(ort->GetTensorElementType(info, &type)) &&
           succeeded(ort->GetDimensionsCount(info, &rank)) && rank <= 64 &&
           succeeded(ort->GetDimensions(info, dims, rank)) &&
           succeeded(ort->GetTensorShapeElementCount(info, &elements));
  ort->ReleaseTensorTypeAndShapeInfo(info);
  uint32_t dtype = oracle_type(type);
  if (!ok) return "cannot read an output tensor's shape";
  if (dtype == ORACLE_DTYPE_OTHER) return "an output has an element type oracle cannot read";
  if (elements && !succeeded(ort->GetTensorMutableData(value, &data))) {
    return "cannot read an output tensor";
  }
  size_t name_len = strlen(name), data_len = elements * element_size(dtype);
  if (data_len > UINT32_MAX) return "an output is over 4 GiB";
  put_u32(b, (uint32_t)name_len);
  put_bytes(b, name, name_len);
  put_pad(b);
  put_u32(b, dtype);
  put_u32(b, (uint32_t)rank);
  for (size_t d = 0; d < rank; d++) put_u32(b, (uint32_t)wire_dim(dims[d]));
  put_u32(b, (uint32_t)data_len);
  put_bytes(b, data, data_len);
  put_pad(b);
  return NULL;
}

/** Returns a failed run's answer: RUN_ERROR and MESSAGE. */
static void return_run_error(jdlo_ctx* c, const char* message) {
  buffer b = {0};
  put_u32(&b, RUN_ERROR);
  put_bytes(&b, message, strlen(message));
  return_buffer(c, &b);
}

/** The names of all a session's outputs, into OUT; 0 when ONNX Runtime fails. */
static int all_outputs(OrtSession* session, tensors* out) {
  OrtAllocator* alloc = NULL;
  size_t count = 0;
  OrtStatus* status = ort->GetAllocatorWithDefaultOptions(&alloc);
  if (!status) status = ort->SessionGetOutputCount(session, &count);
  if (status || !tensors_make(out, count)) {
    if (status) ort->ReleaseStatus(status);
    return 0;
  }
  for (size_t i = 0; i < count; i++) {
    char* name = NULL;
    if ((status = ort->SessionGetOutputName(session, i, alloc, &name))) {
      ort->ReleaseStatus(status);
      return 0;
    }
    out->names[i] = copy_name((const uint8_t*)name, strlen(name));
    alloc->Free(alloc, name);
    if (!out->names[i]) return 0;
  }
  return 1;
}

/** The outputs named in NAMES, each ending in a zero byte, into OUT; 0 when memory runs out. */
static int named_outputs(const uint8_t* names, size_t len, tensors* out) {
  size_t count = 0;
  for (size_t i = 0; i < len; i++) count += names[i] == 0;
  if (!tensors_make(out, count)) return 0;
  for (size_t i = 0, at = 0; i < count; i++) {
    size_t name_len = strlen((const char*)names + at);
    if (!(out->names[i] = copy_name(names + at, name_len))) return 0;
    at += name_len + 1;
  }
  return 1;
}

/**
 * Runs a session: arguments are the session, the inputs in the wire format, and the names of
 * the outputs wanted, each ending in a zero byte, or nothing for every output. The answer is
 * RUN_OK and the outputs in the wire format, in the order asked for, or RUN_ERROR and why ONNX
 * Runtime refused the inputs.
 */
static void session_run(jdlo_ctx* c) {
  oracle_session* s = arg_session(c);
  if (!s) return;
  const uint8_t* names = jdl_arg_bytes_data(c, 2);
  uint32_t names_len = jdl_arg_bytes_len(c, 2);
  if (names_len && names[names_len - 1] != 0) {
    jdl_fail(c, "the output names are malformed");
    return;
  }
  OrtAllocator* alloc = NULL;
  OrtStatus* status = ort->GetAllocatorWithDefaultOptions(&alloc);
  if (status) {
    ort->ReleaseStatus(status);
    jdl_fail(c, "cannot find ONNX Runtime's allocator");
    return;
  }
  tensors in = {0}, out = {0};
  if (!read_inputs(c, jdl_arg_bytes_data(c, 1), jdl_arg_bytes_len(c, 1), alloc, &in)) {
    tensors_free(&in);
    return;
  }
  int listed = names_len ? named_outputs(names, names_len, &out) : all_outputs(s->session, &out);
  if (!listed) {
    tensors_free(&in);
    tensors_free(&out);
    jdl_fail(c, "cannot list the outputs");
    return;
  }
  status = ort->Run(s->session, NULL, (const char* const*)in.names,
                    (const OrtValue* const*)in.values, in.count, (const char* const*)out.names,
                    out.count, out.values);
  tensors_free(&in);
  if (status) {
    char text[1024];
    snprintf(text, sizeof text, "%s", ort->GetErrorMessage(status));
    ort->ReleaseStatus(status);
    tensors_free(&out);
    return_run_error(c, text);
    return;
  }
  buffer b = {0};
  put_u32(&b, RUN_OK);
  put_u32(&b, (uint32_t)out.count);
  const char* refused = NULL;
  for (size_t i = 0; !refused && i < out.count; i++) {
    refused = put_output(&b, out.names[i], out.values[i]);
  }
  tensors_free(&out);
  if (refused) {
    free(b.data);
    return_run_error(c, refused);
    return;
  }
  return_buffer(c, &b);
}

/** The execution providers this ONNX Runtime offers, each name ending in a zero byte. */
static void providers(jdlo_ctx* c) {
  if (!ready(c)) return;
  char** names = NULL;
  int count = 0;
  OrtStatus* status = ort->GetAvailableProviders(&names, &count);
  if (status) {
    ort->ReleaseStatus(status);
    jdl_fail(c, "cannot list the execution providers");
    return;
  }
  buffer b = {0};
  for (int i = 0; i < count; i++) put_bytes(&b, names[i], strlen(names[i]) + 1);
  status = ort->ReleaseAvailableProviders(names, count);
  if (status) ort->ReleaseStatus(status);
  return_buffer(c, &b);
}

static const jello_jdll_export EXPORTS[] = {
    {"providers", providers, JELLO_T_BYTES, 0, {0}, 0},
    {"session_open", session_open, JELLO_T_DYNAMIC, 3, {JELLO_T_BYTES, JELLO_T_I32, JELLO_T_I32},
     JELLO_JDLL_BLOCKING},
    {"session_open_bytes", session_open_bytes, JELLO_T_DYNAMIC, 3,
     {JELLO_T_BYTES, JELLO_T_I32, JELLO_T_I32}, JELLO_JDLL_BLOCKING},
    {"session_close", session_close, JELLO_T_VOID, 1, {JELLO_T_DYNAMIC}, 0},
    {"session_info", session_info, JELLO_T_BYTES, 1, {JELLO_T_DYNAMIC}, 0},
    {"session_run", session_run, JELLO_T_BYTES, 3, {JELLO_T_DYNAMIC, JELLO_T_BYTES, JELLO_T_BYTES},
     JELLO_JDLL_BLOCKING},
};

JELLO_JDLL_LIBRARY(oracle, EXPORTS);
