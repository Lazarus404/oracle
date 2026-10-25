# Providers and threads

ONNX Runtime runs a model through an *execution provider*: its own kernels on the processor, or a GPU's. How a session runs is given by its `Options`, from `oracle.Session`:

```jello
import { Provider, defaultOptions, availableProviders } from oracle.Session;
import type { Options } from oracle.Session;
```

| Field | Type | Means |
|-------|------|-------|
| `provider` | `Provider` | `Provider.Cpu`, `Provider.Cuda` or `Provider.CoreML` |
| `threads` | `I32` | how many threads one run may use; 0 leaves the choice to ONNX Runtime |

`defaultOptions()` is `{ provider: Provider.Cpu, threads: 1 }`, which `open` and the other openers use when given no options. One thread keeps a run from competing with the program's own processes; give more for a large model.

```jello
// expect: [1.0, 2.0, 3.0, 4.0]
import { open, Provider } from oracle.Session;
import { fromF32 } from oracle.Tensor;

let session = open("fixtures/identity.onnx", { provider: Provider.Cpu, threads: 0 });
Std.string(session.runOne(fromF32("X", [1, 4], [1.0f32, 2.0f32, 3.0f32, 4.0f32])).toF32())
```

## GPUs

`Provider.Cuda` runs on an NVIDIA GPU, and needs a build of ONNX Runtime with CUDA, such as `onnxruntime-linux-x64-gpu`. `Provider.CoreML` runs through Apple's Core ML, on macOS. ONNX Runtime runs on the processor whatever parts of a model the provider cannot.

Opening a session with a provider this ONNX Runtime lacks throws, rather than quietly running on the processor. `availableProviders()` gives the names of those it has, such as `"CPUExecutionProvider"` and `"CoreMLExecutionProvider"`:

```jello
// expect: true
import { availableProviders } from oracle.Session;

Std.string(availableProviders().contains("CPUExecutionProvider"))
```

A negative `threads` throws.
