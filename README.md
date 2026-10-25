# oracle

**oracle** runs ONNX models from Jello programs. Give it a model, trained in PyTorch, scikit-learn or anywhere else that exports ONNX, and some tensors, and it gives back the model's answers. Underneath is [ONNX Runtime](https://onnxruntime.ai), Microsoft's inference engine, which oracle wraps in a `Session` with typed `Tensor`s. It also fits small linear models in Jello itself, for tabular data that needs no more.

**Version:** 0.1.0

```jello
import { open } from oracle.Session;
import { fromF32 } from oracle.Tensor;

let session = open("fixtures/identity.onnx");
let output = session.runOne(fromF32("X", [1, 4], [1.0f32, 2.0f32, 3.0f32, 4.0f32]));
output.toF32()                         // [1.0, 2.0, 3.0, 4.0]
```

## Install

Add oracle to your project's `jello.json`:

```json
"dependencies": {
  "oracle": {"github": "Lazarus404/oracle", "tag": "0.1.0"}
}
```

Then fetch oracle and build its native library, which needs a C compiler:

```sh
jelloc deps.get
packages/oracle/build.sh
```

oracle needs ONNX Runtime 1.20 or later. `build.sh` uses one it finds through `pkg-config`, under `ONNXRUNTIME_ROOT`, in `packages/oracle/third_party/onnxruntime` or, on macOS, from Homebrew (`brew install onnxruntime`). When it finds none, it downloads ONNX Runtime 1.20.1 for your system from [its releases](https://github.com/microsoft/onnxruntime/releases), checks the archive against a pinned SHA-256, and unpacks it into `packages/oracle/third_party/onnxruntime`; releases are published for macOS (arm64 and x86_64), Linux (x64 and aarch64) and Windows (x64 and arm64).

`jelloc run` and `jelloc test` find the library in `packages/oracle/jdll/` on their own.

## What you get

| Module | Gives |
|--------|-------|
| `oracle.Session` | `open`, `openBytes` and `withSession`; a `Session`'s `inputs`, `outputs`, `run`, `runOne` and `close`; `Provider`, `Options`, `availableProviders` |
| `oracle.Tensor` | `Tensor`, `DType`, `TensorInfo`; `fromF32` and its kin, `toF32` and its kin; `named`, `argmax`, `softmax`; the wire format, `encodeAll` and `decodeAll` |
| `oracle.Infer` | `infer`, `inferAll`, `inferBytes`, `inferAllBytes`: open, run and close in one call |
| `oracle.Registry` | `Registry`: models by id |
| `oracle.Rows` | rows of features and a last label or target column |
| `oracle.Train` | `Linear`: a linear classifier or regression, fitted in Jello, saved as text |
| `oracle.Meta` | `version()` |

Errors a program can do something about, such as a model that will not load or an input of the wrong shape, throw Bytes that say what went wrong; see [Sessions](docs/sessions.md).

## Documentation

The [guide](docs/README.md) starts at the beginning and covers everything:

| Guide | Covers |
|-------|--------|
| [Getting started](docs/getting-started.md) | Installing ONNX Runtime and oracle, and a first inference |
| [Sessions](docs/sessions.md) | Opening, running and closing models, and one-shot inference |
| [Tensors](docs/tensors.md) | Element types, shapes, making and reading tensors |
| [Providers and threads](docs/providers.md) | Where and on how many threads a model runs |
| [The registry](docs/registry.md) | Models by id |
| [Training](docs/training.md) | Rows, and the `Linear` model fitted in Jello |
| [From training to inference](docs/training-and-inference.md) | Fitting, exporting to ONNX, and running the result |
| [The wire format](docs/bytes.md) | How tensors cross to native code |
| [Building on oracle](docs/integration.md) | Packages that use oracle, natives of their own included |
| [How it works](docs/architecture.md) | The native library, handles, blocking calls and threads |
| [Reference](docs/modules.md) | Every type and function |
| [Testing](docs/testing.md) | Running the tests, and the fixtures |

## Development

```sh
./build.sh      # builds jdll/oracle.jdll
./test.sh       # builds, then runs the unit tests, the examples and the programs
```

Both need Jello's `jelloc` and `jello` on `PATH`, and nothing else: `build.sh` downloads ONNX Runtime into `third_party/onnxruntime` when it finds it nowhere else. The examples in `examples/` run as tests, so they always work as written.

## Licence

The oracle library is under the BSD 3-Clause licence. ONNX Runtime is Microsoft's, under the MIT licence, and is not part of this package: you install it yourself, and its licence and third-party notices come with it.
