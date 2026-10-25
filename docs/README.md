# The oracle guide

oracle runs ONNX models from Jello, on ONNX Runtime. These pages explain it from the beginning; read them in order, or go straight to the one you need.

1. [Getting started](getting-started.md): install ONNX Runtime and oracle, and run a first model.
2. [Sessions](sessions.md): open a model, run it, read its outputs, and close it; one-shot inference.
3. [Tensors](tensors.md): element types and shapes, and making and reading tensors.
4. [Providers and threads](providers.md): running on the processor or a GPU, and on how many threads.
5. [The registry](registry.md): naming models once and opening them by id.
6. [Training](training.md): rows of tabular data, and the linear model oracle fits in Jello.
7. [From training to inference](training-and-inference.md): fitting a model, exporting it to ONNX, and running the result.
8. [The wire format](bytes.md): how tensors cross to native code, byte by byte.
9. [Building on oracle](integration.md): packages that use oracle, natives of their own included.
10. [How it works](architecture.md): the native library underneath, handles, blocking calls and threads.
11. [Reference](modules.md): every type and function on one page.
12. [Testing](testing.md): how oracle is tested, and how to run the tests.

Back to the [README](../README.md).
