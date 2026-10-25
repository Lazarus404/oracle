# Getting started

## What you need

- Jello: `jelloc` and `jello` on your `PATH`.
- A C compiler, to build oracle's native library: `cc` on macOS and Linux, or llvm-mingw's `clang` on Windows (run `build.sh` from Git Bash there).
- ONNX Runtime 1.20 or later, which `build.sh` downloads for you when you have none.

## ONNX Runtime

`build.sh` looks for ONNX Runtime, in order:

1. through `pkg-config`, as `libonnxruntime`;
2. under `ONNXRUNTIME_ROOT`, a directory holding `include/` and `lib/`, such as an archive from [ONNX Runtime's releases](https://github.com/microsoft/onnxruntime/releases) unpacked;
3. in `third_party/onnxruntime`, beside `build.sh`;
4. on macOS, in Homebrew's prefix, after `brew install onnxruntime`.

When it finds none of them, it downloads the ONNX Runtime 1.20.1 release for your system and your compiler's architecture, such as `onnxruntime-linux-x64-1.20.1.tgz`, with `curl`, checks it against the SHA-256 pinned in `build.sh`, and unpacks it into `third_party/onnxruntime`, which later builds then find. The archive stays in `build/`. Releases are published for macOS (arm64 and x86_64), Linux (x64 and aarch64) and Windows (x64 and arm64); on Windows, `build.sh` also needs `unzip`. Elsewhere, install ONNX Runtime yourself and set `ONNXRUNTIME_ROOT` to it.

## Install

Add oracle to the `dependencies` of your project's `jello.json`:

```json
{
  "name": "answers",
  "version": "0.1.0",
  "dependencies": {
    "oracle": {"github": "Lazarus404/oracle", "tag": "0.1.0"}
  }
}
```

Fetch it, then build its native library, `oracle.jdll`:

```sh
jelloc deps.get
packages/oracle/build.sh
```

`build.sh` finds Jello's C headers through `JELLO_ROOT`, if you set it, or else beside the `jello` on your `PATH`. Set `CC` to choose another compiler. The library lands in `packages/oracle/jdll/`, where `jelloc run` and `jelloc test` look for it. It records where ONNX Runtime's library is, so a program finds it without `DYLD_LIBRARY_PATH` or `LD_LIBRARY_PATH`; on Windows, put `onnxruntime.dll`, in the `lib/` of the ONNX Runtime `build.sh` used, beside your program or on `PATH`.

## A first inference

oracle's `fixtures/identity.onnx` is the smallest model there is: it gives back its input, `X`, a 1 by 4 tensor of F32s, as its output, `Y`. Copy it into your project and put this in `src/Main.jello`:

```jello
import { open } from oracle.Session;
import { fromF32 } from oracle.Tensor;

let session = open("fixtures/identity.onnx");
let input = fromF32("X", [1, 4], [1.0f32, 2.0f32, 3.0f32, 4.0f32]);
let output = session.runOne(input);
session.close();
`${output.name} = ${output.toF32()}`
```

and run it:

```sh
$ jelloc run
Y = [1.0, 2.0, 3.0, 4.0]
```

`open` loads the model into ONNX Runtime and gives a `Session`. `fromF32` makes a tensor named `X`, of shape `[1, 4]`, from four numbers. `runOne` runs the model on one input and gives its first output, and `toF32` reads the output's numbers back.

When you are done with a session, `close` frees the model at once. You need not: a session nobody holds is freed when the garbage collector finds it.

## Next

[Sessions](sessions.md) covers opening and running models in full.
