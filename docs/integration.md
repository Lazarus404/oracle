# Building on oracle

oracle is meant to be built on: a package that scores data, runs experiments or trains models can depend on it and use its types in its own API.

## Depending on oracle

Add oracle to the package's `dependencies`, as an application does (see [Getting started](getting-started.md)). A package developed beside oracle, in the same parent directory, can find it there while both change, with `"package_paths": [".."]` in its `jello.json`.

Use oracle's types rather than your own: take and give `Tensor`, `Session` and `Linear`, and throw oracle's errors on, so that a program using both packages passes values between them as they are.

```jello
// expect: [1, 0]
import { open } from oracle.Session;
import type { Session } from oracle.Session;
import { fromF32, argmax } from oracle.Tensor;

// The class a classifier session gives each row of four features.
let classify = fn(session: Session, rows: Array<Array<F32>>): Array<I32> {
  rows.map(fn(row: Array<F32>): I32 { argmax(session.runOne(fromF32("X", [1, 4], row)).toF32()) })
};

let session = open("fixtures/linear.onnx");
Std.string(classify(session, [[0.1f32, 0.9f32, 0.0f32, 0.0f32], [0.9f32, 0.1f32, 0.0f32, 0.0f32]]))
```

`oracle.Rows` gives the shared reading of tabular rows, features then a last label column, so a package that holds such rows reads them as `Linear` does.

## Packages with natives of their own

A package with a native library of its own, say one that trains models on ONNX Runtime's training API, passes tensors to and from it in [the wire format](bytes.md):

- to give its natives tensors, it passes `encodeAll(tensors)` as a `Bytes` argument;
- to take tensors back, its natives return Bytes in the format, and it calls `decodeAll`, or `decodeFrom(raw, at)` when the tensors follow a header of its own.

Its natives load ONNX Runtime themselves; oracle's handles belong to oracle's library, so another library cannot use a `Session`. A model such a package writes out, such as an inference model exported after training, opens with oracle's `open` like any other.
