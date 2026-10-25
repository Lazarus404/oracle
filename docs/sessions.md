# Sessions

A `Session` is a model loaded into ONNX Runtime, ready to run. Everything here is in `oracle.Session`:

```jello
import { open, openBytes, withSession } from oracle.Session;
import type { Session } from oracle.Session;
```

## Opening a model

`open(path)` loads the ONNX file at `path`; `openBytes(model)` loads a model held in Bytes, say one read from an archive or fetched over the network. Both take [options](providers.md) as a second argument, and use `defaultOptions()` without it.

```jello
// expect: X DType.F32 [1, 4] -> Y DType.F32 [1, 4]
import { open, openBytes } from oracle.Session;
import { readText } from std.io.File;

let session = open("fixtures/identity.onnx");
let same = openBytes(readText("fixtures/identity.onnx"));
same.close();
let i = session.inputs[0];
let o = session.outputs[0];
`${i.name} ${i.dtype} ${i.shape} -> ${o.name} ${o.dtype} ${o.shape}`
```

A model that cannot be read or loaded throws, saying why:

```jello
// expect: Session.open: cannot load the model: Load model from missing.onnx failed:Load model missing.onnx failed. File doesn't exist
import { open } from oracle.Session;

try { open("missing.onnx"); "opened" } catch (e) { e as Bytes }
```

## What a model takes and gives

A session's `inputs` and `outputs` are arrays of `TensorInfo`, in the model's order: each has a `name`, a `dtype` and a `shape`. A dimension of -1 is one the model leaves open, typically the size of a batch, and a `dtype` of null is an element type oracle does not pass, such as strings. `inputNames()` and `outputNames()` give just the names.

## Running

`run(inputs)` runs the model on an array of [tensors](tensors.md), matched to the model's inputs by name, and gives its outputs in the model's order. Every input the model has must be given.

`run(inputs, outputs)` asks for only the outputs named, in that order, which can save ONNX Runtime work. `runOne(input)` runs a model of one input and gives its first output.

```jello
// expect: Y [2.0, 4.0, 6.0, 8.0]
import { open } from oracle.Session;
import { fromF32, named } from oracle.Tensor;

let session = open("fixtures/identity.onnx");
let outputs = session.run([fromF32("X", [1, 4], [2.0f32, 4.0f32, 6.0f32, 8.0f32])], ["Y"]);
let y = named(outputs, "Y");
y == null ? "no Y" : `${y.name} ${y.toF32()}`
```

`named(tensors, name)`, from `oracle.Tensor`, finds a tensor by name, or gives null.

A run throws `Session.run:` and the reason when an input is missing, or the model has no input of a tensor's name, and when ONNX Runtime refuses the inputs, as for a shape or element type the model does not take, or an output it does not have. The session is still good afterwards.

```jello
// expect: Session.run: the model has no input Q
import { open } from oracle.Session;
import { fromF32 } from oracle.Tensor;

let session = open("fixtures/identity.onnx");
let input = fromF32("Q", [1, 4], [1.0f32, 2.0f32, 3.0f32, 4.0f32]);
try { session.runOne(input).name } catch (e) { e as Bytes }
```

## Closing

`close()` frees the model now, which is worth doing when a program loads many models or large ones; closing twice does nothing. Running a closed session is a bug, and stops the program with the trap `TYPE_MISMATCH`. Its `inputs` and `outputs` can still be read.

`withSession(path, body)` opens a model, gives the session to `body`, and closes it when `body` returns or throws; it gives what `body` returns.

```jello
// expect: 1 input
import { withSession } from oracle.Session;
import type { Session } from oracle.Session;

let count = withSession("fixtures/identity.onnx", fn(s: Session): I32 { s.inputs.len() });
`${count} input`
```

## One-shot inference

`oracle.Infer` opens a model, runs it and closes it in one call, for a program that runs a model only now and then. Each gives the model's first output for each input:

| Function | Model from | Inputs |
|----------|------------|--------|
| `infer(path, input)` | a file | one tensor |
| `inferAll(path, inputs)` | a file | an array, run one at a time on one session |
| `inferBytes(model, input)` | Bytes | one tensor |
| `inferAllBytes(model, inputs)` | Bytes | an array |

Each takes options last, as `open` does.

```jello
// expect: [[1.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0]]
import { inferAll } from oracle.Infer;
import { fromF32 } from oracle.Tensor;
import type { Tensor } from oracle.Tensor;

let inputs = [
  fromF32("X", [1, 4], [1.0f32, 0.0f32, 0.0f32, 0.0f32]),
  fromF32("X", [1, 4], [0.0f32, 2.0f32, 0.0f32, 0.0f32])
];
Std.string(inferAll("fixtures/identity.onnx", inputs).map(fn(t: Tensor): Array<F32> { t.toF32() }))
```

To run a model many times, keep a `Session` open instead: loading a model costs far more than running a small one.

## Sessions and processes

Opening and running wait on ONNX Runtime, so they park only the [process](architecture.md) that calls them: other processes run meanwhile. A session belongs to the process that opened it; sending one to another process stops the program with the trap `UNSENDABLE`. To run a model in several processes, open it in each.
