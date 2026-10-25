# Reference

```jello
import { open, openBytes, withSession, Provider, defaultOptions, availableProviders } from oracle.Session;
import type { Session, Options } from oracle.Session;
import { Tensor, DType, fromF32, named, argmax, softmax, encodeAll, decodeAll } from oracle.Tensor;
import type { TensorInfo } from oracle.Tensor;
import { infer, inferAll, inferBytes, inferAllBytes } from oracle.Infer;
import { Registry } from oracle.Registry;
import { labelled, regression } from oracle.Rows;
import { Linear, forRows, parse, read } from oracle.Train;
import { version } from oracle.Meta;
```

Functions that take `?options` use `defaultOptions()` when it is left out. Errors a program can handle throw Bytes that start with the function's name, as `Session.open: ...`.

## oracle.Session

| Type | What it is |
|------|------------|
| `Session` | a model loaded into ONNX Runtime; made with `open` or `openBytes` |
| `Options` | `{ provider: Provider, threads: I32 }`; `threads` 0 lets ONNX Runtime choose |
| `Provider` | an enum: `Provider.Cpu`, `Provider.Cuda` or `Provider.CoreML` |

| Function | Result | Does |
|----------|--------|------|
| `open(path, ?options)` | `Session` | loads the ONNX file at `path`; throws when it will not load or the provider is missing |
| `openBytes(model, ?options)` | `Session` | loads a model held in Bytes |
| `withSession(path, body, ?options)` | what `body` gives | opens a session, gives it to `body`, and closes it however `body` ends |
| `defaultOptions()` | `Options` | `{ provider: Provider.Cpu, threads: 1 }` |
| `availableProviders()` | `Array<Bytes>` | the providers ONNX Runtime offers, such as `"CPUExecutionProvider"` |

| Session field or method | Result | Does |
|-------------------------|--------|------|
| `inputs`, `outputs` | `Array<TensorInfo>` | what the model takes and gives, in its order |
| `inputNames()`, `outputNames()` | `Array<Bytes>` | their names |
| `run(inputs, ?outputs)` | `Array<Tensor>` | runs the model; the outputs named in `outputs`, or all; throws when an input is missing or ONNX Runtime refuses them |
| `runOne(input)` | `Tensor` | runs a model of one input; its first output |
| `close()` | `Null` | frees the model now; a closed session traps when run |

## oracle.Tensor

| Type | What it is |
|------|------------|
| `Tensor` | `{ name: Bytes, dtype: DType, shape: Array<I32>, data: Bytes }`, the elements packed little-endian |
| `DType` | an enum: `F32`, `F64`, `I32`, `I64` or `U8` |
| `TensorInfo` | `{ name: Bytes, dtype: ?DType, shape: Array<I32> }`, -1 for an open dimension, null for an element type oracle does not pass |

| Function or method | Result | Does |
|--------------------|--------|------|
| `new Tensor(name, dtype, shape, data)` | `Tensor` | a tensor of packed elements; throws when they do not fill `shape` |
| `fromF32`, `fromF64`, `fromI32`, `fromI64` `(name, shape, values)` | `Tensor` | a tensor of an array of numbers |
| `fromU8(name, shape, data)` | `Tensor` | a tensor of bytes |
| `t.toF32()`, `t.toF64()`, `t.toI32()`, `t.toI64()` | an array | the elements; throws for another type |
| `t.elementCount()` | `I32` | the number of elements |
| `named(tensors, name)` | `?Tensor` | the tensor of that name, or null |
| `argmax(values)` | `I32` | the index of the largest value, -1 for none |
| `softmax(values)` | `Array<F32>` | probabilities from logits |
| `elementCount(shape)` | `I32` | the product of the dimensions |
| `elementSize(dtype)` | `I32` | the bytes of one element |
| `dtypeId(dtype)`, `dtypeOf(id)` | `I32`, `?DType` | a type's number in the wire format, and back |
| `encodeAll(tensors)` | `Bytes` | tensors in [the wire format](bytes.md) |
| `decodeAll(raw)`, `decodeFrom(raw, at)` | `Array<Tensor>` | tensors from the wire format; throws for Bytes in another form |

## oracle.Infer

| Function | Result |
|----------|--------|
| `infer(path, input, ?options)` | the first output of the model at `path` |
| `inferAll(path, inputs, ?options)` | the first output for each input, on one session |
| `inferBytes(model, input, ?options)` | as `infer`, for a model held in Bytes |
| `inferAllBytes(model, inputs, ?options)` | as `inferAll`, for a model held in Bytes |

## oracle.Registry

| Type or method | Result | Does |
|----------------|--------|------|
| `new Registry(?options)` | `Registry` | an empty registry |
| `register(id, path)` | the registry | registers a model, replacing any of that id |
| `ids()` | `Array<Bytes>` | the ids registered |
| `path(id)` | `?Bytes` | the path of an id, or null |
| `open(id)` | `Session` | opens a model; throws for an unknown id |
| `describe(id)` | `ModelInfo` | `{ id, path, inputs, outputs }` of a model; throws for an unknown id |

`Entry`, `{ id: Bytes, path: Bytes }`, is a registry's record of one model.

## oracle.Rows

| Function | Result |
|----------|--------|
| `labelled(row)` | `LabelledRow`: `{ features: Array<F32>, label: I32 }` |
| `regression(row)` | `RegressionRow`: `{ features: Array<F32>, target: F32 }` |
| `featureCount(row)` | `I32`: the columns but the last |
| `labels(rows)` | `Array<I32>`: each row's class |
| `classCount(rows)` | `I32`: one more than the largest class |

## oracle.Train

| Function or method | Result | Does |
|--------------------|--------|------|
| `new Linear(inputDim, outputDim)` | `Linear` | a model of zero weights |
| `forRows(rows)` | `Linear` | a classifier sized for some rows |
| `parse(text)`, `read(path)` | `Linear` | a model of saved weights; throws for anything else |
| `fit(rows, epochs, rate)`, `fitRegression(rows, epochs, rate)` | the model | fits it, in place |
| `logits(features)` | `Array<F32>` | the outputs |
| `predictClass(features)`, `predictValue(features)` | `I32`, `F32` | the class, or the first output |
| `predictRows(rows)` | `Array<I32>` | each row's predicted class |
| `accuracy(rows)`, `loss(rows)`, `regressionLoss(rows)` | `F64` | how well the model fits |
| `copy()` | `Linear` | an independent copy |
| `format()`, `save(path)` | `Bytes`, `Null` | the weights as text, or written to a file |

`Linear`'s fields are `inputDim`, `outputDim`, `weights: Array<Array<F32>>` and
`bias: Array<F32>`. [Training](training.md) gives the details.

## oracle.Meta

| Function | Result |
|----------|--------|
| `version()` | `"0.1.0"` |
