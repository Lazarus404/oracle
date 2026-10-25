# Tensors

A tensor is a name, an element type, a shape and the elements. oracle's `Tensor` keeps the elements packed in Bytes, little-endian, the last dimension varying fastest, which is how ONNX Runtime wants them, so a tensor crosses to it without being converted. Everything here is in `oracle.Tensor`:

```jello
import { Tensor, DType, fromF32, fromI32, named, argmax, softmax } from oracle.Tensor;
import type { TensorInfo } from oracle.Tensor;
```

## Element types

`DType` is the element type: `F32`, `F64`, `I32`, `I64` or `U8`. `elementSize(dtype)` is the bytes one element takes. Most models take and give `F32`; token ids are usually `I64`, and pixels `U8`.

## Shapes

A shape is an `Array<I32>` of dimensions, outermost first: `[1, 4]` is one row of four, and `[]` a single number. `elementCount(shape)` is their product. A tensor's dimensions are never negative; only a model's `TensorInfo` uses -1, for a dimension it leaves open.

## Making tensors

| Function | Elements from |
|----------|---------------|
| `fromF32(name, shape, values: Array<F32>)` | F32s |
| `fromF64(name, shape, values: Array<F64>)` | F64s |
| `fromI32(name, shape, values: Array<I32>)` | I32s |
| `fromI64(name, shape, values: Array<I64>)` | I64s |
| `fromU8(name, shape, data: Bytes)` | bytes, one element each |
| `new Tensor(name, dtype, shape, data)` | elements already packed in `data` |

Each throws when the elements do not fill the shape exactly, or a dimension is negative:

```jello
// expect: 4 elements
// expect: Tensor: X has 12 bytes, but a DType.F32 tensor of shape [1, 4] has 16
import { fromF32 } from oracle.Tensor;

let good = fromF32("X", [1, 4], [1.0f32, 2.0f32, 3.0f32, 4.0f32]);
let bad = try { fromF32("X", [1, 4], [1.0f32, 2.0f32, 3.0f32]); "made" } catch (e) { e as Bytes };
`${good.elementCount()} elements\n${bad}`
```

## Reading tensors

A tensor's fields are `name`, `dtype`, `shape` and `data`. `toF32()`, `toF64()`, `toI32()` and `toI64()` give its elements as an array, and throw when the tensor holds another type; a `U8` tensor's elements are its `data`.

```jello
// expect: [7, 8, 9] DType.I32 [3]
import { fromI32 } from oracle.Tensor;

let t = fromI32("ids", [3], [7, 8, 9]);
`${t.toI32()} ${t.dtype} ${t.shape}`
```

## Picking answers

A classifier's output is usually a row of logits, one per class. `argmax(values)` is the index of the largest, the first of equals, and -1 for none; `softmax(values)` turns logits into probabilities that sum to 1.

```jello
// expect: class 2
// expect: true
import { argmax, softmax } from oracle.Tensor;

let logits = [0.5f32, -1.0f32, 2.0f32];
let p = softmax(logits);
`class ${argmax(logits)}\n${p[2] > p[0] && p[0] > p[1]}`
```

## The wire format

`encodeAll(tensors)` packs an array of tensors into Bytes, and `decodeAll(raw)` unpacks them; [The wire format](bytes.md) gives the layout. A program needs them only to pass tensors to a native library of its own.
