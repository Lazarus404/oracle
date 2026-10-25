# The wire format

Tensors cross between Jello and native code in one encoding, the *wire format*. oracle's own library takes a run's inputs and gives its outputs in it, and a package with natives of its own, such as one that trains models, can make and take tensors the same way. `encodeAll` and `decodeAll`, in `oracle.Tensor`, write and read it.

All numbers are little-endian, and every field starts at a multiple of 4 bytes:

| Field | Bytes |
|-------|-------|
| count | u32: the number of tensors, then for each tensor: |
| name length | u32 |
| name | the name's bytes, then zero bytes to a multiple of 4 |
| dtype | u32: F32 1, F64 2, I32 3, I64 4, U8 5 |
| rank | u32: the number of dimensions |
| dims | an i32 for each dimension, outermost first |
| data length | u32: the bytes of the elements |
| data | the elements, little-endian, the last dimension varying fastest, then zero bytes to a multiple of 4 |

A tensor named `X` of shape `[1, 4]` holding four F32s takes 48 bytes: 4 for the count, 8 for the name and its padding, 8 for the dtype and rank, 8 for the dimensions, 4 for the data length and 16 for the data.

```jello
// expect: 48 bytes, back as X [1, 4] [1.0, 2.0, 3.0, 4.0]
import { fromF32, encodeAll, decodeAll } from oracle.Tensor;

let raw = encodeAll([fromF32("X", [1, 4], [1.0f32, 2.0f32, 3.0f32, 4.0f32])]);
let back = decodeAll(raw)[0];
`${raw.len()} bytes, back as ${back.name} ${back.shape} ${back.toF32()}`
```

`decodeAll` throws when the Bytes are not in the format, and `decodeFrom(raw, at)` reads tensors that start at byte `at`, after a header of a native's own. `dtypeId(dtype)` and `dtypeOf(id)` convert between `DType` and the numbers in the table; `dtypeOf` gives null for a number oracle does not know.
