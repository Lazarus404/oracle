# From training to inference

A model goes from training to answers in three steps: fit it, export it to ONNX, and run the ONNX model with a `Session`. Where you fit it is up to you.

| Fit with | Suits | Export |
|----------|-------|--------|
| `oracle.Train`, in Jello | small tabular classifiers and regressions | `fixtures/export_linear.py` |
| PyTorch, scikit-learn, or another framework | anything else | the framework's ONNX exporter, such as `torch.onnx.export` or `skl2onnx` |

Running a model is the same whichever way it was made; see [Sessions](sessions.md).

## A linear model, end to end

Fit a classifier in Jello and save its weights:

```jello
// expect: saved
import { Linear } from oracle.Train;

let rows = [
  [0.1f32, 0.9f32, 0.0f32, 0.0f32, 1.0f32], [0.2f32, 0.8f32, 0.0f32, 0.0f32, 1.0f32],
  [0.9f32, 0.1f32, 0.0f32, 0.0f32, 0.0f32], [0.8f32, 0.2f32, 0.0f32, 0.0f32, 0.0f32]
];
new Linear(4, 2).fit(rows, 80, 0.2f32).save("weights.txt");
"saved"
```

Export them to ONNX with `export_linear.sh`, in oracle's `fixtures/`, which needs Python 3 with
the `onnx` and `numpy` packages (`python3 -m pip install onnx numpy`):

```sh
packages/oracle/fixtures/export_linear.sh weights.txt linear.onnx
```

The model takes `X`, of shape `[1, INPUTS]`, and gives `Y`, of shape `[1, OUTPUTS]`: the same logits `Linear.logits` gives. oracle's `fixtures/linear.onnx` was made this way, from `fixtures/train_weights.txt`:

```jello
// expect: in Jello: class 1; in ONNX Runtime: class 1
import { read } from oracle.Train;
import { infer } from oracle.Infer;
import { fromF32, argmax } from oracle.Tensor;

let features = [0.1f32, 0.9f32, 0.0f32, 0.0f32];
let jello = read("fixtures/train_weights.txt").predictClass(features);
let onnx = argmax(infer("fixtures/linear.onnx", fromF32("X", [1, 4], features)).toF32());
`in Jello: class ${jello}; in ONNX Runtime: class ${onnx}`
```

## Models from elsewhere

Export a model with a fixed or open batch dimension, and look at what it takes before running it: a session's `inputs` give each input's name, element type and shape, -1 marking a dimension the model leaves open. Give a tensor for every input, by name, and pick the outputs you want by name too; see [Sessions](sessions.md#running).
