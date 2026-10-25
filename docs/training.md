# Training

oracle runs models trained anywhere, but for small tabular problems it can also train one itself, in Jello, with no native code: a linear model fitted by stochastic gradient descent. As a classifier it is softmax regression, one output (logit) per class; with one output it is linear regression.

## Rows

Training data is rows of numbers, `Array<Array<F32>>`: each row's features, then one last column, the class of a classifier's row or the value a regression predicts. `oracle.Rows` splits them:

| Function | Result |
|----------|--------|
| `labelled(row)` | `LabelledRow`, `{ features, label }` |
| `regression(row)` | `RegressionRow`, `{ features, target }` |
| `featureCount(row)` | the number of features: all the columns but the last |
| `labels(rows)` | each row's class |
| `classCount(rows)` | one more than the largest class, and at least 1 |

A label is a class number. A whole number is that class; any other value is class 1 from 0.5 up and class 0 below, for data labelled with probabilities.

```jello
// expect: {features: [0.1, 0.9], label: 1} 3
import { labelled, classCount } from oracle.Rows;

let rows = [[0.1f32, 0.9f32, 1.0f32], [0.3f32, 0.3f32, 2.0f32], [0.5f32, 0.5f32, 0.2f32]];
`${labelled(rows[0])} ${classCount(rows)}`
```

## The Linear model

`Linear`, in `oracle.Train`, has `inputDim` inputs, `outputDim` outputs, `weights`, where `weights[i][j]` multiplies input `i` into output `j`, and `bias`, added to each output. `new Linear(inputs, outputs)` starts with every weight and bias at 0; `forRows(rows)` sizes a classifier for some rows.

```jello
// expect: accuracy 1.0, [0.15, 0.85] is class 1
import { Linear, forRows } from oracle.Train;

let rows = [
  [0.1f32, 0.9f32, 1.0f32], [0.2f32, 0.8f32, 1.0f32],
  [0.9f32, 0.1f32, 0.0f32], [0.8f32, 0.2f32, 0.0f32]
];
let model = forRows(rows).fit(rows, 80, 0.2f32);
`accuracy ${model.accuracy(rows)}, [0.15, 0.85] is class ${model.predictClass([0.15f32, 0.85f32])}`
```

| Method | Result | Does |
|--------|--------|------|
| `fit(rows, epochs, rate)` | the model | fits a classifier: `epochs` passes over the rows, each moving the weights by `rate` times the gradient of the row's cross-entropy |
| `fitRegression(rows, epochs, rate)` | the model | fits the first output to the rows' targets, by their squared error |
| `logits(features)` | `Array<F32>` | the outputs for some features |
| `predictClass(features)` | `I32` | the index of the largest logit |
| `predictValue(features)` | `F32` | the first output |
| `predictRows(rows)` | `Array<I32>` | the class predicted for each row |
| `accuracy(rows)` | `F64` | the share of rows whose class is predicted, from 0 to 1 |
| `loss(rows)` | `F64` | the mean cross-entropy of the predicted class probabilities |
| `regressionLoss(rows)` | `F64` | the mean squared error of the predicted values |
| `copy()` | `Linear` | a model of the same weights, which changes apart from this one |
| `format()` | `Bytes` | the weights as text |
| `save(path)` | `Null` | writes the weights to a file; throws when it cannot |

`fit` and `fitRegression` change the model and return it, so `copy` first to keep the model as it was. `fit` throws for a row whose class is not one of the model's outputs. Features past the model's inputs are ignored, and missing ones count as 0.

A regression is a `Linear` of one output:

```jello
// expect: about 4: true
import { Linear } from oracle.Train;

let line = [[0.0f32, 0.0f32], [1.0f32, 1.0f32], [2.0f32, 2.0f32], [3.0f32, 3.0f32]];
let model = new Linear(1, 1).fitRegression(line, 120, 0.1f32);
let four = model.predictValue([4.0f32]);
`about 4: ${four > 3.5f32 && four < 4.5f32}`
```

## Saving weights

`format()` writes the weights as text: a line `INPUTS OUTPUTS`, a line for each input of its weights to each output, and a line of the biases, numbers separated by spaces. `parse(text)` reads them back, and `read(path)` reads a file that `save` wrote; both throw for text in another form.

```jello
// expect: 1 2
// expect: 0.5 -1.0
// expect: 0.0 0.25
import { parse } from oracle.Train;

parse("1 2\n0.5 -1\n0 0.25\n").format().trim()
```

[From training to inference](training-and-inference.md) turns such a file into an ONNX model.
