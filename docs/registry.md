# The registry

A `Registry`, from `oracle.Registry`, is a catalogue of models by id. A program names its models once, where it is set up, and opens them by id wherever they are used.

```jello
// expect: ["identity", "linear"]
// expect: linear takes X [1, 4] and gives Y [1, 2]
import { Registry } from oracle.Registry;

let models = new Registry();
models.register("identity", "fixtures/identity.onnx").register("linear", "fixtures/linear.onnx");
let info = models.describe("linear");
let session = models.open("identity");
session.close();
Std.string(models.ids()) + "\n"
  + `${info.id} takes ${info.inputs[0].name} ${info.inputs[0].shape} and gives `
  + `${info.outputs[0].name} ${info.outputs[0].shape}`
```

| Method | Result | Does |
|--------|--------|------|
| `new Registry(options)` | | an empty registry, whose models open with `options`, or else `defaultOptions()` |
| `register(id, path)` | the registry | registers the model at `path` as `id`, replacing any already there |
| `ids()` | `Array<Bytes>` | the ids, in the order first registered |
| `path(id)` | `?Bytes` | the path registered as `id`, or null |
| `open(id)` | `Session` | opens the model |
| `describe(id)` | `ModelInfo` | opens the model, reads its inputs and outputs, and closes it |

`ModelInfo` is `{ id, path, inputs, outputs }`, the last two as a session's `inputs` and `outputs`. `open` and `describe` throw for an id nobody registered, as they do for a model that will not open.
