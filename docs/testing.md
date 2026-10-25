# Testing

```sh
./test.sh
```

`test.sh` builds `jdll/oracle.jdll`, downloading ONNX Runtime as [Getting started](getting-started.md) says if `build.sh` finds it nowhere, fetches the test dependency, [degust](https://github.com/Lazarus404/degust), if `packages/` lacks it, and runs `jelloc test`. That compiles every test into one binary and runs:

- **the unit tests**, in `tests/oracle/`, on `std.testing`: one file for each module, from tensors and the wire format to sessions, the registry, rows and training;
- **a golden test**, `tests/oracle/Golden.test.jello`, which compares what `linear.onnx` says of itself, and its outputs for a sweep of inputs, with `tests/oracle/linear-sweep.golden`;
- **the examples**, every program in `examples/`, which degust compiles and runs, checking each prints what its `// expect:` lines say, with the JIT and without;
- **the programs** in `tests/programs/`, for what a unit test cannot check, such as a closed session stopping the program with a trap.

Arguments to `test.sh` go to the test binary, and those after a `--` to the tests themselves:

```sh
./test.sh -v                      # every test's result, not only failures
./test.sh --run oracle/Session    # only the session tests
./test.sh --run Programs          # only the examples and programs
./test.sh -- --update             # rewrite golden files to what the code now gives
```

To add an example, write a program in `examples/` that starts with `// expect:` lines giving its output; it is a test from then on.

## Fixtures

The tests, and the examples, run from the package's root and read `fixtures/`:

| File | What it is |
|------|------------|
| `identity.onnx` | one Identity node: `X`, F32 `[1, 4]`, to `Y`, the same |
| `linear.onnx` | a linear classifier: `X`, F32 `[1, 4]`, to `Y`, F32 `[1, 2]`, exported from `train_weights.txt` |
| `train_weights.txt` | weights `oracle.Train` fitted to four rows, as `format` writes them |
| `roundtrip_weights.txt` | another such file |
| `gen.py` | writes `identity.onnx` |
| `export_linear.py`, `export_linear.sh` | write a linear model from a weights file |

The two scripts need Python 3 with the `onnx` and `numpy` packages:

```sh
python3 fixtures/gen.py
fixtures/export_linear.sh fixtures/train_weights.txt fixtures/linear.onnx
```
