# How it works

oracle has two halves:

```text
 your program
      |
 oracle.Session      Jello: sessions, options and running; oracle.Tensor packs and
 oracle.Tensor              unpacks tensors; oracle.Infer, Registry, Rows and Train
      |                     build on them, the last two in Jello alone
 oracle.jdll         C: sessions, the wire format, and the calls into ONNX Runtime
      |
 ONNX Runtime        C++: loading, optimising and running the model
```

## The native library

`oracle.jdll` is a Jello native library, built from `jdll/oracle.c` by `build.sh` and linked to ONNX Runtime's shared library. `oracle.Session` loads its six functions and gives each a Jello type, and the `Session` prototype wraps them in methods; a program never sees the natives themselves. The library uses only ONNX Runtime's C API, so it works with any release from 1.20
on.

A run's inputs go to the library as one Bytes in [the wire format](bytes.md), and its outputs come back the same way, after a status that says whether ONNX Runtime refused the inputs. The library copies the inputs into tensors ONNX Runtime owns, so their memory is aligned as its kernels want, and copies the outputs out before it frees them.

ONNX Runtime starts once per process, the first time a program opens a model or lists the providers. It logs only fatal errors: every other error comes back to the caller, which throws it.

## Errors

A model that will not load, a provider ONNX Runtime lacks, or inputs it refuses are things a program can handle, so they throw Bytes naming the function and the reason. Running a closed session is a bug, and stops the program with the trap `TYPE_MISMATCH`.

## Handles and memory

A session's native side is a *native handle*, held by the `Session` in its `handle` field. To Jello the handle has an abstract type: it can only be passed back to oracle's natives. The garbage collector frees the model once nothing holds the `Session`, and counts the model's size when it decides to collect, so a program that opens many models frees them sooner. `close()` frees the model at once instead.

## Threads and processes

Opening a model and running it are *blocking* calls: the process making one parks while a thread of the VM's blocking pool makes it, so the VM's schedulers carry on running other processes.

A session belongs to the process that opened it: its handle cannot be sent or captured into another process, which stops the program with the trap `UNSENDABLE`. That keeps `close` from freeing a model while another process runs it. To run a model in several processes, open it in each; ONNX Runtime shares nothing between them but its environment.
