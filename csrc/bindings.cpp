// Python bindings. A new op needs a declaration in ops.h and one line here.
#include <torch/extension.h>

#include "ops.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("embedding", &embedding, "out[t] = table[ids[t]]");
    m.def("rmsnorm", &rmsnorm, "RMSNorm over the last dimension");
    m.def("silu_mul", &silu_mul, "silu(gate) * up");
    m.def("rope", &rope, "rotary position embedding on q and k, returns new (q, k)");
    m.def("kv_write", &kv_write, "store k and v at positions start .. start+T-1 of the KV cache");
    m.def("add", &add, "a + b");
    m.def("gemv", &gemv, "x @ w.T for one token, x [1, K], w [N, K]");
    m.def("decode_attention", &decode_attention, "attention for one query token over the KV cache");
    m.def("argmax", &argmax, "index of the largest value in each row");
}
