// Python bindings. A new op needs a declaration in ops.h and one line here.
#include <torch/extension.h>

#include "ops.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("embedding", &embedding, "out[t] = table[ids[t]]");
    m.def("rmsnorm", &rmsnorm, "RMSNorm over the last dimension");
    m.def("silu_mul", &silu_mul, "silu(gate) * up");
}
