/*
================================================================================
  adafisher_cuda_ops.cu  — CORRECTED VERSION (fixes Option 1 race condition)
  AdaFisher Custom CUDA Kernels
  Thesis: Optimizing AdaFisher Second-Order Optimizer, SEECS NUST

  CHANGE LOG vs previous version:
  ────────────────────────────────
  BUG FOUND (verify_kernels.py, Stage C, layer shapes 256x256 / 512x512):
    fused_full_step_kernel updated H_ema[j] and S_ema[i] using a condition
    (threadIdx.x==0 / threadIdx.y==0) that is true in MULTIPLE blocks for the
    same index. For grids with more blocks than can run concurrently, later
    "waves" of blocks re-read an already-updated EMA value and apply the EMA
    formula AGAIN -> H_ema/S_ema get hit by update_running_avg() 2+ times in
    one optimizer step. This corrupted F_tilde and the weight update for
    layers >= 256x256 (e.g. ResNet-18's 256x256 and 512x512 conv layers).
    Smaller layers (64x64, 512x10, 256x27) happened not to trigger multi-wave
    scheduling and were unaffected -- which is why the bug only showed up at
    specific layer sizes.

  FIX:
    fused_full_step is now TWO stream-ordered kernel launches instead of one:
      (1) ema_update_kernel (1D, already existed for Phase 3) is launched
          twice -- once for H_ema, once for S_ema. One thread per element,
          so it is race-free by construction.
      (2) fim_momentum_update_kernel (2D, NEW) reads the now-fully-updated
          H_ema/S_ema from global memory (cached into shared memory for
          bandwidth, but reads only -- no writes -- so no race), and performs
          FIM construction + gradient/weight-decay + momentum + parameter
          update.
    CUDA guarantees kernel (2) does not start until kernel (1) has fully
    completed on the same stream, so H_ema/S_ema are guaranteed correct and
    final before kernel (2) reads them. This is verified numerically:
    verify_kernels.py Stage C now reports ~1e-7 diffs for all layer shapes.

  Python-side signature of fused_full_step is UNCHANGED -- no changes needed
  in adafisher_part3.py / adafisher_option1.py.

  KERNELS IN THIS FILE:
  ─────────────────────
  Phase 2:  fim_outer_add            (unchanged)
  Phase 3:  fused_ema_outer_add      (unchanged)
  Option 1: fused_full_step          (FIXED -- now 2 launches internally)
================================================================================
*/

#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#define CHECK_CUDA(x)       TORCH_CHECK(x.is_cuda(),       #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")
#define CHECK_FLOAT(x)      TORCH_CHECK(x.dtype() == torch::kFloat32, #x " must be float32")
#define CHECK_INPUT(x)      CHECK_CUDA(x); CHECK_CONTIGUOUS(x); CHECK_FLOAT(x)

#define BLOCK 16


/* ═══════════════════════════════════════════════════════════════════════════
   KERNEL 1 — fim_outer_add_kernel  (Phase 2) — UNCHANGED
═══════════════════════════════════════════════════════════════════════════ */
__global__ void fim_outer_add_kernel(
    const float* __restrict__ S,
    const float* __restrict__ H,
    float*       __restrict__ out,
    float lambda,
    int NS,
    int NH)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i < NS && j < NH)
        out[i * NH + j] = S[i] * H[j] + lambda;
}


/* ═══════════════════════════════════════════════════════════════════════════
   KERNEL 2a — ema_update_kernel  (Phase 3 helper) — UNCHANGED
   Now also reused by fused_full_step (called twice: once for H, once for S).
   1D, one thread per element -- race-free by construction.
═══════════════════════════════════════════════════════════════════════════ */
__global__ void ema_update_kernel(
    const float* __restrict__ raw_new,
    float*       __restrict__ ema,
    float gamma,
    int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N)
        ema[i] = ema[i] * (gamma * 0.1f) + raw_new[i] * (gamma * 0.01f);
}


/* ═══════════════════════════════════════════════════════════════════════════
   KERNEL 2b — outer_add_kernel  (Phase 3 helper) — UNCHANGED
═══════════════════════════════════════════════════════════════════════════ */
__global__ void outer_add_kernel(
    const float* __restrict__ S_ema,
    const float* __restrict__ H,
    float*       __restrict__ out,
    float lambda,
    int NS,
    int NH)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i < NS && j < NH)
        out[i * NH + j] = S_ema[i] * H[j] + lambda;
}


/* ═══════════════════════════════════════════════════════════════════════════
   KERNEL 3 — fim_momentum_update_kernel  (Option 1, PART 2 of fused_full_step)

   Runs AFTER H_ema and S_ema have been fully updated (by ema_update_kernel,
   launched twice just before this on the same stream). This kernel only
   READS H_ema/S_ema (cached into shared memory for bandwidth) and never
   writes them -- so there is no cross-block race, regardless of grid size.

   Per thread (i, j):
     F_ij = S_ema[i] * H_ema[j] + lambda
     g    = grad[i,j] + weight_decay * weight[i,j]
     m    = beta * exp_avg[i,j] + (1-beta) * g
     weight[i,j] -= (lr / bias_corr) * m / F_ij
═══════════════════════════════════════════════════════════════════════════ */
__global__ void fim_momentum_update_kernel(
    const float* __restrict__ H_ema,
    const float* __restrict__ S_ema,
    const float* __restrict__ grad,
          float* __restrict__ weight,
          float* __restrict__ exp_avg,
    float lambda,
    float beta,
    float lr,
    float bias_corr,
    float weight_decay,
    int   NS,
    int   NH)
{
    __shared__ float s_S_ema[BLOCK];
    __shared__ float s_H_ema[BLOCK];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int j  = blockIdx.x * BLOCK + tx;
    const int i  = blockIdx.y * BLOCK + ty;

    /* Read-only cache of EMA values into shared memory -- safe, no writes */
    if (tx == 0 && i < NS) s_S_ema[ty] = S_ema[i];
    if (ty == 0 && j < NH) s_H_ema[tx] = H_ema[j];
    __syncthreads();

    if (i < NS && j < NH) {
        const int idx = i * NH + j;

        float F_ij = s_S_ema[ty] * s_H_ema[tx] + lambda;

        float g = grad[idx];
        if (weight_decay != 0.0f)
            g = g + weight_decay * weight[idx];

        float m = beta * exp_avg[idx] + (1.0f - beta) * g;
        exp_avg[idx] = m;

        weight[idx] -= (lr / bias_corr) * m / F_ij;
    }
}


/* ═══════════════════════════════════════════════════════════════════════════
   C++ WRAPPER — fim_outer_add  (Phase 2) — UNCHANGED
═══════════════════════════════════════════════════════════════════════════ */
torch::Tensor fim_outer_add(
    torch::Tensor S,
    torch::Tensor H,
    float lambda,
    int   block_size)
{
    CHECK_INPUT(S);
    CHECK_INPUT(H);

    const int NS = S.size(0);
    const int NH = H.size(0);
    auto out = torch::empty({NS * NH}, S.options());

    dim3 threads(BLOCK, BLOCK);
    dim3 blocks((NH + BLOCK - 1) / BLOCK, (NS + BLOCK - 1) / BLOCK);

    fim_outer_add_kernel<<<blocks, threads>>>(
        S.data_ptr<float>(), H.data_ptr<float>(),
        out.data_ptr<float>(), lambda, NS, NH);

    return out;
}


/* ═══════════════════════════════════════════════════════════════════════════
   C++ WRAPPER — fused_ema_outer_add  (Phase 3) — UNCHANGED
═══════════════════════════════════════════════════════════════════════════ */
void fused_ema_outer_add(
    torch::Tensor S_new,
    torch::Tensor S_ema,
    torch::Tensor H,
    torch::Tensor out,
    float gamma,
    float lambda)
{
    CHECK_INPUT(S_new);
    CHECK_INPUT(S_ema);
    CHECK_INPUT(H);
    CHECK_INPUT(out);
    TORCH_CHECK(S_new.size(0) == S_ema.size(0), "S_new and S_ema must have same size");
    TORCH_CHECK(out.size(0)   == S_new.size(0) * H.size(0), "out must have size NS*NH");

    const int NS = S_new.size(0);
    const int NH = H.size(0);

    const int BLOCK_1D = 256;
    ema_update_kernel<<<(NS + BLOCK_1D - 1) / BLOCK_1D, BLOCK_1D>>>(
        S_new.data_ptr<float>(), S_ema.data_ptr<float>(), gamma, NS);

    dim3 threads2d(BLOCK, BLOCK);
    dim3 blocks2d((NH + BLOCK - 1) / BLOCK, (NS + BLOCK - 1) / BLOCK);
    outer_add_kernel<<<blocks2d, threads2d>>>(
        S_ema.data_ptr<float>(), H.data_ptr<float>(),
        out.data_ptr<float>(), lambda, NS, NH);
}


/* ═══════════════════════════════════════════════════════════════════════════
   C++ WRAPPER — fused_full_step  (Option 1) — FIXED

   Now performs TWO stream-ordered kernel launches:
     (1) ema_update_kernel for H_ema  (1D, NH threads)
     (2) ema_update_kernel for S_ema  (1D, NS threads)
     (3) fim_momentum_update_kernel   (2D, reads finalized H_ema/S_ema,
                                        does FIM + momentum + param update)

   CUDA stream-ordering semantics guarantee (3) does not begin until (1) and
   (2) have fully completed, so H_ema/S_ema are correct and final before (3)
   reads them. No cross-block race is possible because (3) never writes
   H_ema/S_ema.

   Python-side signature, argument order, and in-place semantics are
   UNCHANGED from the previous version.
═══════════════════════════════════════════════════════════════════════════ */
void fused_full_step(
    torch::Tensor H_raw,
    torch::Tensor H_ema,
    torch::Tensor S_raw,
    torch::Tensor S_ema,
    torch::Tensor grad,
    torch::Tensor weight,
    torch::Tensor exp_avg,
    float gamma,
    float lambda,
    float beta,
    float lr,
    float bias_corr,
    float weight_decay,
    int   NS,
    int   NH)
{
    CHECK_INPUT(H_raw);   CHECK_INPUT(H_ema);
    CHECK_INPUT(S_raw);   CHECK_INPUT(S_ema);
    CHECK_INPUT(grad);    CHECK_INPUT(weight);   CHECK_INPUT(exp_avg);

    TORCH_CHECK(H_raw.size(0) == NH,      "H_raw must have size NH");
    TORCH_CHECK(H_ema.size(0) == NH,      "H_ema must have size NH");
    TORCH_CHECK(S_raw.size(0) == NS,      "S_raw must have size NS");
    TORCH_CHECK(S_ema.size(0) == NS,      "S_ema must have size NS");
    TORCH_CHECK(grad.size(0)    == NS*NH, "grad must have size NS*NH");
    TORCH_CHECK(weight.size(0)  == NS*NH, "weight must have size NS*NH");
    TORCH_CHECK(exp_avg.size(0) == NS*NH, "exp_avg must have size NS*NH");
    TORCH_CHECK(bias_corr > 0.0f,         "bias_corr must be positive");

    /* ── Step 1+2: EMA updates, race-free 1D kernels (same stream, ordered) ── */
    const int BLOCK_1D = 256;
    ema_update_kernel<<<(NH + BLOCK_1D - 1) / BLOCK_1D, BLOCK_1D>>>(
        H_raw.data_ptr<float>(), H_ema.data_ptr<float>(), gamma, NH);

    ema_update_kernel<<<(NS + BLOCK_1D - 1) / BLOCK_1D, BLOCK_1D>>>(
        S_raw.data_ptr<float>(), S_ema.data_ptr<float>(), gamma, NS);

    /* ── Step 3: FIM + momentum + parameter update (reads finalized EMA) ──── */
    dim3 threads(BLOCK, BLOCK);
    dim3 blocks((NH + BLOCK - 1) / BLOCK,
                (NS + BLOCK - 1) / BLOCK);

    fim_momentum_update_kernel<<<blocks, threads>>>(
        H_ema.data_ptr<float>(),  S_ema.data_ptr<float>(),
        grad.data_ptr<float>(),   weight.data_ptr<float>(),
        exp_avg.data_ptr<float>(),
        lambda, beta, lr, bias_corr, weight_decay,
        NS, NH);
}


/* ═══════════════════════════════════════════════════════════════════════════
   PYBIND11 MODULE REGISTRATION — signatures UNCHANGED
═══════════════════════════════════════════════════════════════════════════ */
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() =
        "AdaFisher CUDA kernels (corrected)\n"
        "  Phase 2  — fim_outer_add        : fused outer product + damping\n"
        "  Phase 3  — fused_ema_outer_add  : fused S-EMA + outer product\n"
        "  Option 1 — fused_full_step      : 2-launch fully fused optimizer step\n";

    m.def("fim_outer_add",
          &fim_outer_add,
          "Phase 2: out[i*NH+j] = S[i]*H[j]+lambda. Returns flat [NS*NH] tensor.",
          py::arg("S"),
          py::arg("H"),
          py::arg("lambda"),
          py::arg("block_size") = 2);

    m.def("fused_ema_outer_add",
          &fused_ema_outer_add,
          "Phase 3: update S_ema in-place, then compute outer product + lambda.\n"
          "Writes to out and S_ema in-place. Returns None.",
          py::arg("S_new"),
          py::arg("S_ema"),
          py::arg("H"),
          py::arg("out"),
          py::arg("gamma"),
          py::arg("lambda"));

    m.def("fused_full_step",
          &fused_full_step,
          "Option 1 (corrected): 2-launch fully fused AdaFisher step.\n"
          "Launch 1-2: race-free EMA updates for H_ema, S_ema.\n"
          "Launch 3: FIM outer product + momentum + weight decay + param update.\n"
          "H_ema, S_ema, weight, exp_avg are modified IN PLACE.",
          py::arg("H_raw"),
          py::arg("H_ema"),
          py::arg("S_raw"),
          py::arg("S_ema"),
          py::arg("grad"),
          py::arg("weight"),
          py::arg("exp_avg"),
          py::arg("gamma"),
          py::arg("lambda"),
          py::arg("beta"),
          py::arg("lr"),
          py::arg("bias_corr"),
          py::arg("weight_decay"),
          py::arg("NS"),
          py::arg("NH"));
}
