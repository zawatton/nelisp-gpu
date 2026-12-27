# Adding a GPU

Two drivers sit behind `lisp/nelisp-gpu-driver.el`. `vulkan` runs the engine on any device that meets the
requirements below and is the general fallback. `nv` talks to NVIDIA's kernel module directly; it only queries
so far, and each further vendor would need its own such work.

Commands take `NELISP=<binary>` and `NL_FFI=<directory of nelisp-os-ioctl.el>`. `make nv-report` prints what to
send for an NVIDIA card (no UUID, host name or user name).

| Case | What to add | Command | From `generated` to `verified` |
|---|---|---|---|
| New NVIDIA driver version | `lisp/nv-abi/VERSION.el`, generated | `make nv-abi NV_TAG=VERSION` | on a machine with that driver: `make nv-test NV_ALLOW_GENERATED=1` passes and `make nv-report NV_ALLOW_GENERATED=1` agrees with `nvidia-smi`; then edit the status in the file |
| New card, known family | nothing | `make nv-report` | `nv-test` passes there (its expected ids and family in `test/nv-driver-test.el` are those of the GTX 1060) |
| New family | one entry in `lisp/nelisp-gpu-nv-families.el`, each value with its source | `make nv-test nv-report` | queries match the card: set the family's `:status` to `query-verified`; `:announce-confirmed` only after our own submission works |
| New vendor | `lisp/nelisp-gpu-driver-NAME.el` calling `nelisp-gpu-driver-register`, and one `require` in `nelisp-gpu-driver.el` | `make gpu-driver-test nv-test` | a batch on real hardware equals the CPU |

A generated ABI file is refused unless `nelisp-gpu-nv-allow-generated-abi` is set. `make nv-abi-check NV_TAG=V`
compares a file with the headers again. A new version that renames or removes a structure needs a code change.

## Mesa drivers to study

| Vendor | Mesa driver | Kernel interface | Compiler back end |
|---|---|---|---|
| AMD | RADV (`src/amd/vulkan`) | amdgpu | ACO (`src/amd/compiler`) |
| Intel | ANV (`src/intel/vulkan`) | i915 or xe | `src/intel/compiler` |
| NVIDIA | NVK (`src/nouveau/vulkan`) | nouveau (not NVIDIA's module) | NAK (`src/nouveau/compiler`) |
| Arm Mali | PanVK (`src/panfrost`) | panfrost or panthor | `src/panfrost/compiler` |
| Qualcomm | Turnip (`src/freedreno/vulkan`) | msm | ir3 (`src/freedreno/ir3`) |

Only the NVIDIA rows were read for this code (Mesa 26.3.3); the others are pointers, not studied.

What carries over from NVK to NVIDIA's module: class numbers, the QMD version per compute class
(`compiler/nak/qmd.rs`), the channel methods that launch a QMD (`vulkan/nvk_cmd_dispatch.c`: `SEND_PCAS_A`, then
`SEND_SIGNALING_PCAS_B` up to Turing and `SEND_SIGNALING_PCAS2_B` after) and NAK's instruction encodings. What
does not: object allocation, memory mapping, channel setup and submission, which in NVK are nouveau's
(`DRM_NOUVEAU_EXEC`). So NVK does not settle how a Pascal channel is told about new work.

## What `vulkan` requires

Read from `host/vkserver.c` and from the SPIR-V 1.0 of the 127 kernels of the default list. The driver query
compares these with `host/vkquery` (`make server`) and lists what is missing.

| Requirement | Needed | Guaranteed by the Vulkan specification |
|---|---|---|
| API version | 1.1, a compute queue | |
| maxComputeWorkGroupSize x, invocations | 512 | 128 |
| maxPerStageDescriptorStorageBuffers | 8 | 4 |
| maxComputeSharedMemorySize | 17984 bytes | 16384 |
| push constants | 24 bytes | 128 |
| `VK_KHR_shader_integer_dot_product` (SPIR-V `DotProduct`, `DotProductInput4x8BitPacked`) | 9 dp4a kernels only | optional |

Also: buffers as large as the model needs (`maxStorageBufferRange`; llvmpipe allows 128 MiB), at most 4096
resident buffers, one descriptor pool of 65536 storage buffers. No other extension or SPIR-V capability.

Run so far: GTX 1060 (proprietary driver 550.163.01) and llvmpipe (Mesa, `VK_DRIVER_FILES=.../lvp_icd.json`).
On llvmpipe the driver test, `verify`, `upload-file`, `ternary-kernel` and `chunk-linear` pass. AMD and Intel
hardware has not been run.
