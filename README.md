# SubAnimPack

`SubAnimPack` is a pure-Rust `#![no_std]` + `alloc` codec and evaluator for skeletal animation clips and multi-DoF robotic joint trajectories.

## Features

- **Skeleton-agnostic `SAP1` binary container** supporting `Y`-up and `Z`-up right-handed metric rigs, `FLOATING_SE3`, `SPHERICAL_SO3`, `REVOLUTE_SO2`, `PRISMATIC_R`, and `FIXED` joints with optional robotic joint limits.
- **Closed-loop log-map curve coding (`LOG_MAP_RANS`)** with constant-velocity predictive quantization, exact hierarchical forward-kinematics bone-tip error thinning (`WORST_CASE_PER_JOINT` or `MEAN_PER_CLIP`), and bit-exact integer residual coding via 4-way Recoil interleaved rANS.
- **Fast random-access `SMALLEST3_48B` (14-bit) and `SMALLEST3_32B` (10-bit) modes** for zero-entropy pose decoding.
- **Optional `TRANSFORM_ORTHO` clip-matrix DCT transform coding** for dense archival motion sets.
- **O(1) seek blocks** and SoA batch pose evaluation (`sample_pose_batch`).
- **Portable GPU backend (`sub-animpack-wgpu`)** using precomputed matrix palettes for linear-blend skinning under `naga::valid::Capabilities::empty()`.
- **C99 FFI (`libsub_animpack.so.0`)**, **`wasm-bindgen` bindings**, and **`sub-animpack` CLI**.

## Contracts

Local transforms contain the complete parent-relative pose, including any rest offsets. FK uses column vectors and parent × local composition. Joint kinds, axes and limits are metadata for the caller. The up-axis flag preserves the input basis.

Log-map encoding checks decoded model-space joint positions and local angular error at every stored frame, including DCT blocks. We enforce the per-joint bound for both position contracts. Unrepresentable tolerances return an error. Fixed-width profiles trade accuracy for direct access. The header CRC32C covers bytes 0 through 59. Payload verification checks structure and decoding only.

The parser limits metadata to 64 MiB, block entries to 1,048,576 and payloads to 1 GiB. Use `verify --input FILE` to decode every block. `unpack` emits all stored frames, including a looping clip's final frame, as little-endian translation XYZ and quaternion XYZW floats. Use `skin_batch_async` for browser readback. The synchronous wrapper is native-only.

## Performance and verification

Rust 1.89 or newer is required for the stable AVX-512 intrinsics. The CLI enables `std`, `simd` and parallel block encoding by default. The core's default build uses safe scalar Rust. With `simd`, x86-64 uses runtime detection under `std` and target features under `no_std`. NEON and WebAssembly SIMD128 are selected at compile time. Bare-metal x86-64 without SSE2 uses scalar code.

Repeated log-map samples reuse the last decoded block. With `std`, clones share a synchronized cache. Without `std`, each view has a local cache. Fixed-width samples read only the requested frames. `SkeletonDef::compute_fk_batch` accepts frame-major complete poses.

Run `sub-animpack bench --json` for sampling, encoding, full-block DCT decoding, rANS, FK and batch rates. The original sampling workload uses 2,000 sequential requests over a looping 120-frame, 19-joint clip at 30 Hz. The 128-joint case uses 1 mm position tolerance. Rates include cache misses as the requests cross blocks. The extended benchmark takes additional measurements, so compare individual rates across versions.

The `simd_parity` tests require exact integer results, identical encoded bytes and exact reconstruction on the same host. The kernels preserve the scalar accumulation order and avoid fused operations.

## License

Source-available under the **MIT + No Capture License (`MITNC-1.1`, `SPDX-License-Identifier: LicenseRef-MITNC-1.1`)**. See [`LICENSE`](LICENSE).
