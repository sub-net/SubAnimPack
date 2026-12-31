# SubAnimPack

`SubAnimPack` is a pure-Rust `#![no_std]` + `alloc` codec and evaluator for skeletal animation clips and multi-DoF robotic joint trajectories.

## Features

- **Skeleton-agnostic `SAP1` binary container** supporting `Y`-up and `Z`-up right-handed metric rigs, `FLOATING_SE3`, `SPHERICAL_SO3`, `REVOLUTE_SO2`, `PRISMATIC_R`, and `FIXED` joints with optional robotic joint limits.
- **Closed-loop log-map curve coding (`LOG_MAP_RANS`)** with constant-velocity predictive quantization, exact hierarchical forward-kinematics bone-tip error thinning (`WORST_CASE_PER_JOINT` or `MEAN_PER_CLIP`), and bit-exact integer residual coding via 4-way Recoil interleaved rANS.
- **Fast random-access `SMALLEST3_48B` (14-bit) and `SMALLEST3_32B` (10-bit) modes** for zero-entropy pose decoding.
- **Optional `TRANSFORM_ORTHO` clip-matrix DCT transform coding** for dense archival motion sets.
- **O(1) seek blocks** and SoA batch pose evaluation (`sample_pose_batch`).
- **Portable GPU backend (`sub-animpack-wgpu`)** validating WGSL FK and linear-blend skinning under `naga::valid::Capabilities::empty()`.
- **C99 FFI (`libsub_animpack.so.0`)**, **`wasm-bindgen` bindings**, and **`sub-animpack` CLI**.

## License

Source-available under the **MIT + No Capture License (`MITNC-1.1`, `SPDX-License-Identifier: LicenseRef-MITNC-1.1`)**. See [`LICENSE`](LICENSE).
