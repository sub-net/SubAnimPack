//! Pure-Rust WebAssembly (`wasm-bindgen`) bindings for `SubAnimPack`.

#![forbid(unsafe_code)]

use sub_animpack_core::*;
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub fn version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

#[wasm_bindgen]
pub fn open_header_json(sap: &[u8]) -> Result<String, JsValue> {
    let pack = open_pack(sap).map_err(|e| JsValue::from_str(&e.to_string()))?;
    Ok(format!(
        "{{\"joints\":{},\"clips\":{},\"seek_block_frames\":{},\"z_up\":{},\"has_robot_limits\":{}}}",
        pack.header.joint_count,
        pack.header.clip_count,
        pack.header.seek_block_frames,
        pack.skeleton.z_up,
        pack.skeleton.has_robot_limits
    ))
}

#[wasm_bindgen]
pub fn sample_pose_f32(sap: &[u8], clip_idx: u32, time_s: f32) -> Result<Vec<f32>, JsValue> {
    let pack = open_pack(sap).map_err(|e| JsValue::from_str(&e.to_string()))?;
    let jn = pack.skeleton.joints.len();
    let mut local = vec![JointTransform::default(); jn];
    sample_pose(&pack, clip_idx, time_s, &mut local)
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
    let mut out = Vec::with_capacity(jn * 7);
    for jt in local {
        out.extend_from_slice(&jt.translation);
        out.extend_from_slice(&[jt.rotation.x, jt.rotation.y, jt.rotation.z, jt.rotation.w]);
    }
    Ok(out)
}

#[wasm_bindgen]
pub fn sample_fk_matrices_f32(sap: &[u8], clip_idx: u32, time_s: f32) -> Result<Vec<f32>, JsValue> {
    let pack = open_pack(sap).map_err(|e| JsValue::from_str(&e.to_string()))?;
    let jn = pack.skeleton.joints.len();
    let mut mats = vec![Mat4::IDENTITY; jn];
    sample_pose_fk(&pack, clip_idx, time_s, &mut mats)
        .map_err(|e| JsValue::from_str(&e.to_string()))?;
    let mut out = Vec::with_capacity(jn * 16);
    for m in mats {
        for col in m.cols {
            out.extend_from_slice(&col);
        }
    }
    Ok(out)
}
