//! Panic-safe C99 FFI bindings for `sub-animpack-core`.
#![allow(clippy::missing_safety_doc)]

use std::cell::RefCell;
use std::ffi::{c_char, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::slice;

use sub_animpack_core::synthetic::{synthetic_clip_frames, synthetic_rig};
use sub_animpack_core::*;

pub const SUB_ANIMPACK_OK: i32 = 0;
pub const SUB_ANIMPACK_ERR_NULL: i32 = -1;
pub const SUB_ANIMPACK_ERR_ARG: i32 = -2;
pub const SUB_ANIMPACK_ERR_CODEC: i32 = -3;
pub const SUB_ANIMPACK_ERR_PANIC: i32 = -4;

const VERSION_CSTR: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes();
const EMPTY_CSTR: &[u8] = b"\0";
const PANIC_CSTR: &[u8] = b"internal panic\0";

pub struct SubAnimPackHandle {
    bytes: Vec<u8>,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SubAnimBuffer {
    pub data: *mut u8,
    pub len: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SubAnimJointPose {
    pub translation: [f32; 3],
    pub rotation_xyzw: [f32; 4],
}

enum ErrorSlot {
    Empty,
    Static(&'static [u8]),
    Owned(CString),
}

thread_local! {
    static LAST_ERROR: RefCell<ErrorSlot> = const { RefCell::new(ErrorSlot::Empty) };
    static LAST_CODE: RefCell<i32> = const { RefCell::new(SUB_ANIMPACK_OK) };
}

fn clear_error() {
    let _ = LAST_CODE.try_with(|c| *c.borrow_mut() = SUB_ANIMPACK_OK);
    let _ = LAST_ERROR.try_with(|e| *e.borrow_mut() = ErrorSlot::Empty);
}

fn set_error(code: i32, msg: String) -> i32 {
    let _ = LAST_CODE.try_with(|c| *c.borrow_mut() = code);
    let slot = CString::new(msg.replace('\0', " "))
        .map(ErrorSlot::Owned)
        .unwrap_or(ErrorSlot::Static(b"SubAnimPack FFI error\0"));
    let _ = LAST_ERROR.try_with(|e| *e.borrow_mut() = slot);
    code
}

fn run_guarded(f: impl FnOnce() -> i32) -> i32 {
    clear_error();
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(rc) => rc,
        Err(_) => {
            let _ = LAST_CODE.try_with(|c| *c.borrow_mut() = SUB_ANIMPACK_ERR_PANIC);
            let _ = LAST_ERROR.try_with(|e| *e.borrow_mut() = ErrorSlot::Static(PANIC_CSTR));
            SUB_ANIMPACK_ERR_PANIC
        }
    }
}

fn write_buf(out: *mut SubAnimBuffer, vec: Vec<u8>) {
    let mut boxed = vec.into_boxed_slice();
    let len = boxed.len();
    let data = if len == 0 {
        ptr::null_mut()
    } else {
        let p = boxed.as_mut_ptr();
        let _ = Box::into_raw(boxed);
        p
    };
    unsafe {
        *out = SubAnimBuffer { data, len };
    }
}

#[no_mangle]
pub extern "C" fn sub_animpack_version() -> *const c_char {
    VERSION_CSTR.as_ptr().cast()
}

#[no_mangle]
pub extern "C" fn sub_animpack_error_code() -> i32 {
    LAST_CODE
        .try_with(|c| *c.borrow())
        .unwrap_or(SUB_ANIMPACK_OK)
}

#[no_mangle]
pub extern "C" fn sub_animpack_error() -> *const c_char {
    LAST_ERROR
        .try_with(|slot| match &*slot.borrow() {
            ErrorSlot::Empty => EMPTY_CSTR.as_ptr().cast(),
            ErrorSlot::Static(s) => s.as_ptr().cast(),
            ErrorSlot::Owned(c) => c.as_ptr(),
        })
        .unwrap_or_else(|_| EMPTY_CSTR.as_ptr().cast())
}

#[no_mangle]
pub unsafe extern "C" fn sub_animpack_free(buf: SubAnimBuffer) {
    if !buf.data.is_null() && buf.len > 0 {
        unsafe {
            let _ = Box::from_raw(ptr::slice_from_raw_parts_mut(buf.data, buf.len));
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn sub_animpack_encode_synthetic(
    joint_count: u16,
    frame_count: u32,
    profile: u8,
    out_sap1: *mut SubAnimBuffer,
) -> i32 {
    run_guarded(|| {
        if out_sap1.is_null() {
            return set_error(SUB_ANIMPACK_ERR_NULL, "out_sap1 is null".into());
        }
        if joint_count == 0 || joint_count > 256 || frame_count == 0 || frame_count > 4096 {
            return set_error(
                SUB_ANIMPACK_ERR_ARG,
                "invalid synthetic rig dimensions".into(),
            );
        }
        let prof = match CodecProfile::from_u8(profile) {
            Ok(p) => p,
            Err(e) => return set_error(SUB_ANIMPACK_ERR_ARG, e.to_string()),
        };
        let skel = synthetic_rig(joint_count as usize, false);
        let frames = synthetic_clip_frames(&skel, frame_count as usize, 30.0);
        let clip = ClipInput {
            name: "synthetic",
            looping: true,
            root_motion: false,
            fps: 30.0,
            phase_markers: [0.2, 0.5, 0.8],
            frames: &frames,
            events: &[],
        };
        match encode_pack(
            &skel,
            &[clip],
            &EncodeOptions {
                profile: prof,
                ..EncodeOptions::default()
            },
        ) {
            Ok(blob) => {
                write_buf(out_sap1, blob);
                SUB_ANIMPACK_OK
            }
            Err(e) => set_error(SUB_ANIMPACK_ERR_CODEC, e.to_string()),
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn sub_animpack_open(bytes: *const u8, len: usize) -> *mut SubAnimPackHandle {
    clear_error();
    match catch_unwind(AssertUnwindSafe(|| {
        if bytes.is_null() {
            set_error(SUB_ANIMPACK_ERR_NULL, "bytes is null".into());
            return ptr::null_mut();
        }
        let slice = unsafe { slice::from_raw_parts(bytes, len) };
        if let Err(e) = open_pack(slice) {
            set_error(SUB_ANIMPACK_ERR_CODEC, e.to_string());
            return ptr::null_mut();
        }
        Box::into_raw(Box::new(SubAnimPackHandle {
            bytes: slice.to_vec(),
        }))
    })) {
        Ok(p) => p,
        Err(_) => {
            let _ = LAST_CODE.try_with(|c| *c.borrow_mut() = SUB_ANIMPACK_ERR_PANIC);
            let _ = LAST_ERROR.try_with(|e| *e.borrow_mut() = ErrorSlot::Static(PANIC_CSTR));
            ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn sub_animpack_close(handle: *mut SubAnimPackHandle) {
    if !handle.is_null() {
        unsafe {
            let _ = Box::from_raw(handle);
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn sub_animpack_sample_pose(
    handle: *const SubAnimPackHandle,
    clip_idx: u32,
    time_s: f32,
    out_poses: *mut SubAnimJointPose,
    out_len: usize,
) -> i32 {
    run_guarded(|| {
        if handle.is_null() || out_poses.is_null() {
            return set_error(SUB_ANIMPACK_ERR_NULL, "null pointer argument".into());
        }
        let h = unsafe { &*handle };
        let pack = match open_pack(&h.bytes) {
            Ok(p) => p,
            Err(e) => return set_error(SUB_ANIMPACK_ERR_CODEC, e.to_string()),
        };
        let jn = pack.skeleton.joints.len();
        if out_len < jn {
            return set_error(SUB_ANIMPACK_ERR_ARG, "out_poses buffer too small".into());
        }
        let mut local = vec![JointTransform::default(); jn];
        if let Err(e) = sample_pose(&pack, clip_idx, time_s, &mut local) {
            return set_error(SUB_ANIMPACK_ERR_CODEC, e.to_string());
        }
        let out = unsafe { slice::from_raw_parts_mut(out_poses, jn) };
        for (slot, jt) in out.iter_mut().zip(local.iter()) {
            *slot = SubAnimJointPose {
                translation: jt.translation,
                rotation_xyzw: [jt.rotation.x, jt.rotation.y, jt.rotation.z, jt.rotation.w],
            };
        }
        SUB_ANIMPACK_OK
    })
}

#[no_mangle]
pub unsafe extern "C" fn sub_animpack_sample_fk(
    handle: *const SubAnimPackHandle,
    clip_idx: u32,
    time_s: f32,
    out_mats16: *mut f32,
    out_joint_len: usize,
) -> i32 {
    run_guarded(|| {
        if handle.is_null() || out_mats16.is_null() {
            return set_error(SUB_ANIMPACK_ERR_NULL, "null pointer argument".into());
        }
        let h = unsafe { &*handle };
        let pack = match open_pack(&h.bytes) {
            Ok(p) => p,
            Err(e) => return set_error(SUB_ANIMPACK_ERR_CODEC, e.to_string()),
        };
        let jn = pack.skeleton.joints.len();
        if out_joint_len < jn {
            return set_error(SUB_ANIMPACK_ERR_ARG, "out_mats16 buffer too small".into());
        }
        let mut mats = vec![Mat4::IDENTITY; jn];
        if let Err(e) = sample_pose_fk(&pack, clip_idx, time_s, &mut mats) {
            return set_error(SUB_ANIMPACK_ERR_CODEC, e.to_string());
        }
        let out = unsafe { slice::from_raw_parts_mut(out_mats16, jn * 16) };
        for (j, m) in mats.iter().enumerate() {
            for c in 0..4 {
                for r in 0..4 {
                    out[j * 16 + c * 4 + r] = m.cols[c][r];
                }
            }
        }
        SUB_ANIMPACK_OK
    })
}
