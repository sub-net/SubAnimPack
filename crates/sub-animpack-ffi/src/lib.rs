//! Panic-safe C99 FFI bindings for `sub-animpack-core`.
#![deny(unsafe_op_in_unsafe_fn)]

use std::cell::RefCell;
use std::ffi::c_char;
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
pub struct SubAnimPackHandle {
    pack: AnimPackView<'static>,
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

// A stable buffer per thread keeps borrowed error pointers live until
// thread exit. Callers must copy the text before the next operation.
thread_local! {
    static LAST_ERROR: RefCell<[u8; 256]> = const { RefCell::new([0;256]) };
    static LAST_CODE: RefCell<i32> = const { RefCell::new(SUB_ANIMPACK_OK) };
}

fn record(code: i32, msg: &str) -> i32 {
    let _ = LAST_CODE.try_with(|c| *c.borrow_mut() = code);
    let _ = LAST_ERROR.try_with(|e| {
        let mut buf = e.borrow_mut();
        let n = msg.len().min(buf.len() - 1);
        buf[..n].copy_from_slice(&msg.as_bytes()[..n]);
        buf[n] = 0;
    });
    code
}
fn clear_error() {
    record(SUB_ANIMPACK_OK, "");
}
fn set_error(code: i32, msg: String) -> i32 {
    record(code, &msg)
}

fn valid_range<T>(ptr: *const T, len: usize) -> bool {
    ptr.is_aligned()
        && len <= isize::MAX as usize / size_of::<T>()
        && ptr.addr().checked_add(len * size_of::<T>()).is_some()
}

fn run_guarded(f: impl FnOnce() -> i32) -> i32 {
    clear_error();
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(rc) => rc,
        Err(_) => {
            record(SUB_ANIMPACK_ERR_PANIC, "internal panic");
            SUB_ANIMPACK_ERR_PANIC
        }
    }
}

fn buffer(vec: Vec<u8>) -> SubAnimBuffer {
    let len = vec.len();
    let data = Box::into_raw(vec.into_boxed_slice()).cast::<u8>();
    SubAnimBuffer { data, len }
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

/// Thread-local, read-only UTF-8. Copy before the next encode/open/sample or thread exit.
#[no_mangle]
pub extern "C" fn sub_animpack_error() -> *const c_char {
    LAST_ERROR
        .try_with(|slot| slot.borrow().as_ptr().cast())
        .unwrap_or(c"".as_ptr())
}

/// # Safety
/// Pass the original, unmodified buffer exactly once after all borrows end, or a null buffer.
#[no_mangle]
pub unsafe extern "C" fn sub_animpack_free(buf: SubAnimBuffer) {
    if !buf.data.is_null() && buf.len > 0 && valid_range(buf.data, buf.len) {
        // SAFETY: caller returns the original unique Box allocation with its exact length.
        unsafe {
            let _ = Box::from_raw(ptr::slice_from_raw_parts_mut(buf.data, buf.len));
        }
    }
}

/// # Safety
/// Provide exclusive writable aligned storage for one buffer. Free successful output exactly once.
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
        if !valid_range(out_sap1, 1) {
            return set_error(SUB_ANIMPACK_ERR_ARG, "invalid output pointer".into());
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
                // SAFETY: aligned, exclusive writable slot per contract. No previous value is read.
                unsafe {
                    out_sap1.write(buffer(blob));
                }
                SUB_ANIMPACK_OK
            }
            Err(e) => set_error(SUB_ANIMPACK_ERR_CODEC, e.to_string()),
        }
    })
}

/// # Safety
/// The input must be readable in one allocation for len bytes throughout the call. Close the returned owned copy exactly once.
#[no_mangle]
pub unsafe extern "C" fn sub_animpack_open(bytes: *const u8, len: usize) -> *mut SubAnimPackHandle {
    clear_error();
    match catch_unwind(AssertUnwindSafe(|| {
        if bytes.is_null() {
            set_error(SUB_ANIMPACK_ERR_NULL, "bytes is null".into());
            return ptr::null_mut();
        }
        if !valid_range(bytes, len) {
            record(SUB_ANIMPACK_ERR_ARG, "invalid input range");
            return ptr::null_mut();
        }
        // SAFETY: checked address and isize bounds, caller guarantees a single live readable allocation.
        let slice = unsafe { slice::from_raw_parts(bytes, len) };
        match open_pack(slice) {
            Ok(pack) => Box::into_raw(Box::new(SubAnimPackHandle {
                pack: pack.into_owned(),
            })),
            Err(e) => {
                set_error(SUB_ANIMPACK_ERR_CODEC, e.to_string());
                ptr::null_mut()
            }
        }
    })) {
        Ok(p) => p,
        Err(_) => {
            record(SUB_ANIMPACK_ERR_PANIC, "internal panic");
            ptr::null_mut()
        }
    }
}

/// # Safety
/// Pass null or a live handle from open, once, after all sampling calls have ended.
#[no_mangle]
pub unsafe extern "C" fn sub_animpack_close(handle: *mut SubAnimPackHandle) {
    if !handle.is_null() && valid_range(handle, 1) {
        // SAFETY: aligned unique live handle returned by Box::into_raw, with no outstanding borrows.
        unsafe {
            let _ = Box::from_raw(handle);
        }
    }
}

/// # Safety
/// Keep the handle live. Output must be exclusive, aligned, writable for out_len poses and disjoint from the handle. It may be uninitialized.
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
        if !valid_range(handle, 1) || !valid_range(out_poses.cast::<SubAnimJointPose>(), out_len) {
            return record(SUB_ANIMPACK_ERR_ARG, "invalid handle or output range");
        }
        // SAFETY: aligned live handle from open, disjoint from the exclusive output.
        let h = unsafe { &*handle };
        let pack = &h.pack;
        let jn = pack.skeleton.joints.len();
        if out_len < jn {
            return set_error(SUB_ANIMPACK_ERR_ARG, "out_poses buffer too small".into());
        }
        let mut local = vec![JointTransform::default(); jn];
        if let Err(e) = sample_pose(pack, clip_idx, time_s, &mut local) {
            return set_error(SUB_ANIMPACK_ERR_CODEC, e.to_string());
        }
        for (i, jt) in local.iter().enumerate() {
            let pose = SubAnimJointPose {
                translation: jt.translation,
                rotation_xyzw: [jt.rotation.x, jt.rotation.y, jt.rotation.z, jt.rotation.w],
            };
            // SAFETY: i < jn <= out_len, aligned non-aliasing writable slots, possibly uninitialized.
            unsafe {
                out_poses.add(i).write(pose);
            }
        }
        SUB_ANIMPACK_OK
    })
}

/// # Safety
/// Keep the handle live. Output must be exclusive, aligned, writable for 16 floats per joint and disjoint from the handle. It may be uninitialized.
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
        if !valid_range(handle, 1) || !valid_range(out_mats16.cast::<[f32; 16]>(), out_joint_len) {
            return record(SUB_ANIMPACK_ERR_ARG, "invalid handle or output range");
        }
        // SAFETY: aligned live handle from open, disjoint from the exclusive output.
        let h = unsafe { &*handle };
        let pack = &h.pack;
        let jn = pack.skeleton.joints.len();
        if out_joint_len < jn {
            return set_error(SUB_ANIMPACK_ERR_ARG, "out_mats16 buffer too small".into());
        }
        let mut mats = vec![Mat4::IDENTITY; jn];
        if let Err(e) = sample_pose_fk(pack, clip_idx, time_s, &mut mats) {
            return set_error(SUB_ANIMPACK_ERR_CODEC, e.to_string());
        }
        for (j, m) in mats.iter().enumerate() {
            // SAFETY: j < jn <= out_joint_len, checked 16-float extent, alignment and exclusive storage.
            unsafe {
                out_mats16.cast::<[[f32; 4]; 4]>().add(j).write(m.cols);
            }
        }
        SUB_ANIMPACK_OK
    })
}

#[test]
fn rejects_unrepresentable_extents_and_misalignment() {
    use std::mem::MaybeUninit;
    let mut storage = MaybeUninit::<SubAnimBuffer>::uninit();
    let bad = storage.as_mut_ptr().cast::<u8>().wrapping_add(1).cast();
    // SAFETY: deliberately invalid extents/alignment are rejected before access.
    unsafe {
        assert!(sub_animpack_open(b"x".as_ptr(), usize::MAX).is_null());
        assert_eq!(sub_animpack_error_code(), SUB_ANIMPACK_ERR_ARG);
        assert_eq!(
            sub_animpack_encode_synthetic(1, 1, 0, bad),
            SUB_ANIMPACK_ERR_ARG
        );
        let mut out = MaybeUninit::<SubAnimJointPose>::uninit();
        assert_eq!(
            sub_animpack_encode_synthetic(1, 1, 0, storage.as_mut_ptr()),
            0
        );
        let buf = storage.assume_init();
        let handle = sub_animpack_open(buf.data, buf.len);
        sub_animpack_free(buf);
        assert!(!handle.is_null());
        assert_eq!(
            sub_animpack_sample_pose(handle, 0, 0., out.as_mut_ptr(), usize::MAX),
            SUB_ANIMPACK_ERR_ARG
        );
        assert_eq!(
            sub_animpack_sample_fk(
                handle,
                0,
                0.,
                out.as_mut_ptr().cast::<u8>().add(1).cast(),
                1
            ),
            SUB_ANIMPACK_ERR_ARG
        );
        sub_animpack_close(handle);
    }
}

#[test]
fn writes_uninitialized_buffers_and_owns_input_copy() {
    use std::mem::MaybeUninit;
    let mut buf = MaybeUninit::uninit();
    let mut pose = MaybeUninit::uninit();
    let mut matrices = MaybeUninit::<[f32; 16]>::uninit();
    // SAFETY: all slots have natural alignment and capacity for one joint.
    // Success precedes each read, and both owned allocations are released once.
    unsafe {
        assert_eq!(sub_animpack_encode_synthetic(1, 2, 0, buf.as_mut_ptr()), 0);
        let buf = buf.assume_init();
        let handle = sub_animpack_open(buf.data, buf.len);
        sub_animpack_free(buf);
        assert!(!handle.is_null());
        assert_eq!(
            sub_animpack_sample_pose(handle, 0, 0., pose.as_mut_ptr(), 0),
            -2
        );
        let err = sub_animpack_error();
        assert!(!std::ffi::CStr::from_ptr(err).is_empty());
        assert_eq!(
            sub_animpack_sample_pose(handle, 0, 0., pose.as_mut_ptr(), 1),
            0
        );
        assert_eq!(sub_animpack_error_code(), 0);
        assert!(pose.assume_init().rotation_xyzw[3].is_finite());
        assert_eq!(
            sub_animpack_sample_fk(handle, 0, 0., matrices.as_mut_ptr().cast(), 1),
            0
        );
        assert_eq!(matrices.assume_init()[15], 1.);
        sub_animpack_close(handle);
    }
}
