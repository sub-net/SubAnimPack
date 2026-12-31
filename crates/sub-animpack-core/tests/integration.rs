use sub_animpack_core::synthetic::{
    synthetic_clip_frames, synthetic_rig, synthetic_robot_arm_6dof,
};
use sub_animpack_core::*;

#[test]
fn log_map_worst_case_and_mean_error_contracts() {
    let skel = synthetic_rig(19, false);
    let fc = 120usize;
    let fps = 30.0f32;
    let frames = synthetic_clip_frames(&skel, fc, fps);
    let clip = ClipInput {
        name: "walk_cycle",
        looping: false,
        root_motion: false,
        fps,
        phase_markers: [0.2, 0.5, 0.8],
        frames: &frames,
        events: &[],
    };

    for (contract, tol_m) in [
        (
            ErrorContract::WorstCasePerJoint { pos_tol_m: 1e-4 },
            1e-4f32,
        ),
        (ErrorContract::MeanPerClip { pos_tol_m: 1e-3 }, 1e-3f32),
    ] {
        let opts = EncodeOptions {
            contract,
            profile: CodecProfile::LogMapRans,
            seek_block_frames: 32,
            ..EncodeOptions::default()
        };
        let blob = encode_pack(&skel, core::slice::from_ref(&clip), &opts).expect("encode");
        let raw_bytes = fc * 19 * 28;
        assert!(
            blob.len() < raw_bytes,
            "expected compression: {} vs {}",
            blob.len(),
            raw_bytes
        );

        let pack = open_pack(&blob).expect("open");
        let mut local = vec![JointTransform::default(); 19];
        let mut ref_pos = vec![[0.0f32; 3]; 19];
        let mut rec_pos = vec![[0.0f32; 3]; 19];
        let mut max_err = 0.0f32;
        let mut sum_err = 0.0f64;
        let mut cnt = 0usize;
        for t in 0..fc {
            let time_s = t as f32 / fps;
            sample_pose(&pack, 0, time_s, &mut local).expect("sample");
            skel.compute_fk_positions(&frames[t * 19..(t + 1) * 19], &mut ref_pos);
            skel.compute_fk_positions(&local, &mut rec_pos);
            for j in 0..19 {
                let e = vec3_dist(ref_pos[j], rec_pos[j]);
                assert!(e.is_finite());
                max_err = max_err.max(e);
                sum_err += f64::from(e);
                cnt += 1;
            }
        }
        if matches!(contract, ErrorContract::WorstCasePerJoint { .. }) {
            assert!(max_err <= tol_m, "max_err={max_err:e} tol={tol_m:e}");
        } else {
            let mean = sum_err / cnt as f64;
            assert!(mean <= f64::from(tol_m), "mean={mean:e} tol={tol_m:e}");
        }
    }
}

#[test]
fn smallest3_and_robot_limits_and_dct_roundtrip() {
    let robot = synthetic_robot_arm_6dof();
    let fc = 64usize;
    let frames = synthetic_clip_frames(&robot, fc, 60.0);
    let clip = ClipInput {
        name: "arm_reach",
        looping: false,
        root_motion: false,
        fps: 60.0,
        phase_markers: [0.1, 0.5, 0.9],
        frames: &frames,
        events: &[],
    };

    for profile in [CodecProfile::Smallest3_48B, CodecProfile::Smallest3_32B] {
        let blob = encode_pack(
            &robot,
            core::slice::from_ref(&clip),
            &EncodeOptions {
                profile,
                contract: ErrorContract::FastSmallest3 {
                    bits_per_component: 14,
                },
                ..EncodeOptions::default()
            },
        )
        .expect("encode s3");
        let pack = open_pack(&blob).expect("open s3");
        assert!(pack.skeleton.z_up);
        assert!(pack.skeleton.has_robot_limits);
        let mut local = vec![JointTransform::default(); 6];
        sample_pose(&pack, 0, 0.5, &mut local).expect("seek");
        assert!(local
            .iter()
            .all(|jt| jt.rotation.dot(jt.rotation).is_finite()));
    }

    // Ortho DCT-II mode
    let blob = encode_pack(
        &robot,
        &[clip],
        &EncodeOptions {
            transform_ortho: true,
            profile: CodecProfile::LogMapRans,
            contract: ErrorContract::WorstCasePerJoint { pos_tol_m: 1e-3 },
            ..EncodeOptions::default()
        },
    )
    .expect("encode dct");
    let pack = open_pack(&blob).expect("open dct");
    let mut local = vec![JointTransform::default(); 6];
    sample_pose(&pack, 0, 0.25, &mut local).expect("seek dct");
    assert!((pack.header.flags & FLAG_TRANSFORM_ORTHO) != 0);
}

#[test]
fn quaternion_singularity_o1_seek_and_adversarial() {
    let q0 = Quat::IDENTITY;
    let l0 = q0.to_log_map();
    assert!(l0[0].abs() < 1e-6 && l0[1].abs() < 1e-6 && l0[2].abs() < 1e-6);
    let q180 = Quat::from_xyzw(1.0, 0.0, 0.0, 0.0);
    let l180 = q180.to_log_map();
    let rec = Quat::from_log_map(l180);
    assert!(rec.dot(q180).abs() > 0.999);

    let skel = synthetic_rig(12, true);
    let frames = synthetic_clip_frames(&skel, 65, 30.0);
    let clip = ClipInput {
        name: "seek_test",
        looping: false,
        root_motion: true,
        fps: 30.0,
        phase_markers: [0.0, 0.5, 1.0],
        frames: &frames,
        events: &[],
    };
    let blob = encode_pack(&skel, &[clip], &EncodeOptions::default()).expect("encode");
    let pack = open_pack(&blob).expect("open");
    let mut a = vec![JointTransform::default(); 12];
    let mut b = vec![JointTransform::default(); 12];
    sample_pose(&pack, 0, 1.5, &mut a).expect("seek a");
    sample_pose(&pack, 0, 0.0, &mut b).expect("seek 0");
    sample_pose(&pack, 0, 1.5, &mut b).expect("seek b");
    for j in 0..12 {
        assert_eq!(a[j].translation, b[j].translation);
        assert_eq!(a[j].rotation, b[j].rotation);
    }

    // Batch SoA parity
    let mut soa = PoseBatchSoA::default();
    sample_pose_batch(
        &pack,
        &[PoseRequest {
            clip_idx: 0,
            time_s: 1.5,
        }],
        &mut soa,
    )
    .expect("batch");
    assert_eq!(soa.count, 1);
    assert_eq!(soa.tx[0], a[0].translation[0]);

    // Adversarial header checks
    assert_eq!(
        open_pack(&blob[..16]).unwrap_err(),
        AnimError::TruncatedInput
    );
    let mut bad_magic = blob.clone();
    bad_magic[0] = b'X';
    assert_eq!(open_pack(&bad_magic).unwrap_err(), AnimError::InvalidMagic);
    let mut bad_crc = blob.clone();
    bad_crc[10] ^= 1;
    assert_eq!(open_pack(&bad_crc).unwrap_err(), AnimError::CrcMismatch);
    assert_eq!(
        sample_pose(&pack, 99, 0.0, &mut a).unwrap_err(),
        AnimError::ClipOutOfRange
    );

    // Crafted u64 payload_offset > u32::MAX (with valid header CRC32C) must not truncate on wasm32.
    let mut bad_off = blob.clone();
    bad_off[36..44].copy_from_slice(&((1u64 << 32) + 64).to_le_bytes());
    let new_crc = crc32c(&bad_off[0..60]);
    bad_off[60..64].copy_from_slice(&new_crc.to_le_bytes());
    assert!(open_pack(&bad_off).is_err());
}

#[test]
fn rans_edge_values_roundtrip() {
    let vals: Vec<u32> = vec![
        0,
        1,
        2,
        62,
        63,
        64,
        65,
        127,
        128,
        1000,
        65_535,
        65_536,
        1_000_000,
        2_000_000,
        u32::MAX / 2,
        u32::MAX - 1,
        u32::MAX,
        0,
        0,
        0,
        3,
        7,
        15,
        31,
    ];
    let enc = rans::encode_u32_residuals(&vals);
    let dec = rans::decode_u32_residuals(&enc, vals.len()).expect("rans decode");
    assert_eq!(dec, vals);
}

fn clip(frames: &[JointTransform]) -> ClipInput<'_> {
    ClipInput {
        name: "x",
        fps: 30.,
        looping: false,
        frames,
        events: &[],
        root_motion: false,
        phase_markers: [0.; 3],
    }
}
fn u32_at(b: &[u8], o: usize) -> usize {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as usize
}
fn set(b: &mut [u8], o: usize, v: u32) {
    b[o..o + 4].copy_from_slice(&v.to_le_bytes());
    if o < 60 {
        let crc = crc32c(&b[..60]);
        b[60..64].copy_from_slice(&crc.to_le_bytes());
    }
}

#[test]
fn rejects_missing_or_overlapping_directories_and_payloads() {
    let rig = synthetic_rig(1, false);
    let frames = vec![JointTransform::default(); 65];
    let blob = encode_pack(&rig, &[clip(&frames), clip(&frames)], &Default::default()).unwrap();
    let dir = u32_at(&blob, 28);
    let first = u32_at(&blob, dir + 16);
    for (offset, value) in [
        (dir + 12, 1),
        (dir + 12, u32::MAX),
        (dir + 16, dir as u32),
        (dir + 45 + 16, first as u32),
        (first + 16, 0),
        (first + 8, u32::MAX),
    ] {
        let mut bad = blob.clone();
        set(&mut bad, offset, value);
        assert!(open_pack(&bad).is_err(), "offset {offset}");
    }
}

#[test]
fn allocation_bombs_fail_before_reserving() {
    let rig = synthetic_rig(1, false);
    let clips: Vec<_> = (0..9)
        .map(|_| {
            clip(&[JointTransform {
                translation: [0.; 3],
                rotation: Quat::IDENTITY,
            }])
        })
        .collect();
    let mut blob = encode_pack(&rig, &clips, &Default::default()).unwrap();
    set(&mut blob, 12, 8);
    let dir = u32_at(&blob, 28);
    for i in 0..9 {
        set(&mut blob, dir + 45 * i + 8, MAX_FRAMES_PER_CLIP);
        set(&mut blob, dir + 45 * i + 12, MAX_FRAMES_PER_CLIP / 8);
    }
    assert_eq!(open_pack(&blob).unwrap_err(), AnimError::AllocationLimit);
    assert_eq!(
        codec::decode_seek_block(&[], usize::MAX, 256, CodecProfile::Smallest3_48B),
        Err(AnimError::AllocationLimit)
    );
    let mut r = rans::encode_u32_residuals(&[0; 4]);
    r[..4].copy_from_slice(&u32::MAX.to_le_bytes());
    assert_eq!(
        rans::decode_u32_residuals(&r, u32::MAX as usize),
        Err(AnimError::AllocationLimit)
    );
}

#[test]
fn rejects_nonfinite_metadata_times_steps_and_transforms() {
    let rig = synthetic_rig(1, false);
    let mut frames = [JointTransform::default(); 8];
    for profile in [
        CodecProfile::LogMapRans,
        CodecProfile::Smallest3_48B,
        CodecProfile::Smallest3_32B,
    ] {
        for transform_ortho in [false, true] {
            let opts = EncodeOptions {
                profile,
                transform_ortho,
                ..Default::default()
            };
            let blob = encode_pack(&rig, &[clip(&frames)], &opts).unwrap();
            let dir = u32_at(&blob, 28);
            let block = u32_at(&blob, 36);
            for v in [f32::NAN, f32::INFINITY, 0., -1.] {
                for o in [dir + 4, 20] {
                    let mut bad = blob.clone();
                    set(&mut bad, o, v.to_bits());
                    assert!(open_pack(&bad).is_err());
                }
                let mut bad = blob.clone();
                if profile == CodecProfile::LogMapRans {
                    set(
                        &mut bad,
                        block + if transform_ortho { 5 } else { 6 },
                        v.to_bits(),
                    );
                } else {
                    set(&mut bad, block, f32::NAN.to_bits());
                }
                assert!(open_pack(&bad).unwrap().decode_block(0, 0).is_err());
            }
            assert!(sample_pose(&open_pack(&blob).unwrap(), 0, f32::NAN, &mut frames).is_err());
            frames[0].rotation.x = f32::NAN;
            assert!(encode_pack(&rig, &[clip(&frames)], &opts).is_err());
            frames[0] = JointTransform::default();
        }
    }
    for opts in [
        EncodeOptions {
            rot_tol_rad: f32::NAN,
            ..Default::default()
        },
        EncodeOptions {
            contract: ErrorContract::WorstCasePerJoint {
                pos_tol_m: f32::NAN,
            },
            ..Default::default()
        },
    ] {
        assert!(encode_pack(&rig, &[clip(&frames)], &opts).is_err());
    }
}

#[test]
fn refuses_saturating_quantization() {
    let rig = synthetic_rig(1, false);
    let mut frames = [JointTransform::default(); 3];
    frames[0].translation[1] = 100_000.;
    for transform_ortho in [false, true] {
        assert!(encode_pack(
            &rig,
            &[clip(&frames)],
            &EncodeOptions {
                transform_ortho,
                ..Default::default()
            }
        )
        .is_err());
    }
}

#[test]
fn decoded_dct_and_thinned_fk_and_leaf_rotation_obey_bounds() {
    let rig = synthetic_rig(19, false);
    let mut frames = synthetic_clip_frames(&rig, 120, 30.);
    frames[11 * 19 + 18].rotation = Quat::from_log_map([0.3, -0.5, 0.8]);
    for transform_ortho in [false, true] {
        let opts = EncodeOptions {
            transform_ortho,
            rot_tol_rad: 5e-5,
            ..Default::default()
        };
        let blob = encode_pack(&rig, &[clip(&frames)], &opts).unwrap();
        let pack = open_pack(&blob).unwrap();
        let mut rec = [JointTransform::default(); 19];
        let mut a = [[0.; 3]; 19];
        let mut b = a;
        for (t, frame) in frames.as_chunks::<19>().0.iter().enumerate() {
            sample_pose(&pack, 0, t as f32 / 30., &mut rec).unwrap();
            rig.compute_fk_positions(frame, &mut a);
            rig.compute_fk_positions(&rec, &mut b);
            for j in 0..19 {
                assert!(vec3_dist(a[j], b[j]) <= 1e-4);
                let x = frame[j].rotation.normalize();
                let y = rec[j].rotation.normalize().align_to(x);
                let d = ((x.x - y.x).powi(2)
                    + (x.y - y.y).powi(2)
                    + (x.z - y.z).powi(2)
                    + (x.w - y.w).powi(2))
                .sqrt();
                assert!(4. * (d * 0.5).asin() <= opts.rot_tol_rad);
            }
        }
    }
}

#[test]
fn rans_full_frequency_duplicate_and_unused_data() {
    for values in [vec![], vec![0; 257], vec![u32::MAX; 39]] {
        assert_eq!(
            rans::decode_u32_residuals(&rans::encode_u32_residuals(&values), values.len()).unwrap(),
            values
        );
    }
    let mut bad = rans::encode_u32_residuals(&[0, 1, 2, 3]);
    bad[8] = bad[5];
    assert!(rans::decode_u32_residuals(&bad, 4).is_err());
    for (at, len) in [(24, 2), (28, 1)] {
        let mut bad = rans::encode_u32_residuals(&[0; 4]);
        bad[at] = 1;
        bad.resize(bad.len() + len, 0);
        assert!(rans::decode_u32_residuals(&bad, 4).is_err());
    }
}

#[test]
fn events_round_trip_and_validate_clip_ownership() {
    let rig = synthetic_rig(1, false);
    let frames = [JointTransform::default()];
    let events = [ClipEventInput {
        frame_idx: 0,
        time_s: 0.,
        tag_hash: 42,
        name: "start".into(),
    }];
    let mut b = encode_pack(
        &rig,
        &[ClipInput {
            events: &events,
            ..clip(&frames)
        }],
        &Default::default(),
    )
    .unwrap();
    assert_eq!(open_pack(&b).unwrap().events, events);
    let off = u32_at(&b, 32);
    b[off] = 1;
    assert!(open_pack(&b).is_err());
}

#[test]
fn right_handed_parent_rotation_preserves_pivot_and_axes() {
    let mut rig = synthetic_rig(4, true);
    for j in &mut rig.joints[1..] {
        j.parent = 0;
    }
    let mut local = [JointTransform::default(); 4];
    local[0].translation = [3., -4., 5.];
    local[0].rotation = Quat::from_log_map([0., 0., std::f32::consts::FRAC_PI_2]);
    local[1].translation = [2., 0., 0.];
    local[2].translation = [0., -3., 0.];
    local[3].translation = [0., 0., 4.];
    let mut pos = [[0.; 3]; 4];
    rig.compute_fk_positions(&local, &mut pos);
    for (got, want) in
        pos.into_iter()
            .zip([[3., -4., 5.], [3., -2., 5.], [6., -4., 5.], [3., -4., 9.]])
    {
        assert!(vec3_dist(got, want) < 1e-6);
    }
}

#[test]
fn cached_random_access_matches_block_decode_at_clip_and_block_boundaries() {
    let rig = synthetic_rig(35, true);
    let a = synthetic_clip_frames(&rig, 67, 30.);
    let b = synthetic_clip_frames(&rig, 67, 55.);
    for profile in [
        CodecProfile::LogMapRans,
        CodecProfile::Smallest3_32B,
        CodecProfile::Smallest3_48B,
    ] {
        let bytes = encode_pack(
            &rig,
            &[clip(&a), clip(&b)],
            &EncodeOptions {
                profile,
                ..Default::default()
            },
        )
        .unwrap();
        let pack = open_pack(&bytes).unwrap();
        let mut out = [JointTransform::default(); 35];
        for ci in [0, 1, 0] {
            let frames: Vec<_> = (0..3)
                .flat_map(|i| pack.decode_block(ci, i).unwrap())
                .collect();
            for frame in [65, 31, 63, 0, 66, 33, 1, 32, 31] {
                sample_pose(&pack, ci as u32, frame as f32 / 30., &mut out).unwrap();
                assert_eq!(out, frames[frame * 35..frame * 35 + 35]);
                if frame == 31 || frame == 63 {
                    let t = (frame as f32 + 0.5) / 30.;
                    sample_pose(&pack, ci as u32, t, &mut out).unwrap();
                    for j in 0..35 {
                        let x = frames[frame * 35 + j];
                        let y = frames[(frame + 1) * 35 + j];
                        let frac = t * 30. - frame as f32;
                        assert_eq!(
                            out[j].translation,
                            vec3_lerp(x.translation, y.translation, frac)
                        );
                        assert_eq!(out[j].rotation, x.rotation.slerp(y.rotation, frac));
                    }
                }
            }
        }
    }
}

#[test]
fn fk_rejects_nonfinite_inputs_and_accumulation_overflow() {
    let rig = synthetic_rig(2, false);
    for value in [f32::NAN, f32::MAX] {
        let local = [JointTransform {
            translation: [value, 0., 0.],
            rotation: Quat::IDENTITY,
        }; 32];
        let mut out = [Mat4::IDENTITY; 32];
        assert!(rig.compute_fk(&local, &mut out).is_err());
        assert!(rig.compute_fk_batch(&local, &mut out).is_err());
    }
}
