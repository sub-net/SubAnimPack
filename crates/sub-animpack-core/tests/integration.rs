use sub_animpack_core::synthetic::{
    synthetic_clip_frames, synthetic_rig, synthetic_robot_arm_6dof,
};
use sub_animpack_core::*;

#[test]
fn log_map_worst_case_and_mean_error_contracts() {
    let skel = synthetic_rig(19, false);
    let fc = 90usize;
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
            assert!(max_err <= tol_m * 1.15, "max_err={max_err:e} tol={tol_m:e}");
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
