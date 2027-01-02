use std::env;
use std::fs;
use std::hint::black_box;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::process;
use std::time::Instant;

use sub_animpack_core::synthetic::{synthetic_clip_frames, synthetic_rig};
use sub_animpack_core::*;

fn usage() -> ! {
    eprintln!(
        "sub-animpack {} — skeleton-agnostic animation and joint-trajectory codec (SAP1)\n\
         Usage:\n\
         \tsub-animpack pack --synthetic [--profile logmap|s3-48|s3-32] --output FILE [--json]\n\
         \tsub-animpack unpack --input FILE --output FILE\n\
         \tsub-animpack eval --input FILE --clip IDX --time SEC [--json]\n\
         \tsub-animpack info --input FILE [--json]\n\
         \tsub-animpack verify --input FILE\n\
         \tsub-animpack bench [--json]",
        env!("CARGO_PKG_VERSION")
    );
    process::exit(2);
}

fn next_val(args: &[String], idx: &mut usize, flag: &str) -> String {
    *idx += 1;
    args.get(*idx).cloned().unwrap_or_else(|| {
        eprintln!("error: missing value for {flag}");
        process::exit(2);
    })
}

fn create_temp_sibling(path: &std::path::Path) -> std::io::Result<(PathBuf, fs::File)> {
    use std::io;
    let file_name = path
        .file_name()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "invalid output path"))?;
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => std::path::Path::new("."),
    };
    let pid = process::id();
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    for attempt in 0..16u32 {
        let cand = parent.join(format!(
            ".{}.tmp.{pid}.{stamp}.{attempt}",
            file_name.to_string_lossy()
        ));
        match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&cand)
        {
            Ok(f) => return Ok((cand, f)),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
    Err(io::Error::other("failed to allocate unique temp file"))
}

fn write_atomic(path: &std::path::Path, bytes: &[u8]) -> std::io::Result<()> {
    let (tmp_path, mut file) = create_temp_sibling(path)?;
    if let Err(e) = file.write_all(bytes).and_then(|()| file.sync_all()) {
        drop(file);
        let _ = fs::remove_file(&tmp_path);
        return Err(e);
    }
    drop(file);
    if let Err(e) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(e);
    }
    Ok(())
}

fn cmd_pack(args: &[String]) {
    let mut profile = CodecProfile::LogMapRans;
    let mut out: Option<PathBuf> = None;
    let mut json = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--synthetic" => {}
            "--profile" => {
                profile = match next_val(args, &mut i, "--profile").as_str() {
                    "logmap" => CodecProfile::LogMapRans,
                    "s3-48" => CodecProfile::Smallest3_48B,
                    "s3-32" => CodecProfile::Smallest3_32B,
                    other => {
                        eprintln!("error: unknown profile {other}");
                        process::exit(2);
                    }
                };
            }
            "--output" => out = Some(PathBuf::from(next_val(args, &mut i, "--output"))),
            "--json" => json = true,
            other => {
                eprintln!("error: unknown flag {other}");
                usage();
            }
        }
        i += 1;
    }
    let skel = synthetic_rig(19, false);
    let frames = synthetic_clip_frames(&skel, 90, 30.0);
    let clip = ClipInput {
        name: "synthetic_walk",
        looping: true,
        root_motion: false,
        fps: 30.0,
        phase_markers: [0.2, 0.5, 0.8],
        frames: &frames,
        events: &[],
    };
    let blob = checked(encode_pack(
        &skel,
        &[clip],
        &EncodeOptions {
            profile,
            ..EncodeOptions::default()
        },
    ));
    if let Some(p) = out {
        if let Err(e) = write_atomic(&p, &blob) {
            eprintln!("error: failed to write {}: {e}", p.display());
            process::exit(1);
        }
    }
    let raw_bytes = 90 * 19 * 28;
    if json {
        println!(
            "{{\"bytes\":{},\"raw_bytes\":{},\"ratio\":{:.2}}}",
            blob.len(),
            raw_bytes,
            raw_bytes as f64 / blob.len().max(1) as f64
        );
    } else {
        println!(
            "pack: {} bytes (raw {} bytes, ratio {:.2}x)",
            blob.len(),
            raw_bytes,
            raw_bytes as f64 / blob.len().max(1) as f64
        );
    }
}

fn cmd_unpack(args: &[String]) {
    let mut input: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--input" => input = Some(PathBuf::from(next_val(args, &mut i, "--input"))),
            "--output" => output = Some(PathBuf::from(next_val(args, &mut i, "--output"))),
            other => {
                eprintln!("error: unknown flag {other}");
                usage();
            }
        }
        i += 1;
    }
    let bytes = checked(fs::read(input.unwrap_or_else(|| usage())));
    let pack = checked(open_pack(&bytes));
    let output = output.unwrap_or_else(|| usage());
    checked(verify(&pack));
    let (tmp_path, file) = checked(create_temp_sibling(&output));
    let res = (|| -> std::io::Result<u64> {
        let mut raw = BufWriter::new(file);
        let count = unpack(&pack, &mut raw)?;
        raw.flush()?;
        let file = raw
            .into_inner()
            .map_err(std::io::IntoInnerError::into_error)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&tmp_path, &output)?;
        Ok(count)
    })();
    let count = match res {
        Ok(n) => n,
        Err(e) => {
            let _ = fs::remove_file(&tmp_path);
            eprintln!("error: failed to write {}: {e}", output.display());
            process::exit(1);
        }
    };
    println!("unpack: wrote {count} raw bytes");
}

fn checked<T, E: std::fmt::Display>(result: Result<T, E>) -> T {
    result.unwrap_or_else(|e| {
        eprintln!("error: {e}");
        process::exit(1)
    })
}

fn verify(pack: &AnimPackView<'_>) -> Result<(), AnimError> {
    for (ci, clip) in pack.clips.iter().enumerate() {
        for bi in 0..clip.block_count {
            pack.decode_block(ci, bi as usize)?;
        }
    }
    Ok(())
}

fn unpack(pack: &AnimPackView<'_>, raw: &mut impl Write) -> std::io::Result<u64> {
    let mut count = 0;
    for (ci, clip) in pack.clips.iter().enumerate() {
        for bi in 0..clip.block_count {
            let block = pack
                .decode_block(ci, bi as usize)
                .map_err(|e| std::io::Error::other(e.to_string()))?;
            for jt in block {
                let q = jt.rotation;
                for v in jt.translation.into_iter().chain([q.x, q.y, q.z, q.w]) {
                    raw.write_all(&v.to_le_bytes())?;
                    count += 4;
                }
            }
        }
    }
    Ok(count)
}

fn cmd_eval(args: &[String]) {
    let mut input: Option<PathBuf> = None;
    let mut clip_idx: u32 = 0;
    let mut time_s: f32 = 0.0;
    let mut json = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--input" => input = Some(PathBuf::from(next_val(args, &mut i, "--input"))),
            "--clip" => {
                clip_idx = next_val(args, &mut i, "--clip")
                    .parse()
                    .unwrap_or_else(|_| {
                        eprintln!("error: invalid --clip value");
                        process::exit(2);
                    });
            }
            "--time" => {
                time_s = next_val(args, &mut i, "--time")
                    .parse()
                    .unwrap_or_else(|_| {
                        eprintln!("error: invalid --time value");
                        process::exit(2);
                    });
            }
            "--json" => json = true,
            other => {
                eprintln!("error: unknown flag {other}");
                usage();
            }
        }
        i += 1;
    }
    let bytes = checked(fs::read(input.unwrap_or_else(|| usage())));
    let pack = checked(open_pack(&bytes));
    let mut pose = vec![JointTransform::default(); pack.skeleton.joints.len()];
    checked(sample_pose(&pack, clip_idx, time_s, &mut pose));
    if json {
        println!(
            "{{\"clip\":{clip_idx},\"time_s\":{time_s:.4},\"joints\":{},\"root_t\":[{:.5},{:.5},{:.5}]}}",
            pose.len(),
            pose[0].translation[0],
            pose[0].translation[1],
            pose[0].translation[2]
        );
    } else {
        println!(
            "eval: clip={clip_idx} t={time_s:.3}s joints={} root_t={:?}",
            pose.len(),
            pose[0].translation
        );
    }
}

fn cmd_info_verify(args: &[String], verify_only: bool) {
    let mut input: Option<PathBuf> = None;
    let mut json = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--input" => input = Some(PathBuf::from(next_val(args, &mut i, "--input"))),
            "--json" => json = true,
            other => {
                eprintln!("error: unknown flag {other}");
                usage();
            }
        }
        i += 1;
    }
    let bytes = checked(fs::read(input.unwrap_or_else(|| usage())));
    let pack = open_pack(&bytes).unwrap_or_else(|e| {
        eprintln!("error: invalid SAP1: {e}");
        process::exit(1);
    });
    if verify_only {
        checked(verify(&pack));
        println!(
            "verify: OK (joints={}, clips={})",
            pack.header.joint_count, pack.header.clip_count
        );
    } else if json {
        println!(
            "{{\"joints\":{},\"clips\":{},\"seek_block_frames\":{},\"payload_bytes\":{}}}",
            pack.header.joint_count,
            pack.header.clip_count,
            pack.header.seek_block_frames,
            pack.header.payload_len
        );
    } else {
        println!(
            "SAP1 v1: joints={} clips={} seek_block={} payload={} bytes",
            pack.header.joint_count,
            pack.header.clip_count,
            pack.header.seek_block_frames,
            pack.header.payload_len
        );
    }
}

fn rate(iters: usize, units: usize, mut run: impl FnMut(usize)) -> f64 {
    let start = Instant::now();
    for i in 0..iters {
        run(i);
    }
    (iters * units) as f64 / start.elapsed().as_secs_f64().max(1e-9)
}

fn sample_rate(pack: &AnimPackView<'_>, fc: usize) -> f64 {
    let mut pose = vec![JointTransform::default(); pack.skeleton.joints.len()];
    rate(2000, 1, |i| {
        sample_pose(pack, 0, black_box((i % fc) as f32 / 30.), &mut pose).unwrap();
        black_box(&pose);
    })
}

fn cmd_bench(args: &[String]) {
    let json = args.iter().any(|a| a == "--json");
    let skel = synthetic_rig(19, false);
    let fc = 120usize;
    let frames = synthetic_clip_frames(&skel, fc, 30.0);
    let clip = ClipInput {
        name: "bench_walk",
        looping: true,
        root_motion: false,
        fps: 30.0,
        phase_markers: [0.2, 0.5, 0.8],
        frames: &frames,
        events: &[],
    };
    let encode = |profile, transform_ortho| {
        let contract = match profile {
            CodecProfile::LogMapRans => EncodeOptions::default().contract,
            CodecProfile::Smallest3_48B => ErrorContract::FastSmallest3 {
                bits_per_component: 14,
            },
            CodecProfile::Smallest3_32B => ErrorContract::FastSmallest3 {
                bits_per_component: 10,
            },
        };
        encode_pack(
            &skel,
            std::slice::from_ref(&clip),
            &EncodeOptions {
                profile,
                contract,
                transform_ortho,
                ..Default::default()
            },
        )
        .unwrap()
    };
    let lm = encode(CodecProfile::LogMapRans, false);
    let s48 = encode(CodecProfile::Smallest3_48B, false);
    let pack = open_pack(&lm).unwrap();
    let lm_ps = sample_rate(&pack, fc);
    let s48_ps = sample_rate(&open_pack(&s48).unwrap(), fc);
    let s32 = encode(CodecProfile::Smallest3_32B, false);
    let dct = encode(CodecProfile::LogMapRans, true);
    let dct_pack = open_pack(&dct).unwrap();
    let s32_ps = sample_rate(&open_pack(&s32).unwrap(), fc);
    let lm_encode = rate(8, fc, |_| {
        black_box(encode(CodecProfile::LogMapRans, false));
    });
    let dct_encode = rate(8, fc, |_| {
        black_box(encode(CodecProfile::LogMapRans, true));
    });
    let dct_decode = rate(16, fc, |_| {
        for block in 0..dct_pack.clips[0].block_count {
            black_box(dct_pack.decode_block(0, block as usize).unwrap());
        }
    });
    let residuals: Vec<u32> = (0..16384u32)
        .map(|i| if i % 7 == 0 { i * 3 } else { i % 32 })
        .collect();
    let encoded = rans::encode_u32_residuals(&residuals);
    let rans_enc = rate(24, residuals.len(), |_| {
        black_box(rans::encode_u32_residuals(&residuals));
    });
    let rans_dec = rate(24, residuals.len(), |_| {
        black_box(rans::decode_u32_residuals(&encoded, residuals.len()).unwrap());
    });
    let mut models = vec![Mat4::IDENTITY; frames.len()];
    let fk = rate(2400, 1, |i| {
        let start = (i % fc) * 19;
        skel.compute_fk(&frames[start..start + 19], &mut models[..19])
            .unwrap();
        black_box(&models[..19]);
    });
    let fk_batch = rate(20, fc, |_| {
        skel.compute_fk_batch(&frames, &mut models).unwrap();
        black_box(&models);
    });
    let reqs: Vec<_> = (0..fc)
        .map(|i| PoseRequest {
            clip_idx: 0,
            time_s: i as f32 / 30.,
        })
        .collect();
    let mut soa = PoseBatchSoA::default();
    let batch = rate(20, fc, |_| {
        sample_pose_batch(&pack, &reqs, &mut soa).unwrap();
        black_box(&soa);
    });
    let big = synthetic_rig(128, true);
    let big_frames = synthetic_clip_frames(&big, fc, 30.);
    let large = encode_pack(
        &big,
        &[ClipInput {
            frames: &big_frames,
            ..clip
        }],
        &EncodeOptions {
            contract: ErrorContract::WorstCasePerJoint { pos_tol_m: 1e-3 },
            ..Default::default()
        },
    )
    .unwrap();
    let large_ps = sample_rate(&open_pack(&large).unwrap(), fc);
    #[cfg(feature = "gpu")]
    black_box(sub_animpack_wgpu::SHADER_MODULES);
    let sizes = [
        ("logmap_bytes", lm.len()),
        ("s3_48_bytes", s48.len()),
        ("raw_bytes", fc * 19 * 28),
        ("s3_32_bytes", s32.len()),
        ("dct_bytes", dct.len()),
        ("logmap_128_bytes", large.len()),
    ];
    let rates = [
        ("logmap_poses_per_s", lm_ps),
        ("s3_48_poses_per_s", s48_ps),
        ("s3_32_poses_per_s", s32_ps),
        ("logmap_encode_poses_per_s", lm_encode),
        ("dct_encode_poses_per_s", dct_encode),
        ("dct_decode_poses_per_s", dct_decode),
        ("rans_encode_values_per_s", rans_enc),
        ("rans_decode_values_per_s", rans_dec),
        ("fk_poses_per_s", fk),
        ("fk_batch_poses_per_s", fk_batch),
        ("batch_poses_per_s", batch),
        ("logmap_128_poses_per_s", large_ps),
    ];
    let fields = sizes
        .iter()
        .map(|(k, v)| (k, v.to_string()))
        .chain(rates.iter().map(|(k, v)| (k, format!("{v:.1}"))));
    if json {
        let fields: Vec<_> = fields
            .map(|(key, value)| format!(r#""{key}":{value}"#))
            .collect();
        println!("{{{}}}", fields.join(","));
    } else {
        for (key, value) in fields {
            println!("{key} = {value}");
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        usage();
    }
    match args[1].as_str() {
        "--version" | "-V" => println!("sub-animpack {}", env!("CARGO_PKG_VERSION")),
        "--help" | "-h" => usage(),
        "pack" => cmd_pack(&args[2..]),
        "unpack" => cmd_unpack(&args[2..]),
        "eval" => cmd_eval(&args[2..]),
        "info" => cmd_info_verify(&args[2..], false),
        "verify" => cmd_info_verify(&args[2..], true),
        "bench" => cmd_bench(&args[2..]),
        other => {
            eprintln!("error: unknown command '{other}'");
            usage();
        }
    }
}

#[test]
fn looping_export_and_verify_visit_the_final_block() {
    let rig = synthetic_rig(1, false);
    let mut frames = [JointTransform::default(); 33];
    frames[32].translation[0] = 7.;
    let clip = ClipInput {
        name: "x",
        looping: true,
        frames: &frames,
        fps: 30.,
        root_motion: false,
        events: &[],
        phase_markers: [0.; 3],
    };
    let mut blob = encode_pack(&rig, &[clip], &Default::default()).unwrap();
    let pack = open_pack(&blob).unwrap();
    let mut raw = Vec::new();
    assert_eq!(unpack(&pack, &mut raw).unwrap(), 33 * 28);
    assert_eq!(&raw[32 * 28..32 * 28 + 4], &7f32.to_le_bytes());
    *blob.last_mut().unwrap() ^= 128;
    assert!(verify(&open_pack(&blob).unwrap()).is_err());
}
