//! Compares with values written by tests/golden/core.py. Skipped when they are absent.
use ds_core::{cv::*, geom::*, img::*, npz::Npz};
use std::path::PathBuf;

fn dir() -> Option<PathBuf> {
    let d = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/golden");
    if !d.join("rig.npz").exists() {
        eprintln!("skipped: run tests/golden/core.py first");
        return None;
    }
    Some(d)
}

/// (mean, max) absolute difference.
fn diff(a: &[f32], b: &[f64]) -> (f64, f64) {
    assert_eq!(a.len(), b.len());
    let d: Vec<f64> = a.iter().zip(b).map(|(x, y)| (*x as f64 - y).abs()).collect();
    (d.iter().sum::<f64>() / d.len() as f64, d.iter().cloned().fold(0., f64::max))
}

#[test]
fn opencv_kernels() {
    let Some(d) = dir() else { return };
    let z = Npz::open(&d.join("cv.npz")).unwrap();
    let rgb = read_rgb(&d.join("rgb.png")).unwrap();
    let gray8 = |k: &str| Img::from_vec(z.get(k).unwrap().shape[1], z.get(k).unwrap().shape[0], 1, z.get(k).unwrap().bytes.clone());
    let g = rgb.channel(0);
    let f = g.map(|v| v as f32);
    let check = |name: &str, a: Vec<f32>, mean: f64, max: f64| {
        let (m, x) = diff(&a, &z.f64(name).unwrap());
        println!("{name:9} mean {m:.5} max {x:.5}");
        assert!(m <= mean && x <= max, "{name}: mean {m} max {x}");
    };
    let u = |m: Img<u8>| m.map(|v| v as f32).data;
    check("gray", u(to_gray(&rgb)), 0., 0.);
    check("jpg_rgb", u(read_rgb(&d.join("rgb.jpg")).unwrap()), 1., 12.);
    check("jpg_gray", u(read_gray(&d.join("rgb.jpg")).unwrap()), 0.2, 2.);
    check("area", u(resize_area(&rgb, 117, 83)), 0.01, 1.);
    check("half", u(resize_area(&rgb, 160, 120)), 0., 0.);
    // cv2 rounds 8-bit bilinear weights to 11 bits; one level of difference is expected.
    check("linear", u(resize_linear(&rgb, 417, 283)), 0.2, 1.);
    check("near", u(resize_nearest(&rgb, 117, 283)), 0., 0.);
    check("gauss", gaussian(&f, 2.3).data, 1e-3, 1e-2);
    check("box", box_blur(&f, 7).data, 1e-3, 1e-2);
    check("sobel", sobel(&f).0.data, 1e-3, 1e-2);
    check("pyr", u(pyr_down(&g)), 0., 0.);
    let e = Element::ellipse(7, 5);
    check("dilate", u(dilate(&g, &e)), 0., 0.);
    check("erode", u(erode(&g, &e)), 0., 0.);
    let blob = gray8("blob");
    check("opened", u(open(&blob, &Element::rect(5, 5))), 0., 0.);
    let f32s = |k: &str| z.get(k).unwrap().f32().unwrap();
    check("remap", u(remap_linear(&rgb, &f32s("mx"), &f32s("my"), 320, Border::Constant(9))), 0.3, 6.);
    check("dist", distance(&blob).data, 1e-5, 1e-4);
    let mut a: Vec<f32> = components(&blob).1[1..].iter().map(|b| b.area as f32).collect();
    a.sort_by(f32::total_cmp);
    check("areas", a, 0., 0.);

    let c = good_features(&g, 120, 0.012, 8., None, 5);
    let want = f32s("corners");
    let same = want.chunks(2).filter(|w| c.iter().any(|p| p == *w)).count();
    println!("corners {same}/{} ({} found)", want.len() / 2, c.len());
    assert!(same * 100 >= want.len() / 2 * 95);
    let pts: Vec<[f32; 2]> = want.chunks(2).map(|v| [v[0], v[1]]).collect();
    let pyr = |m: &Gray| LkPyramid::new(m, 2, 19);
    let q = lucas_kanade(&pyr(&g), &pyr(&gray8("g2")), &pts, None, &LkParams { win: 19, levels: 2, iters: 18, eps: 0.03 });
    let (flow, ok) = (f32s("flow"), z.f64("flow_ok").unwrap());
    let mut e: Vec<f64> = vec![];
    let mut status = 0;
    for i in 0..pts.len() {
        status += (q[i].is_some() == (ok[i] > 0.)) as usize;
        if let (Some(q), true) = (q[i], ok[i] > 0.) {
            e.push((q[0] as f64 - flow[2 * i] as f64).hypot(q[1] as f64 - flow[2 * i + 1] as f64));
        }
    }
    let (m, p) = (ds_core::util::median(&e), ds_core::util::percentile(&e, 95.));
    println!("flow median {m:.4} p95 {p:.4} px, status agrees {status}/{}", pts.len());
    assert!(m < 0.01 && p < 0.1 && status * 100 >= pts.len() * 97);
}

#[test]
fn camera_and_trajectory() {
    let Some(d) = dir() else { return };
    let z = Npz::open(&d.join("rig.npz")).unwrap();
    let rig = Rig::load(&d.join("rig.json")).unwrap();
    let close = |a: f64, b: f64, tol: f64| assert!((a - b).abs() <= tol || (a.is_nan() && b.is_nan()), "{a} != {b}");
    let x = z.f64("X").unwrap();
    for c in rig.cams() {
        let g = |s: &str| z.f64(&format!("{}_{s}", c.name)).unwrap();
        let (uv, ok, pix, ray) = (g("uv"), g("ok"), g("pix"), g("ray"));
        for (i, p) in x.chunks(3).enumerate() {
            let q = c.project(V3::new(p[0], p[1], p[2]));
            assert_eq!(q.is_some(), ok[i] != 0., "{} point {i}", c.name);
            if let Some(q) = q {
                close(q.x, uv[2 * i], 1e-7);
                close(q.y, uv[2 * i + 1], 1e-7);
            }
        }
        for (i, p) in pix.chunks(2).enumerate() {
            match c.unproject(V2::new(p[0], p[1])) {
                Some(r) => (0..3).for_each(|k| close(r[k], ray[3 * i + k], 1e-9)),
                None => assert!(ray[3 * i].is_nan()),
            }
        }
    }
    let tr = Trajectory::load(&d.join("poses/test.npz")).unwrap();
    let (pose, plane) = (z.f64("pose").unwrap(), z.f64("plane").unwrap());
    for (i, t) in z.f64("ts").unwrap().into_iter().enumerate() {
        let m = tr.world_ego(t).rows();
        (0..16).for_each(|k| close(m[k / 4][k % 4], pose[16 * i + k], 1e-10));
        let (n, h) = tr.ground_plane(t);
        (0..3).for_each(|k| close(n[k], plane[4 * i + k], 1e-10));
        close(h, plane[4 * i + 3], 1e-10);
    }
}
