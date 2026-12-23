use ds_ai::*;
use ds_core::npz::Array;
use serde_json::json;

/// Needs a Python with NumPy in DASHSPLAT_PYTHON.
#[test]
fn round_trip() {
    if std::env::var_os("DASHSPLAT_PYTHON").is_none() {
        eprintln!("skipped: set DASHSPLAT_PYTHON");
        return;
    }
    let mut w = Worker::start(concat!(env!("CARGO_MANIFEST_DIR"), "/../..").as_ref()).unwrap();
    // Larger than any pipe buffer, both ways at once.
    let big: Vec<f32> = (0..3_000_000).map(|v| v as f32).collect();
    let req = |i: usize| Request { op: "echo", args: json!({"i": i}), arrays: vec![Array::new(&[1500, 2000], &big), Array::new(&[2], &[true, false])] };
    let mut seen = vec![];
    w.stream((0..5).map(|i| Ok(req(i))), |i, r| {
        assert_eq!(r.arrays[0].f32()?, big);
        assert_eq!(r.arrays[1].dtype, "b1");
        seen.push((i, r.result["i"].as_u64().unwrap()));
        Ok(())
    })
    .unwrap();
    assert_eq!(seen, (0..5).map(|i| (i as usize, i)).collect::<Vec<_>>());
    let e = w.call(Request { op: "echo", args: json!({"fail": true}), arrays: vec![] }).err().unwrap();
    assert!(e.to_string().contains("requested failure"));
    // The worker survives a failed request.
    assert_eq!(w.call(req(9)).unwrap().result["i"], 9);
}
