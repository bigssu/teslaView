//! cv2's fixed-point 8-bit RGB to CIELAB: the repair's thresholds are in its units.
use std::sync::LazyLock;

struct Tables {
    /// Linear light, 11 bits.
    linear: [i32; 256],
    /// CIE f(t), 15 bits, for t up to 1.5 in steps of 1 / (8 * 255).
    f: Vec<i32>,
    /// RGB to XYZ over the D65 white, 12 bits.
    xyz: [[i32; 3]; 3],
}

static TABLES: LazyLock<Tables> = LazyLock::new(|| {
    let linear = std::array::from_fn(|i| {
        let v = i as f64 / 255.;
        let v = if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) };
        (255. * 8. * v).round_ties_even() as i32
    });
    let f = (0..256 * 3 / 2 * 8)
        .map(|i| {
            let x = i as f64 / (255. * 8.);
            let y = if x < 0.008856 { x * 7.787 + 0.13793103448275862 } else { x.cbrt() };
            (32768. * y).round_ties_even() as i32
        })
        .collect();
    let m: [([f64; 3], f64); 3] = [([0.412453, 0.357580, 0.180423], 0.950456), ([0.212671, 0.715160, 0.072169], 1.), ([0.019334, 0.119193, 0.950227], 1.088754)];
    Tables { linear, f, xyz: m.map(|(r, white)| r.map(|v| (v * 4096. / white).round_ties_even() as i32)) }
});

/// L scaled to 0..255, a and b offset by 128.
pub fn pixel(p: &[u8]) -> [u8; 3] {
    let t = &*TABLES;
    let round = |v: i32, bits: i32| (v + (1 << (bits - 1))) >> bits;
    let c = [0, 1, 2].map(|i| t.linear[p[i] as usize]);
    let [x, y, z] = t.xyz.map(|m| t.f[round(m[0] * c[0] + m[1] * c[1] + m[2] * c[2], 12) as usize]);
    let l = round(296 * y - (16 * 255 * 32768 + 50) / 100, 15);
    [l, round(500 * (x - y) + (128 << 15), 15), round(200 * (y - z) + (128 << 15), 15)].map(|v| v.clamp(0, 255) as u8)
}

/// CIELAB in its usual units (L 0..100).
pub fn units(p: [u8; 3]) -> [f32; 3] {
    [p[0] as f32 * (100. / 255.), p[1] as f32 - 128., p[2] as f32 - 128.]
}

#[cfg(test)]
mod tests {
    #[test]
    fn known_colours() {
        // cv2.cvtColor(..., COLOR_RGB2LAB)
        for (rgb, lab) in [([0; 3], [0, 128, 128]), ([255; 3], [255, 128, 128]), ([255, 0, 0], [136, 208, 195]), ([10, 200, 90], [181, 63, 171]), ([12, 40, 250], [89, 196, 27])] {
            assert_eq!(super::pixel(&rgb), lab, "{rgb:?}");
        }
    }
}
