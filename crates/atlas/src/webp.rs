//! Lossy WebP with lossless alpha, the format the viewer streams the ground in.
use anyhow::{anyhow, ensure, Context, Result};
use ds_core::img::Img;
use image_webp::{ColorType, WebPDecoder, WebPEncoder};
use std::io::Cursor;
use webp_rust::{encoder::encode_lossy_rgba_to_vp8_with_config, LossyEncodingConfig};

/// Straight RGBA to a WebP file.
pub fn encode(m: &Img<u8>) -> Result<Vec<u8>> {
    ensure!(m.c == 4, "expected an RGBA image");
    let (w, h) = (m.w, m.h);
    // Matches the error of libwebp's quality 92, which the original used, at about its size.
    let cfg = LossyEncodingConfig { quality: 95., method: 3, segments: 1, filter_strength: 0, ..Default::default() };
    // webp-rust 0.5 writes a broken stream when only 1 to 2 % of the 16-pixel blocks are empty: it drops
    // their data but does not announce that. Empty rows below the picture keep the share above that;
    // blocks are stored row by row, so the true height in the header hides them again.
    ensure!(w > 0 && h > 0 && h < 1 << 14, "unsupported size {w} x {h}");
    let rows = h.div_ceil(16);
    let padded = (rows + 2 + rows.div_ceil(20)) * 16;
    let mut data = m.data.clone();
    data.resize(w * padded * 4, 0);
    let mut vp8 = encode_lossy_rgba_to_vp8_with_config(w, padded, &data, &cfg).map_err(|e| anyhow!("VP8: {e:?}"))?;
    ensure!(vp8.get(3..6) == Some(&[0x9d, 1, 0x2a]) && vp8.get(8..10) == Some(&(padded as u16).to_le_bytes()), "unexpected VP8 frame layout");
    vp8[8..10].copy_from_slice(&(h as u16).to_le_bytes());

    // Alpha: gradient filter (method 3), then a VP8L stream without its 5-byte header.
    let a = |x: usize, y: usize| m.data[(y * w + x) * 4 + 3];
    let residual: Vec<u8> = (0..w * h)
        .map(|i| {
            let (x, y) = (i % w, i / w);
            let guess = match (x, y) {
                (0, 0) => 0,
                (_, 0) => a(x - 1, 0),
                (0, _) => a(0, y - 1),
                _ => (a(x - 1, y) as i32 + a(x, y - 1) as i32 - a(x - 1, y - 1) as i32).clamp(0, 255) as u8,
            };
            a(x, y).wrapping_sub(guess)
        })
        .collect();
    let mut file = vec![];
    WebPEncoder::new(&mut file).encode(&residual, w as u32, h as u32, ColorType::L8)?;
    ensure!(file.get(12..16) == Some(b"VP8L"), "unexpected lossless WebP layout");
    let n = u32::from_le_bytes(file[16..20].try_into()?) as usize;
    let mut alpha = vec![3 << 2 | 1];
    alpha.extend(&file[25..20 + n]);

    let mut canvas = vec![0x10, 0, 0, 0]; // has alpha
    for v in [w, h] {
        canvas.extend(&(v as u32 - 1).to_le_bytes()[..3]);
    }
    let mut out = b"RIFF\0\0\0\0WEBP".to_vec();
    for (tag, data) in [(b"VP8X", canvas), (b"ALPH", alpha), (b"VP8 ", vp8)] {
        out.extend(tag);
        out.extend((data.len() as u32).to_le_bytes());
        out.extend(&data);
        out.resize(out.len().next_multiple_of(2), 0);
    }
    let n = out.len() as u32 - 8;
    out[4..8].copy_from_slice(&n.to_le_bytes());
    // A broken texture would only show as a hole in the viewer.
    WebPDecoder::new(Cursor::new(&out)).and_then(|mut d| d.read_image(&mut vec![0; w * h * 4])).context("the encoded texture does not decode")?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pictures with every share of empty blocks, the few-per-cent ones included.
    #[test]
    fn any_share_of_empty_blocks_decodes() {
        let (w, h) = (256, 256);
        for empty in [0, 1, 2, 3, 5, 6, 8, 40, 256] {
            let mut m = Img::new(w, h, 4);
            let mut r = 1u32;
            for (i, p) in m.data.chunks_exact_mut(4).enumerate() {
                r = r.wrapping_mul(1664525).wrapping_add(1013904223);
                if i / w / 16 * 16 + i % w / 16 >= empty {
                    p.copy_from_slice(&[(r >> 24) as u8, (r >> 16) as u8, 90, 255]);
                }
            }
            encode(&m).unwrap_or_else(|e| panic!("{empty} empty blocks: {e:#}"));
        }
    }

    #[test]
    fn colour_is_close_and_alpha_exact() {
        let (w, h) = (75, 50);
        let mut m = Img::new(w, h, 4);
        for (i, p) in m.data.chunks_exact_mut(4).enumerate() {
            let (x, y) = (i % w, i / w);
            p.copy_from_slice(&[(60 + x) as u8, (90 + y) as u8, 100, (1 + x * y % 255) as u8]);
        }
        let p = std::env::temp_dir().join(format!("ds-atlas-{}.webp", std::process::id()));
        std::fs::write(&p, encode(&m).unwrap()).unwrap();
        let o = ds_core::img::read_webp(&p).unwrap();
        std::fs::remove_file(&p).unwrap();
        assert_eq!((o.w, o.h, o.c), (w, h, 4));
        for (a, b) in m.data.chunks_exact(4).zip(o.data.chunks_exact(4)) {
            assert_eq!(a[3], b[3]);
            assert!((0..3).all(|k| a[k].abs_diff(b[k]) < 12), "{a:?} {b:?}");
        }
    }
}
