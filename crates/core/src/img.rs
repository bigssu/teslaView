//! 8/16-bit and float images, JPEG and PNG files.
use crate::util::write_atomic;
use anyhow::{bail, Context, Result};
use std::{fs, io::Cursor, path::Path};

/// Interleaved image: `data[(y * w + x) * c + k]`.
#[derive(Clone, Debug, PartialEq)]
pub struct Img<T> {
    pub w: usize,
    pub h: usize,
    pub c: usize,
    pub data: Vec<T>,
}
pub type Gray = Img<u8>;
pub type Rgb = Img<u8>;
pub type ImgF = Img<f32>;

impl<T: Copy + Default> Img<T> {
    pub fn new(w: usize, h: usize, c: usize) -> Self {
        Self { w, h, c, data: vec![T::default(); w * h * c] }
    }
    pub fn from_vec(w: usize, h: usize, c: usize, data: Vec<T>) -> Self {
        assert_eq!(data.len(), w * h * c, "image size does not match its data");
        Self { w, h, c, data }
    }
    #[inline]
    pub fn at(&self, x: usize, y: usize) -> T {
        self.data[(y * self.w + x) * self.c]
    }
    #[inline]
    pub fn px(&self, x: usize, y: usize) -> &[T] {
        let i = (y * self.w + x) * self.c;
        &self.data[i..i + self.c]
    }
    #[inline]
    pub fn px_mut(&mut self, x: usize, y: usize) -> &mut [T] {
        let i = (y * self.w + x) * self.c;
        &mut self.data[i..i + self.c]
    }
    pub fn row(&self, y: usize) -> &[T] {
        &self.data[y * self.w * self.c..(y + 1) * self.w * self.c]
    }
    pub fn map<U>(&self, f: impl Fn(T) -> U) -> Img<U> {
        Img { w: self.w, h: self.h, c: self.c, data: self.data.iter().map(|&v| f(v)).collect() }
    }
    pub fn crop(&self, x: usize, y: usize, w: usize, h: usize) -> Self {
        let mut data = Vec::with_capacity(w * h * self.c);
        for j in y..y + h {
            data.extend_from_slice(&self.row(j)[x * self.c..(x + w) * self.c]);
        }
        Self { w, h, c: self.c, data }
    }
    pub fn channel(&self, k: usize) -> Self {
        Self { w: self.w, h: self.h, c: 1, data: self.data.iter().skip(k).step_by(self.c).copied().collect() }
    }
}

/// Decoded file at its stored depth and channel count (cv2.IMREAD_UNCHANGED, but RGB order).
pub enum Any {
    U8(Img<u8>),
    U16(Img<u16>),
}

fn jpeg(b: &[u8], gray: bool) -> Result<Img<u8>> {
    use zune_jpeg::{zune_core::{bytestream::ZCursor, colorspace::ColorSpace, options::DecoderOptions}, JpegDecoder};
    let cs = if gray { ColorSpace::Luma } else { ColorSpace::RGB };
    let mut d = JpegDecoder::new_with_options(ZCursor::new(b), DecoderOptions::default().jpeg_set_out_colorspace(cs));
    let data = d.decode().map_err(|e| anyhow::anyhow!("JPEG: {e:?}"))?;
    let (w, h) = d.dimensions().context("JPEG without dimensions")?;
    Ok(Img::from_vec(w, h, if gray { 1 } else { 3 }, data))
}

fn png_decode(b: &[u8]) -> Result<Any> {
    let mut d = png::Decoder::new(Cursor::new(b));
    d.set_transformations(png::Transformations::EXPAND);
    let mut r = d.read_info()?;
    let mut buf = vec![0; r.output_buffer_size().context("PNG too large")?];
    let i = r.next_frame(&mut buf)?;
    buf.truncate(i.buffer_size());
    let (w, h, c) = (i.width as usize, i.height as usize, i.color_type.samples());
    Ok(match i.bit_depth {
        png::BitDepth::Sixteen => Any::U16(Img::from_vec(w, h, c, buf.chunks_exact(2).map(|v| u16::from_be_bytes([v[0], v[1]])).collect())),
        _ => Any::U8(Img::from_vec(w, h, c, buf)),
    })
}

pub fn read_any(p: &Path) -> Result<Any> {
    let b = fs::read(p).with_context(|| format!("read {}", p.display()))?;
    if b.starts_with(&[0xff, 0xd8]) { jpeg(&b, false).map(Any::U8) } else { png_decode(&b) }.with_context(|| p.display().to_string())
}

/// 3-channel RGB (alpha dropped, gray replicated).
pub fn read_rgb(p: &Path) -> Result<Rgb> {
    let Any::U8(m) = read_any(p)? else { bail!("{}: expected an 8-bit image", p.display()) };
    if m.c == 3 {
        return Ok(m);
    }
    let data = m.data.chunks_exact(m.c).flat_map(|v| if m.c < 3 { [v[0]; 3] } else { [v[0], v[1], v[2]] }).collect();
    Ok(Img::from_vec(m.w, m.h, 3, data))
}

/// Colour picture at 1/k size (cv2.IMREAD_REDUCED_COLOR_k): means of k x k pixels, sizes rounded up.
pub fn read_reduced(p: &Path, k: usize) -> Result<Rgb> {
    let m = read_rgb(p)?;
    let (w, h) = (m.w.div_ceil(k), m.h.div_ceil(k));
    let mut o = Rgb::new(w, h, 3);
    let mut sum = vec![0u32; w * 3];
    for (y, out) in o.data.chunks_exact_mut(w * 3).enumerate() {
        sum.fill(0);
        for j in 0..k {
            let row = m.row((y * k + j).min(m.h - 1));
            for (x, s) in sum.chunks_exact_mut(3).enumerate() {
                for i in 0..k {
                    let q = 3 * (x * k + i).min(m.w - 1);
                    (0..3).for_each(|c| s[c] += row[q + c] as u32);
                }
            }
        }
        out.iter_mut().zip(&sum).for_each(|(o, s)| *o = ((s + (k * k / 2) as u32) / (k * k) as u32) as u8);
    }
    Ok(o)
}

/// 8-bit luma. JPEGs decode their Y plane directly, as OpenCV does.
pub fn read_gray(p: &Path) -> Result<Gray> {
    let b = fs::read(p).with_context(|| format!("read {}", p.display()))?;
    let ctx = || p.display().to_string();
    if b.starts_with(&[0xff, 0xd8]) {
        return jpeg(&b, true).with_context(ctx);
    }
    match png_decode(&b).with_context(ctx)? {
        Any::U8(m) if m.c == 1 => Ok(m),
        Any::U8(m) if m.c == 2 => Ok(m.channel(0)),
        Any::U8(m) => Ok(crate::cv::to_gray(&m)),
        Any::U16(_) => bail!("{}: expected an 8-bit image", p.display()),
    }
}

/// Instance-id masks: 8 or 16 bit, widened to u16.
pub fn read_ids(p: &Path) -> Result<Img<u16>> {
    Ok(match read_any(p)? {
        Any::U16(m) => m,
        Any::U8(m) => m.map(|v| v as u16),
    })
}

/// WebP file as straight RGBA.
pub fn read_webp(p: &Path) -> Result<Img<u8>> {
    let ctx = || p.display().to_string();
    let b = fs::read(p).with_context(|| format!("read {}", p.display()))?;
    let mut d = image_webp::WebPDecoder::new(Cursor::new(b)).with_context(ctx)?;
    let (w, h) = d.dimensions();
    let mut data = vec![0; d.output_buffer_size().with_context(ctx)?];
    d.read_image(&mut data).with_context(ctx)?;
    if !d.has_alpha() {
        data = data.chunks_exact(3).flat_map(|v| [v[0], v[1], v[2], 255]).collect();
    }
    Ok(Img::from_vec(w as usize, h as usize, 4, data))
}

pub fn encode_jpeg(m: &Img<u8>, quality: u8) -> Result<Vec<u8>> {
    let mut out = vec![];
    let ct = match m.c {
        1 => jpeg_encoder::ColorType::Luma,
        3 => jpeg_encoder::ColorType::Rgb,
        c => bail!("cannot write a {c}-channel JPEG"),
    };
    let mut e = jpeg_encoder::Encoder::new(&mut out, quality);
    e.set_sampling_factor(jpeg_encoder::SamplingFactor::F_2_2);
    e.encode(&m.data, m.w.try_into()?, m.h.try_into()?, ct)?;
    Ok(out)
}

pub fn write_jpeg(p: &Path, m: &Img<u8>, quality: u8) -> Result<()> {
    write_atomic(p, &encode_jpeg(m, quality)?)
}

fn png_encode(w: usize, h: usize, c: usize, depth: png::BitDepth, data: &[u8]) -> Result<Vec<u8>> {
    let mut out = vec![];
    let mut e = png::Encoder::new(&mut out, w as u32, h as u32);
    e.set_color([png::ColorType::Grayscale, png::ColorType::GrayscaleAlpha, png::ColorType::Rgb, png::ColorType::Rgba][c - 1]);
    e.set_depth(depth);
    e.set_compression(png::Compression::Fast);
    e.write_header()?.write_image_data(data)?;
    Ok(out)
}

pub fn encode_png(m: &Img<u8>) -> Result<Vec<u8>> {
    png_encode(m.w, m.h, m.c, png::BitDepth::Eight, &m.data)
}

pub fn write_png(p: &Path, m: &Img<u8>) -> Result<()> {
    write_atomic(p, &encode_png(m)?)
}

pub fn write_png16(p: &Path, m: &Img<u16>) -> Result<()> {
    let b: Vec<u8> = m.data.iter().flat_map(|v| v.to_be_bytes()).collect();
    write_atomic(p, &png_encode(m.w, m.h, m.c, png::BitDepth::Sixteen, &b)?)
}

/// Full-range planar 4:2:0 frame, handed to the encoder without a trip through RGB.
pub struct Yuv420<'a> {
    pub w: usize,
    pub h: usize,
    pub data: &'a [u8],
}

impl jpeg_encoder::ImageBuffer for Yuv420<'_> {
    fn get_jpeg_color_type(&self) -> jpeg_encoder::JpegColorType {
        jpeg_encoder::JpegColorType::Ycbcr
    }
    fn width(&self) -> u16 {
        self.w as u16
    }
    fn height(&self) -> u16 {
        self.h as u16
    }
    fn fill_buffers(&self, y: u16, out: &mut [Vec<u8>; 4]) {
        let (y, cw) = (y as usize, self.w.div_ceil(2));
        out[0].extend_from_slice(&self.data[y * self.w..(y + 1) * self.w]);
        for k in 0..2 {
            let start = self.w * self.h + k * cw * self.h.div_ceil(2) + y / 2 * cw;
            let row = &self.data[start..start + cw];
            out[1 + k].extend(row.iter().flat_map(|&v| [v, v]).take(self.w));
        }
    }
}

pub fn encode_jpeg_yuv(m: Yuv420, quality: u8) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(m.w * m.h / 2);
    let mut e = jpeg_encoder::Encoder::new(&mut out, quality);
    e.set_sampling_factor(jpeg_encoder::SamplingFactor::F_2_2);
    e.encode_image(m)?;
    Ok(out)
}
