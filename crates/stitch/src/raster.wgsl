// Appearance fit of splats with fixed geometry: forward compositor, loss gradient, backward compositor and Adam.
// The compositor is adapted from MetalSplat rasterize.metal (84e8c3a) through dashsplat's fit_raster.cu:
//
// MIT License, Copyright (c) 2026 Thibaut CHAUFFIER
//
// Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
// documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
// rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
// permit persons to whom the Software is furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
// Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
// WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
// COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
// OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

struct Step {
    w: u32,
    h: u32,
    /// Splats in the view, the first `drawn` of them in `geom`.
    n: u32,
    drawn: u32,
    /// Weights of the loss terms, divided by their normalisers.
    photo: f32,
    edge: f32,
    sky: f32,
    depth: f32,
    rate: f32,
    colour_range: f32,
}
struct Geom {
    u: f32,
    v: f32,
    a: f32,
    b: f32,
    c: f32,
    /// Opacity factor of the anti-aliasing filter.
    comp: f32,
    logz: f32,
    id: u32,
}
struct Target {
    rgb: vec3f,
    weight: f32,
    sky: f32,
    /// Weight and log of the teacher's depth.
    depth_weight: f32,
    logz: f32,
    pad: f32,
}
struct Pixel {
    rgb: vec3f,
    trans: f32,
    /// Sums of splat weights, and of weights times log depth.
    cover: f32,
    logz: f32,
    last: i32,
    pad: f32,
}
struct Moments {
    anchor: vec4f,
    m: vec4f,
    v: vec4f,
    /// Decay of m and v to the power of the update count.
    decay: vec4f,
}

@group(0) @binding(0) var<uniform> S: Step;
/// Colour and opacity logit of every splat.
@group(0) @binding(1) var<storage, read_write> params: array<vec4f>;
@group(0) @binding(2) var<storage, read> geom: array<Geom>;
/// Indices into geom by 16 px tile, front to back, and the first index of each tile.
@group(0) @binding(3) var<storage, read> pairs: array<u32>;
@group(0) @binding(4) var<storage, read> tiles: array<u32>;
@group(0) @binding(5) var<storage, read> want: array<Target>;
@group(0) @binding(6) var<storage, read_write> pixels: array<Pixel>;
/// Pixel pairs compared by each offset of the edge loss.
@group(0) @binding(7) var<storage, read_write> counts: array<atomic<u32>, 4>;
/// Loss gradient by colour (3), cover and logz.
@group(0) @binding(8) var<storage, read_write> slope: array<array<f32, 5>>;
/// Gradient of colour and opacity by drawn splat: 64-bit fixed point in two words, as WGSL has no float atomics.
@group(0) @binding(9) var<storage, read_write> grad: array<array<atomic<u32>, 8>>;
@group(0) @binding(10) var<storage, read_write> moments: array<Moments>;
@group(0) @binding(11) var<storage, read> ids: array<u32>;

const TILE = 16u;
const BG = vec3f(22., 26., 30.) / 255.;
const FAINT = 1. / 255.;
const OFFSETS = array<vec2i, 4>(vec2i(1, 0), vec2i(0, 1), vec2i(3, 0), vec2i(0, 3));

fn density(g: Geom, p: vec2f) -> f32 {
    let d = p + .5 - vec2f(g.u, g.v);
    let e = -.5 * (g.a * d.x * d.x + 2. * g.b * d.x * d.y + g.c * d.y * d.y);
    return select(exp(e), 0., e > 0.);
}
fn sigmoid(x: f32) -> f32 {
    return 1. / (1. + exp(-x));
}

@compute @workgroup_size(16, 16)
fn forward(@builtin(global_invocation_id) at: vec3u, @builtin(workgroup_id) tile: vec3u) {
    if at.x >= S.w || at.y >= S.h { return; }
    let t = tile.y * ((S.w + TILE - 1) / TILE) + tile.x;
    var o = Pixel(vec3f(), 1., 0., 0., -1, 0.);
    for (var i = tiles[t]; i < tiles[t + 1]; i++) {
        let g = geom[pairs[i]];
        let p = params[g.id];
        let alpha = min(.99, sigmoid(p.w) * g.comp * density(g, vec2f(at.xy)));
        if alpha < FAINT { continue; }
        let next = o.trans * (1. - alpha);
        if next < 1e-4 { break; }
        let w = o.trans * alpha;
        o.rgb += w * p.rgb;
        o.cover += w;
        o.logz += w * g.logz;
        o.trans = next;
        o.last = i32(i);
    }
    o.rgb += o.trans * BG;
    pixels[at.y * S.w + at.x] = o;
}

fn valid(x: vec2i) -> bool {
    if any(x < vec2i()) || x.x >= i32(S.w) || x.y >= i32(S.h) { return false; }
    let i = x.y * i32(S.w) + x.x;
    return want[i].weight > .18 && max(pixels[i].cover, .02) > .24;
}

@compute @workgroup_size(16, 16)
fn count(@builtin(global_invocation_id) at: vec3u) {
    let x = vec2i(at.xy);
    if !valid(x) { return; }
    for (var k = 0; k < 4; k++) {
        if valid(x + OFFSETS[k]) { atomicAdd(&counts[k], 1u); }
    }
}

fn residual(x: vec2i) -> vec3f {
    let i = x.y * i32(S.w) + x.x;
    return pixels[i].rgb - want[i].rgb;
}

@compute @workgroup_size(16, 16)
fn loss(@builtin(global_invocation_id) at: vec3u) {
    if at.x >= S.w || at.y >= S.h { return; }
    let x = vec2i(at.xy);
    let i = at.y * S.w + at.x;
    let t = want[i];
    let p = pixels[i];
    let r = residual(x);
    var c = S.photo * t.weight * r / sqrt(r * r + .006 * .006);
    if valid(x) {
        for (var k = 0; k < 4; k++) {
            for (var s = -1; s <= 1; s += 2) {
                let y = x + s * OFFSETS[k];
                if valid(y) {
                    let d = r - residual(y);
                    c += S.edge / f32(atomicLoad(&counts[k])) * d / sqrt(d * d + .008 * .008);
                }
            }
        }
    }
    var cover = S.sky * t.sky;
    var logz = 0.;
    if t.depth_weight > 0. && p.cover > .3 {
        let e = p.logz / p.cover - t.logz;
        if abs(e) <= .65 {
            logz = S.depth * t.depth_weight * sign(e) / p.cover;
            cover -= logz * p.logz / p.cover;
        }
    }
    slope[i] = array(c.r, c.g, c.b, cover, logz);
}

fn accumulate(g: u32, k: u32, value: f32) {
    // In units of 2^-44: the high word holds multiples of 2^-12.
    let x = abs(value) * 4096.;
    var hi = u32(x);
    var lo = u32(fract(x) * 4294967296.);
    if value < 0. {
        lo = ~lo + 1;
        hi = ~hi + u32(lo == 0);
    }
    let old = atomicAdd(&grad[g][2 * k], lo);
    hi += u32(old + lo < old);
    if hi != 0 { atomicAdd(&grad[g][2 * k + 1], hi); }
}

@compute @workgroup_size(16, 16)
fn backward(@builtin(global_invocation_id) at: vec3u, @builtin(workgroup_id) tile: vec3u) {
    if at.x >= S.w || at.y >= S.h { return; }
    let t = tile.y * ((S.w + TILE - 1) / TILE) + tile.x;
    let at_pixel = at.y * S.w + at.x;
    let s = slope[at_pixel];
    let ds = vec3f(s[0], s[1], s[2]);
    var trans = pixels[at_pixel].trans;
    // What lies behind the current splat.
    var rgb = BG;
    var cover = 0.;
    var logz = 0.;
    for (var i = pixels[at_pixel].last; i >= i32(tiles[t]); i--) {
        let k = pairs[i];
        let g = geom[k];
        let p = params[g.id];
        let d = density(g, vec2f(at.xy));
        let raw = sigmoid(p.w) * g.comp * d;
        let alpha = min(.99, raw);
        if alpha < FAINT { continue; }
        trans /= 1. - alpha;
        let dc = trans * alpha * ds;
        accumulate(k, 0, dc.r);
        accumulate(k, 1, dc.g);
        accumulate(k, 2, dc.b);
        if raw < .99 {
            accumulate(k, 3, trans * d * (dot(p.rgb - rgb, ds) + (1. - cover) * s[3] + (g.logz - logz) * s[4]));
        }
        rgb = mix(rgb, p.rgb, alpha);
        cover = mix(cover, 1., alpha);
        logz = mix(logz, g.logz, alpha);
    }
}

fn collected(g: u32, k: u32) -> f32 {
    var lo = atomicExchange(&grad[g][2 * k], 0u);
    var hi = atomicExchange(&grad[g][2 * k + 1], 0u);
    let negative = hi >= 0x80000000u;
    if negative {
        lo = ~lo + 1;
        hi = ~hi + u32(lo == 0);
    }
    let v = f32(hi) / 4096. + f32(lo) / 17592186044416.;
    return select(v, -v, negative);
}

/// Loss gradient by the parameters of the k-th splat in the view.
fn gradient(k: u32) -> vec4f {
    let p = params[ids[k]];
    var g = vec4f();
    if k < S.drawn {
        let a = sigmoid(p.w);
        g = vec4f(collected(k, 0), collected(k, 1), collected(k, 2), collected(k, 3) * geom[k].comp * a * (1. - a));
    }
    let n = f32(S.n);
    return g + 2. * (p - moments[ids[k]].anchor) * vec4f(vec3f(.0005 / (3. * n)), .0002 / n);
}

@compute @workgroup_size(256)
fn adam(@builtin(global_invocation_id) at: vec3u) {
    if at.x >= S.n { return; }
    let g = gradient(at.x);
    if dot(abs(g), vec4f(1.)) <= 1e-11 { return; }
    let id = ids[at.x];
    var s = moments[id];
    s.decay *= vec4f(.85, .985, 1., 1.);
    s.m = .85 * s.m + .15 * g;
    s.v = .985 * s.v + .015 * g * g;
    let step = s.m / (1. - s.decay.x) / (sqrt(s.v / (1. - s.decay.y)) + 2e-8);
    let p = params[id] - S.rate * step * vec4f(.007, .007, .007, .023);
    let rgb = clamp(clamp(p.rgb, s.anchor.rgb - S.colour_range, s.anchor.rgb + S.colour_range), vec3f(), vec3f(1.));
    params[id] = vec4f(rgb, clamp(p.w, s.anchor.w - .55, s.anchor.w + .44));
    moments[id] = s;
}

/// Test entry point: writes the gradient of each splat in the view over its parameters.
@compute @workgroup_size(256)
fn dump(@builtin(global_invocation_id) at: vec3u) {
    if at.x < S.n { params[ids[at.x]] = gradient(at.x); }
}
