// Per-scene white balance for the "Natural" grade: the camera footage has a teal/green cast, so the gains make the
// colour of the road surface neutral grey at the same brightness. Measured by crates/cli/src/cache.rs (stored in
// rsb/index.json).

export type WhiteBalance = { gains: [number, number, number]; road: [number, number, number]; samples: number };

const h16 = new Uint16Array(1);
const hf = new Float32Array(1);
const hu = new Uint32Array(hf.buffer);
/** IEEE half bits -> float */
export function fromHalf(h: number) {
  h16[0] = h;
  const s = (h >> 15) & 1, e = (h >> 10) & 31, f = h & 1023;
  if (e === 0) return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
  if (e === 31) return f ? NaN : s ? -Infinity : Infinity;
  hu[0] = (s << 31) | ((e - 15 + 127) << 23) | (f << 13);
  return hf[0];
}
