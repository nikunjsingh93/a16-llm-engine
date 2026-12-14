// Arithmetic that rounds as the processor's does.
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_integer_dot_product : require
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer I4 { ivec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer F { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) writeonly buffer O { float v[]; };

// a / b for positive normal numbers, in integers but for a first guess: the chip's own quotient is a step or so off now and then, and
// the driver spoils steps with fractions that would mend it.
float quo(float a, float b) {
  const uint ia = floatBitsToUint(a), ib = floatBitsToUint(b), ma = ia & 0x7fffff | 0x800000, mb = ib & 0x7fffff | 0x800000;
  const int k = ma >= mb ? 23 : 24; // so that the quotient has 24 bits
  uint q = uint(float(ma) / float(mb) * float(1 << k)); int r = int((ma << k) - q * mb); // (the rest is small: 32 bits hold it)
  [[unroll]] for (int i = 0; i < 3; i++) { if (r < 0) { q--; r += int(mb); } else if (r >= int(mb)) { q++; r -= int(mb); } }
  if (2 * r > int(mb) || 2 * r == int(mb) && (q & 1) == 1) q++;
  return uintBitsToFloat((uint(int(ia >> 23) - int(ib >> 23) + 150 - k) << 23) + q - 0x800000);
}
// a / d for a normal number and d a little below 2^k (127, 254), in integers: with constants the driver spoils the steps above.
float by(float a, uint d, int k) {
  const uint b = floatBitsToUint(a), n = (b & 0x7fffff | 0x800000) << k, q = n / d, r = n - q * d; const int e = int(b >> 23) - k;
  uint m = q; int x = e;
  if (q < 1 << 24) { if (2 * r > d || 2 * r == d && (q & 1) == 1) m++; }
  else { m = q >> 1; x++; if ((q & 1) == 1 && (r > 0 || (m & 1) == 1)) m++; }
  return uintBitsToFloat((uint(x) << 23) + m - 0x800000);
}
float over(float d) {
  float q = 1.0 / d, r = fma(-q, d, 1.0), z = intBitsToFloat(floatBitsToInt(q) + (r > 0 ? 1 : -1));
  return abs(fma(-z, d, 1.0)) < abs(r) ? z : q;
}
float ex(float v) {
  precise float x = max(min(v, 88.0), -87.0);
  float n = roundEven(x * 1.44269504088896340736); precise float r = fma(-n, 0.69314575, x); r = fma(-n, 1.4286068e-6, r);
  precise float p = 1.9875691e-4 * 7.0;
  p = fma(p, r, 8.333333e-3); p = fma(p, r, 4.1666666e-2); p = fma(p, r, 1.6666667e-1); p = fma(p, r, 0.5); p = fma(p, r, 1.0); p = fma(p, r, 1.0);
  return intBitsToFloat(floatBitsToInt(p) + (int(n) << 23));
}
float sig(float x) { precise float d = 1.0 + ex(-x); return over(d); }
