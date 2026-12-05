#if defined(MOE_VB) && QT == Q4_K && defined(XCACHE) && !defined(Q2F)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void moe_down_q512(__global const uchar* rd, int N, int K, __global const uint* tabs,
                            __global const char* hq, __global const float* hsc, int S, __global const int* tiles,
                            __global const float* swt, __global float* y XARGS_D) {
  const int ti = get_group_id(1);
  if (ti >= tiles[0]) return;
  const int e = tiles[1 + 3 * ti], first = tiles[2 + 3 * ti], nr = tiles[3 + 3 * ti];
  const int lane = get_sub_group_local_id(), n0 = get_global_id(0) / 16 * GROWS;
  uint8 a[TM];
  float sa[TM];
  int sum[TM];
#pragma unroll
  for (int m = 0; m < TM; ++m) if (m < nr) {
    a[m] = vload8(0, (__global const uint*)(hq + (size_t)(first + m) * 512 + 32 * lane));
    sa[m] = hsc[(size_t)lane * S + first + m];
    sum[m] = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) sum[m] += dot_4x8packed_ss_int(a[m][j], 0x01010101u);
  }
  __global const uchar* base = (__global const uchar*)xaddr[e] + xod;
  __local uint kt[1];
#pragma unroll
  for (int r = 0; r < GROWS; ++r) {
    const int n = n0 + r;
    if (n >= N) continue;
    uint w[8]; int s0, s1, m0, m1; float d, dm;
    vblock(base + ((size_t)n * 2 + lane / 8) * BBP, lane % 8, kt, w, &d, &dm, &s0, &s1, &m0, &m1);
#pragma unroll
    for (int m = 0; m < TM; ++m) if (m < nr) {
      const float term = d * (float)moe_dot(a[m], w, s0, s1) - dm * (float)(m0 * sum[m]);
      const float v = sub_group_reduce_add(0.0f + sa[m] * term);
      if (lane == 0) y[(size_t)(first + m) * N + n] = swt[first + m] * v;
    }
  }
}
#endif
