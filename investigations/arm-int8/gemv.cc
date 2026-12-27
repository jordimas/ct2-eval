// Time of one int8 GEMM (m x k activations, k x n weights) with Ruy as CTranslate2 calls it, against a plain
// NEON sdot loop, for the small m seen while decoding. Single thread. Also checks that both give the same result.
#include <arm_neon.h>
#include <ruy/ruy.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#if !defined(__APPLE__)
__attribute__((target("arch=armv8.2-a+dotprod")))
#endif
static void sdot_gemm(const int8_t* a, const int8_t* w, int32_t* c, int m, int k, int n) {  // w: n x k, row major
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n; ++j) {
      const int8_t* x = a + i * k;
      const int8_t* y = w + static_cast<size_t>(j) * k;
      int32x4_t s0 = vdupq_n_s32(0), s1 = s0, s2 = s0, s3 = s0;
      for (int d = 0; d < k; d += 64) {
        s0 = vdotq_s32(s0, vld1q_s8(x + d), vld1q_s8(y + d));
        s1 = vdotq_s32(s1, vld1q_s8(x + d + 16), vld1q_s8(y + d + 16));
        s2 = vdotq_s32(s2, vld1q_s8(x + d + 32), vld1q_s8(y + d + 32));
        s3 = vdotq_s32(s3, vld1q_s8(x + d + 48), vld1q_s8(y + d + 48));
      }
      c[i * n + j] = vaddvq_s32(vaddq_s32(vaddq_s32(s0, s1), vaddq_s32(s2, s3)));
    }
}

template <class F>
static double ms(F f) {
  f();
  const auto t = std::chrono::steady_clock::now();
  int it = 0;
  double el = 0;
  do { f(); ++it; el = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count(); } while (el < 500);
  return el / it;
}

int main() {
  std::mt19937 rng(1);
  ruy::Context ctx;
  std::printf("| k x n | m | ruy, repack each call (ms) | ruy, cached weights (ms) | sdot loop (ms) | ruy transposed, cached (ms) | same result |\n|---|---|---|---|---|---|---|\n");
  for (const auto& kn : {std::pair<int, int>{1152, 4608}, {4608, 1152}, {640, 262144}}) {
    const int k = kn.first, n = kn.second;
    std::vector<int8_t> w(static_cast<size_t>(k) * n);
    for (auto& v : w) v = static_cast<int8_t>(static_cast<int>(rng() % 255) - 127);
    for (int m : {1, 2, 4, 8, 16}) {
      std::vector<int8_t> a(static_cast<size_t>(m) * k);
      for (auto& v : a) v = static_cast<int8_t>(static_cast<int>(rng() % 255) - 127);
      std::vector<int32_t> c(static_cast<size_t>(m) * n), ref(c.size());
      auto ruy_mul = [&](ruy::CachePolicy policy) {
        ruy::Matrix<int8_t> lhs, rhs;
        ruy::Matrix<int32_t> dst;
        ruy::MakeSimpleLayout(m, k, ruy::Order::kRowMajor, lhs.mutable_layout());
        lhs.set_data(a.data());
        ruy::MakeSimpleLayout(k, n, ruy::Order::kColMajor, rhs.mutable_layout());
        rhs.set_data(w.data());
        rhs.set_cache_policy(policy);
        ruy::MakeSimpleLayout(m, n, ruy::Order::kRowMajor, dst.mutable_layout());
        dst.set_data(c.data());
        ruy::MulParams<int32_t, int32_t> params;
        ruy::Mul(lhs, rhs, params, &ctx, &dst);
      };
      const double repack = ms([&] { ruy_mul(ruy::CachePolicy::kNeverCache); });
      const double cached = ms([&] { ruy_mul(ruy::CachePolicy::kAlwaysCache); });
      const double plain = ms([&] { sdot_gemm(a.data(), w.data(), ref.data(), m, k, n); });
      // Only for m = 1: (1 x k)(k x n) holds the same numbers as (n x k)(k x 1), which has one destination column.
      double flipped = 0;
      bool flipped_ok = true;
      if (m == 1) {
        std::vector<int32_t> t(n);
        flipped = ms([&] {
          ruy::Matrix<int8_t> lhs, rhs;
          ruy::Matrix<int32_t> dst;
          ruy::MakeSimpleLayout(n, k, ruy::Order::kRowMajor, lhs.mutable_layout());
          lhs.set_data(w.data());
          lhs.set_cache_policy(ruy::CachePolicy::kAlwaysCache);
          ruy::MakeSimpleLayout(k, 1, ruy::Order::kColMajor, rhs.mutable_layout());
          rhs.set_data(a.data());
          ruy::MakeSimpleLayout(n, 1, ruy::Order::kColMajor, dst.mutable_layout());
          dst.set_data(t.data());
          ruy::MulParams<int32_t, int32_t> params;
          ruy::Mul(lhs, rhs, params, &ctx, &dst);
        });
        flipped_ok = t == ref;
        ctx.ClearPrepackedCache();
      }
      std::printf("| %d x %d | %d | %.3f | %.3f | %.3f | %.3f | %s |\n", k, n, m, repack, cached, plain, flipped, c == ref && flipped_ok ? "yes" : "NO");
      std::fflush(stdout);
    }
  }
}
