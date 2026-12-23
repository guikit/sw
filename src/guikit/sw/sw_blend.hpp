#pragma once

#include "guikit/graphics/color.hpp"
#include "keel/core.h"
#include "keel/math.h"

namespace guikit::sw::detail {

/// Packs premultiplied channels into `SurfacePixelFormat::ABGR8888_Premul` (`[R,G,B,A]` bytes LE).
[[nodiscard]] inline constexpr keel::u32 PackAbgrPremul(keel::u32 r, keel::u32 g, keel::u32 b, keel::u32 a) noexcept {
    return (a << 24u) | (b << 16u) | (g << 8u) | r;
}

/// Converts a straight-alpha `Color` into premultiplied `ABGR8888_Premul`.
[[nodiscard]] inline constexpr keel::u32 PremultiplyColor(Color c) noexcept {
    if (c.a == 0u) return 0u;
    if (c.a == 255u) {
        return PackAbgrPremul(c.r, c.g, c.b, 255u);
    }
    const keel::u32 a = c.a;
    const keel::u32 r = (keel::as<keel::u32>(c.r) * a + 127u) / 255u;
    const keel::u32 g = (keel::as<keel::u32>(c.g) * a + 127u) / 255u;
    const keel::u32 b = (keel::as<keel::u32>(c.b) * a + 127u) / 255u;
    return PackAbgrPremul(r, g, b, a);
}

/// Fast divide-by-255 approximation exact for all `x` in `[0 .. 65025]`.
[[nodiscard]] inline constexpr keel::u32 Div255(keel::u32 x) noexcept {
    return (x + 1u + (x >> 8u)) >> 8u;
}

/// Scales a premultiplied `ABGR8888_Premul` pixel by coverage in `[0..255]`.
[[nodiscard]] inline constexpr keel::u32 ScalePremul(keel::u32 srcPremul, keel::u32 cov) noexcept {
    if (cov == 0u) return 0u;
    if (cov >= 255u) return srcPremul;
    const keel::u32 r = Div255((srcPremul & 0xFFu) * cov);
    const keel::u32 g = Div255(((srcPremul >> 8u) & 0xFFu) * cov);
    const keel::u32 b = Div255(((srcPremul >> 16u) & 0xFFu) * cov);
    const keel::u32 a = Div255(((srcPremul >> 24u) & 0xFFu) * cov);
    return PackAbgrPremul(r, g, b, a);
}

/// Blends premultiplied `src` over premultiplied `dst` using Porter-Duff `SrcOver`.
[[nodiscard]] inline constexpr keel::u32 BlendSrcOverPremul(keel::u32 dst, keel::u32 src) noexcept {
    const keel::u32 sa = (src >> 24u) & 0xFFu;
    if (sa == 0u) return dst;
    if (sa == 255u) return src;
    const keel::u32 invA = 255u - sa;
    const keel::u32 dr = dst & 0xFFu;
    const keel::u32 dg = (dst >> 8u) & 0xFFu;
    const keel::u32 db = (dst >> 16u) & 0xFFu;
    const keel::u32 da = (dst >> 24u) & 0xFFu;
    const keel::u32 sr = src & 0xFFu;
    const keel::u32 sg = (src >> 8u) & 0xFFu;
    const keel::u32 sb = (src >> 16u) & 0xFFu;
    const keel::u32 outR = keel::min<keel::u32>(255u, sr + Div255(dr * invA));
    const keel::u32 outG = keel::min<keel::u32>(255u, sg + Div255(dg * invA));
    const keel::u32 outB = keel::min<keel::u32>(255u, sb + Div255(db * invA));
    const keel::u32 outA = keel::min<keel::u32>(255u, sa + Div255(da * invA));
    return PackAbgrPremul(outR, outG, outB, outA);
}

/// Blends a premultiplied source color scaled by `[0..255]` coverage over `dst`.
[[nodiscard]] inline constexpr keel::u32 BlendSrcOverPremulCov(
    keel::u32 dst,
    keel::u32 srcPremul,
    keel::u32 cov
) noexcept {
    if (cov == 0u) return dst;
    if (cov >= 255u) return BlendSrcOverPremul(dst, srcPremul);
    return BlendSrcOverPremul(dst, ScalePremul(srcPremul, cov));
}

/// Fills a horizontal span with a solid premultiplied pixel (`SrcOver`), SIMD-accelerated in `sw_sdf.cpp`.
void FillSpanPremul(keel::u32* dst, keel::u32 count, keel::u32 srcPremul) noexcept;

/// Overwrites a horizontal span unconditionally (for Clear), SIMD-accelerated in `sw_sdf.cpp`.
void StoreSpanRaw(keel::u32* dst, keel::u32 count, keel::u32 rawPixel) noexcept;

/// Blits a premultiplied `ABGR8888_Premul` source span over `dst` (`SrcOver`), SIMD-accelerated in `sw_sdf.cpp`.
void BlitSpanPremul(keel::u32* dst, const keel::u32* src, keel::u32 count) noexcept;

/// Branchless normalized coverage rounding `[0..1] -> [0..255]` avoiding `f64` conversion.
[[nodiscard]] inline keel::u32 RoundCov255(keel::f32 cov01) noexcept {
    const keel::f32 c = keel::clamp(cov01, 0.0f, 1.0f);
    return keel::as<keel::u32>(c * 255.0f + 0.5f);
}

/// Smooth anti-aliased edge coverage from signed distance in physical pixels (`d <= -0.5` -> 255, `d >= 0.5` -> 0).
[[nodiscard]] inline keel::u32 CoverageFromSdf(keel::f32 distPx) noexcept {
    return RoundCov255(0.5f - distPx);
}

/// Evaluates the signed distance from point `(px, py)` (relative to center) to a rounded box of half-size `(hx, hy)` and radius `r`.
[[nodiscard]] inline keel::f32 SdRoundedBox(
    keel::f32 px,
    keel::f32 py,
    keel::f32 hx,
    keel::f32 hy,
    keel::f32 r
) noexcept {
    const keel::f32 qx = keel::abs(px) - hx + r;
    const keel::f32 qy = keel::abs(py) - hy + r;
    const keel::f32 ox = keel::max(qx, 0.0f);
    const keel::f32 oy = keel::max(qy, 0.0f);
    const keel::f32 outside = keel::sqrt(ox * ox + oy * oy);
    const keel::f32 inside = keel::min(keel::max(qx, qy), 0.0f);
    return outside + inside - r;
}

} // namespace guikit::sw::detail
