#include "guikit/sw/sw_internal.hpp"
#include "guikit/sw/sw_simd.hpp"
#include "keel/static_array.h"

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define GUIKIT_SW_SIMD_NEON 1
#elif defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#include <emmintrin.h>
#define GUIKIT_SW_SIMD_SSE2 1
#endif

namespace guikit::sw::detail {

void FillSpanPremul(keel::u32* dst, keel::u32 count, keel::u32 srcPremul) noexcept {
#if defined(GUIKIT_SW_WITH_HIGHWAY) && GUIKIT_SW_WITH_HIGHWAY
    FillSpanPremulHwy(dst, count, srcPremul);
    return;
#else
    if (!dst || count == 0u) return;
    const keel::u32 sa = (srcPremul >> 24u) & 0xFFu;
    if (sa == 0u) return;

    keel::u32 i = 0u;
    if (sa == 255u) {
#if defined(GUIKIT_SW_SIMD_NEON)
        const uint32x4_t vsrc = vdupq_n_u32(srcPremul);
        for (; i + 4u <= count; i += 4u) {
            vst1q_u32(dst + i, vsrc);
        }
#elif defined(GUIKIT_SW_SIMD_SSE2)
        const __m128i vsrc = _mm_set1_epi32(keel::as<keel::i32>(srcPremul));
        for (; i + 4u <= count; i += 4u) {
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), vsrc);
        }
#endif
        for (; i < count; ++i) {
            dst[i] = srcPremul;
        }
        return;
    }

    const keel::u16 sr = keel::as<keel::u16>(srcPremul & 0xFFu);
    const keel::u16 sg = keel::as<keel::u16>((srcPremul >> 8u) & 0xFFu);
    const keel::u16 sb = keel::as<keel::u16>((srcPremul >> 16u) & 0xFFu);
    const keel::u16 sA16 = keel::as<keel::u16>(sa);
    const keel::u16 invA16 = keel::as<keel::u16>(255u - sa);

#if defined(GUIKIT_SW_SIMD_NEON)
    const uint16x8_t vinvA = vdupq_n_u16(invA16);
    const uint16x8_t vones = vdupq_n_u16(1u);
    const uint16x4_t vsrc4 = {sr, sg, sb, sA16};
    const uint16x8_t vsrc8 = vcombine_u16(vsrc4, vsrc4);
    for (; i + 2u <= count; i += 2u) {
        const uint8x8_t vd8 = vreinterpret_u8_u32(vld1_u32(dst + i));
        const uint16x8_t vd16 = vmovl_u8(vd8);
        const uint16x8_t prod = vmulq_u16(vd16, vinvA);
        const uint16x8_t scaled = vshrq_n_u16(vaddq_u16(vaddq_u16(prod, vones), vshrq_n_u16(prod, 8)), 8);
        const uint8x8_t out8 = vqmovn_u16(vaddq_u16(vsrc8, scaled));
        vst1_u32(dst + i, vreinterpret_u32_u8(out8));
    }
#elif defined(GUIKIT_SW_SIMD_SSE2)
    const __m128i zero = _mm_setzero_si128();
    const __m128i vinvA = _mm_set1_epi16(keel::as<keel::i16>(invA16));
    const __m128i vones = _mm_set1_epi16(1);
    const __m128i vsrcPair = _mm_set_epi16(
        keel::as<keel::i16>(sA16), keel::as<keel::i16>(sb), keel::as<keel::i16>(sg), keel::as<keel::i16>(sr),
        keel::as<keel::i16>(sA16), keel::as<keel::i16>(sb), keel::as<keel::i16>(sg), keel::as<keel::i16>(sr)
    );
    for (; i + 2u <= count; i += 2u) {
        const __m128i vd = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(dst + i));
        const __m128i vd16 = _mm_unpacklo_epi8(vd, zero);
        const __m128i prod = _mm_mullo_epi16(vd16, vinvA);
        const __m128i t = _mm_add_epi16(_mm_add_epi16(prod, vones), _mm_srli_epi16(prod, 8));
        const __m128i scaled = _mm_srli_epi16(t, 8);
        const __m128i out16 = _mm_add_epi16(vsrcPair, scaled);
        const __m128i out8 = _mm_packus_epi16(out16, zero);
        _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + i), out8);
    }
#else
    keel::unused(sr, sg, sb, sA16, invA16);
#endif
    for (; i < count; ++i) {
        dst[i] = BlendSrcOverPremul(dst[i], srcPremul);
    }
#endif
}

void StoreSpanRaw(keel::u32* dst, keel::u32 count, keel::u32 rawPixel) noexcept {
#if defined(GUIKIT_SW_WITH_HIGHWAY) && GUIKIT_SW_WITH_HIGHWAY
    StoreSpanRawHwy(dst, count, rawPixel);
    return;
#else
    if (!dst || count == 0u) return;
    keel::u32 i = 0u;
#if defined(GUIKIT_SW_SIMD_NEON)
    const uint32x4_t v = vdupq_n_u32(rawPixel);
    for (; i + 4u <= count; i += 4u) {
        vst1q_u32(dst + i, v);
    }
#elif defined(GUIKIT_SW_SIMD_SSE2)
    const __m128i v = _mm_set1_epi32(keel::as<keel::i32>(rawPixel));
    for (; i + 4u <= count; i += 4u) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), v);
    }
#endif
    for (; i < count; ++i) {
        dst[i] = rawPixel;
    }
#endif
}

void BlitSpanPremul(keel::u32* dst, const keel::u32* src, keel::u32 count) noexcept {
#if defined(GUIKIT_SW_WITH_HIGHWAY) && GUIKIT_SW_WITH_HIGHWAY
    BlitSpanPremulHwy(dst, src, count);
    return;
#else
    if (!dst || !src || count == 0u) return;
    keel::u32 i = 0u;
    for (; i + 4u <= count; i += 4u) {
        const keel::u32 p0 = src[i];
        const keel::u32 p1 = src[i + 1u];
        const keel::u32 p2 = src[i + 2u];
        const keel::u32 p3 = src[i + 3u];
        if (((p0 | p1 | p2 | p3) & 0xFF000000u) == 0u) {
            continue;
        }
        if (((p0 & p1 & p2 & p3) & 0xFF000000u) == 0xFF000000u) {
#if defined(GUIKIT_SW_SIMD_NEON)
            vst1q_u32(dst + i, vld1q_u32(src + i));
#elif defined(GUIKIT_SW_SIMD_SSE2)
            _mm_storeu_si128(
                reinterpret_cast<__m128i*>(dst + i),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i))
            );
#else
            dst[i] = p0;
            dst[i + 1u] = p1;
            dst[i + 2u] = p2;
            dst[i + 3u] = p3;
#endif
            continue;
        }
        if ((p0 >> 24u) == 255u) dst[i] = p0;
        else if ((p0 >> 24u) > 0u) dst[i] = BlendSrcOverPremul(dst[i], p0);
        if ((p1 >> 24u) == 255u) dst[i + 1u] = p1;
        else if ((p1 >> 24u) > 0u) dst[i + 1u] = BlendSrcOverPremul(dst[i + 1u], p1);
        if ((p2 >> 24u) == 255u) dst[i + 2u] = p2;
        else if ((p2 >> 24u) > 0u) dst[i + 2u] = BlendSrcOverPremul(dst[i + 2u], p2);
        if ((p3 >> 24u) == 255u) dst[i + 3u] = p3;
        else if ((p3 >> 24u) > 0u) dst[i + 3u] = BlendSrcOverPremul(dst[i + 3u], p3);
    }
    for (; i < count; ++i) {
        const keel::u32 s = src[i];
        const keel::u32 sa = s >> 24u;
        if (sa == 0u) continue;
        if (sa == 255u) dst[i] = s;
        else dst[i] = BlendSrcOverPremul(dst[i], s);
    }
#endif
}

} // namespace guikit::sw::detail

namespace guikit::sw {

namespace {

/// Fast Abramowitz & Stegun 7.1.28 rational erf approximation (max error <= 2e-6, zero exp() calls).
[[nodiscard]] inline keel::f32 FastErf(keel::f32 x) noexcept {
    const keel::f32 ax = keel::min(keel::abs(x), 4.0f);
    const keel::f32 p = 1.0f + ax * (0.0705230784f + ax * (0.0422820123f +
                        ax * (0.0092705272f + ax * (0.0001520143f +
                        ax * (0.0002765672f + ax * 0.0000430638f)))));
    const keel::f32 p2 = p * p;
    const keel::f32 p4 = p2 * p2;
    const keel::f32 p8 = p4 * p4;
    const keel::f32 p16 = p8 * p8;
    const keel::f32 y = 1.0f - (1.0f / p16);
    return (x < 0.0f) ? -y : y;
}

[[nodiscard]] inline keel::f32 EvalGradientT(
    const Gradient& g,
    keel::f32 pxX,
    keel::f32 pxY,
    Rect rectPx
) noexcept {
    if (g.kind == GradientKind::Radial) {
        const keel::f32 cx = rectPx.x + g.start.x * rectPx.w;
        const keel::f32 cy = rectPx.y + g.start.y * rectPx.h;
        const keel::f32 rx = keel::max(1.0f, rectPx.w * 0.5f * keel::max(0.05f, g.end.x));
        const keel::f32 ry = keel::max(1.0f, rectPx.h * 0.5f * keel::max(0.05f, g.end.x));
        const keel::f32 nx = (pxX - cx) / rx;
        const keel::f32 ny = (pxY - cy) / ry;
        return keel::clamp(keel::sqrt(nx * nx + ny * ny), 0.0f, 1.0f);
    }
    const keel::f32 sx = rectPx.x + g.start.x * rectPx.w;
    const keel::f32 sy = rectPx.y + g.start.y * rectPx.h;
    const keel::f32 ex = rectPx.x + g.end.x * rectPx.w;
    const keel::f32 ey = rectPx.y + g.end.y * rectPx.h;
    const keel::f32 dx = ex - sx;
    const keel::f32 dy = ey - sy;
    const keel::f32 lenSq = dx * dx + dy * dy;
    if (lenSq < 1e-5f) return 0.5f;
    return keel::clamp(((pxX - sx) * dx + (pxY - sy) * dy) / lenSq, 0.0f, 1.0f);
}

} // namespace

void SwCanvas::Clear(Color color, keel::Optional<Rect> rect) {
    if (!m_impl || !m_impl->HasTarget()) return;
    if (m_impl->recording) {
        m_impl->deferredList.PushClear(color, rect);
        return;
    }
    const keel::u32 raw = detail::PremultiplyColor(color);
    const auto& clip = m_impl->ActiveClipRef();

    keel::i32 x0 = clip.scissor.x0;
    keel::i32 y0 = clip.scissor.y0;
    keel::i32 x1 = clip.scissor.x1;
    keel::i32 y1 = clip.scissor.y1;
    if (rect.has_value()) {
        const Rect pr = m_impl->ToPxRect(*rect);
        x0 = keel::max(x0, keel::floor_i32(pr.x));
        y0 = keel::max(y0, keel::floor_i32(pr.y));
        x1 = keel::min(x1, keel::ceil_i32(pr.Right()));
        y1 = keel::min(y1, keel::ceil_i32(pr.Bottom()));
    }
    if (x0 >= x1 || y0 >= y1) return;

    const keel::u32 span = keel::as<keel::u32>(x1 - x0);
    for (keel::i32 y = y0; y < y1; ++y) {
        detail::StoreSpanRaw(m_impl->target + keel::as<keel::usize>(y) * m_impl->stride + x0, span, raw);
    }
}

void SwCanvas::DrawRect(Rect rect, Color fill) {
    if (!m_impl || !m_impl->HasTarget() || fill.a == 0u || rect.w <= 0.0f || rect.h <= 0.0f) return;
    if (m_impl->recording) {
        m_impl->deferredList.PushRect(rect, fill);
        return;
    }
    const Rect pr = m_impl->ToPxRect(rect);
    const auto& clip = m_impl->ActiveClipRef();
    const keel::i32 x0 = keel::max(clip.scissor.x0, keel::floor_i32(pr.x));
    const keel::i32 y0 = keel::max(clip.scissor.y0, keel::floor_i32(pr.y));
    const keel::i32 x1 = keel::min(clip.scissor.x1, keel::ceil_i32(pr.Right()));
    const keel::i32 y1 = keel::min(clip.scissor.y1, keel::ceil_i32(pr.Bottom()));
    if (x0 >= x1 || y0 >= y1) return;

    const keel::u32 srcPremul = detail::PremultiplyColor(fill);

    // Fast integer-aligned interior span path
    const keel::i32 ix0 = keel::max(x0, keel::ceil_i32(pr.x));
    const keel::i32 iy0 = keel::max(y0, keel::ceil_i32(pr.y));
    const keel::i32 ix1 = keel::min(x1, keel::floor_i32(pr.Right()));
    const keel::i32 iy1 = keel::min(y1, keel::floor_i32(pr.Bottom()));

    const bool fullyOpaqueAligned = (ix0 == x0 && iy0 == y0 && ix1 == x1 && iy1 == y1);
    if (fullyOpaqueAligned) {
        for (keel::i32 y = y0; y < y1; ++y) {
            keel::u32* row = m_impl->target + keel::as<keel::usize>(y) * m_impl->stride;
            clip.FillSpan(row, x0, x1, y, srcPremul);
        }
        return;
    }

    for (keel::i32 y = y0; y < y1; ++y) {
        const keel::f32 fy0 = keel::max(pr.y, keel::as<keel::f32>(y));
        const keel::f32 fy1 = keel::min(pr.Bottom(), keel::as<keel::f32>(y + 1));
        const keel::f32 covY = keel::clamp(fy1 - fy0, 0.0f, 1.0f);
        if (covY <= 0.0f) continue;

        keel::u32* row = m_impl->target + keel::as<keel::usize>(y) * m_impl->stride;
        if (covY >= 0.999f && ix0 < ix1) {
            for (keel::i32 x = x0; x < ix0; ++x) {
                const keel::f32 covX = keel::clamp(keel::min(pr.Right(), keel::as<keel::f32>(x + 1)) - keel::max(pr.x, keel::as<keel::f32>(x)), 0.0f, 1.0f);
                clip.BlendPixel(row + x, x, y, srcPremul, detail::RoundCov255(covX));
            }
            clip.FillSpan(row, ix0, ix1, y, srcPremul);
            for (keel::i32 x = ix1; x < x1; ++x) {
                const keel::f32 covX = keel::clamp(keel::min(pr.Right(), keel::as<keel::f32>(x + 1)) - keel::max(pr.x, keel::as<keel::f32>(x)), 0.0f, 1.0f);
                clip.BlendPixel(row + x, x, y, srcPremul, detail::RoundCov255(covX));
            }
        } else {
            for (keel::i32 x = x0; x < x1; ++x) {
                const keel::f32 covX = keel::clamp(keel::min(pr.Right(), keel::as<keel::f32>(x + 1)) - keel::max(pr.x, keel::as<keel::f32>(x)), 0.0f, 1.0f);
                const keel::u32 cov = detail::RoundCov255(covX * covY);
                clip.BlendPixel(row + x, x, y, srcPremul, cov);
            }
        }
    }
}

void SwCanvas::DrawRoundRect(
    Rect rect,
    keel::f32 radius,
    Color fill,
    Color stroke,
    keel::f32 strokeWidth
) {
    if (!m_impl || !m_impl->HasTarget() || rect.w <= 0.0f || rect.h <= 0.0f) return;
    if (m_impl->recording) {
        m_impl->deferredList.PushRoundRect(rect, radius, fill, stroke, strokeWidth);
        return;
    }
    const keel::f32 eff = m_impl->EffScale();
    const Rect pr = m_impl->ToPxRect(rect);
    const keel::f32 r = keel::clamp(radius * eff, 0.0f, keel::min(pr.w, pr.h) * 0.5f);
    const keel::f32 sw = (stroke.a > 0u && strokeWidth > 0.0f) ? (strokeWidth * eff) : 0.0f;
    const bool hasFill = fill.a > 0u;
    const bool hasStroke = sw > 0.0f;
    if (!hasFill && !hasStroke) return;

    if (r < 0.25f && !hasStroke) {
        DrawRect(rect, fill);
        return;
    }

    const auto& clip = m_impl->ActiveClipRef();
    const keel::f32 pad = hasStroke ? 1.5f : 1.0f;
    const keel::i32 x0 = keel::max(clip.scissor.x0, keel::floor_i32(pr.x - pad));
    const keel::i32 y0 = keel::max(clip.scissor.y0, keel::floor_i32(pr.y - pad));
    const keel::i32 x1 = keel::min(clip.scissor.x1, keel::ceil_i32(pr.Right() + pad));
    const keel::i32 y1 = keel::min(clip.scissor.y1, keel::ceil_i32(pr.Bottom() + pad));
    if (x0 >= x1 || y0 >= y1) return;

    const keel::f32 cx = pr.x + pr.w * 0.5f;
    const keel::f32 cy = pr.y + pr.h * 0.5f;
    const keel::f32 hx = pr.w * 0.5f;
    const keel::f32 hy = pr.h * 0.5f;
    const keel::u32 fillPremul = detail::PremultiplyColor(fill);
    const keel::u32 strokePremul = detail::PremultiplyColor(stroke);

    // Core unrounded fast-span bounds strictly inside fill region (zero sqrt per interior pixel)
    const keel::f32 innerInset = hasStroke ? (sw + 1.0f) : 1.0f;
    const keel::i32 coreY0 = keel::max(y0, keel::ceil_i32(pr.y + keel::max(r, innerInset)));
    const keel::i32 coreY1 = keel::min(y1, keel::floor_i32(pr.Bottom() - keel::max(r, innerInset)));
    const keel::i32 coreX0 = keel::max(x0, keel::ceil_i32(pr.x + innerInset));
    const keel::i32 coreX1 = keel::min(x1, keel::floor_i32(pr.Right() - innerInset));

    for (keel::i32 y = y0; y < y1; ++y) {
        const keel::f32 py = (keel::as<keel::f32>(y) + 0.5f) - cy;
        keel::u32* row = m_impl->target + keel::as<keel::usize>(y) * m_impl->stride;
        const bool inCoreY = (y >= coreY0 && y < coreY1 && coreX0 < coreX1);

        auto shadePixel = [&](keel::i32 x) noexcept {
            const keel::f32 px = (keel::as<keel::f32>(x) + 0.5f) - cx;
            const keel::f32 dOuter = detail::SdRoundedBox(px, py, hx, hy, r);
            const keel::f32 outerCovF = keel::clamp(0.5f - dOuter, 0.0f, 1.0f);
            if (outerCovF <= 0.0f) return;

            if (!hasStroke) {
                clip.BlendPixel(row + x, x, y, fillPremul, detail::RoundCov255(outerCovF));
                return;
            }
            const keel::f32 innerCovF = keel::clamp(0.5f - (dOuter + sw), 0.0f, 1.0f);
            const keel::f32 strokeCovF = keel::max(0.0f, outerCovF - innerCovF);
            keel::u32 src = 0u;
            if (hasFill && innerCovF > 0.0f) {
                src = detail::ScalePremul(fillPremul, detail::RoundCov255(innerCovF));
            }
            if (strokeCovF > 0.0f) {
                const keel::u32 st = detail::ScalePremul(strokePremul, detail::RoundCov255(strokeCovF));
                src = detail::BlendSrcOverPremul(src, st);
            }
            if ((src >> 24u) > 0u) {
                clip.BlendPixel(row + x, x, y, src, 255u);
            }
        };

        if (inCoreY) {
            for (keel::i32 x = x0; x < coreX0; ++x) shadePixel(x);
            if (hasFill) {
                clip.FillSpan(row, coreX0, coreX1, y, fillPremul);
            }
            for (keel::i32 x = coreX1; x < x1; ++x) shadePixel(x);
        } else {
#if defined(GUIKIT_SW_WITH_HIGHWAY) && GUIKIT_SW_WITH_HIGHWAY
            if (!hasStroke && !clip.HasRoundedClip()) {
                detail::ShadeRoundRectRowHwy(row, x0, x1, py, cx, hx, hy, r, fillPremul);
                continue;
            }
#endif
            for (keel::i32 x = x0; x < x1; ++x) shadePixel(x);
        }
    }
}

void SwCanvas::DrawGradientRoundRect(
    Rect rect,
    keel::f32 radius,
    const Gradient& fill,
    Color stroke,
    keel::f32 strokeWidth,
    keel::Optional<const Gradient&> strokeGradient
) {
    if (!m_impl || !m_impl->HasTarget() || rect.w <= 0.0f || rect.h <= 0.0f) return;
    if (m_impl->recording) {
        m_impl->deferredList.PushGradientRoundRect(rect, radius, fill, stroke, strokeWidth, strokeGradient);
        return;
    }
    const keel::f32 eff = m_impl->EffScale();
    const Rect pr = m_impl->ToPxRect(rect);
    const keel::f32 r = keel::clamp(radius * eff, 0.0f, keel::min(pr.w, pr.h) * 0.5f);
    const bool hasFill = fill.IsValid();
    const bool hasStrokeGrad = (strokeGradient.has_value() && strokeGradient->IsValid());
    const bool hasStroke = (strokeWidth > 0.0f) && (hasStrokeGrad || stroke.a > 0u);
    const keel::f32 sw = hasStroke ? (strokeWidth * eff) : 0.0f;
    if (!hasFill && !hasStroke) return;

    const auto& clip = m_impl->ActiveClipRef();
    const keel::f32 pad = hasStroke ? 1.5f : 1.0f;
    const keel::i32 x0 = keel::max(clip.scissor.x0, keel::floor_i32(pr.x - pad));
    const keel::i32 y0 = keel::max(clip.scissor.y0, keel::floor_i32(pr.y - pad));
    const keel::i32 x1 = keel::min(clip.scissor.x1, keel::ceil_i32(pr.Right() + pad));
    const keel::i32 y1 = keel::min(clip.scissor.y1, keel::ceil_i32(pr.Bottom() + pad));
    if (x0 >= x1 || y0 >= y1) return;

    const keel::f32 cx = pr.x + pr.w * 0.5f;
    const keel::f32 cy = pr.y + pr.h * 0.5f;
    const keel::f32 hx = pr.w * 0.5f;
    const keel::f32 hy = pr.h * 0.5f;
    const keel::u32 solidStrokePremul = detail::PremultiplyColor(stroke);

    static constexpr keel::usize kGradLutSize = 512u;
    static constexpr keel::i32 kMaxLutIdx = keel::as<keel::i32>(kGradLutSize - 1u);
    static constexpr keel::i32 kMaxLutFixed = kMaxLutIdx << 16;
    static constexpr keel::f32 kLutScaleF = keel::as<keel::f32>(kGradLutSize - 1u);
    static constexpr keel::f32 kLutScaleFixed = kLutScaleF * 65536.0f;

    keel::StaticArray<keel::u32, kGradLutSize> fillLut{};
    bool fillAllOpaque = true;
    bool isLinear = false;
    bool isVerticalLinear = false;
    keel::f32 dtdx = 0.0f;
    keel::f32 dtdy = 0.0f;
    keel::f32 tOrigin = 0.5f;
    keel::f32 rcx = cx;
    keel::f32 rcy = cy;
    keel::f32 invRx = 1.0f;
    keel::f32 invRy = 1.0f;

    if (hasFill) {
        const keel::f32 invLast = 1.0f / kLutScaleF;
        for (keel::usize i = 0u; i < kGradLutSize; ++i) {
            const Color sc = fill.Sample(keel::as<keel::f32>(i) * invLast);
            if (sc.a < 255u) {
                fillAllOpaque = false;
            }
            fillLut[i] = detail::PremultiplyColor(sc);
        }
        isLinear = (fill.kind == GradientKind::Linear);
        if (isLinear) {
            const keel::f32 sx = pr.x + fill.start.x * pr.w;
            const keel::f32 sy = pr.y + fill.start.y * pr.h;
            const keel::f32 ex = pr.x + fill.end.x * pr.w;
            const keel::f32 ey = pr.y + fill.end.y * pr.h;
            const keel::f32 dx = ex - sx;
            const keel::f32 dy = ey - sy;
            const keel::f32 lenSq = dx * dx + dy * dy;
            if (lenSq >= 1e-5f) {
                const keel::f32 invLenSq = 1.0f / lenSq;
                dtdx = dx * invLenSq;
                dtdy = dy * invLenSq;
                tOrigin = -(sx * dtdx + sy * dtdy);
            } else {
                dtdx = 0.0f;
                dtdy = 0.0f;
                tOrigin = 0.5f;
            }
            isVerticalLinear = (keel::abs(dtdx) * pr.w < 1.0e-4f);
        } else {
            rcx = pr.x + fill.start.x * pr.w;
            rcy = pr.y + fill.start.y * pr.h;
            const keel::f32 rx = keel::max(1.0f, pr.w * 0.5f * keel::max(0.05f, fill.end.x));
            const keel::f32 ry = keel::max(1.0f, pr.h * 0.5f * keel::max(0.05f, fill.end.x));
            invRx = 1.0f / rx;
            invRy = 1.0f / ry;
        }
    }

    auto sampleFillLut = [&](keel::f32 t) noexcept -> keel::u32 {
        const keel::i32 idx = keel::clamp(keel::round_i32(t * kLutScaleF), 0, kMaxLutIdx);
        return fillLut[keel::as<keel::usize>(idx)];
    };

    const keel::f32 innerInset = hasStroke ? (sw + 1.0f) : 1.0f;
    const keel::i32 coreY0 = keel::max(y0, keel::ceil_i32(pr.y + keel::max(r, innerInset)));
    const keel::i32 coreY1 = keel::min(y1, keel::floor_i32(pr.Bottom() - keel::max(r, innerInset)));
    const keel::i32 coreX0 = keel::max(x0, keel::ceil_i32(pr.x + innerInset));
    const keel::i32 coreX1 = keel::min(x1, keel::floor_i32(pr.Right() - innerInset));
    const bool hasRoundedClip = clip.HasRoundedClip();

    for (keel::i32 y = y0; y < y1; ++y) {
        const keel::f32 absY = keel::as<keel::f32>(y) + 0.5f;
        const keel::f32 py = absY - cy;
        keel::u32* row = m_impl->target + keel::as<keel::usize>(y) * m_impl->stride;

        auto shadePixel = [&](keel::i32 x) noexcept {
            const keel::f32 absX = keel::as<keel::f32>(x) + 0.5f;
            const keel::f32 px = absX - cx;
            const keel::f32 dOuter = detail::SdRoundedBox(px, py, hx, hy, r);
            const keel::f32 outerCovF = keel::clamp(0.5f - dOuter, 0.0f, 1.0f);
            if (outerCovF <= 0.0f) return;

            const keel::f32 innerCovF = hasStroke ? keel::clamp(0.5f - (dOuter + sw), 0.0f, 1.0f) : outerCovF;
            const keel::f32 strokeCovF = hasStroke ? keel::max(0.0f, outerCovF - innerCovF) : 0.0f;

            keel::u32 src = 0u;
            if (hasFill && innerCovF > 0.0f) {
                keel::f32 t = 0.5f;
                if (isLinear) {
                    t = tOrigin + absX * dtdx + absY * dtdy;
                } else {
                    const keel::f32 nx = (absX - rcx) * invRx;
                    const keel::f32 ny = (absY - rcy) * invRy;
                    t = keel::sqrt(nx * nx + ny * ny);
                }
                const keel::u32 fc = sampleFillLut(t);
                src = detail::ScalePremul(fc, detail::RoundCov255(innerCovF));
            }
            if (strokeCovF > 0.0f) {
                const keel::u32 sc = hasStrokeGrad
                    ? detail::PremultiplyColor(strokeGradient->Sample(EvalGradientT(*strokeGradient, absX, absY, pr)))
                    : solidStrokePremul;
                const keel::u32 st = detail::ScalePremul(sc, detail::RoundCov255(strokeCovF));
                src = detail::BlendSrcOverPremul(src, st);
            }
            if ((src >> 24u) > 0u) {
                clip.BlendPixel(row + x, x, y, src, 255u);
            }
        };

        const bool inCoreY = (y >= coreY0 && y < coreY1 && coreX0 < coreX1);
        if (inCoreY) {
            for (keel::i32 x = x0; x < coreX0; ++x) shadePixel(x);
            if (hasFill) {
                if (isVerticalLinear) {
                    const keel::u32 rowPremul = sampleFillLut(tOrigin + absY * dtdy);
                    clip.FillSpan(row, coreX0, coreX1, y, rowPremul);
                } else {
                    keel::i32 fx0 = coreX0;
                    keel::i32 fx1 = coreX1;
                    if (hasRoundedClip) {
                        clip.ComputeFullCoverageSpan(y, coreX0, coreX1, fx0, fx1);
                    }
                    if (isLinear) {
                        keel::i32 lutPos = keel::round_i32(
                            (tOrigin + (keel::as<keel::f32>(coreX0) + 0.5f) * dtdx + absY * dtdy) * kLutScaleFixed
                        );
                        const keel::i32 lutStep = keel::round_i32(dtdx * kLutScaleFixed);
                        if (fx0 >= fx1) {
                            for (keel::i32 x = coreX0; x < coreX1; ++x) {
                                const keel::i32 idx = keel::clamp(lutPos, 0, kMaxLutFixed) >> 16;
                                clip.BlendPixel(row + x, x, y, fillLut[keel::as<keel::usize>(idx)], 255u);
                                lutPos += lutStep;
                            }
                        } else {
                            for (keel::i32 x = coreX0; x < fx0; ++x) {
                                const keel::i32 idx = keel::clamp(lutPos, 0, kMaxLutFixed) >> 16;
                                clip.BlendPixel(row + x, x, y, fillLut[keel::as<keel::usize>(idx)], 255u);
                                lutPos += lutStep;
                            }
#if defined(GUIKIT_SW_WITH_HIGHWAY) && GUIKIT_SW_WITH_HIGHWAY
                            detail::ShadeLinearGradientCoreRowHwy(
                                row, fx0, fx1, lutPos, lutStep, kMaxLutFixed, fillLut.data(), fillAllOpaque
                            );
                            lutPos += lutStep * (fx1 - fx0);
#else
                            if (fillAllOpaque) {
                                for (keel::i32 x = fx0; x < fx1; ++x) {
                                    const keel::i32 idx = keel::clamp(lutPos, 0, kMaxLutFixed) >> 16;
                                    row[x] = fillLut[keel::as<keel::usize>(idx)];
                                    lutPos += lutStep;
                                }
                            } else {
                                for (keel::i32 x = fx0; x < fx1; ++x) {
                                    const keel::i32 idx = keel::clamp(lutPos, 0, kMaxLutFixed) >> 16;
                                    row[x] = detail::BlendSrcOverPremul(row[x], fillLut[keel::as<keel::usize>(idx)]);
                                    lutPos += lutStep;
                                }
                            }
#endif
                            for (keel::i32 x = fx1; x < coreX1; ++x) {
                                const keel::i32 idx = keel::clamp(lutPos, 0, kMaxLutFixed) >> 16;
                                clip.BlendPixel(row + x, x, y, fillLut[keel::as<keel::usize>(idx)], 255u);
                                lutPos += lutStep;
                            }
                        }
                    } else {
                        const keel::f32 ny = (absY - rcy) * invRy;
                        const keel::f32 nySq = ny * ny;
                        keel::f32 nx = ((keel::as<keel::f32>(coreX0) + 0.5f) - rcx) * invRx;
                        if (fx0 >= fx1) {
                            for (keel::i32 x = coreX0; x < coreX1; ++x) {
                                const keel::f32 t = keel::sqrt(nx * nx + nySq);
                                clip.BlendPixel(row + x, x, y, sampleFillLut(t), 255u);
                                nx += invRx;
                            }
                        } else {
                            for (keel::i32 x = coreX0; x < fx0; ++x) {
                                const keel::f32 t = keel::sqrt(nx * nx + nySq);
                                clip.BlendPixel(row + x, x, y, sampleFillLut(t), 255u);
                                nx += invRx;
                            }
#if defined(GUIKIT_SW_WITH_HIGHWAY) && GUIKIT_SW_WITH_HIGHWAY
                            detail::ShadeRadialGradientCoreRowHwy(
                                row, fx0, fx1, nx, invRx, nySq, kLutScaleF, kMaxLutIdx, fillLut.data(), fillAllOpaque
                            );
                            nx += invRx * keel::as<keel::f32>(fx1 - fx0);
#else
                            if (fillAllOpaque) {
                                for (keel::i32 x = fx0; x < fx1; ++x) {
                                    const keel::f32 t = keel::sqrt(nx * nx + nySq);
                                    row[x] = sampleFillLut(t);
                                    nx += invRx;
                                }
                            } else {
                                for (keel::i32 x = fx0; x < fx1; ++x) {
                                    const keel::f32 t = keel::sqrt(nx * nx + nySq);
                                    row[x] = detail::BlendSrcOverPremul(row[x], sampleFillLut(t));
                                    nx += invRx;
                                }
                            }
#endif
                            for (keel::i32 x = fx1; x < coreX1; ++x) {
                                const keel::f32 t = keel::sqrt(nx * nx + nySq);
                                clip.BlendPixel(row + x, x, y, sampleFillLut(t), 255u);
                                nx += invRx;
                            }
                        }
                    }
                }
            }
            for (keel::i32 x = coreX1; x < x1; ++x) shadePixel(x);
        } else {
            for (keel::i32 x = x0; x < x1; ++x) shadePixel(x);
        }
    }
}

void SwCanvas::DrawShadow(
    Rect rect,
    keel::f32 cornerRadius,
    keel::f32 blurRadius,
    Vec2 offset,
    Color color,
    keel::f32 spread
) {
    if (!m_impl || !m_impl->HasTarget() || color.a == 0u || rect.w <= 0.0f || rect.h <= 0.0f) return;
    if (m_impl->recording) {
        m_impl->deferredList.PushShadow(rect, cornerRadius, blurRadius, offset, color, spread);
        return;
    }
    const keel::f32 eff = m_impl->EffScale();
    const Rect base(
        rect.x + offset.x - spread,
        rect.y + offset.y - spread,
        rect.w + spread * 2.0f,
        rect.h + spread * 2.0f
    );
    if (base.w <= 0.0f || base.h <= 0.0f) return;

    const keel::f32 blurPx = keel::max(0.0f, blurRadius * eff);
    if (blurPx < 1.0f) {
        DrawRoundRect(base, keel::max(0.0f, cornerRadius + spread), color);
        return;
    }

    const Rect pr = m_impl->ToPxRect(base);
    const keel::f32 r = keel::clamp((cornerRadius + spread) * eff, 0.0f, keel::min(pr.w, pr.h) * 0.5f);
    const keel::f32 sigma = blurPx * 0.5f;
    const keel::f32 pad = blurPx * 1.5f;

    const auto& clip = m_impl->ActiveClipRef();
    const keel::i32 x0 = keel::max(clip.scissor.x0, keel::floor_i32(pr.x - pad));
    const keel::i32 y0 = keel::max(clip.scissor.y0, keel::floor_i32(pr.y - pad));
    const keel::i32 x1 = keel::min(clip.scissor.x1, keel::ceil_i32(pr.Right() + pad));
    const keel::i32 y1 = keel::min(clip.scissor.y1, keel::ceil_i32(pr.Bottom() + pad));
    if (x0 >= x1 || y0 >= y1) return;

    const keel::f32 cx = pr.x + pr.w * 0.5f;
    const keel::f32 cy = pr.y + pr.h * 0.5f;
    const keel::f32 hx = pr.w * 0.5f;
    const keel::f32 hy = pr.h * 0.5f;
    const keel::f32 invSigma = 1.0f / keel::max(sigma, 0.001f);
    const keel::f32 coreMargin = 3.2f * sigma;
    const keel::u32 srcPremul = detail::PremultiplyColor(color);

    for (keel::i32 y = y0; y < y1; ++y) {
        const keel::f32 py = (keel::as<keel::f32>(y) + 0.5f) - cy;
        const keel::f32 gy = 0.5f * (FastErf((py + hy) * invSigma) - FastErf((py - hy) * invSigma));
        if (gy <= (0.5f / 255.0f)) continue;

        // Corner shrink depends only on Y — evaluate once per scanline.
        const keel::f32 distFromYEnd = keel::max(keel::abs(py) - (hy - r), 0.0f);
        const keel::f32 cornerShrink = (r > 0.001f && distFromYEnd > 0.0f)
            ? (r - keel::sqrt(keel::max(0.0f, r * r - distFromYEnd * distFromYEnd)))
            : 0.0f;
        const keel::f32 effHalfW = hx - cornerShrink;
        if (effHalfW <= 0.0f) continue;

        keel::u32* row = m_impl->target + keel::as<keel::usize>(y) * m_impl->stride;
        auto shadeShadowPixel = [&](keel::i32 x) noexcept {
            const keel::f32 px = (keel::as<keel::f32>(x) + 0.5f) - cx;
            const keel::f32 gx = 0.5f * (FastErf((px + effHalfW) * invSigma) - FastErf((px - effHalfW) * invSigma));
            const keel::u32 cov = detail::RoundCov255(gx * gy);
            if (cov > 0u) {
                clip.BlendPixel(row + x, x, y, srcPremul, cov);
            }
        };

        // Fast SIMD flat-core span where gx >= 0.9999f (skips all inner FastErf/exp calls).
        if (effHalfW > coreMargin) {
            const keel::f32 flatHalf = effHalfW - coreMargin;
            const keel::i32 flatX0 = keel::clamp(keel::ceil_i32(cx - flatHalf), x0, x1);
            const keel::i32 flatX1 = keel::clamp(keel::floor_i32(cx + flatHalf), flatX0, x1);
            for (keel::i32 x = x0; x < flatX0; ++x) shadeShadowPixel(x);
            if (flatX0 < flatX1) {
                const keel::u32 covFlat = detail::RoundCov255(gy);
                if (covFlat == 255u) {
                    clip.FillSpan(row, flatX0, flatX1, y, srcPremul);
                } else if (covFlat > 0u) {
                    clip.FillSpan(row, flatX0, flatX1, y, detail::ScalePremul(srcPremul, covFlat));
                }
            }
            for (keel::i32 x = flatX1; x < x1; ++x) shadeShadowPixel(x);
        } else {
            for (keel::i32 x = x0; x < x1; ++x) shadeShadowPixel(x);
        }
    }
}

void SwCanvas::DrawLine(Vec2 p1, Vec2 p2, Color color, keel::f32 strokeWidth) {
    if (!m_impl || !m_impl->HasTarget() || color.a == 0u || strokeWidth <= 0.0f) return;
    if (m_impl->recording) {
        m_impl->deferredList.PushLine(p1, p2, color, strokeWidth);
        return;
    }
    const keel::f32 eff = m_impl->EffScale();
    const Vec2 a = m_impl->ToPx(p1);
    const Vec2 b = m_impl->ToPx(p2);
    const keel::f32 halfW = keel::max(0.5f, strokeWidth * eff * 0.5f);
    const keel::f32 pad = halfW + 1.5f;

    const auto& clip = m_impl->ActiveClipRef();
    const keel::i32 x0 = keel::max(clip.scissor.x0, keel::floor_i32(keel::min(a.x, b.x) - pad));
    const keel::i32 y0 = keel::max(clip.scissor.y0, keel::floor_i32(keel::min(a.y, b.y) - pad));
    const keel::i32 x1 = keel::min(clip.scissor.x1, keel::ceil_i32(keel::max(a.x, b.x) + pad));
    const keel::i32 y1 = keel::min(clip.scissor.y1, keel::ceil_i32(keel::max(a.y, b.y) + pad));
    if (x0 >= x1 || y0 >= y1) return;

    const keel::f32 vx = b.x - a.x;
    const keel::f32 vy = b.y - a.y;
    const keel::f32 lenSq = vx * vx + vy * vy;
    const keel::f32 invLenSq = (lenSq > 1e-6f) ? (1.0f / lenSq) : 0.0f;
    const keel::u32 srcPremul = detail::PremultiplyColor(color);

    for (keel::i32 y = y0; y < y1; ++y) {
        const keel::f32 py = keel::as<keel::f32>(y) + 0.5f;
        keel::u32* row = m_impl->target + keel::as<keel::usize>(y) * m_impl->stride;
        for (keel::i32 x = x0; x < x1; ++x) {
            const keel::f32 px = keel::as<keel::f32>(x) + 0.5f;
            const keel::f32 t = (lenSq > 1e-6f) ? keel::clamp(((px - a.x) * vx + (py - a.y) * vy) * invLenSq, 0.0f, 1.0f) : 0.0f;
            const keel::f32 dx = px - (a.x + vx * t);
            const keel::f32 dy = py - (a.y + vy * t);
            const keel::f32 dist = keel::sqrt(dx * dx + dy * dy) - halfW;
            const keel::u32 cov = detail::CoverageFromSdf(dist);
            if (cov > 0u) {
                clip.BlendPixel(row + x, x, y, srcPremul, cov);
            }
        }
    }
}

void SwCanvas::DrawArc(
    Vec2 center,
    keel::f32 radius,
    keel::f32 startAngleRad,
    keel::f32 endAngleRad,
    Color color,
    keel::f32 strokeWidth,
    bool roundCaps
) {
    ICanvas::DrawArc(center, radius, startAngleRad, endAngleRad, color, strokeWidth, roundCaps);
}

} // namespace guikit::sw
