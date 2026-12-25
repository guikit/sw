#if defined(GUIKIT_SW_WITH_HIGHWAY) && GUIKIT_SW_WITH_HIGHWAY

#include "guikit/sw/sw_blend.hpp"
#include "guikit/sw/sw_simd.hpp"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "guikit/sw/sw_highway.cpp"
#include <hwy/foreach_target.h>
#include <hwy/highway.h>

HWY_BEFORE_NAMESPACE();
namespace guikit::sw::detail::HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

[[nodiscard]] HWY_INLINE keel::u32 ScalarDiv255(keel::u32 x) noexcept {
    return (x + 1u + (x >> 8u)) >> 8u;
}

[[nodiscard]] HWY_INLINE keel::u32 ScalarBlendSrcOver(keel::u32 dst, keel::u32 src) noexcept {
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
    const keel::u32 outR = keel::min<keel::u32>(255u, sr + ScalarDiv255(dr * invA));
    const keel::u32 outG = keel::min<keel::u32>(255u, sg + ScalarDiv255(dg * invA));
    const keel::u32 outB = keel::min<keel::u32>(255u, sb + ScalarDiv255(db * invA));
    const keel::u32 outA = keel::min<keel::u32>(255u, sa + ScalarDiv255(da * invA));
    return (outA << 24u) | (outB << 16u) | (outG << 8u) | outR;
}

[[nodiscard]] HWY_INLINE keel::u32 ScalarScalePremul(keel::u32 srcPremul, keel::u32 cov) noexcept {
    if (cov == 0u) return 0u;
    if (cov >= 255u) return srcPremul;
    const keel::u32 r = ScalarDiv255((srcPremul & 0xFFu) * cov);
    const keel::u32 g = ScalarDiv255(((srcPremul >> 8u) & 0xFFu) * cov);
    const keel::u32 b = ScalarDiv255(((srcPremul >> 16u) & 0xFFu) * cov);
    const keel::u32 a = ScalarDiv255(((srcPremul >> 24u) & 0xFFu) * cov);
    return (a << 24u) | (b << 16u) | (g << 8u) | r;
}

[[nodiscard]] HWY_INLINE keel::u32 ScalarPremultiplyAbgr(keel::u32 s) noexcept {
    const keel::u32 a = (s >> 24u) & 0xFFu;
    if (a == 255u) return s;
    if (a == 0u) return 0u;
    const keel::u32 r = ScalarDiv255((s & 0xFFu) * a);
    const keel::u32 g = ScalarDiv255(((s >> 8u) & 0xFFu) * a);
    const keel::u32 b = ScalarDiv255(((s >> 16u) & 0xFFu) * a);
    return (a << 24u) | (b << 16u) | (g << 8u) | r;
}

[[nodiscard]] HWY_INLINE keel::u32 ScalarBilerpPacked(keel::u32 p0, keel::u32 p1, keel::u32 w0, keel::u32 w1) noexcept {
    const keel::u32 rb = (((p0 & 0x00FF00FFu) * w0 + (p1 & 0x00FF00FFu) * w1 + 0x00800080u) >> 8u) & 0x00FF00FFu;
    const keel::u32 ag = ((((p0 >> 8u) & 0x00FF00FFu) * w0 + ((p1 >> 8u) & 0x00FF00FFu) * w1 + 0x00800080u)) & 0xFF00FF00u;
    return rb | ag;
}

void StoreSpanRawImpl(keel::u32* dst, keel::u32 count, keel::u32 rawPixel) {
    keel::usize i = 0u;
    const keel::usize n = keel::as<keel::usize>(count);
#if HWY_TARGET != HWY_SCALAR
    const hn::ScalableTag<keel::u32> d32;
    const keel::usize lanes = hn::Lanes(d32);
    const auto v = hn::Set(d32, rawPixel);
    for (; i + lanes <= n; i += lanes) {
        hn::StoreU(v, d32, dst + i);
    }
#endif
    for (; i < n; ++i) {
        dst[i] = rawPixel;
    }
}

void FillSpanPremulImpl(keel::u32* dst, keel::u32 count, keel::u32 srcPremul) {
    if (!dst || count == 0u) return;
    const keel::u32 sa = (srcPremul >> 24u) & 0xFFu;
    if (sa == 0u) return;
    if (sa == 255u) {
        StoreSpanRawImpl(dst, count, srcPremul);
        return;
    }

    keel::usize i = 0u;
    const keel::usize n = keel::as<keel::usize>(count);
#if HWY_TARGET != HWY_SCALAR
    const hn::ScalableTag<keel::u32> d32;
    const hn::Repartition<keel::u8, decltype(d32)> d8;
    const hn::Rebind<keel::u16, hn::Half<decltype(d8)>> d16;
    const keel::usize lanes32 = hn::Lanes(d32);
    const keel::u16 invA16 = keel::as<keel::u16>(255u - sa);

    const auto vsrc32 = hn::Set(d32, srcPremul);
    const auto vsrc8 = hn::BitCast(d8, vsrc32);
    const auto vsrcLo16 = hn::PromoteLowerTo(d16, vsrc8);
    const auto vsrcHi16 = hn::PromoteUpperTo(d16, vsrc8);
    const auto vinvA16 = hn::Set(d16, invA16);
    const auto vones16 = hn::Set(d16, keel::u16{1u});

    for (; i + lanes32 <= n; i += lanes32) {
        const auto vd8 = hn::BitCast(d8, hn::LoadU(d32, dst + i));
        const auto vdLo16 = hn::PromoteLowerTo(d16, vd8);
        const auto vdHi16 = hn::PromoteUpperTo(d16, vd8);

        const auto pLo = hn::Mul(vdLo16, vinvA16);
        const auto pHi = hn::Mul(vdHi16, vinvA16);
        const auto sLo = hn::ShiftRight<8>(hn::Add(hn::Add(pLo, vones16), hn::ShiftRight<8>(pLo)));
        const auto sHi = hn::ShiftRight<8>(hn::Add(hn::Add(pHi, vones16), hn::ShiftRight<8>(pHi)));

        const auto oLo = hn::Add(vsrcLo16, sLo);
        const auto oHi = hn::Add(vsrcHi16, sHi);
        const auto out8 = hn::OrderedDemote2To(d8, oLo, oHi);
        hn::StoreU(hn::BitCast(d32, out8), d32, dst + i);
    }
#endif
    for (; i < n; ++i) {
        dst[i] = ScalarBlendSrcOver(dst[i], srcPremul);
    }
}

void BlitSpanPremulImpl(keel::u32* dst, const keel::u32* src, keel::u32 count) {
    if (!dst || !src || count == 0u) return;
    keel::usize i = 0u;
    const keel::usize n = keel::as<keel::usize>(count);
#if HWY_TARGET != HWY_SCALAR
    const hn::ScalableTag<keel::u32> d32;
    const hn::Repartition<keel::u8, decltype(d32)> d8;
    const hn::Rebind<keel::u16, hn::Half<decltype(d8)>> d16;
    const keel::usize lanes32 = hn::Lanes(d32);
    const auto vzero32 = hn::Zero(d32);
    const auto vff32 = hn::Set(d32, 255u);
    const auto vones16 = hn::Set(d16, keel::u16{1u});

    for (; i + lanes32 <= n; i += lanes32) {
        const auto vsrc32 = hn::LoadU(d32, src + i);
        const auto vsa32 = hn::ShiftRight<24>(vsrc32);
        if (hn::AllTrue(d32, hn::Eq(vsa32, vzero32))) {
            continue;
        }
        if (hn::AllTrue(d32, hn::Eq(vsa32, vff32))) {
            hn::StoreU(vsrc32, d32, dst + i);
            continue;
        }

        const auto vinvA32 = hn::Sub(vff32, vsa32);
        const auto vinvPair = hn::Or(vinvA32, hn::ShiftLeft<8>(vinvA32));
        const auto vinvBcast8 = hn::BitCast(d8, hn::Or(vinvPair, hn::ShiftLeft<16>(vinvPair)));

        const auto vsrc8 = hn::BitCast(d8, vsrc32);
        const auto vd8 = hn::BitCast(d8, hn::LoadU(d32, dst + i));

        const auto invLo16 = hn::PromoteLowerTo(d16, vinvBcast8);
        const auto invHi16 = hn::PromoteUpperTo(d16, vinvBcast8);
        const auto vdLo16 = hn::PromoteLowerTo(d16, vd8);
        const auto vdHi16 = hn::PromoteUpperTo(d16, vd8);
        const auto vsLo16 = hn::PromoteLowerTo(d16, vsrc8);
        const auto vsHi16 = hn::PromoteUpperTo(d16, vsrc8);

        const auto pLo = hn::Mul(vdLo16, invLo16);
        const auto pHi = hn::Mul(vdHi16, invHi16);
        const auto sLo = hn::ShiftRight<8>(hn::Add(hn::Add(pLo, vones16), hn::ShiftRight<8>(pLo)));
        const auto sHi = hn::ShiftRight<8>(hn::Add(hn::Add(pHi, vones16), hn::ShiftRight<8>(pHi)));

        const auto out8 = hn::OrderedDemote2To(d8, hn::Add(vsLo16, sLo), hn::Add(vsHi16, sHi));
        hn::StoreU(hn::BitCast(d32, out8), d32, dst + i);
    }
#endif
    for (; i < n; ++i) {
        dst[i] = ScalarBlendSrcOver(dst[i], src[i]);
    }
}

void ShadeRoundRectRowImpl(
    keel::u32* row,
    keel::i32 x0,
    keel::i32 x1,
    keel::f32 py,
    keel::f32 cx,
    keel::f32 hx,
    keel::f32 hy,
    keel::f32 r,
    keel::u32 fillPremul
) {
    if (!row || x0 >= x1) return;
    keel::i32 x = x0;
    const keel::f32 bx = hx - r;
    const keel::f32 qy = keel::abs(py) - hy + r;
    const keel::f32 oy = keel::max(qy, 0.0f);
    const keel::f32 oySq = oy * oy;

#if HWY_TARGET != HWY_SCALAR
    const hn::ScalableTag<keel::f32> df;
    const hn::Rebind<keel::u32, decltype(df)> du32;
    const keel::i32 lanes = keel::as<keel::i32>(hn::Lanes(df));
    const auto vzero = hn::Zero(df);
    const auto vone = hn::Set(df, 1.0f);
    const auto vhalf = hn::Set(df, 0.5f);
    const auto v255f = hn::Set(df, 255.0f);
    const auto vbx = hn::Set(df, bx);
    const auto vqy = hn::Set(df, qy);
    const auto voySq = hn::Set(df, oySq);
    const auto vr = hn::Set(df, r);
    const auto vcx = hn::Set(df, cx);
    const auto vIota = hn::ConvertTo(df, hn::Iota(hn::Rebind<keel::i32, decltype(df)>(), 0));
    const keel::u32 maxCovBuf = 64u;
    keel::u32 covBuf[maxCovBuf]{};

    if (hn::Lanes(df) <= maxCovBuf) {
        for (; x + lanes <= x1; x += lanes) {
            const auto vx = hn::Add(hn::Set(df, keel::as<keel::f32>(x) + 0.5f), vIota);
            const auto vpx = hn::Sub(vx, vcx);
            const auto vqx = hn::Sub(hn::Abs(vpx), vbx);
            const auto vox = hn::Max(vqx, vzero);
            const auto voutside = hn::Sqrt(hn::Add(hn::Mul(vox, vox), voySq));
            const auto vinside = hn::Min(hn::Max(vqx, vqy), vzero);
            const auto vd = hn::Sub(hn::Add(voutside, vinside), vr);
            const auto vcovF = hn::Clamp(hn::Sub(vhalf, vd), vzero, vone);
            if (hn::AllTrue(df, hn::Le(vcovF, vzero))) {
                continue;
            }
            const auto vcovU = hn::ConvertTo(du32, hn::Add(hn::Mul(vcovF, v255f), vhalf));
            if (hn::AllTrue(du32, hn::Ge(vcovU, hn::Set(du32, 255u)))) {
                FillSpanPremulImpl(row + x, keel::as<keel::u32>(lanes), fillPremul);
                continue;
            }
            hn::StoreU(vcovU, du32, covBuf);
            for (keel::i32 k = 0; k < lanes; ++k) {
                const keel::u32 cov = covBuf[keel::as<keel::usize>(k)];
                if (cov > 0u) {
                    const keel::u32 src = (cov >= 255u) ? fillPremul : ScalarScalePremul(fillPremul, cov);
                    row[x + k] = ScalarBlendSrcOver(row[x + k], src);
                }
            }
        }
    }
#endif
    for (; x < x1; ++x) {
        const keel::f32 px = (keel::as<keel::f32>(x) + 0.5f) - cx;
        const keel::f32 qx = keel::abs(px) - bx;
        const keel::f32 ox = keel::max(qx, 0.0f);
        const keel::f32 dOuter = keel::sqrt(ox * ox + oySq) + keel::min(keel::max(qx, qy), 0.0f) - r;
        const keel::f32 covF = keel::clamp(0.5f - dOuter, 0.0f, 1.0f);
        if (covF > 0.0f) {
            const keel::u32 cov = keel::as<keel::u32>(covF * 255.0f + 0.5f);
            if (cov > 0u) {
                const keel::u32 src = (cov >= 255u) ? fillPremul : ScalarScalePremul(fillPremul, cov);
                row[x] = ScalarBlendSrcOver(row[x], src);
            }
        }
    }
}

void CommitScanlineCoverageImpl(
    keel::u32* row,
    keel::i32 bx0,
    const keel::f32* scanCover,
    const keel::f32* scanArea,
    keel::usize spanW,
    keel::u32 srcPremul,
    bool evenOdd
) noexcept {
    if (!row || !scanCover || !scanArea || spanW == 0u) return;
    keel::f32 accum = 0.0f;
    keel::usize i = 0u;
#if HWY_TARGET != HWY_SCALAR
    const hn::ScalableTag<keel::f32> df;
    const hn::Rebind<keel::u32, decltype(df)> du32;
    const keel::usize lanes = hn::Lanes(df);
    const auto vzero = hn::Zero(df);
    const auto vone = hn::Set(df, 1.0f);
    const auto vhalf = hn::Set(df, 0.5f);
    const auto vtwo = hn::Set(df, 2.0f);
    const auto v255f = hn::Set(df, 255.0f);
    constexpr keel::usize kMaxCovBuf = 64u;
    keel::f32 rawBuf[kMaxCovBuf]{};
    keel::u32 covBuf[kMaxCovBuf]{};

    if (lanes <= kMaxCovBuf) {
        while (i + lanes <= spanW) {
            const auto vc = hn::LoadU(df, scanCover + i);
            // Fast skip completely empty interior/exterior runs
            if (accum == 0.0f && hn::AllTrue(df, hn::Eq(vc, vzero)) &&
                hn::AllTrue(df, hn::Eq(hn::LoadU(df, scanArea + i), vzero))) {
                i += lanes;
                continue;
            }
            // Fast opaque interior run where coverage delta is zero across the chunk
            if (!evenOdd && accum >= 0.9999f && hn::AllTrue(df, hn::Eq(vc, vzero)) &&
                hn::AllTrue(df, hn::Eq(hn::LoadU(df, scanArea + i), vzero))) {
                FillSpanPremulImpl(row + bx0 + keel::as<keel::i32>(i), keel::as<keel::u32>(lanes), srcPremul);
                i += lanes;
                continue;
            }
            for (keel::usize k = 0u; k < lanes; ++k) {
                const keel::f32 c = scanCover[i + k];
                const keel::f32 a = scanArea[i + k];
                rawBuf[k] = accum + (c - a);
                accum += c;
            }
            const auto vraw = hn::LoadU(df, rawBuf);
            auto vcovF = vzero;
            if (evenOdd) {
                const auto vabs = hn::Abs(vraw);
                const auto vmod2 = hn::Sub(vabs, hn::Mul(vtwo, hn::Floor(hn::Mul(vabs, vhalf))));
                vcovF = hn::IfThenElse(hn::Gt(vmod2, vone), hn::Sub(vtwo, vmod2), vmod2);
            } else {
                vcovF = hn::Clamp(hn::Abs(vraw), vzero, vone);
            }
            const auto vcovU = hn::BitCast(du32, hn::NearestInt(hn::Mul(vcovF, v255f)));
            hn::StoreU(vcovU, du32, covBuf);
            for (keel::usize k = 0u; k < lanes; ++k) {
                const keel::u32 cov = covBuf[k];
                if (cov > 0u) {
                    const keel::u32 src = (cov >= 255u) ? srcPremul : ScalarScalePremul(srcPremul, cov);
                    const keel::i32 px = bx0 + keel::as<keel::i32>(i + k);
                    row[px] = ScalarBlendSrcOver(row[px], src);
                }
            }
            i += lanes;
        }
    }
#endif
    for (; i < spanW; ++i) {
        const keel::f32 c = scanCover[i];
        const keel::f32 a = scanArea[i];
        const keel::f32 rawW = accum + (c - a);
        accum += c;

        keel::f32 covF = 0.0f;
        if (evenOdd) {
            const keel::f32 absW = keel::abs(rawW);
            const keel::f32 mod2 = absW - 2.0f * keel::floor(absW * 0.5f);
            covF = (mod2 > 1.0f) ? (2.0f - mod2) : mod2;
        } else {
            covF = keel::clamp(keel::abs(rawW), 0.0f, 1.0f);
        }
        const keel::u32 cov = keel::as<keel::u32>(keel::round_i32(covF * 255.0f));
        if (cov > 0u) {
            const keel::u32 src = (cov >= 255u) ? srcPremul : ScalarScalePremul(srcPremul, cov);
            const keel::i32 px = bx0 + keel::as<keel::i32>(i);
            row[px] = ScalarBlendSrcOver(row[px], src);
        }
    }
}

void BlitDataFieldRowImpl(
    keel::u32* dstRow,
    keel::i32 x0,
    keel::i32 x1,
    const keel::f32* srcRow,
    keel::u32 texW,
    keel::f32 plotX,
    keel::f32 invPlotW,
    keel::f32 xMinNorm,
    keel::f32 xSpanNorm,
    keel::f32 valMin,
    keel::f32 invSpan,
    const keel::u32* lut256,
    keel::u32 bgPremul
) {
    if (!dstRow || !srcRow || !lut256 || texW == 0u || x0 >= x1) return;
    keel::i32 x = x0;
    const keel::f32 texWf = keel::as<keel::f32>(texW);

#if HWY_TARGET != HWY_SCALAR
    const keel::f32 maxColF = keel::as<keel::f32>(texW - 1u);
    const hn::ScalableTag<keel::f32> df;
    const hn::Rebind<keel::i32, decltype(df)> di32;
    const hn::Rebind<keel::u32, decltype(df)> du32;
    const keel::i32 lanes = keel::as<keel::i32>(hn::Lanes(df));
    const auto vzero = hn::Zero(df);
    const auto vone = hn::Set(df, 1.0f);
    const auto v255f = hn::Set(df, 255.0f);
    const auto vplotX = hn::Set(df, plotX);
    const auto vinvPlotW = hn::Set(df, invPlotW);
    const auto vxMin = hn::Set(df, xMinNorm);
    const auto vxSpan = hn::Set(df, xSpanNorm);
    const auto vtexWf = hn::Set(df, texWf);
    const auto vmaxCol = hn::Set(df, maxColF);
    const auto vvalMin = hn::Set(df, valMin);
    const auto vinvSpan = hn::Set(df, invSpan);
    const auto vbg = hn::Set(du32, bgPremul);
    const auto vopaque = hn::Set(du32, 0xFF000000u);
    const auto vIota = hn::ConvertTo(df, hn::Iota(di32, 0));

    for (; x + lanes <= x1; x += lanes) {
        const auto vx = hn::Add(hn::Set(df, keel::as<keel::f32>(x) + 0.5f), vIota);
        const auto vuRaw = hn::Clamp(hn::Mul(hn::Sub(vx, vplotX), vinvPlotW), vzero, vone);
        const auto vu = hn::Add(vxMin, hn::Mul(vuRaw, vxSpan));
        const auto vcolIdx = hn::ConvertTo(di32, hn::Min(vmaxCol, hn::Floor(hn::Mul(vu, vtexWf))));
        const auto vval = hn::GatherIndex(df, srcRow, vcolIdx);
        const auto vnorm = hn::Mul(hn::Sub(vval, vvalMin), vinvSpan);
        const auto vmask = hn::Gt(vval, vvalMin);
        const auto vlutIdx = hn::Clamp(hn::NearestInt(hn::Mul(vnorm, v255f)), hn::Zero(di32), hn::Set(di32, 255));
        const auto vrgb = hn::Or(hn::GatherIndex(du32, lut256, vlutIdx), vopaque);
        const auto vout = hn::IfThenElse(hn::RebindMask(du32, vmask), vrgb, vbg);
        hn::StoreU(vout, du32, dstRow + x);
    }
#endif
    for (; x < x1; ++x) {
        const keel::f32 uRaw = keel::clamp(((keel::as<keel::f32>(x) + 0.5f) - plotX) * invPlotW, 0.0f, 1.0f);
        const keel::f32 u = xMinNorm + uRaw * xSpanNorm;
        const keel::u32 colIdx = keel::min(texW - 1u, keel::as<keel::u32>(keel::floor_i32(u * texWf)));
        const keel::f32 val = srcRow[colIdx];
        const keel::f32 norm = (val - valMin) * invSpan;
        keel::u32 outPx = bgPremul;
        if (norm > 0.0f || val > valMin) {
            const keel::u32 lutIdx = keel::as<keel::u32>(keel::clamp(keel::round_i32(norm * 255.0f), 0, 255));
            outPx = lut256[lutIdx] | 0xFF000000u;
        }
        dstRow[x] = outPx;
    }
}

void CommitScanlineCoverageNonZeroImpl(
    keel::u32* row,
    keel::i32 bx0,
    const keel::f32* scanCover,
    const keel::f32* scanArea,
    keel::usize spanW,
    keel::u32 srcPremul
) {
    CommitScanlineCoverageImpl(row, bx0, scanCover, scanArea, spanW, srcPremul, false);
}

void CommitScanlineCoverageEvenOddImpl(
    keel::u32* row,
    keel::i32 bx0,
    const keel::f32* scanCover,
    const keel::f32* scanArea,
    keel::usize spanW,
    keel::u32 srcPremul
) {
    CommitScanlineCoverageImpl(row, bx0, scanCover, scanArea, spanW, srcPremul, true);
}

bool PremultiplyRowAbgrImpl(const keel::u32* src, keel::u32* dst, keel::usize count) {
    if (!src || !dst || count == 0u) return true;
    bool allOpaque = true;
    keel::usize i = 0u;
#if HWY_TARGET != HWY_SCALAR
    const hn::ScalableTag<keel::u32> d32;
    const hn::Repartition<keel::u8, decltype(d32)> d8;
    const hn::Rebind<keel::u16, hn::Half<decltype(d8)>> d16;
    const keel::usize lanes32 = hn::Lanes(d32);
    const auto vAlphaMask = hn::Set(d32, 0xFF000000u);
    const auto vones16 = hn::Set(d16, keel::u16{1u});
    const auto v255_16 = hn::Set(d16, keel::u16{255u});

    for (; i + lanes32 <= count; i += lanes32) {
        const auto vs32 = hn::LoadU(d32, src + i);
        if (hn::AllTrue(d32, hn::Eq(hn::And(vs32, vAlphaMask), vAlphaMask))) {
            hn::StoreU(vs32, d32, dst + i);
            continue;
        }
        allOpaque = false;
        const auto va32 = hn::ShiftRight<24>(vs32);
        // Replicate alpha byte to all 4 bytes of each pixel lane: a * 0x01010101
        const auto vaRep32 = hn::Mul(va32, hn::Set(d32, 0x01010101u));
        const auto vs8 = hn::BitCast(d8, vs32);
        const auto va8 = hn::BitCast(d8, vaRep32);

        const auto pLo = hn::Mul(hn::PromoteLowerTo(d16, vs8), hn::PromoteLowerTo(d16, va8));
        const auto pHi = hn::Mul(hn::PromoteUpperTo(d16, vs8), hn::PromoteUpperTo(d16, va8));
        const auto rgbLo = hn::ShiftRight<8>(hn::Add(hn::Add(pLo, vones16), hn::ShiftRight<8>(pLo)));
        const auto rgbHi = hn::ShiftRight<8>(hn::Add(hn::Add(pHi, vones16), hn::ShiftRight<8>(pHi)));
        // Preserve original alpha in byte 3 of each pixel (RGB premultiplied, A unchanged)
        const auto rgb32 = hn::BitCast(d32, hn::OrderedDemote2To(d8, rgbLo, rgbHi));
        const auto out32 = hn::Or(hn::AndNot(vAlphaMask, rgb32), hn::And(vs32, vAlphaMask));
        keel::unused(v255_16);
        hn::StoreU(out32, d32, dst + i);
    }
#endif
    for (; i < count; ++i) {
        const keel::u32 s = src[i];
        if ((s & 0xFF000000u) != 0xFF000000u) {
            allOpaque = false;
            dst[i] = ScalarPremultiplyAbgr(s);
        } else {
            dst[i] = s;
        }
    }
    return allOpaque;
}

void ScaleAndBlitSpanPremulImpl(
    keel::u32* dst,
    const keel::u32* srcPremul,
    keel::u32 count,
    keel::u8 opacity,
    bool srcAllOpaque
) {
    if (!dst || !srcPremul || count == 0u || opacity == 0u) return;
    if (opacity == 255u) {
        if (srcAllOpaque) {
            keel::mem_copy(dst, srcPremul, keel::as<keel::usize>(count) * sizeof(keel::u32));
        } else {
            BlitSpanPremulImpl(dst, srcPremul, count);
        }
        return;
    }

    keel::usize i = 0u;
    const keel::usize n = keel::as<keel::usize>(count);
    const keel::u32 op = keel::as<keel::u32>(opacity);
#if HWY_TARGET != HWY_SCALAR
    const hn::ScalableTag<keel::u32> d32;
    const hn::Repartition<keel::u8, decltype(d32)> d8;
    const hn::Rebind<keel::u16, hn::Half<decltype(d8)>> d16;
    const keel::usize lanes32 = hn::Lanes(d32);
    const auto vop16 = hn::Set(d16, keel::as<keel::u16>(op));
    const auto vones16 = hn::Set(d16, keel::u16{1u});
    const auto v255_16 = hn::Set(d16, keel::u16{255u});
    const auto vrep = hn::Set(d32, 0x01010101u);

    for (; i + lanes32 <= n; i += lanes32) {
        const auto vs8 = hn::BitCast(d8, hn::LoadU(d32, srcPremul + i));
        const auto spLo = hn::Mul(hn::PromoteLowerTo(d16, vs8), vop16);
        const auto spHi = hn::Mul(hn::PromoteUpperTo(d16, vs8), vop16);
        const auto sLo = hn::ShiftRight<8>(hn::Add(hn::Add(spLo, vones16), hn::ShiftRight<8>(spLo)));
        const auto sHi = hn::ShiftRight<8>(hn::Add(hn::Add(spHi, vones16), hn::ShiftRight<8>(spHi)));
        const auto sScaled32 = hn::BitCast(d32, hn::OrderedDemote2To(d8, sLo, sHi));

        const auto sa32 = hn::ShiftRight<24>(sScaled32);
        const auto invA8 = hn::BitCast(d8, hn::Mul(hn::Sub(hn::Set(d32, 255u), sa32), vrep));
        const auto vd8 = hn::BitCast(d8, hn::LoadU(d32, dst + i));

        const auto dpLo = hn::Mul(hn::PromoteLowerTo(d16, vd8), hn::PromoteLowerTo(d16, invA8));
        const auto dpHi = hn::Mul(hn::PromoteUpperTo(d16, vd8), hn::PromoteUpperTo(d16, invA8));
        const auto dLo = hn::ShiftRight<8>(hn::Add(hn::Add(dpLo, vones16), hn::ShiftRight<8>(dpLo)));
        const auto dHi = hn::ShiftRight<8>(hn::Add(hn::Add(dpHi, vones16), hn::ShiftRight<8>(dpHi)));

        const auto oLo = hn::Min(v255_16, hn::Add(sLo, dLo));
        const auto oHi = hn::Min(v255_16, hn::Add(sHi, dHi));
        hn::StoreU(hn::BitCast(d32, hn::OrderedDemote2To(d8, oLo, oHi)), d32, dst + i);
    }
#endif
    for (; i < n; ++i) {
        dst[i] = ScalarBlendSrcOver(dst[i], ScalarScalePremul(srcPremul[i], op));
    }
}

void BlitBilinearPremulRowImpl(
    keel::u32* dstRow,
    keel::i32 x0,
    keel::i32 x1,
    const keel::u32* row0,
    const keel::u32* row1,
    keel::u32 srcW,
    keel::f32 destX,
    keel::f32 invDestW,
    keel::u32 wy1_256,
    keel::u8 opacity,
    bool srcAllOpaque
) {
    if (!dstRow || !row0 || !row1 || srcW == 0u || x0 >= x1 || opacity == 0u) return;
    const keel::u32 wy1 = (wy1_256 > 256u) ? 256u : wy1_256;
    const keel::u32 wy0 = 256u - wy1;
    const keel::f32 maxSrcXF = keel::as<keel::f32>(srcW - 1u);
    const keel::f32 srcWF = keel::as<keel::f32>(srcW);
    const keel::f32 stepFx = invDestW * srcWF;
    const keel::f32 baseFx = ((keel::as<keel::f32>(x0) + 0.5f - destX) * invDestW) * srcWF - 0.5f;
    const keel::u32 op = keel::as<keel::u32>(opacity);
    const bool directOpaqueStore = srcAllOpaque && (opacity == 255u);
    keel::i32 x = x0;
#if HWY_TARGET != HWY_SCALAR
    const hn::ScalableTag<keel::f32> df;
    const hn::Rebind<keel::i32, decltype(df)> di32;
    const hn::Rebind<keel::u32, decltype(df)> du32;
    const keel::i32 lanes = keel::as<keel::i32>(hn::Lanes(df));
    const auto vzeroF = hn::Zero(df);
    const auto vmaxSrcXF = hn::Set(df, maxSrcXF);
    const auto v256F = hn::Set(df, 256.0f);
    const auto v256U = hn::Set(du32, 256u);
    const auto vwy0 = hn::Set(du32, wy0);
    const auto vwy1 = hn::Set(du32, wy1);
    const auto vMaxIdx = hn::Set(di32, keel::as<keel::i32>(srcW - 1u));
    const auto vOneI = hn::Set(di32, 1);
    const auto vRbMask = hn::Set(du32, 0x00FF00FFu);
    const auto vAgMask = hn::Set(du32, 0xFF00FF00u);
    const auto vHalf = hn::Set(du32, 0x00800080u);
    const auto vAlphaMask = hn::Set(du32, 0xFF000000u);
    const auto viota = hn::ConvertTo(df, hn::Iota(di32, 0));

    for (; x + lanes <= x1; x += lanes) {
        const auto vstep = hn::Mul(hn::Add(viota, hn::Set(df, keel::as<keel::f32>(x - x0))), hn::Set(df, stepFx));
        const auto vfx = hn::Clamp(hn::Add(hn::Set(df, baseFx), vstep), vzeroF, vmaxSrcXF);
        const auto vix0F = hn::Floor(vfx);
        const auto vix0 = hn::ConvertTo(di32, vix0F);
        const auto vix1 = hn::Min(hn::Add(vix0, vOneI), vMaxIdx);
        const auto vtx = hn::Sub(vfx, vix0F);
        const auto vwx1 = hn::BitCast(du32, hn::NearestInt(hn::Clamp(hn::Mul(vtx, v256F), vzeroF, v256F)));
        const auto vwx0 = hn::Sub(v256U, vwx1);

        const auto p00 = hn::GatherIndex(du32, row0, vix0);
        const auto p10 = hn::GatherIndex(du32, row0, vix1);
        const auto p01 = hn::GatherIndex(du32, row1, vix0);
        const auto p11 = hn::GatherIndex(du32, row1, vix1);

        // Vertical pass (overflow-free 2x16-bit lanes: max = 255*256 + 128 = 65408 <= 65535)
        const auto rb0 = hn::And(
            hn::ShiftRight<8>(hn::Add(hn::Add(hn::Mul(hn::And(p00, vRbMask), vwy0),
                                              hn::Mul(hn::And(p01, vRbMask), vwy1)), vHalf)),
            vRbMask
        );
        const auto ag0 = hn::And(
            hn::Add(hn::Add(hn::Mul(hn::And(hn::ShiftRight<8>(p00), vRbMask), vwy0),
                            hn::Mul(hn::And(hn::ShiftRight<8>(p01), vRbMask), vwy1)), vHalf),
            vAgMask
        );
        const auto t0 = hn::Or(rb0, ag0);

        const auto rb1 = hn::And(
            hn::ShiftRight<8>(hn::Add(hn::Add(hn::Mul(hn::And(p10, vRbMask), vwy0),
                                              hn::Mul(hn::And(p11, vRbMask), vwy1)), vHalf)),
            vRbMask
        );
        const auto ag1 = hn::And(
            hn::Add(hn::Add(hn::Mul(hn::And(hn::ShiftRight<8>(p10), vRbMask), vwy0),
                            hn::Mul(hn::And(hn::ShiftRight<8>(p11), vRbMask), vwy1)), vHalf),
            vAgMask
        );
        const auto t1 = hn::Or(rb1, ag1);

        // Horizontal pass
        const auto rb = hn::And(
            hn::ShiftRight<8>(hn::Add(hn::Add(hn::Mul(hn::And(t0, vRbMask), vwx0),
                                              hn::Mul(hn::And(t1, vRbMask), vwx1)), vHalf)),
            vRbMask
        );
        const auto ag = hn::And(
            hn::Add(hn::Add(hn::Mul(hn::And(hn::ShiftRight<8>(t0), vRbMask), vwx0),
                            hn::Mul(hn::And(hn::ShiftRight<8>(t1), vRbMask), vwx1)), vHalf),
            vAgMask
        );
        const auto blended = hn::Or(rb, ag);

        if (directOpaqueStore) {
            hn::StoreU(hn::Or(blended, vAlphaMask), du32, dstRow + x);
        } else {
            keel::u32 tmp[HWY_MAX_LANES_D(decltype(du32))];
            hn::StoreU(blended, du32, tmp);
            for (keel::i32 k = 0; k < lanes; ++k) {
                keel::u32 s = tmp[k];
                if (op < 255u) s = ScalarScalePremul(s, op);
                dstRow[x + k] = ScalarBlendSrcOver(dstRow[x + k], s);
            }
        }
    }
#endif
    for (; x < x1; ++x) {
        const keel::f32 fx = keel::clamp(baseFx + keel::as<keel::f32>(x - x0) * stepFx, 0.0f, maxSrcXF);
        const keel::u32 ix0 = keel::as<keel::u32>(keel::floor_i32(fx));
        const keel::u32 ix1 = keel::min(ix0 + 1u, srcW - 1u);
        const keel::u32 wx1 = keel::as<keel::u32>(keel::clamp(keel::round_i32((fx - keel::as<keel::f32>(ix0)) * 256.0f), 0, 256));
        const keel::u32 wx0 = 256u - wx1;
        const keel::u32 t0 = ScalarBilerpPacked(row0[ix0], row1[ix0], wy0, wy1);
        const keel::u32 t1 = ScalarBilerpPacked(row0[ix1], row1[ix1], wy0, wy1);
        keel::u32 s = ScalarBilerpPacked(t0, t1, wx0, wx1);
        if (directOpaqueStore) {
            dstRow[x] = s | 0xFF000000u;
        } else {
            if (op < 255u) s = ScalarScalePremul(s, op);
            dstRow[x] = ScalarBlendSrcOver(dstRow[x], s);
        }
    }
}

void ShadeLinearGradientCoreRowImpl(
    keel::u32* row,
    keel::i32 x0,
    keel::i32 x1,
    keel::i32 lutPos,
    keel::i32 lutStep,
    keel::i32 maxLutFixed,
    const keel::u32* fillLut,
    bool allOpaque
) {
    if (!row || !fillLut || x0 >= x1) return;
    keel::i32 x = x0;
#if HWY_TARGET != HWY_SCALAR
    const hn::ScalableTag<keel::i32> di32;
    const hn::Rebind<keel::u32, decltype(di32)> du32;
    const keel::i32 lanes = keel::as<keel::i32>(hn::Lanes(di32));
    const auto vzero = hn::Zero(di32);
    const auto vmax = hn::Set(di32, maxLutFixed);
    const auto vstep = hn::Set(di32, lutStep);
    const auto viota = hn::Iota(di32, 0);
    const auto vbaseStep = hn::Mul(viota, vstep);

    if (allOpaque) {
        for (; x + lanes <= x1; x += lanes) {
            const auto vpos = hn::Add(hn::Set(di32, lutPos), vbaseStep);
            const auto vidx = hn::ShiftRight<16>(hn::Clamp(vpos, vzero, vmax));
            hn::StoreU(hn::GatherIndex(du32, fillLut, vidx), du32, row + x);
            lutPos += lutStep * lanes;
        }
    } else {
        const hn::Repartition<keel::u8, decltype(du32)> d8;
        const hn::Rebind<keel::u16, hn::Half<decltype(d8)>> d16;
        const auto vones16 = hn::Set(d16, keel::u16{1u});
        const auto v255_16 = hn::Set(d16, keel::u16{255u});
        const auto vrep = hn::Set(du32, keel::u32{0x01010101u});
        const auto v255_32 = hn::Set(du32, keel::u32{255u});
        const auto vAlphaMask = hn::Set(du32, keel::u32{0xFF000000u});
        for (; x + lanes <= x1; x += lanes) {
            const auto vpos = hn::Add(hn::Set(di32, lutPos), vbaseStep);
            const auto vidx = hn::ShiftRight<16>(hn::Clamp(vpos, vzero, vmax));
            const auto vs32 = hn::GatherIndex(du32, fillLut, vidx);
            if (hn::AllTrue(du32, hn::Eq(hn::And(vs32, vAlphaMask), vAlphaMask))) {
                hn::StoreU(vs32, du32, row + x);
            } else {
                const auto sa32 = hn::ShiftRight<24>(vs32);
                const auto invA8 = hn::BitCast(d8, hn::Mul(hn::Sub(v255_32, sa32), vrep));
                const auto vd8 = hn::BitCast(d8, hn::LoadU(du32, row + x));
                const auto vs8 = hn::BitCast(d8, vs32);
                const auto pLo = hn::Mul(hn::PromoteLowerTo(d16, vd8), hn::PromoteLowerTo(d16, invA8));
                const auto pHi = hn::Mul(hn::PromoteUpperTo(d16, vd8), hn::PromoteUpperTo(d16, invA8));
                const auto dLo = hn::ShiftRight<8>(hn::Add(hn::Add(pLo, vones16), hn::ShiftRight<8>(pLo)));
                const auto dHi = hn::ShiftRight<8>(hn::Add(hn::Add(pHi, vones16), hn::ShiftRight<8>(pHi)));
                const auto oLo = hn::Min(v255_16, hn::Add(hn::PromoteLowerTo(d16, vs8), dLo));
                const auto oHi = hn::Min(v255_16, hn::Add(hn::PromoteUpperTo(d16, vs8), dHi));
                hn::StoreU(hn::BitCast(du32, hn::OrderedDemote2To(d8, oLo, oHi)), du32, row + x);
            }
            lutPos += lutStep * lanes;
        }
    }
#endif
    for (; x < x1; ++x) {
        const keel::i32 idx = keel::clamp(lutPos, 0, maxLutFixed) >> 16;
        const keel::u32 c = fillLut[keel::as<keel::usize>(idx)];
        row[x] = allOpaque ? c : ScalarBlendSrcOver(row[x], c);
        lutPos += lutStep;
    }
}

void ShadeRadialGradientCoreRowImpl(
    keel::u32* row,
    keel::i32 x0,
    keel::i32 x1,
    keel::f32 startNx,
    keel::f32 invRx,
    keel::f32 nySq,
    keel::f32 lutScaleF,
    keel::i32 maxLutIdx,
    const keel::u32* fillLut,
    bool allOpaque
) {
    if (!row || !fillLut || x0 >= x1) return;
    keel::i32 x = x0;
    keel::f32 nx = startNx;
#if HWY_TARGET != HWY_SCALAR
    const hn::ScalableTag<keel::f32> df;
    const hn::Rebind<keel::i32, decltype(df)> di32;
    const hn::Rebind<keel::u32, decltype(df)> du32;
    const keel::i32 lanes = keel::as<keel::i32>(hn::Lanes(df));
    const auto vinvRx = hn::Set(df, invRx);
    const auto vnySq = hn::Set(df, nySq);
    const auto vlutScale = hn::Set(df, lutScaleF);
    const auto vzeroI = hn::Zero(di32);
    const auto vmaxIdx = hn::Set(di32, maxLutIdx);
    const auto viota = hn::ConvertTo(df, hn::Iota(di32, 0));
    const auto vstepOffset = hn::Mul(viota, vinvRx);
    const auto vlaneStep = invRx * keel::as<keel::f32>(lanes);

    if (allOpaque) {
        for (; x + lanes <= x1; x += lanes) {
            const auto vnx = hn::Add(hn::Set(df, nx), vstepOffset);
            const auto vt = hn::Sqrt(hn::MulAdd(vnx, vnx, vnySq));
            const auto vidx = hn::Clamp(hn::NearestInt(hn::Mul(vt, vlutScale)), vzeroI, vmaxIdx);
            hn::StoreU(hn::GatherIndex(du32, fillLut, vidx), du32, row + x);
            nx += vlaneStep;
        }
    } else {
        const hn::Repartition<keel::u8, decltype(du32)> d8;
        const hn::Rebind<keel::u16, hn::Half<decltype(d8)>> d16;
        const auto vones16 = hn::Set(d16, keel::u16{1u});
        const auto v255_16 = hn::Set(d16, keel::u16{255u});
        const auto vrep = hn::Set(du32, keel::u32{0x01010101u});
        const auto v255_32 = hn::Set(du32, keel::u32{255u});
        const auto vAlphaMask = hn::Set(du32, keel::u32{0xFF000000u});
        for (; x + lanes <= x1; x += lanes) {
            const auto vnx = hn::Add(hn::Set(df, nx), vstepOffset);
            const auto vt = hn::Sqrt(hn::MulAdd(vnx, vnx, vnySq));
            const auto vidx = hn::Clamp(hn::NearestInt(hn::Mul(vt, vlutScale)), vzeroI, vmaxIdx);
            const auto vs32 = hn::GatherIndex(du32, fillLut, vidx);
            if (hn::AllTrue(du32, hn::Eq(hn::And(vs32, vAlphaMask), vAlphaMask))) {
                hn::StoreU(vs32, du32, row + x);
            } else {
                const auto sa32 = hn::ShiftRight<24>(vs32);
                const auto invA8 = hn::BitCast(d8, hn::Mul(hn::Sub(v255_32, sa32), vrep));
                const auto vd8 = hn::BitCast(d8, hn::LoadU(du32, row + x));
                const auto vs8 = hn::BitCast(d8, vs32);
                const auto pLo = hn::Mul(hn::PromoteLowerTo(d16, vd8), hn::PromoteLowerTo(d16, invA8));
                const auto pHi = hn::Mul(hn::PromoteUpperTo(d16, vd8), hn::PromoteUpperTo(d16, invA8));
                const auto dLo = hn::ShiftRight<8>(hn::Add(hn::Add(pLo, vones16), hn::ShiftRight<8>(pLo)));
                const auto dHi = hn::ShiftRight<8>(hn::Add(hn::Add(pHi, vones16), hn::ShiftRight<8>(pHi)));
                const auto oLo = hn::Min(v255_16, hn::Add(hn::PromoteLowerTo(d16, vs8), dLo));
                const auto oHi = hn::Min(v255_16, hn::Add(hn::PromoteUpperTo(d16, vs8), dHi));
                hn::StoreU(hn::BitCast(du32, hn::OrderedDemote2To(d8, oLo, oHi)), du32, row + x);
            }
            nx += vlaneStep;
        }
    }
#endif
    for (; x < x1; ++x) {
        const keel::f32 t = keel::sqrt(nx * nx + nySq);
        const keel::i32 idx = keel::clamp(keel::round_i32(t * lutScaleF), 0, maxLutIdx);
        const keel::u32 c = fillLut[keel::as<keel::usize>(idx)];
        row[x] = allOpaque ? c : ScalarBlendSrcOver(row[x], c);
        nx += invRx;
    }
}

void RasterizeTriangle2DRowImpl(
    keel::u32* row,
    keel::i32 x0,
    keel::i32 x1,
    keel::f32 py,
    keel::f32 p0x, keel::f32 p0y,
    keel::f32 p1x, keel::f32 p1y,
    keel::f32 p2x, keel::f32 p2y,
    keel::f32 invArea,
    keel::f32 invE0, keel::f32 invE1, keel::f32 invE2,
    bool solidColor,
    keel::u32 solidPremul,
    keel::f32 c0r, keel::f32 c0g, keel::f32 c0b, keel::f32 c0a,
    keel::f32 c1r, keel::f32 c1g, keel::f32 c1b, keel::f32 c1a,
    keel::f32 c2r, keel::f32 c2g, keel::f32 c2b, keel::f32 c2a
) {
    if (!row || x0 >= x1) return;
    // Edge function matches sw_path.cpp: EdgeFn(a, b, p) = (px - ax)*(by - ay) - (py - ay)*(bx - ax)
    const keel::f32 d0dx = (p2y - p1y);
    const keel::f32 d1dx = (p0y - p2y);
    const keel::f32 d2dx = (p1y - p0y);
    const keel::f32 startPx = keel::as<keel::f32>(x0) + 0.5f;
    keel::f32 w0 = (startPx - p1x) * (p2y - p1y) - (py - p1y) * (p2x - p1x);
    keel::f32 w1 = (startPx - p2x) * (p0y - p2y) - (py - p2y) * (p0x - p2x);
    keel::f32 w2 = (startPx - p0x) * (p1y - p0y) - (py - p0y) * (p1x - p0x);

    keel::i32 x = x0;
#if HWY_TARGET != HWY_SCALAR
    const hn::ScalableTag<keel::f32> df;
    const hn::Rebind<keel::u32, decltype(df)> du32;
    const hn::Rebind<keel::i32, decltype(df)> di32;
    const keel::i32 lanes = keel::as<keel::i32>(hn::Lanes(df));
    const auto vzeroF = hn::Zero(df);
    const auto voneF = hn::Set(df, 1.0f);
    const auto vhalfF = hn::Set(df, 0.5f);
    const auto vnegHalfF = hn::Set(df, -0.5f);
    const auto v255F = hn::Set(df, 255.0f);
    const auto vinvArea = hn::Set(df, invArea);
    const auto vinvE0 = hn::Set(df, invE0);
    const auto vinvE1 = hn::Set(df, invE1);
    const auto vinvE2 = hn::Set(df, invE2);
    const auto viota = hn::ConvertTo(df, hn::Iota(di32, 0));
    const auto vw0Off = hn::Mul(viota, hn::Set(df, d0dx));
    const auto vw1Off = hn::Mul(viota, hn::Set(df, d1dx));
    const auto vw2Off = hn::Mul(viota, hn::Set(df, d2dx));
    const auto w0StepL = d0dx * keel::as<keel::f32>(lanes);
    const auto w1StepL = d1dx * keel::as<keel::f32>(lanes);
    const auto w2StepL = d2dx * keel::as<keel::f32>(lanes);
    const bool solidOpaque = solidColor && ((solidPremul >> 24u) == 255u);
    const auto vSolid = hn::Set(du32, solidPremul);
    const auto v255U = hn::Set(du32, keel::u32{255u});
    const auto vzeroU = hn::Zero(du32);
    const auto vinv255 = hn::Set(df, 1.0f / 255.0f);
    const auto veps = hn::Set(df, 1e-5f);
    const auto vc0r = hn::Set(df, c0r); const auto vc0g = hn::Set(df, c0g); const auto vc0b = hn::Set(df, c0b); const auto vc0a = hn::Set(df, c0a);
    const auto vc1r = hn::Set(df, c1r); const auto vc1g = hn::Set(df, c1g); const auto vc1b = hn::Set(df, c1b); const auto vc1a = hn::Set(df, c1a);
    const auto vc2r = hn::Set(df, c2r); const auto vc2g = hn::Set(df, c2g); const auto vc2b = hn::Set(df, c2b); const auto vc2a = hn::Set(df, c2a);

    for (; x + lanes <= x1; x += lanes) {
        const auto vw0 = hn::Add(hn::Set(df, w0), vw0Off);
        const auto vw1 = hn::Add(hn::Set(df, w1), vw1Off);
        const auto vw2 = hn::Add(hn::Set(df, w2), vw2Off);
        const auto minD = hn::Min(hn::Mul(vw0, vinvE0), hn::Min(hn::Mul(vw1, vinvE1), hn::Mul(vw2, vinvE2)));
        const auto active = hn::Gt(minD, vnegHalfF);
        if (hn::AllFalse(df, active)) {
            w0 += w0StepL;
            w1 += w1StepL;
            w2 += w2StepL;
            continue;
        }
        const auto covF = hn::Clamp(hn::Add(minD, vhalfF), vzeroF, voneF);
        const auto vcov = hn::BitCast(du32, hn::NearestInt(hn::Mul(covF, v255F)));
        if (solidOpaque && hn::AllTrue(du32, hn::Eq(vcov, v255U))) {
            hn::StoreU(vSolid, du32, row + x);
        } else if (solidColor) {
            keel::u32 covTmp[HWY_MAX_LANES_D(decltype(du32))];
            hn::StoreU(vcov, du32, covTmp);
            for (keel::i32 k = 0; k < lanes; ++k) {
                const keel::u32 cov = covTmp[k];
                if (cov == 0u) continue;
                const keel::u32 src = (cov == 255u) ? solidPremul : ScalarScalePremul(solidPremul, cov);
                row[x + k] = ((src >> 24u) == 255u) ? src : ScalarBlendSrcOver(row[x + k], src);
            }
        } else {
            const auto b0 = hn::Clamp(hn::Mul(vw0, vinvArea), vzeroF, voneF);
            const auto b1 = hn::Clamp(hn::Mul(vw1, vinvArea), vzeroF, voneF);
            const auto b2 = hn::Clamp(hn::Mul(vw2, vinvArea), vzeroF, voneF);
            const auto invSum = hn::Div(voneF, hn::Max(veps, hn::Add(hn::Add(b0, b1), b2)));
            const auto n0 = hn::Mul(b0, invSum);
            const auto n1 = hn::Mul(b1, invSum);
            const auto n2 = hn::Mul(b2, invSum);
            const auto rU = hn::BitCast(du32, hn::NearestInt(hn::Clamp(hn::MulAdd(n2, vc2r, hn::MulAdd(n1, vc1r, hn::Mul(n0, vc0r))), vzeroF, v255F)));
            const auto gU = hn::BitCast(du32, hn::NearestInt(hn::Clamp(hn::MulAdd(n2, vc2g, hn::MulAdd(n1, vc1g, hn::Mul(n0, vc0g))), vzeroF, v255F)));
            const auto bU = hn::BitCast(du32, hn::NearestInt(hn::Clamp(hn::MulAdd(n2, vc2b, hn::MulAdd(n1, vc1b, hn::Mul(n0, vc0b))), vzeroF, v255F)));
            const auto aU = hn::BitCast(du32, hn::NearestInt(hn::Clamp(hn::MulAdd(n2, vc2a, hn::MulAdd(n1, vc1a, hn::Mul(n0, vc0a))), vzeroF, v255F)));
            keel::u32 covTmp[HWY_MAX_LANES_D(decltype(du32))];
            keel::u32 rTmp[HWY_MAX_LANES_D(decltype(du32))];
            keel::u32 gTmp[HWY_MAX_LANES_D(decltype(du32))];
            keel::u32 bTmp[HWY_MAX_LANES_D(decltype(du32))];
            keel::u32 aTmp[HWY_MAX_LANES_D(decltype(du32))];
            hn::StoreU(vcov, du32, covTmp);
            hn::StoreU(rU, du32, rTmp);
            hn::StoreU(gU, du32, gTmp);
            hn::StoreU(bU, du32, bTmp);
            hn::StoreU(aU, du32, aTmp);
            keel::unused(vzeroU, vinv255);
            for (keel::i32 k = 0; k < lanes; ++k) {
                const keel::u32 cov = covTmp[k];
                const keel::u32 a = aTmp[k];
                if (cov == 0u || a == 0u) continue;
                const keel::u32 pr = (rTmp[k] * a + 127u) / 255u;
                const keel::u32 pg = (gTmp[k] * a + 127u) / 255u;
                const keel::u32 pb = (bTmp[k] * a + 127u) / 255u;
                const keel::u32 packed = (a << 24u) | (pb << 16u) | (pg << 8u) | pr;
                const keel::u32 src = (cov == 255u) ? packed : ScalarScalePremul(packed, cov);
                row[x + k] = ((src >> 24u) == 255u) ? src : ScalarBlendSrcOver(row[x + k], src);
            }
        }
        w0 += w0StepL;
        w1 += w1StepL;
        w2 += w2StepL;
    }
#endif
    for (; x < x1; ++x) {
        const keel::f32 minD = keel::min(w0 * invE0, keel::min(w1 * invE1, w2 * invE2));
        if (minD > -0.5f) {
            const keel::u32 cov = keel::as<keel::u32>(keel::round_i32(keel::clamp(minD + 0.5f, 0.0f, 1.0f) * 255.0f));
            if (cov > 0u) {
                if (solidColor) {
                    const keel::u32 src = (cov == 255u) ? solidPremul : ScalarScalePremul(solidPremul, cov);
                    row[x] = ((src >> 24u) == 255u) ? src : ScalarBlendSrcOver(row[x], src);
                } else {
                    const keel::f32 b0 = keel::clamp(w0 * invArea, 0.0f, 1.0f);
                    const keel::f32 b1 = keel::clamp(w1 * invArea, 0.0f, 1.0f);
                    const keel::f32 b2 = keel::clamp(w2 * invArea, 0.0f, 1.0f);
                    const keel::f32 invSum = 1.0f / keel::max(1e-5f, b0 + b1 + b2);
                    const keel::f32 n0 = b0 * invSum;
                    const keel::f32 n1 = b1 * invSum;
                    const keel::f32 n2 = b2 * invSum;
                    const keel::u32 r = keel::as<keel::u32>(keel::clamp(keel::round_i32(n0 * c0r + n1 * c1r + n2 * c2r), 0, 255));
                    const keel::u32 g = keel::as<keel::u32>(keel::clamp(keel::round_i32(n0 * c0g + n1 * c1g + n2 * c2g), 0, 255));
                    const keel::u32 b = keel::as<keel::u32>(keel::clamp(keel::round_i32(n0 * c0b + n1 * c1b + n2 * c2b), 0, 255));
                    const keel::u32 a = keel::as<keel::u32>(keel::clamp(keel::round_i32(n0 * c0a + n1 * c1a + n2 * c2a), 0, 255));
                    if (a > 0u) {
                        const keel::u32 pr = (r * a + 127u) / 255u;
                        const keel::u32 pg = (g * a + 127u) / 255u;
                        const keel::u32 pb = (b * a + 127u) / 255u;
                        const keel::u32 packed = (a << 24u) | (pb << 16u) | (pg << 8u) | pr;
                        const keel::u32 src = (cov == 255u) ? packed : ScalarScalePremul(packed, cov);
                        row[x] = ((src >> 24u) == 255u) ? src : ScalarBlendSrcOver(row[x], src);
                    }
                }
            }
        }
        w0 += d0dx;
        w1 += d1dx;
        w2 += d2dx;
    }
}

} // namespace guikit::sw::detail::HWY_NAMESPACE
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace guikit::sw::detail {
namespace {
HWY_EXPORT(StoreSpanRawImpl);
HWY_EXPORT(FillSpanPremulImpl);
HWY_EXPORT(BlitSpanPremulImpl);
HWY_EXPORT(ShadeRoundRectRowImpl);
HWY_EXPORT(CommitScanlineCoverageNonZeroImpl);
HWY_EXPORT(CommitScanlineCoverageEvenOddImpl);
HWY_EXPORT(BlitDataFieldRowImpl);
HWY_EXPORT(PremultiplyRowAbgrImpl);
HWY_EXPORT(ScaleAndBlitSpanPremulImpl);
HWY_EXPORT(BlitBilinearPremulRowImpl);
HWY_EXPORT(ShadeLinearGradientCoreRowImpl);
HWY_EXPORT(ShadeRadialGradientCoreRowImpl);
HWY_EXPORT(RasterizeTriangle2DRowImpl);
} // namespace

void WarmupSimdDispatchHwy() noexcept {
    if (!hwy::GetChosenTarget().IsInitialized()) {
        keel::discard(hwy::SupportedTargets());
    }
}

void StoreSpanRawHwy(keel::u32* dst, keel::u32 count, keel::u32 rawPixel) noexcept {
    HWY_DYNAMIC_DISPATCH(StoreSpanRawImpl)(dst, count, rawPixel);
}

void FillSpanPremulHwy(keel::u32* dst, keel::u32 count, keel::u32 srcPremul) noexcept {
    HWY_DYNAMIC_DISPATCH(FillSpanPremulImpl)(dst, count, srcPremul);
}

void BlitSpanPremulHwy(keel::u32* dst, const keel::u32* src, keel::u32 count) noexcept {
    HWY_DYNAMIC_DISPATCH(BlitSpanPremulImpl)(dst, src, count);
}

void ShadeRoundRectRowHwy(
    keel::u32* row,
    keel::i32 x0,
    keel::i32 x1,
    keel::f32 py,
    keel::f32 cx,
    keel::f32 hx,
    keel::f32 hy,
    keel::f32 r,
    keel::u32 fillPremul
) noexcept {
    HWY_DYNAMIC_DISPATCH(ShadeRoundRectRowImpl)(row, x0, x1, py, cx, hx, hy, r, fillPremul);
}

void CommitScanlineCoverageNonZeroHwy(
    keel::u32* row,
    keel::i32 bx0,
    const keel::f32* scanCover,
    const keel::f32* scanArea,
    keel::usize spanW,
    keel::u32 srcPremul
) noexcept {
    HWY_DYNAMIC_DISPATCH(CommitScanlineCoverageNonZeroImpl)(row, bx0, scanCover, scanArea, spanW, srcPremul);
}

void CommitScanlineCoverageEvenOddHwy(
    keel::u32* row,
    keel::i32 bx0,
    const keel::f32* scanCover,
    const keel::f32* scanArea,
    keel::usize spanW,
    keel::u32 srcPremul
) noexcept {
    HWY_DYNAMIC_DISPATCH(CommitScanlineCoverageEvenOddImpl)(row, bx0, scanCover, scanArea, spanW, srcPremul);
}

void BlitDataFieldRowHwy(
    keel::u32* dstRow,
    keel::i32 x0,
    keel::i32 x1,
    const keel::f32* srcRow,
    keel::u32 texW,
    keel::f32 plotX,
    keel::f32 invPlotW,
    keel::f32 xMinNorm,
    keel::f32 xSpanNorm,
    keel::f32 valMin,
    keel::f32 invSpan,
    const keel::u32* lut256,
    keel::u32 bgPremul
) noexcept {
    HWY_DYNAMIC_DISPATCH(BlitDataFieldRowImpl)(
        dstRow, x0, x1, srcRow, texW, plotX, invPlotW, xMinNorm, xSpanNorm, valMin, invSpan, lut256, bgPremul
    );
}

bool PremultiplyRowAbgrHwy(const keel::u32* src, keel::u32* dst, keel::usize count) noexcept {
    return HWY_DYNAMIC_DISPATCH(PremultiplyRowAbgrImpl)(src, dst, count);
}

void ScaleAndBlitSpanPremulHwy(
    keel::u32* dst,
    const keel::u32* srcPremul,
    keel::u32 count,
    keel::u8 opacity,
    bool srcAllOpaque
) noexcept {
    HWY_DYNAMIC_DISPATCH(ScaleAndBlitSpanPremulImpl)(dst, srcPremul, count, opacity, srcAllOpaque);
}

void BlitBilinearPremulRowHwy(
    keel::u32* dstRow,
    keel::i32 x0,
    keel::i32 x1,
    const keel::u32* row0,
    const keel::u32* row1,
    keel::u32 srcW,
    keel::f32 destX,
    keel::f32 invDestW,
    keel::u32 wy1_256,
    keel::u8 opacity,
    bool srcAllOpaque
) noexcept {
    HWY_DYNAMIC_DISPATCH(BlitBilinearPremulRowImpl)(
        dstRow, x0, x1, row0, row1, srcW, destX, invDestW, wy1_256, opacity, srcAllOpaque
    );
}

void ShadeLinearGradientCoreRowHwy(
    keel::u32* row,
    keel::i32 x0,
    keel::i32 x1,
    keel::i32 lutPos,
    keel::i32 lutStep,
    keel::i32 maxLutFixed,
    const keel::u32* fillLut,
    bool allOpaque
) noexcept {
    HWY_DYNAMIC_DISPATCH(ShadeLinearGradientCoreRowImpl)(
        row, x0, x1, lutPos, lutStep, maxLutFixed, fillLut, allOpaque
    );
}

void ShadeRadialGradientCoreRowHwy(
    keel::u32* row,
    keel::i32 x0,
    keel::i32 x1,
    keel::f32 startNx,
    keel::f32 invRx,
    keel::f32 nySq,
    keel::f32 lutScaleF,
    keel::i32 maxLutIdx,
    const keel::u32* fillLut,
    bool allOpaque
) noexcept {
    HWY_DYNAMIC_DISPATCH(ShadeRadialGradientCoreRowImpl)(
        row, x0, x1, startNx, invRx, nySq, lutScaleF, maxLutIdx, fillLut, allOpaque
    );
}

void RasterizeTriangle2DRowHwy(
    keel::u32* row,
    keel::i32 x0,
    keel::i32 x1,
    keel::f32 py,
    keel::f32 p0x, keel::f32 p0y,
    keel::f32 p1x, keel::f32 p1y,
    keel::f32 p2x, keel::f32 p2y,
    keel::f32 invArea,
    keel::f32 invE0, keel::f32 invE1, keel::f32 invE2,
    bool solidColor,
    keel::u32 solidPremul,
    keel::f32 c0r, keel::f32 c0g, keel::f32 c0b, keel::f32 c0a,
    keel::f32 c1r, keel::f32 c1g, keel::f32 c1b, keel::f32 c1a,
    keel::f32 c2r, keel::f32 c2g, keel::f32 c2b, keel::f32 c2a
) noexcept {
    HWY_DYNAMIC_DISPATCH(RasterizeTriangle2DRowImpl)(
        row, x0, x1, py, p0x, p0y, p1x, p1y, p2x, p2y,
        invArea, invE0, invE1, invE2, solidColor, solidPremul,
        c0r, c0g, c0b, c0a, c1r, c1g, c1b, c1a, c2r, c2g, c2b, c2a
    );
}

} // namespace guikit::sw::detail
#endif // HWY_ONCE

#endif // GUIKIT_SW_WITH_HIGHWAY
