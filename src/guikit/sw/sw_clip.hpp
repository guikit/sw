#pragma once

#include "guikit/core/geometry.hpp"
#include "guikit/sw/sw_blend.hpp"
#include "keel/core.h"
#include "keel/math.h"
#include "keel/small_array.h"

namespace guikit::sw::detail {

struct ScissorRect {
    keel::i32 x0{0};
    keel::i32 y0{0};
    keel::i32 x1{0};
    keel::i32 y1{0};

    [[nodiscard]] constexpr bool Empty() const noexcept {
        return x0 >= x1 || y0 >= y1;
    }

    [[nodiscard]] constexpr ScissorRect Intersect(const ScissorRect& o) const noexcept {
        return ScissorRect{
            keel::max(x0, o.x0),
            keel::max(y0, o.y0),
            keel::min(x1, o.x1),
            keel::min(y1, o.y1)
        };
    }

    [[nodiscard]] Rect ToRect() const noexcept {
        if (Empty()) return Rect(0.0f, 0.0f, 0.0f, 0.0f);
        return Rect(
            keel::as<keel::f32>(x0),
            keel::as<keel::f32>(y0),
            keel::as<keel::f32>(x1 - x0),
            keel::as<keel::f32>(y1 - y0)
        );
    }
};

struct RoundedClipMask {
    keel::f32 cx{0.0f};
    keel::f32 cy{0.0f};
    keel::f32 hx{0.0f};
    keel::f32 hy{0.0f};
    keel::f32 radiusPx{0.0f};

    [[nodiscard]] keel::u32 EvaluateCoverage(keel::f32 pxX, keel::f32 pxY) const noexcept {
        const keel::f32 dx = keel::abs(pxX - cx);
        const keel::f32 dy = keel::abs(pxY - cy);
        // Fast O(1) core reject for pixels strictly inside the unrounded cross
        if ((dx <= hx - radiusPx && dy <= hy) || (dy <= hy - radiusPx && dx <= hx)) {
            if (dx <= hx - 0.5f && dy <= hy - 0.5f) {
                return 255u;
            }
        }
        const keel::f32 d = SdRoundedBox(pxX - cx, pxY - cy, hx, hy, radiusPx);
        return CoverageFromSdf(d);
    }

    /// Shrinks `[ioX0, ioX1)` to a conservative sub-span where mask coverage is strictly 255 on pixel row `y`.
    void ClipFullCoverageSpan(keel::i32 y, keel::i32& ioX0, keel::i32& ioX1) const noexcept {
        if (ioX0 >= ioX1) return;
        const keel::f32 py = keel::as<keel::f32>(y) + 0.5f;
        const keel::f32 dy = keel::abs(py - cy);
        if (dy > hy - 0.505f) {
            ioX1 = ioX0;
            return;
        }
        keel::f32 maxDx = 0.0f;
        if (dy <= hy - radiusPx) {
            maxDx = hx - 0.505f;
        } else {
            const keel::f32 rInner = radiusPx - 0.505f;
            const keel::f32 cyCorner = dy - (hy - radiusPx);
            if (rInner <= 0.0f || cyCorner >= rInner) {
                ioX1 = ioX0;
                return;
            }
            maxDx = (hx - radiusPx) + keel::sqrt(keel::max(0.0f, rInner * rInner - cyCorner * cyCorner));
        }
        if (maxDx <= 0.0f) {
            ioX1 = ioX0;
            return;
        }
        const keel::i32 m0 = keel::ceil_i32(cx - maxDx - 0.5f);
        const keel::i32 m1 = keel::floor_i32(cx + maxDx - 0.5f) + 1;
        ioX0 = keel::max(ioX0, m0);
        ioX1 = keel::min(ioX1, m1);
    }
};

struct ClipState {
    ScissorRect scissor{};
    keel::SmallArray<RoundedClipMask, 4> roundedMasks{};

    [[nodiscard]] ClipState Clone() const {
        ClipState out{};
        out.scissor = scissor;
        for (keel::usize i = 0u; i < roundedMasks.size(); ++i) {
            out.roundedMasks.push_back(roundedMasks[i]);
        }
        return out;
    }

    [[nodiscard]] bool HasRoundedClip() const noexcept {
        return !roundedMasks.empty();
    }

    [[nodiscard]] keel::u32 EvaluateRoundedCoverage(keel::f32 pxX, keel::f32 pxY) const noexcept {
        keel::u32 cov = 255u;
        for (keel::usize i = 0u; i < roundedMasks.size(); ++i) {
            const keel::u32 mc = roundedMasks[i].EvaluateCoverage(pxX, pxY);
            if (mc == 0u) return 0u;
            cov = (cov == 255u) ? mc : Div255(cov * mc);
        }
        return cov;
    }

    /// Returns true if the pixel bounding box `[x0, y0, x1, y1)` lies completely outside any rounded mask corner.
    [[nodiscard]] bool IntersectsRoundedCore(keel::i32 pxX, keel::i32 pxY) const noexcept {
        return EvaluateRoundedCoverage(keel::as<keel::f32>(pxX) + 0.5f, keel::as<keel::f32>(pxY) + 0.5f) > 0u;
    }

    inline void BlendPixel(keel::u32* dst, keel::i32 x, keel::i32 y, keel::u32 srcPremul, keel::u32 cov) const noexcept {
        if (cov == 0u) return;
        if (HasRoundedClip()) {
            const keel::u32 mc = EvaluateRoundedCoverage(
                keel::as<keel::f32>(x) + 0.5f,
                keel::as<keel::f32>(y) + 0.5f
            );
            if (mc == 0u) return;
            cov = (cov == 255u) ? mc : Div255(cov * mc);
        }
        *dst = BlendSrcOverPremulCov(*dst, srcPremul, cov);
    }

    inline void ComputeFullCoverageSpan(
        keel::i32 y,
        keel::i32 x0,
        keel::i32 x1,
        keel::i32& outFullX0,
        keel::i32& outFullX1
    ) const noexcept {
        keel::i32 fx0 = x0;
        keel::i32 fx1 = x1;
        for (keel::usize i = 0u; i < roundedMasks.size() && fx0 < fx1; ++i) {
            roundedMasks[i].ClipFullCoverageSpan(y, fx0, fx1);
        }
        if (fx0 >= fx1) {
            outFullX0 = x0;
            outFullX1 = x0;
        } else {
            outFullX0 = fx0;
            outFullX1 = fx1;
        }
    }

    inline void FillSpan(keel::u32* rowPtr, keel::i32 x0, keel::i32 x1, keel::i32 y, keel::u32 srcPremul) const noexcept {
        if (x0 >= x1) return;
        if (!HasRoundedClip()) {
            FillSpanPremul(rowPtr + x0, keel::as<keel::u32>(x1 - x0), srcPremul);
            return;
        }
        keel::i32 fx0 = x0;
        keel::i32 fx1 = x0;
        ComputeFullCoverageSpan(y, x0, x1, fx0, fx1);
        const keel::f32 py = keel::as<keel::f32>(y) + 0.5f;
        if (fx0 >= fx1) {
            for (keel::i32 x = x0; x < x1; ++x) {
                const keel::u32 mc = EvaluateRoundedCoverage(keel::as<keel::f32>(x) + 0.5f, py);
                if (mc > 0u) {
                    rowPtr[x] = BlendSrcOverPremulCov(rowPtr[x], srcPremul, mc);
                }
            }
            return;
        }
        for (keel::i32 x = x0; x < fx0; ++x) {
            const keel::u32 mc = EvaluateRoundedCoverage(keel::as<keel::f32>(x) + 0.5f, py);
            if (mc > 0u) {
                rowPtr[x] = BlendSrcOverPremulCov(rowPtr[x], srcPremul, mc);
            }
        }
        FillSpanPremul(rowPtr + fx0, keel::as<keel::u32>(fx1 - fx0), srcPremul);
        for (keel::i32 x = fx1; x < x1; ++x) {
            const keel::u32 mc = EvaluateRoundedCoverage(keel::as<keel::f32>(x) + 0.5f, py);
            if (mc > 0u) {
                rowPtr[x] = BlendSrcOverPremulCov(rowPtr[x], srcPremul, mc);
            }
        }
    }

    inline void BlitSpan(
        keel::u32* rowPtr,
        const keel::u32* srcSpan,
        keel::i32 x0,
        keel::i32 x1,
        keel::i32 y
    ) const noexcept {
        if (x0 >= x1) return;
        if (!HasRoundedClip()) {
            BlitSpanPremul(rowPtr + x0, srcSpan, keel::as<keel::u32>(x1 - x0));
            return;
        }
        keel::i32 fx0 = x0;
        keel::i32 fx1 = x0;
        ComputeFullCoverageSpan(y, x0, x1, fx0, fx1);
        const keel::f32 py = keel::as<keel::f32>(y) + 0.5f;
        if (fx0 >= fx1) {
            for (keel::i32 x = x0; x < x1; ++x) {
                const keel::u32 s = srcSpan[x - x0];
                if ((s >> 24u) == 0u) continue;
                const keel::u32 mc = EvaluateRoundedCoverage(keel::as<keel::f32>(x) + 0.5f, py);
                if (mc > 0u) {
                    rowPtr[x] = BlendSrcOverPremulCov(rowPtr[x], s, mc);
                }
            }
            return;
        }
        for (keel::i32 x = x0; x < fx0; ++x) {
            const keel::u32 s = srcSpan[x - x0];
            if ((s >> 24u) == 0u) continue;
            const keel::u32 mc = EvaluateRoundedCoverage(keel::as<keel::f32>(x) + 0.5f, py);
            if (mc > 0u) {
                rowPtr[x] = BlendSrcOverPremulCov(rowPtr[x], s, mc);
            }
        }
        BlitSpanPremul(rowPtr + fx0, srcSpan + (fx0 - x0), keel::as<keel::u32>(fx1 - fx0));
        for (keel::i32 x = fx1; x < x1; ++x) {
            const keel::u32 s = srcSpan[x - x0];
            if ((s >> 24u) == 0u) continue;
            const keel::u32 mc = EvaluateRoundedCoverage(keel::as<keel::f32>(x) + 0.5f, py);
            if (mc > 0u) {
                rowPtr[x] = BlendSrcOverPremulCov(rowPtr[x], s, mc);
            }
        }
    }
};

} // namespace guikit::sw::detail
