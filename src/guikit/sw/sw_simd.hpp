#pragma once

#include "keel/core.h"

namespace guikit::sw::detail {

#if defined(GUIKIT_SW_WITH_HIGHWAY) && GUIKIT_SW_WITH_HIGHWAY

void WarmupSimdDispatchHwy() noexcept;

void StoreSpanRawHwy(keel::u32* dst, keel::u32 count, keel::u32 rawPixel) noexcept;
void FillSpanPremulHwy(keel::u32* dst, keel::u32 count, keel::u32 srcPremul) noexcept;
void BlitSpanPremulHwy(keel::u32* dst, const keel::u32* src, keel::u32 count) noexcept;
[[nodiscard]] bool PremultiplyRowAbgrHwy(const keel::u32* src, keel::u32* dst, keel::usize count) noexcept;
void ScaleAndBlitSpanPremulHwy(
    keel::u32* dst,
    const keel::u32* srcPremul,
    keel::u32 count,
    keel::u8 opacity,
    bool srcAllOpaque
) noexcept;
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
) noexcept;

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
) noexcept;

void CommitScanlineCoverageNonZeroHwy(
    keel::u32* row,
    keel::i32 bx0,
    const keel::f32* scanCover,
    const keel::f32* scanArea,
    keel::usize spanW,
    keel::u32 srcPremul
) noexcept;

void CommitScanlineCoverageEvenOddHwy(
    keel::u32* row,
    keel::i32 bx0,
    const keel::f32* scanCover,
    const keel::f32* scanArea,
    keel::usize spanW,
    keel::u32 srcPremul
) noexcept;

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
) noexcept;

void ShadeLinearGradientCoreRowHwy(
    keel::u32* row,
    keel::i32 x0,
    keel::i32 x1,
    keel::i32 lutPos,
    keel::i32 lutStep,
    keel::i32 maxLutFixed,
    const keel::u32* fillLut,
    bool allOpaque
) noexcept;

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
) noexcept;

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
) noexcept;

#endif // GUIKIT_SW_WITH_HIGHWAY

} // namespace guikit::sw::detail
