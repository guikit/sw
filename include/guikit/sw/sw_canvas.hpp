#pragma once

#include "guikit/backend/i_canvas.hpp"
#include "keel/smart_ptr.h"

namespace guikit::sw {

/// Pure C++20, zero-dependency software 2D vector, text, image, 2D-LUT field,
/// retained-layer, and 3D depth-buffered `ICanvas` renderer.
///
/// Targets `SurfacePixelFormat::ABGR8888_Premul` (`(A<<24)|(B<<16)|(G<<8)|R`),
/// matching `guikit::TextCompositor` and `keel::imagefile::decode_image_rgba8`.
/// Compiles cleanly on both Host platforms and `KEEL_FREESTANDING` bare metal.
class SwCanvas final
    : public ICanvas
    , public ICpuSurfaceCanvas
    , public IGpuPassRenderer
    , public IRetainedLayerCanvas {
public:
    explicit SwCanvas(bool loadDefaultFonts = true);
    ~SwCanvas() override;

    SwCanvas(const SwCanvas&) = delete;
    SwCanvas& operator=(const SwCanvas&) = delete;
    SwCanvas(SwCanvas&&) noexcept;
    SwCanvas& operator=(SwCanvas&&) noexcept;

    // Capability queries
    [[nodiscard]] ICpuSurfaceCanvas* QueryCpuSurface() noexcept override { return this; }
    [[nodiscard]] const ICpuSurfaceCanvas* QueryCpuSurface() const noexcept override { return this; }
    [[nodiscard]] IGpuPassRenderer* QueryGpuPassRenderer() noexcept override { return this; }
    [[nodiscard]] const IGpuPassRenderer* QueryGpuPassRenderer() const noexcept override { return this; }
    [[nodiscard]] IRetainedLayerCanvas* QueryRetainedLayerCanvas() noexcept override { return this; }
    [[nodiscard]] const IRetainedLayerCanvas* QueryRetainedLayerCanvas() const noexcept override { return this; }

    // ICpuSurfaceCanvas
    [[nodiscard]] SurfacePixelFormat GetPixelFormat() const noexcept override {
        return SurfacePixelFormat::ABGR8888_Premul;
    }
    void SetTarget(keel::u32* buffer, keel::u32 width, keel::u32 height, keel::u32 stride) override;
    bool CaptureRegion(Rect rect, keel::Array<keel::u32>& outPixels, keel::u32& outW, keel::u32& outH) override;
    bool RestoreRegion(Rect rect, PixelRef pixels) override;

    // IGpuPassRenderer (2D data-field + LUT CPU pass)
    void SetGpuShadersEnabled(bool enabled) noexcept override;
    [[nodiscard]] bool SupportsGpuShaders() const noexcept override;
    [[nodiscard]] bool HasActiveGpuPasses() const noexcept override;
    bool DrawGpuShaderPass(const GpuShaderPassDesc& pass, bool punchHole = true) override;

    // IRetainedLayerCanvas (LRU offscreen CPU layer cache)
    [[nodiscard]] bool IsCachedLayerValid(
        keel::u64 layerKey,
        keel::u64 stateHash,
        Vec2 logicalSize,
        keel::f32 scale
    ) const noexcept override;
    [[nodiscard]] bool IsCachedLayerValidScaled(
        keel::u64 layerKey,
        keel::u64 stateHash,
        keel::ValueSink<keel::u32> outBakedPxW = {},
        keel::ValueSink<keel::u32> outBakedPxH = {}
    ) const noexcept override;
    [[nodiscard]] bool DrawCachedLayer(keel::u64 layerKey, keel::u64 stateHash, Rect destRect) override;
    [[nodiscard]] bool DrawCachedLayerScaled(
        keel::u64 layerKey,
        keel::u64 stateHash,
        Rect destRect,
        keel::f32 maxScaleRatio = 1.75f
    ) override;
    bool BakeCachedLayer(
        keel::u64 layerKey,
        keel::u64 stateHash,
        Vec2 logicalSize,
        const DrawList& localCommands
    ) override;
    void InvalidateCachedLayer(keel::u64 layerKey) noexcept override;

    // Font management
    bool LoadFontFile(keel::StringRef path, FontStyle style = FontStyle::Regular) override;
    bool LoadFontMemory(
        keel::StringRef name,
        keel::ArrayRef<keel::u8> data,
        FontStyle style = FontStyle::Regular,
        keel::StringRef mimeType = "ttf"
    ) override;
    bool AddFallbackFontMemory(keel::ArrayRef<keel::u8> data, bool copyData = true) override;
    void ClearFallbackFonts() noexcept override;

    // Frame lifecycle & transforms
    void Begin(keel::u32 width, keel::u32 height, keel::f32 scale = 1.0f) override;
    void End() override;
    [[nodiscard]] keel::f32 GetScale() const noexcept override;
    [[nodiscard]] Transform2D GetPixelTransform() const noexcept override;
    void SetScale(keel::f32 scale) override;
    void PushTransform(const Transform2D& transform) override;
    void PopTransform() override;
    [[nodiscard]] keel::StringRef GetBackendName() const noexcept override;

    // Clear & clipping
    void Clear(Color color, keel::Optional<Rect> rect = keel::kNullOpt) override;
    [[nodiscard]] bool SupportsRoundedClip() const noexcept override { return true; }
    void PushClip(Rect clipRect) override;
    void PushRoundedClip(Rect clipRect, keel::f32 cornerRadius) override;
    void PopClip() override;

    // 2D primitives & SDF
    void DrawRect(Rect rect, Color fill) override;
    void DrawRoundRect(
        Rect rect,
        keel::f32 radius,
        Color fill,
        Color stroke = Color(0, 0, 0, 0),
        keel::f32 strokeWidth = 0.0f
    ) override;
    void DrawShadow(
        Rect rect,
        keel::f32 cornerRadius,
        keel::f32 blurRadius,
        Vec2 offset = {0.0f, 4.0f},
        Color color = Color(0, 0, 0, 96),
        keel::f32 spread = 0.0f
    ) override;
    void DrawGradientRoundRect(
        Rect rect,
        keel::f32 radius,
        const Gradient& fill,
        Color stroke = Color(0, 0, 0, 0),
        keel::f32 strokeWidth = 0.0f,
        keel::Optional<const Gradient&> strokeGradient = keel::kNullOpt
    ) override;
    void DrawLine(Vec2 p1, Vec2 p2, Color color, keel::f32 strokeWidth = 1.0f) override;
    void DrawArc(
        Vec2 center,
        keel::f32 radius,
        keel::f32 startAngleRad,
        keel::f32 endAngleRad,
        Color color,
        keel::f32 strokeWidth = 1.5f,
        bool roundCaps = true
    ) override;
    void DrawTriangle(
        Vec2 p1,
        Vec2 p2,
        Vec2 p3,
        Color fill,
        Color stroke = Color(0, 0, 0, 0),
        keel::f32 strokeWidth = 0.0f
    ) override;
    void DrawTriangles(keel::ArrayRef<ColoredVertex2D> vertices) override;
    void DrawScene3D(const Scene3DPassDesc& scene) override;
    void DrawPath(const VectorPath& path, const PathPaint& paint) override;

    // Text
    Vec2 MeasureText(keel::StringRef text, keel::f32 fontSize) override;
    Vec2 MeasureTextStyled(keel::StringRef text, keel::f32 fontSize, FontStyle style) override;
    [[nodiscard]] keel::f32 GetLineHeight(keel::f32 fontSize) override;
    void DrawText(keel::StringRef text, Vec2 pos, keel::f32 fontSize, Color color) override;
    void DrawTextStyled(
        keel::StringRef text,
        Vec2 pos,
        keel::f32 fontSize,
        Color color,
        FontStyle style,
        keel::f32 angleDeg = 0.0f
    ) override;
    void DrawTextBox(
        keel::StringRef text,
        Rect bounds,
        keel::f32 fontSize,
        Color color,
        keel::f32 alignX = 0.0f,
        keel::f32 alignY = 0.5f
    ) override;
    void DrawTextBoxStyled(
        keel::StringRef text,
        Rect bounds,
        keel::f32 fontSize,
        Color color,
        FontStyle style,
        keel::f32 alignX = 0.0f,
        keel::f32 alignY = 0.5f
    ) override;
    [[nodiscard]] keel::StringRef GetTextEngineName() const noexcept override;
    [[nodiscard]] bool SupportsFontHinting() const noexcept override;
    void SetTextRenderSettings(const TextRenderSettings& settings) noexcept override;
    [[nodiscard]] const TextRenderSettings& GetTextRenderSettings() const noexcept override;

    // Images & pixels
    Vec2 GetImageSize(keel::StringRef source) override;
    bool DrawImage(
        keel::StringRef source,
        Rect destRect,
        keel::f32 cornerRadius = 0.0f,
        keel::u8 opacity = 255
    ) override;
    bool DrawImageMask(
        keel::StringRef source,
        Rect destRect,
        Color tint,
        keel::f32 cornerRadius = 0.0f
    ) override;
    bool DrawPixels(
        PixelRef pixels,
        Rect destRect,
        keel::f32 cornerRadius = 0.0f,
        keel::u8 opacity = 255
    ) override;
    [[nodiscard]] bool IsCachedPixelsValid(
        keel::u64 cacheKey,
        keel::u64 generation,
        keel::u32 width = 0u,
        keel::u32 height = 0u
    ) const noexcept override;
    bool DrawCachedPixels(
        keel::u64 cacheKey,
        keel::u64 generation,
        PixelRef pixels,
        Rect destRect,
        keel::f32 cornerRadius = 0.0f,
        keel::u8 opacity = 255u
    ) override;

    void TrimCaches() noexcept override;
    [[nodiscard]] bool ReadPixelsRgba(
        keel::u32 x,
        keel::u32 y,
        keel::u32 w,
        keel::u32 h,
        keel::MutArrayRef<keel::u32> outRgba
    ) override;

    using ParallelTileFn = void(*)(
        keel::u32 tileCount,
        void* userCtx,
        void(*tileBody)(keel::u32 tileIdx, void* bodyCtx),
        void* bodyCtx
    );
    void SetParallelExecutor(ParallelTileFn fn, void* userCtx = nullptr, keel::u32 workerCount = 1u) noexcept;

    struct Impl;

private:
    keel::UniquePtr<Impl> m_impl;
};

} // namespace guikit::sw
