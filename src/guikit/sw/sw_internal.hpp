#pragma once

#include "guikit/graphics/draw_list.hpp"
#include "guikit/graphics/image_cache.hpp"
#include "guikit/sw/sw_canvas.hpp"
#include "guikit/sw/sw_clip.hpp"
#include "keel/arena.h"
#include "keel/array.h"
#include "keel/atomic.h"
#include "keel/hash_map.h"
#include "keel/small_array.h"
#include "keel/sync.h"

#if defined(GUIKIT_SW_HAS_TEXT_ENGINE) && GUIKIT_SW_HAS_TEXT_ENGINE
#include "guikit/backend/text_engine.hpp"
#endif

namespace guikit::sw {

struct CachedLayerEntry {
    keel::u64 layerKey{0u};
    keel::u64 stateHash{0u};
    keel::u32 widthPx{0u};
    keel::u32 heightPx{0u};
    keel::f32 scale{1.0f};
    bool allOpaque{false};
    keel::u64 lastUsedFrame{0u};
    keel::Array<keel::u32> pixels;
};

struct CachedPixelsEntry {
    keel::u64 cacheKey{0u};
    keel::u64 generation{0u};
    keel::u32 widthPx{0u};
    keel::u32 heightPx{0u};
    bool allOpaque{false};
    keel::u64 lastUsedFrame{0u};
    keel::Array<keel::u32> premulPixels;
};

struct PathPoint {
    keel::f32 x{0.0f};
    keel::f32 y{0.0f};
};

struct PathSubpath {
    keel::usize start{0u};
    keel::usize count{0u};
    bool closed{false};
};

struct PathEdge {
    keel::f32 x0{0.0f};
    keel::f32 y0{0.0f};
    keel::f32 x1{0.0f};
    keel::f32 y1{0.0f};
    keel::f32 dir{1.0f};
};

struct DeferredCmdInterval {
    keel::i32 y0{0};
    keel::i32 y1{0};
    bool isStateCmd{false};
};

struct SwCanvas::Impl {
    static constexpr keel::usize kMaxCachedLayers = 64u;
    static constexpr keel::usize kMaxCachedLayerBytes = 64u * 1024u * 1024u;
    static constexpr keel::usize kMaxCachedPixels = 96u;
    static constexpr keel::usize kMaxCachedPixelBytes = 64u * 1024u * 1024u;

    keel::u32* target{nullptr};
    keel::u32 width{0u};
    keel::u32 height{0u};
    keel::u32 stride{0u};

    keel::f32 baseScale{1.0f};
    keel::SmallArray<Transform2D, 16> transformStack{};
    keel::SmallArray<detail::ClipState, 24> clipStack{};
    TextRenderSettings textSettings{};

    bool gpuShadersEnabled{true};
    bool hasActiveGpuPasses{false};
    keel::u64 frameCounter{0u};

#if defined(GUIKIT_SW_HAS_TEXT_ENGINE) && GUIKIT_SW_HAS_TEXT_ENGINE
    TextEngine textEngine;
#endif
    ImageCache imageCache;

    // Reusable scratch buffers (zero per-primitive heap churn)
    keel::Array<PathPoint> pathPts;
    keel::Array<PathSubpath> pathSubpaths;
    keel::Array<PathPoint> strokeContourPts;
    keel::Array<PathSubpath> strokeContourSubs;
    keel::Array<PathEdge> edges;
    keel::Array<keel::f32> scanCover;
    keel::Array<keel::f32> scanArea;
    keel::Array<keel::f32> depthBuffer;
    keel::Array<keel::u32> textPatch;

    keel::Array<CachedLayerEntry> layerCache;
    keel::usize layerCacheBytes{0u};

    keel::Array<CachedPixelsEntry> pixelCache;
    keel::usize pixelCacheBytes{0u};

    // Deferred DrawList & SMP tile-band state
    DrawList deferredList{};
    keel::Arena deferredGpuArena{4096};
    keel::Array<DeferredCmdInterval> deferredIntervals{};
    keel::Array<keel::u8> tileHasWorkScratch{};
    VectorPath replayScratchPath{};
    bool recording{false};
    bool replayingTile{false};
    keel::f32 frameStartScale{1.0f};

    ParallelTileFn parallelFn{nullptr};
    void* parallelUserCtx{nullptr};
    keel::u32 parallelWorkers{1u};

    mutable keel::Mutex cacheMutex{};
    Impl* sharedCaches{nullptr};

    bool useTileBand{false};
    keel::i32 tileBandY0{0};
    keel::i32 tileBandY1{0};

    keel::Array<keel::UniquePtr<SwCanvas>> tileWorkers{};
    keel::Mutex workerPoolMu{};
    keel::Array<keel::u32> idleWorkers{};

    Impl() { ResetRootClip(); }

    [[nodiscard]] Impl* CacheOwner() noexcept { return sharedCaches ? sharedCaches : this; }
    [[nodiscard]] const Impl* CacheOwner() const noexcept { return sharedCaches ? sharedCaches : this; }

    void FlushDeferred(SwCanvas& owner);

    [[nodiscard]] bool HasTarget() const noexcept {
        return target != nullptr && width > 0u && height > 0u && stride >= width;
    }

    [[nodiscard]] Transform2D ActiveTransform() const noexcept {
        if (transformStack.empty()) {
            return Transform2D{baseScale, Vec2{0.0f, 0.0f}};
        }
        return transformStack.back();
    }

    [[nodiscard]] keel::f32 EffScale() const noexcept {
        return ActiveTransform().scale;
    }

    [[nodiscard]] Vec2 ToPx(Vec2 p) const noexcept {
        return ActiveTransform().Apply(p);
    }

    [[nodiscard]] Rect ToPxRect(Rect r) const noexcept {
        const Transform2D t = ActiveTransform();
        const Vec2 p0 = t.Apply(Vec2(r.x, r.y));
        return Rect(p0.x, p0.y, r.w * t.scale, r.h * t.scale);
    }

    [[nodiscard]] const detail::ClipState& ActiveClipRef() const noexcept {
        static const detail::ClipState kEmpty{};
        return clipStack.empty() ? kEmpty : clipStack.back();
    }

    void ResetRootClip() {
        clipStack.clear();
        detail::ClipState root{};
        const keel::i32 h = keel::as<keel::i32>(height);
        const keel::i32 y0 = useTileBand ? keel::clamp(tileBandY0, 0, h) : 0;
        const keel::i32 y1 = useTileBand ? keel::clamp(tileBandY1, y0, h) : h;
        root.scissor = detail::ScissorRect{0, y0, keel::as<keel::i32>(width), y1};
        clipStack.push_back(keel::move(root));
    }

    void EnsureRootClip() {
        if (clipStack.empty()) {
            ResetRootClip();
        }
    }

    // Shared rasterizers implemented across sw_sdf.cpp / sw_path.cpp
    void FillSubpathsAA(keel::ArrayRef<PathSubpath> subpaths, keel::ArrayRef<PathPoint> pts, FillRule rule, Color color);
    void StrokeSubpathsAA(
        keel::ArrayRef<PathSubpath> subpaths,
        keel::ArrayRef<PathPoint> pts,
        keel::f32 widthPx,
        bool dashed,
        keel::f32 dashOnPx,
        keel::f32 dashOffPx,
        Color color
    );
    void RasterizeTriangleGouraud(
        Vec2 p0, Color c0,
        Vec2 p1, Color c1,
        Vec2 p2, Color c2,
        bool withDepth,
        keel::f32 z0, keel::f32 z1, keel::f32 z2,
        bool writeDepth
    );
    void RasterizeLine3D(const Line3D& line);
    void BlitPremulImage(
        const keel::u32* srcPixels,
        keel::u32 srcW,
        keel::u32 srcH,
        keel::u32 srcStride,
        Rect destPx,
        keel::f32 cornerRadiusPx,
        bool isMask,
        Color tint,
        keel::u8 opacity,
        bool srcAlreadyPremul,
        bool srcAllOpaque = false
    );
};

} // namespace guikit::sw
