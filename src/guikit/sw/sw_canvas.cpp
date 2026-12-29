#include "guikit/sw.hpp"
#include "guikit/sw/sw_internal.hpp"
#include "guikit/sw/sw_simd.hpp"

#include "guikit/backend/text_compositor.hpp"
#include "guikit/backend/vector_backend.hpp"
#include "guikit/core/assets.hpp"
#include "guikit/graphics/draw_list.hpp"
#include "keel/fs.h"

namespace guikit::sw {

namespace {

[[nodiscard]] inline keel::u32 BilinearSample(
    const keel::u32* src,
    keel::u32 srcW,
    keel::u32 srcH,
    keel::u32 srcStride,
    keel::f32 u,
    keel::f32 v
) noexcept {
    const keel::f32 fx = keel::clamp(u * keel::as<keel::f32>(srcW) - 0.5f, 0.0f, keel::as<keel::f32>(srcW - 1u));
    const keel::f32 fy = keel::clamp(v * keel::as<keel::f32>(srcH) - 0.5f, 0.0f, keel::as<keel::f32>(srcH - 1u));
    const keel::u32 x0 = keel::as<keel::u32>(keel::floor_i32(fx));
    const keel::u32 y0 = keel::as<keel::u32>(keel::floor_i32(fy));
    const keel::u32 x1 = keel::min(x0 + 1u, srcW - 1u);
    const keel::u32 y1 = keel::min(y0 + 1u, srcH - 1u);
    const keel::f32 tx = fx - keel::as<keel::f32>(x0);
    const keel::f32 ty = fy - keel::as<keel::f32>(y0);

    const keel::u32 p00 = src[keel::as<keel::usize>(y0) * srcStride + x0];
    const keel::u32 p10 = src[keel::as<keel::usize>(y0) * srcStride + x1];
    const keel::u32 p01 = src[keel::as<keel::usize>(y1) * srcStride + x0];
    const keel::u32 p11 = src[keel::as<keel::usize>(y1) * srcStride + x1];

    const keel::f32 w00 = (1.0f - tx) * (1.0f - ty);
    const keel::f32 w10 = tx * (1.0f - ty);
    const keel::f32 w01 = (1.0f - tx) * ty;
    const keel::f32 w11 = tx * ty;

    auto lerpCh = [&](keel::u32 shift) noexcept -> keel::u32 {
        const keel::f32 c =
            w00 * keel::as<keel::f32>((p00 >> shift) & 0xFFu) +
            w10 * keel::as<keel::f32>((p10 >> shift) & 0xFFu) +
            w01 * keel::as<keel::f32>((p01 >> shift) & 0xFFu) +
            w11 * keel::as<keel::f32>((p11 >> shift) & 0xFFu);
        return keel::as<keel::u32>(keel::clamp(keel::round_i32(c), 0, 255));
    };
    return detail::PackAbgrPremul(lerpCh(0u), lerpCh(8u), lerpCh(16u), lerpCh(24u));
}

[[nodiscard]] bool LoadBytesFromAssetsOrFs(keel::StringRef path, keel::Array<keel::u8>& outBytes) {
    if (const auto asset = Assets::Find(path); asset && !asset->Empty()) {
        outBytes.clear();
        outBytes.append(asset->Bytes());
        return true;
    }
    auto res = keel::fs_read_file(path);
    if (res.is_ok() && !res.value().empty()) {
        outBytes = keel::move(res.value());
        return true;
    }
    return false;
}

class OptionalLock {
public:
    explicit OptionalLock(keel::Mutex* mu) noexcept : m_mu(mu) {
        if (m_mu) m_mu->lock();
    }
    ~OptionalLock() {
        if (m_mu) m_mu->unlock();
    }
    OptionalLock(const OptionalLock&) = delete;
    OptionalLock& operator=(const OptionalLock&) = delete;

private:
    keel::Mutex* m_mu{nullptr};
};

void ComputeDeferredYIntervals(
    const DrawList& list,
    keel::u32 canvasW,
    keel::u32 canvasH,
    keel::f32 startScale,
    keel::Array<DeferredCmdInterval>& outIntervals
) {
    const auto cmds = list.Commands();
    outIntervals.clear();
    outIntervals.reserve(cmds.size());

    keel::SmallArray<Transform2D, 16> xfStack;
    keel::SmallArray<detail::ScissorRect, 24> scStack;
    xfStack.push_back(Transform2D{startScale, Vec2{0.0f, 0.0f}});
    scStack.push_back(detail::ScissorRect{0, 0, keel::as<keel::i32>(canvasW), keel::as<keel::i32>(canvasH)});

    auto toPxY = [&](keel::f32 ly) noexcept -> keel::f32 {
        return xfStack.back().Apply(Vec2{0.0f, ly}).y;
    };
    auto clampY = [&](keel::f32 py0, keel::f32 py1, DeferredCmdInterval& iv) noexcept {
        const auto& sc = scStack.back();
        if (sc.x0 >= sc.x1 || sc.y0 >= sc.y1) {
            iv.y0 = 0;
            iv.y1 = 0;
            return;
        }
        iv.y0 = keel::max(sc.y0, keel::floor_i32(py0));
        iv.y1 = keel::min(sc.y1, keel::ceil_i32(py1));
    };

    for (const DrawCommand& cmd : cmds) {
        DeferredCmdInterval iv{};
        const Transform2D xf = xfStack.back();
        const auto& sc = scStack.back();
        switch (cmd.type) {
            case DrawCommandType::PushTransform:
                xfStack.push_back(xf.Then(Transform2D{cmd.p0, Vec2{cmd.p1, cmd.p2}}));
                iv.isStateCmd = true;
                break;
            case DrawCommandType::PopTransform:
                if (xfStack.size() > 1u) xfStack.pop_back();
                iv.isStateCmd = true;
                break;
            case DrawCommandType::PushClip: {
                const Vec2 p0 = xf.Apply(Vec2{cmd.rect.x, cmd.rect.y});
                const detail::ScissorRect add{
                    keel::floor_i32(p0.x),
                    keel::floor_i32(p0.y),
                    keel::ceil_i32(p0.x + cmd.rect.w * xf.scale),
                    keel::ceil_i32(p0.y + cmd.rect.h * xf.scale)
                };
                scStack.push_back(sc.Intersect(add));
                iv.isStateCmd = true;
                break;
            }
            case DrawCommandType::PopClip:
                if (scStack.size() > 1u) scStack.pop_back();
                iv.isStateCmd = true;
                break;
            case DrawCommandType::Clear:
                if (cmd.flag) {
                    const keel::f32 py0 = toPxY(cmd.rect.y);
                    clampY(py0, py0 + cmd.rect.h * xf.scale, iv);
                } else {
                    iv.y0 = sc.y0;
                    iv.y1 = sc.y1;
                }
                break;
            case DrawCommandType::DrawRect:
            case DrawCommandType::DrawGlassRect:
            case DrawCommandType::DrawImage:
            case DrawCommandType::DrawImageMask:
            case DrawCommandType::DrawPixels:
            case DrawCommandType::DrawCachedPixels:
            case DrawCommandType::DrawTexture:
            case DrawCommandType::DrawCachedLayer: {
                const keel::f32 py0 = toPxY(cmd.rect.y);
                clampY(py0 - 2.0f, py0 + cmd.rect.h * xf.scale + 2.0f, iv);
                break;
            }
            case DrawCommandType::DrawRoundRect:
            case DrawCommandType::DrawGradientRoundRect: {
                const keel::f32 pad = keel::max(0.0f, cmd.p1) * xf.scale + 2.0f;
                const keel::f32 py0 = toPxY(cmd.rect.y);
                clampY(py0 - pad, py0 + cmd.rect.h * xf.scale + pad, iv);
                break;
            }
            case DrawCommandType::DrawShadow: {
                const keel::f32 spread = cmd.auxRect.x;
                const keel::f32 blurPad = keel::max(0.0f, cmd.p1) * 1.5f * xf.scale + 2.0f;
                const keel::f32 py0 = toPxY(cmd.rect.y + cmd.p3 - spread);
                const keel::f32 ph = (cmd.rect.h + spread * 2.0f) * xf.scale;
                clampY(py0 - blurPad, py0 + ph + blurPad, iv);
                break;
            }
            case DrawCommandType::DrawLine: {
                const keel::f32 pad = keel::max(0.5f, cmd.p0 * 0.5f) * xf.scale + 2.0f;
                const keel::f32 minY = toPxY(keel::min(cmd.rect.y, cmd.rect.h));
                const keel::f32 maxY = toPxY(keel::max(cmd.rect.y, cmd.rect.h));
                clampY(minY - pad, maxY + pad, iv);
                break;
            }
            case DrawCommandType::DrawArc: {
                const keel::f32 r = (cmd.rect.w + keel::max(0.0f, cmd.rect.h) * 0.5f) * xf.scale + 2.0f;
                const keel::f32 cy = toPxY(cmd.rect.y);
                clampY(cy - r, cy + r, iv);
                break;
            }
            case DrawCommandType::DrawTriangle: {
                const keel::f32 pad = keel::max(0.0f, cmd.p0) * xf.scale + 2.0f;
                const keel::f32 minY = toPxY(keel::min(cmd.rect.y, keel::min(cmd.rect.h, cmd.auxRect.y)));
                const keel::f32 maxY = toPxY(keel::max(cmd.rect.y, keel::max(cmd.rect.h, cmd.auxRect.y)));
                clampY(minY - pad, maxY + pad, iv);
                break;
            }
            case DrawCommandType::DrawTriangles: {
                if (const auto* payload = static_cast<const DrawTrianglesPayload*>(cmd.payload);
                    payload && !payload->vertices.empty()) {
                    keel::f32 minY = payload->vertices[0].pos.y;
                    keel::f32 maxY = minY;
                    for (keel::usize i = 1u; i < payload->vertices.size(); ++i) {
                        const keel::f32 vy = payload->vertices[i].pos.y;
                        minY = keel::min(minY, vy);
                        maxY = keel::max(maxY, vy);
                    }
                    clampY(toPxY(minY) - 2.0f, toPxY(maxY) + 2.0f, iv);
                }
                break;
            }
            case DrawCommandType::DrawPath: {
                if (const auto* payload = static_cast<const DrawPathPayload*>(cmd.payload);
                    payload && !payload->points.empty()) {
                    keel::f32 minY = payload->points[0].y;
                    keel::f32 maxY = minY;
                    for (keel::usize i = 1u; i < payload->points.size(); ++i) {
                        const keel::f32 vy = payload->points[i].y;
                        minY = keel::min(minY, vy);
                        maxY = keel::max(maxY, vy);
                    }
                    const keel::f32 pad = (payload->paint.renderStroke ? payload->paint.strokeWidthPx * 0.5f * xf.scale : 0.0f) + 3.0f;
                    clampY(toPxY(minY) - pad, toPxY(maxY) + pad, iv);
                }
                break;
            }
            case DrawCommandType::DrawText:
            case DrawCommandType::DrawTextStyled: {
                const bool rotated = (cmd.type == DrawCommandType::DrawTextStyled) && (keel::abs(cmd.p1) >= 0.05f);
                bool multiline = false;
                for (keel::usize i = 0u; i < cmd.text.size(); ++i) {
                    if (cmd.text[i] == '\n') {
                        multiline = true;
                        break;
                    }
                }
                if (rotated || multiline) {
                    iv.y0 = sc.y0;
                    iv.y1 = sc.y1;
                } else {
                    const keel::f32 py = toPxY(cmd.rect.y);
                    const keel::f32 fsPx = cmd.p0 * xf.scale;
                    clampY(py - fsPx * 0.5f - 4.0f, py + fsPx * 2.2f + 4.0f, iv);
                }
                break;
            }
            case DrawCommandType::DrawTextBox:
            case DrawCommandType::DrawTextBoxStyled: {
                const keel::f32 fsPx = cmd.p0 * xf.scale;
                const keel::f32 pad = keel::max(6.0f, fsPx * 0.75f);
                const keel::f32 py0 = toPxY(cmd.rect.y);
                clampY(py0 - pad, py0 + cmd.rect.h * xf.scale + pad, iv);
                break;
            }
            case DrawCommandType::DrawScene3D: {
                if (const auto* payload = static_cast<const DrawScene3DPayload*>(cmd.payload)) {
                    const Rect& vr = payload->desc.viewportRect;
                    const keel::f32 py0 = toPxY(vr.y);
                    clampY(py0 - 2.0f, py0 + vr.h * xf.scale + 2.0f, iv);
                }
                break;
            }
            case DrawCommandType::DrawGpuShaderPass: {
                if (const auto* payload = static_cast<const DrawGpuPassPayload*>(cmd.payload)) {
                    const Rect& pr = payload->desc.plotRect;
                    const keel::f32 py0 = toPxY(pr.y);
                    clampY(py0 - 2.0f, py0 + pr.h * xf.scale + 2.0f, iv);
                }
                break;
            }
        }
        outIntervals.push_back(iv);
    }
}

void ReplayTileCommands(
    ICanvas& target,
    const DrawList& list,
    const DeferredCmdInterval* intervals,
    keel::i32 tileY0,
    keel::i32 tileY1,
    VectorPath& scratchPath
) {
    const auto cmds = list.Commands();
    const ICanvas::ScopedDefaultFont regFontScope(&target, FontStyle::Regular);
    for (keel::usize i = 0u; i < cmds.size(); ++i) {
        const DeferredCmdInterval& iv = intervals[i];
        if (!iv.isStateCmd && (iv.y1 <= tileY0 || iv.y0 >= tileY1)) {
            continue;
        }
        const DrawCommand& cmd = cmds[i];
        switch (cmd.type) {
            case DrawCommandType::Clear:
                target.Clear(cmd.color, cmd.flag ? keel::Optional<Rect>(cmd.rect) : keel::kNullOpt);
                break;
            case DrawCommandType::PushClip:
                if (cmd.p0 > 0.0f) {
                    target.PushRoundedClip(cmd.rect, cmd.p0);
                } else {
                    target.PushClip(cmd.rect);
                }
                break;
            case DrawCommandType::PopClip:
                target.PopClip();
                break;
            case DrawCommandType::PushTransform:
                target.PushTransform(Transform2D{cmd.p0, Vec2{cmd.p1, cmd.p2}});
                break;
            case DrawCommandType::PopTransform:
                target.PopTransform();
                break;
            case DrawCommandType::DrawRect:
                target.DrawRect(cmd.rect, cmd.color);
                break;
            case DrawCommandType::DrawRoundRect:
                target.DrawRoundRect(cmd.rect, cmd.p0, cmd.color, cmd.strokeColor, cmd.p1);
                break;
            case DrawCommandType::DrawShadow:
                target.DrawShadow(cmd.rect, cmd.p0, cmd.p1, Vec2{cmd.p2, cmd.p3}, cmd.color, cmd.auxRect.x);
                break;
            case DrawCommandType::DrawGlassRect:
                if (const auto* gp = static_cast<const GlassParams*>(cmd.payload)) {
                    target.DrawGlassRect(cmd.rect, cmd.p0, *gp);
                }
                break;
            case DrawCommandType::DrawGradientRoundRect:
                if (const auto* gp = static_cast<const DrawGradientPayload*>(cmd.payload)) {
                    target.DrawGradientRoundRect(
                        cmd.rect, cmd.p0, gp->fill, cmd.strokeColor, cmd.p1,
                        gp->hasStrokeGradient ? keel::Optional<const Gradient&>(gp->strokeGradient) : keel::kNullOpt
                    );
                }
                break;
            case DrawCommandType::DrawText:
                target.DrawText(cmd.text, Vec2{cmd.rect.x, cmd.rect.y}, cmd.p0, cmd.color);
                break;
            case DrawCommandType::DrawTextStyled:
                target.DrawTextStyled(cmd.text, Vec2{cmd.rect.x, cmd.rect.y}, cmd.p0, cmd.color, cmd.fontStyle, cmd.p1);
                break;
            case DrawCommandType::DrawTextBox:
                target.DrawTextBox(cmd.text, cmd.rect, cmd.p0, cmd.color, cmd.p1, cmd.p2);
                break;
            case DrawCommandType::DrawTextBoxStyled:
                target.DrawTextBoxStyled(cmd.text, cmd.rect, cmd.p0, cmd.color, cmd.fontStyle, cmd.p1, cmd.p2);
                break;
            case DrawCommandType::DrawLine:
                target.DrawLine(Vec2{cmd.rect.x, cmd.rect.y}, Vec2{cmd.rect.w, cmd.rect.h}, cmd.color, cmd.p0);
                break;
            case DrawCommandType::DrawArc:
                target.DrawArc(Vec2{cmd.rect.x, cmd.rect.y}, cmd.rect.w, cmd.p0, cmd.p1, cmd.color, cmd.rect.h, cmd.flag);
                break;
            case DrawCommandType::DrawTriangle:
                target.DrawTriangle(
                    Vec2{cmd.rect.x, cmd.rect.y},
                    Vec2{cmd.rect.w, cmd.rect.h},
                    Vec2{cmd.auxRect.x, cmd.auxRect.y},
                    cmd.color, cmd.strokeColor, cmd.p0
                );
                break;
            case DrawCommandType::DrawTriangles:
                if (const auto* payload = static_cast<const DrawTrianglesPayload*>(cmd.payload)) {
                    target.DrawTriangles(payload->vertices);
                }
                break;
            case DrawCommandType::DrawScene3D:
                if (const auto* payload = static_cast<const DrawScene3DPayload*>(cmd.payload)) {
                    target.DrawScene3D(payload->desc);
                }
                break;
            case DrawCommandType::DrawCachedLayer:
                if (const auto* payload = static_cast<const DrawCachedLayerPayload*>(cmd.payload)) {
                    if (auto* lc = target.QueryRetainedLayerCanvas()) {
                        if (payload->maxScaleRatio > 1.0f) {
                            keel::discard(lc->DrawCachedLayerScaled(payload->layerKey, payload->stateHash, cmd.rect, payload->maxScaleRatio));
                        } else {
                            keel::discard(lc->DrawCachedLayer(payload->layerKey, payload->stateHash, cmd.rect));
                        }
                    }
                }
                break;
            case DrawCommandType::DrawPath:
                if (const auto* payload = static_cast<const DrawPathPayload*>(cmd.payload)) {
                    scratchPath.Clear();
                    scratchPath.verbs.resize(payload->verbs.size());
                    scratchPath.points.resize(payload->points.size());
                    if (!payload->verbs.empty()) {
                        keel::mem_copy(scratchPath.verbs.data(), payload->verbs.data(), payload->verbs.size() * sizeof(PathVerb));
                    }
                    if (!payload->points.empty()) {
                        keel::mem_copy(scratchPath.points.data(), payload->points.data(), payload->points.size() * sizeof(Vec2));
                    }
                    target.DrawPath(scratchPath, payload->paint);
                }
                break;
            case DrawCommandType::DrawImage:
                keel::discard(target.DrawImage(cmd.text, cmd.rect, cmd.p0, cmd.opacity));
                break;
            case DrawCommandType::DrawImageMask:
                keel::discard(target.DrawImageMask(cmd.text, cmd.rect, cmd.color, cmd.p0));
                break;
            case DrawCommandType::DrawPixels:
                keel::discard(target.DrawPixels(cmd.pixels, cmd.rect, cmd.p0, cmd.opacity));
                break;
            case DrawCommandType::DrawCachedPixels:
                if (const auto* payload = static_cast<const DrawCachedPixelsPayload*>(cmd.payload)) {
                    keel::discard(target.DrawCachedPixels(payload->cacheKey, payload->generation, cmd.pixels, cmd.rect, cmd.p0, cmd.opacity));
                }
                break;
            case DrawCommandType::DrawTexture:
                target.DrawTexture(cmd.handle, cmd.rect, cmd.flag ? keel::Optional<Rect>(cmd.auxRect) : keel::kNullOpt, cmd.color);
                break;
            case DrawCommandType::DrawGpuShaderPass:
                if (const auto* payload = static_cast<const DrawGpuPassPayload*>(cmd.payload)) {
                    keel::discard(target.DrawGpuShaderPass(payload->desc, payload->punchHole));
                }
                break;
        }
    }
}

} // namespace

void SwCanvas::Impl::FlushDeferred(SwCanvas& owner) {
    if (!recording) return;
    recording = false;
    if (deferredList.Empty() || !HasTarget()) {
        deferredList.Reset();
        deferredGpuArena.reset();
        return;
    }

    const keel::f32 savedScale = baseScale;
    auto savedTransforms = keel::move(transformStack);
    auto savedClips = keel::move(clipStack);

    baseScale = frameStartScale;
    transformStack.clear();
    ResetRootClip();

    static constexpr keel::u32 kTileHeightPx = 64u;
    static constexpr keel::usize kMinParallelCmds = 16u;
    const bool canParallel = (parallelFn != nullptr) && (parallelWorkers > 1u) &&
                               (height > kTileHeightPx) &&
                               (deferredList.CommandCount() >= kMinParallelCmds);

    if (!canParallel) {
        owner.Submit(deferredList);
    } else {
        const keel::u32 tileCount = (height + kTileHeightPx - 1u) / kTileHeightPx;
        ComputeDeferredYIntervals(deferredList, width, height, frameStartScale, deferredIntervals);

        tileHasWorkScratch.assign(tileCount, 0u);
        for (keel::usize i = 0u; i < deferredIntervals.size(); ++i) {
            const DeferredCmdInterval& iv = deferredIntervals[i];
            if (iv.isStateCmd || iv.y0 >= iv.y1) continue;
            const keel::u32 t0 = keel::as<keel::u32>(keel::max(0, iv.y0)) / kTileHeightPx;
            const keel::u32 t1 = keel::min(tileCount - 1u, keel::as<keel::u32>(keel::max(0, iv.y1 - 1)) / kTileHeightPx);
            for (keel::u32 t = t0; t <= t1; ++t) {
                tileHasWorkScratch[t] = 1u;
            }
        }

        while (tileWorkers.size() < parallelWorkers) {
            tileWorkers.push_back(keel::make_unique<SwCanvas>(false));
        }
        idleWorkers.clear();
        for (keel::u32 i = 0u; i < keel::as<keel::u32>(tileWorkers.size()); ++i) {
            idleWorkers.push_back(i);
        }

        struct TileDispatchCtx {
            Impl* owner{nullptr};
            const DeferredCmdInterval* intervals{nullptr};
            const keel::u8* tileHasWork{nullptr};
            keel::Atomic<bool> anyGpuPass{false};
        };

        auto tileBody = [](keel::u32 tileIdx, void* bodyCtx) {
            auto* ctx = static_cast<TileDispatchCtx*>(bodyCtx);
            if (!ctx->tileHasWork[tileIdx]) return;
            Impl* o = ctx->owner;
            const keel::i32 y0 = keel::as<keel::i32>(tileIdx * kTileHeightPx);
            const keel::i32 y1 = keel::min(keel::as<keel::i32>(o->height), y0 + keel::as<keel::i32>(kTileHeightPx));
            if (y0 >= y1) return;

            bool hasPooled = false;
            keel::u32 workerIdx = 0u;
            {
                keel::LockGuard<keel::Mutex> lock(o->workerPoolMu);
                if (!o->idleWorkers.empty()) {
                    workerIdx = o->idleWorkers.back();
                    o->idleWorkers.pop_back();
                    hasPooled = true;
                }
            }

            SwCanvas localFallback(false);
            SwCanvas* worker = hasPooled ? o->tileWorkers[workerIdx].get() : &localFallback;
            Impl* wi = worker->m_impl.get();
            wi->target = o->target;
            wi->width = o->width;
            wi->height = o->height;
            wi->stride = o->stride;
            wi->baseScale = o->frameStartScale;
            wi->textSettings = o->textSettings;
            wi->gpuShadersEnabled = o->gpuShadersEnabled;
            wi->hasActiveGpuPasses = false;
            wi->frameCounter = o->frameCounter;
            wi->sharedCaches = o;
            wi->replayingTile = true;
            wi->useTileBand = true;
            wi->tileBandY0 = y0;
            wi->tileBandY1 = y1;
            wi->transformStack.clear();
            wi->ResetRootClip();

            ReplayTileCommands(*worker, o->deferredList, ctx->intervals, y0, y1, wi->replayScratchPath);

            if (wi->hasActiveGpuPasses) {
                ctx->anyGpuPass.store(true, keel::MemoryOrder::Relaxed);
            }
            wi->replayingTile = false;
            wi->useTileBand = false;
            wi->sharedCaches = nullptr;

            if (hasPooled) {
                keel::LockGuard<keel::Mutex> lock(o->workerPoolMu);
                o->idleWorkers.push_back(workerIdx);
            }
        };

        TileDispatchCtx dispatchCtx{};
        dispatchCtx.owner = this;
        dispatchCtx.intervals = deferredIntervals.data();
        dispatchCtx.tileHasWork = tileHasWorkScratch.data();
#if defined(GUIKIT_SW_WITH_HIGHWAY) && GUIKIT_SW_WITH_HIGHWAY
        detail::WarmupSimdDispatchHwy();
#endif
        parallelFn(tileCount, parallelUserCtx, tileBody, &dispatchCtx);
        if (dispatchCtx.anyGpuPass.load(keel::MemoryOrder::Relaxed)) {
            hasActiveGpuPasses = true;
        }
    }

    deferredList.Reset();
    deferredGpuArena.reset();
    baseScale = savedScale;
    transformStack = keel::move(savedTransforms);
    clipStack = keel::move(savedClips);
}

void SwCanvas::Impl::BlitPremulImage(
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
    bool srcAllOpaque
) {
    if (!HasTarget() || !srcPixels || srcW == 0u || srcH == 0u || destPx.w <= 0.0f || destPx.h <= 0.0f || opacity == 0u) {
        return;
    }
    const auto& clip = ActiveClipRef();
    const keel::i32 x0 = keel::max(clip.scissor.x0, keel::floor_i32(destPx.x));
    const keel::i32 y0 = keel::max(clip.scissor.y0, keel::floor_i32(destPx.y));
    const keel::i32 x1 = keel::min(clip.scissor.x1, keel::ceil_i32(destPx.Right()));
    const keel::i32 y1 = keel::min(clip.scissor.y1, keel::ceil_i32(destPx.Bottom()));
    if (x0 >= x1 || y0 >= y1) return;

    const keel::f32 r = keel::clamp(cornerRadiusPx, 0.0f, keel::min(destPx.w, destPx.h) * 0.5f);
    const bool hasCorner = r > 0.25f;
    const keel::f32 cx = destPx.x + destPx.w * 0.5f;
    const keel::f32 cy = destPx.y + destPx.h * 0.5f;
    const keel::f32 hx = destPx.w * 0.5f;
    const keel::f32 hy = destPx.h * 0.5f;
    const keel::f32 invW = 1.0f / destPx.w;
    const keel::f32 invH = 1.0f / destPx.h;
    const bool exact1to1 = (keel::abs(destPx.w - keel::as<keel::f32>(srcW)) < 0.05f &&
                            keel::abs(destPx.h - keel::as<keel::f32>(srcH)) < 0.05f &&
                            keel::abs(destPx.x - keel::round(destPx.x)) < 0.05f &&
                            keel::abs(destPx.y - keel::round(destPx.y)) < 0.05f);
    const keel::i32 baseDstX = keel::round_i32(destPx.x);
    const keel::i32 baseDstY = keel::round_i32(destPx.y);
    const keel::u32 tintPremul = detail::PremultiplyColor(tint);

    // Fast path for 1:1 unrounded premultiplied blits (cached retained layers & cached pixel buffers)
    if (exact1to1 && (srcAlreadyPremul || srcAllOpaque) && !isMask && !hasCorner) {
        const keel::i32 bx0 = keel::max(x0, baseDstX);
        const keel::i32 bx1 = keel::min(x1, baseDstX + keel::as<keel::i32>(srcW));
        if (bx0 < bx1) {
            for (keel::i32 y = y0; y < y1; ++y) {
                const keel::i32 sy = y - baseDstY;
                if (sy < 0 || sy >= keel::as<keel::i32>(srcH)) continue;
                keel::u32* dstRow = target + keel::as<keel::usize>(y) * stride;
                const keel::u32* srcRow = srcPixels + keel::as<keel::usize>(sy) * srcStride;
                if (opacity == 255u && !srcAllOpaque) {
                    clip.BlitSpan(dstRow, srcRow + (bx0 - baseDstX), bx0, bx1, y);
                } else {
                    keel::i32 fx0 = bx0;
                    keel::i32 fx1 = bx1;
                    if (clip.HasRoundedClip()) {
                        clip.ComputeFullCoverageSpan(y, bx0, bx1, fx0, fx1);
                    }
                    for (keel::i32 x = bx0; x < fx0; ++x) {
                        const keel::u32 s = srcRow[x - baseDstX];
                        if ((s >> 24u) > 0u) clip.BlendPixel(dstRow + x, x, y, s, opacity);
                    }
                    if (fx0 < fx1) {
#if defined(GUIKIT_SW_WITH_HIGHWAY) && GUIKIT_SW_WITH_HIGHWAY
                        detail::ScaleAndBlitSpanPremulHwy(
                            dstRow + fx0, srcRow + (fx0 - baseDstX), keel::as<keel::u32>(fx1 - fx0), opacity, srcAllOpaque
                        );
#else
                        if (opacity == 255u && srcAllOpaque) {
                            keel::mem_copy(dstRow + fx0, srcRow + (fx0 - baseDstX), keel::as<keel::usize>(fx1 - fx0) * sizeof(keel::u32));
                        } else {
                            for (keel::i32 x = fx0; x < fx1; ++x) {
                                const keel::u32 s = srcRow[x - baseDstX];
                                if ((s >> 24u) > 0u) dstRow[x] = detail::BlendSrcOverPremulCov(dstRow[x], s, opacity);
                            }
                        }
#endif
                    }
                    for (keel::i32 x = fx1; x < bx1; ++x) {
                        const keel::u32 s = srcRow[x - baseDstX];
                        if ((s >> 24u) > 0u) clip.BlendPixel(dstRow + x, x, y, s, opacity);
                    }
                }
            }
        }
        return;
    }

#if defined(GUIKIT_SW_WITH_HIGHWAY) && GUIKIT_SW_WITH_HIGHWAY
    // Fast SIMD bilinear path for scaled unrounded premultiplied or opaque blits
    if (!exact1to1 && (srcAlreadyPremul || srcAllOpaque) && !isMask && !hasCorner) {
        const keel::f32 maxSrcYF = keel::as<keel::f32>(srcH - 1u);
        for (keel::i32 y = y0; y < y1; ++y) {
            const keel::f32 py = keel::as<keel::f32>(y) + 0.5f;
            const keel::f32 v = (py - destPx.y) * invH;
            const keel::f32 fy = keel::clamp(v * keel::as<keel::f32>(srcH) - 0.5f, 0.0f, maxSrcYF);
            const keel::u32 iy0 = keel::as<keel::u32>(keel::floor_i32(fy));
            const keel::u32 iy1 = keel::min(iy0 + 1u, srcH - 1u);
            const keel::u32 wy1_256 = keel::as<keel::u32>(keel::clamp(keel::round_i32((fy - keel::as<keel::f32>(iy0)) * 256.0f), 0, 256));
            keel::u32* dstRow = target + keel::as<keel::usize>(y) * stride;
            const keel::u32* row0 = srcPixels + keel::as<keel::usize>(iy0) * srcStride;
            const keel::u32* row1 = srcPixels + keel::as<keel::usize>(iy1) * srcStride;

            keel::i32 fx0 = x0;
            keel::i32 fx1 = x1;
            if (clip.HasRoundedClip()) {
                clip.ComputeFullCoverageSpan(y, x0, x1, fx0, fx1);
            }
            for (keel::i32 x = x0; x < fx0; ++x) {
                const keel::f32 u = (keel::as<keel::f32>(x) + 0.5f - destPx.x) * invW;
                const keel::u32 s = BilinearSample(srcPixels, srcW, srcH, srcStride, u, v);
                if ((s >> 24u) > 0u) clip.BlendPixel(dstRow + x, x, y, s, opacity);
            }
            if (fx0 < fx1) {
                detail::BlitBilinearPremulRowHwy(
                    dstRow, fx0, fx1, row0, row1, srcW, destPx.x, invW, wy1_256, opacity, srcAllOpaque
                );
            }
            for (keel::i32 x = fx1; x < x1; ++x) {
                const keel::f32 u = (keel::as<keel::f32>(x) + 0.5f - destPx.x) * invW;
                const keel::u32 s = BilinearSample(srcPixels, srcW, srcH, srcStride, u, v);
                if ((s >> 24u) > 0u) clip.BlendPixel(dstRow + x, x, y, s, opacity);
            }
        }
        return;
    }
#endif

    for (keel::i32 y = y0; y < y1; ++y) {
        const keel::f32 py = keel::as<keel::f32>(y) + 0.5f;
        const keel::f32 v = (py - destPx.y) * invH;
        keel::u32* dstRow = target + keel::as<keel::usize>(y) * stride;
        for (keel::i32 x = x0; x < x1; ++x) {
            const keel::f32 px = keel::as<keel::f32>(x) + 0.5f;
            keel::u32 cov = 255u;
            if (hasCorner) {
                const keel::f32 d = detail::SdRoundedBox(px - cx, py - cy, hx, hy, r);
                cov = detail::CoverageFromSdf(d);
                if (cov == 0u) continue;
            }

            keel::u32 sample = 0u;
            if (exact1to1) {
                const keel::i32 sx = keel::clamp(x - baseDstX, 0, keel::as<keel::i32>(srcW) - 1);
                const keel::i32 sy = keel::clamp(y - baseDstY, 0, keel::as<keel::i32>(srcH) - 1);
                sample = srcPixels[keel::as<keel::usize>(sy) * srcStride + sx];
            } else {
                const keel::f32 u = (px - destPx.x) * invW;
                sample = BilinearSample(srcPixels, srcW, srcH, srcStride, u, v);
            }

            if (isMask) {
                const keel::u32 maskA = (sample >> 24u) & 0xFFu;
                const keel::u32 effCov = detail::Div255(maskA * cov);
                if (effCov > 0u) {
                    clip.BlendPixel(dstRow + x, x, y, tintPremul, effCov);
                }
            } else {
                keel::u32 srcPremul = sample;
                if (!srcAlreadyPremul) {
                    const Color c(
                        keel::as<keel::u8>(sample & 0xFFu),
                        keel::as<keel::u8>((sample >> 8u) & 0xFFu),
                        keel::as<keel::u8>((sample >> 16u) & 0xFFu),
                        keel::as<keel::u8>((sample >> 24u) & 0xFFu)
                    );
                    srcPremul = detail::PremultiplyColor(c);
                }
                if (opacity < 255u) {
                    cov = detail::Div255(cov * opacity);
                }
                if ((srcPremul >> 24u) > 0u && cov > 0u) {
                    clip.BlendPixel(dstRow + x, x, y, srcPremul, cov);
                }
            }
        }
    }
}

SwCanvas::SwCanvas(bool loadDefaultFonts)
    : m_impl(keel::make_unique<Impl>()) {
#if defined(GUIKIT_SW_WITH_HIGHWAY) && GUIKIT_SW_WITH_HIGHWAY
    detail::WarmupSimdDispatchHwy();
#endif
#if defined(GUIKIT_SW_HAS_TEXT_ENGINE) && GUIKIT_SW_HAS_TEXT_ENGINE
    if (loadDefaultFonts && m_impl->textEngine.IsAvailable()) {
        keel::discard(m_impl->textEngine.LoadDefaultEmbeddedFonts());
    }
#else
    keel::unused(loadDefaultFonts);
#endif
}

SwCanvas::~SwCanvas() = default;
SwCanvas::SwCanvas(SwCanvas&&) noexcept = default;
SwCanvas& SwCanvas::operator=(SwCanvas&&) noexcept = default;

void SwCanvas::SetTarget(keel::u32* buffer, keel::u32 width, keel::u32 height, keel::u32 stride) {
    if (!m_impl) return;
    if (m_impl->recording) m_impl->FlushDeferred(*this);
    m_impl->target = buffer;
    m_impl->width = width;
    m_impl->height = height;
    m_impl->stride = (stride >= width) ? stride : width;
    m_impl->ResetRootClip();
}

bool SwCanvas::CaptureRegion(Rect rect, keel::Array<keel::u32>& outPixels, keel::u32& outW, keel::u32& outH) {
    outW = 0u;
    outH = 0u;
    if (!m_impl || !m_impl->HasTarget() || rect.w <= 0.0f || rect.h <= 0.0f) return false;
    if (m_impl->recording) m_impl->FlushDeferred(*this);
    const Rect pr = m_impl->ToPxRect(rect);
    const keel::i32 x0 = keel::max(0, keel::floor_i32(pr.x));
    const keel::i32 y0 = keel::max(0, keel::floor_i32(pr.y));
    const keel::i32 x1 = keel::min(keel::as<keel::i32>(m_impl->width), keel::ceil_i32(pr.Right()));
    const keel::i32 y1 = keel::min(keel::as<keel::i32>(m_impl->height), keel::ceil_i32(pr.Bottom()));
    if (x0 >= x1 || y0 >= y1) return false;

    outW = keel::as<keel::u32>(x1 - x0);
    outH = keel::as<keel::u32>(y1 - y0);
    outPixels.resize(keel::as<keel::usize>(outW) * outH);
    for (keel::u32 row = 0u; row < outH; ++row) {
        const keel::u32* src = m_impl->target + keel::as<keel::usize>(y0 + keel::as<keel::i32>(row)) * m_impl->stride + x0;
        keel::mem_copy(outPixels.data() + keel::as<keel::usize>(row) * outW, src, keel::as<keel::usize>(outW) * sizeof(keel::u32));
    }
    return true;
}

bool SwCanvas::RestoreRegion(Rect rect, PixelRef pixels) {
    if (!m_impl || !m_impl->HasTarget() || pixels.Empty()) return false;
    if (m_impl->recording) m_impl->FlushDeferred(*this);
    const Rect pr = m_impl->ToPxRect(rect);
    const keel::i32 x0 = keel::max(0, keel::floor_i32(pr.x));
    const keel::i32 y0 = keel::max(0, keel::floor_i32(pr.y));
    const keel::i32 copyW = keel::min(keel::as<keel::i32>(pixels.Width()), keel::as<keel::i32>(m_impl->width) - x0);
    const keel::i32 copyH = keel::min(keel::as<keel::i32>(pixels.Height()), keel::as<keel::i32>(m_impl->height) - y0);
    if (copyW <= 0 || copyH <= 0) return false;

    for (keel::i32 row = 0; row < copyH; ++row) {
        const auto srcRow = pixels.Row(keel::as<keel::u32>(row));
        keel::u32* dst = m_impl->target + keel::as<keel::usize>(y0 + row) * m_impl->stride + x0;
        keel::mem_copy(dst, srcRow.data(), keel::as<keel::usize>(copyW) * sizeof(keel::u32));
    }
    return true;
}

void SwCanvas::SetGpuShadersEnabled(bool enabled) noexcept {
    if (m_impl) m_impl->gpuShadersEnabled = enabled;
}

bool SwCanvas::SupportsGpuShaders() const noexcept {
    return m_impl && m_impl->gpuShadersEnabled;
}

bool SwCanvas::HasActiveGpuPasses() const noexcept {
    return m_impl && m_impl->hasActiveGpuPasses;
}

bool SwCanvas::DrawGpuShaderPass(const GpuShaderPassDesc& pass, bool punchHole) {
    keel::unused(punchHole);
    if (!m_impl || !m_impl->HasTarget() || !m_impl->gpuShadersEnabled) return false;
    if (pass.dataField.empty() || pass.plotRect.w <= 0.0f || pass.plotRect.h <= 0.0f) return false;
    if (pass.lutAbgr256.size() < 256u) return false;

    // Specialized polar radar/sonar shaders fall back to SonarView's own crisp CPU rasterizer
    if (pass.shader.shaderId == "guikit.sonar.v1") {
        return false;
    }

    if (m_impl->recording) {
        GpuShaderPassDesc copied = pass;
        const keel::usize fieldCount = pass.dataField.size();
        keel::f32* fieldBuf = m_impl->deferredGpuArena.alloc_array<keel::f32>(fieldCount);
        keel::u32* lutBuf = m_impl->deferredGpuArena.alloc_array<keel::u32>(pass.lutAbgr256.size());
        if (!fieldBuf || !lutBuf) {
            return false;
        }
        keel::mem_copy(fieldBuf, pass.dataField.data(), fieldCount * sizeof(keel::f32));
        keel::mem_copy(lutBuf, pass.lutAbgr256.data(), pass.lutAbgr256.size() * sizeof(keel::u32));
        copied.dataField = keel::MdRef<keel::f32, 2>(
            keel::ArrayRef<keel::f32>(fieldBuf, fieldCount),
            pass.dataField.extent(0),
            pass.dataField.extent(1)
        );
        copied.lutAbgr256 = keel::ArrayRef<keel::u32>(lutBuf, pass.lutAbgr256.size());
        m_impl->deferredList.PushGpuShaderPass(copied, punchHole);
        m_impl->hasActiveGpuPasses = true;
        return true;
    }

    const keel::u32 texH = keel::as<keel::u32>(pass.dataField.extent(0));
    const keel::u32 texW = keel::as<keel::u32>(pass.dataField.extent(1));
    if (texW == 0u || texH == 0u) return false;

    const Rect plotPx = m_impl->ToPxRect(pass.plotRect);
    const auto& clip = m_impl->ActiveClipRef();
    const keel::i32 x0 = keel::max(clip.scissor.x0, keel::floor_i32(plotPx.x));
    const keel::i32 y0 = keel::max(clip.scissor.y0, keel::floor_i32(plotPx.y));
    const keel::i32 x1 = keel::min(clip.scissor.x1, keel::ceil_i32(plotPx.Right()));
    const keel::i32 y1 = keel::min(clip.scissor.y1, keel::ceil_i32(plotPx.Bottom()));
    if (x0 >= x1 || y0 >= y1) return true;

    const bool isWaterfall = (pass.shader.shaderId == "guikit.waterfall.v1");
    const bool isSpectrogram = (pass.shader.shaderId == "guikit.spectrogram.v1");
    const keel::f32* field = pass.dataField.data();
    const keel::u32* lut = pass.lutAbgr256.data();

    const keel::f32 valMin = (isWaterfall || isSpectrogram) ? pass.params[0].x : pass.dataNormOffset;
    const keel::f32 valMax = (isWaterfall || isSpectrogram) ? pass.params[0].y : (pass.dataNormOffset + pass.dataNormScale);
    const keel::f32 invSpan = 1.0f / keel::max(1e-5f, valMax - valMin);
    const keel::f32 xMinNorm = (isWaterfall && pass.params[0].w > pass.params[0].z) ? pass.params[0].z : 0.0f;
    const keel::f32 xMaxNorm = (isWaterfall && pass.params[0].w > pass.params[0].z) ? pass.params[0].w : 1.0f;
    const bool invertTime = isWaterfall && (pass.params[2].z > 0.5f);
    const keel::u32 headRow = pass.headRow % texH;
    const keel::u32 bgPremul = detail::PremultiplyColor(pass.bgColor);
    const keel::f32 invPlotW = 1.0f / plotPx.w;
    const keel::f32 invPlotH = 1.0f / plotPx.h;

    for (keel::i32 y = y0; y < y1; ++y) {
        const keel::f32 v = keel::clamp(((keel::as<keel::f32>(y) + 0.5f) - plotPx.y) * invPlotH, 0.0f, 1.0f);
        keel::u32 rowIdx = 0u;
        if (isWaterfall) {
            const keel::f32 ageF = invertTime ? (1.0f - v) : v;
            const keel::u32 age = keel::min(texH - 1u, keel::as<keel::u32>(keel::floor_i32(ageF * keel::as<keel::f32>(texH))));
            rowIdx = (headRow + texH - age) % texH;
        } else if (isSpectrogram) {
            rowIdx = keel::min(texH - 1u, keel::as<keel::u32>(keel::floor_i32((1.0f - v) * keel::as<keel::f32>(texH))));
        } else {
            rowIdx = keel::min(texH - 1u, keel::as<keel::u32>(keel::floor_i32(v * keel::as<keel::f32>(texH))));
        }

        const keel::f32* srcRow = field + keel::as<keel::usize>(rowIdx) * texW;
        keel::u32* dstRow = m_impl->target + keel::as<keel::usize>(y) * m_impl->stride;
#if defined(GUIKIT_SW_WITH_HIGHWAY) && GUIKIT_SW_WITH_HIGHWAY
        if (!clip.HasRoundedClip()) {
            detail::BlitDataFieldRowHwy(
                dstRow, x0, x1, srcRow, texW,
                plotPx.x, invPlotW, xMinNorm, xMaxNorm - xMinNorm,
                valMin, invSpan, lut, bgPremul
            );
            continue;
        }
#endif
        for (keel::i32 x = x0; x < x1; ++x) {
            const keel::f32 uRaw = keel::clamp(((keel::as<keel::f32>(x) + 0.5f) - plotPx.x) * invPlotW, 0.0f, 1.0f);
            const keel::f32 u = xMinNorm + uRaw * (xMaxNorm - xMinNorm);
            const keel::u32 colIdx = keel::min(texW - 1u, keel::as<keel::u32>(keel::floor_i32(u * keel::as<keel::f32>(texW))));
            const keel::f32 val = srcRow[colIdx];
            const keel::f32 norm = (val - valMin) * invSpan;
            keel::u32 outPx = bgPremul;
            if (norm > 0.0f || val > valMin) {
                const keel::u32 lutIdx = keel::as<keel::u32>(keel::clamp(keel::round_i32(norm * 255.0f), 0, 255));
                outPx = lut[lutIdx] | 0xFF000000u;
            }
            clip.BlendPixel(dstRow + x, x, y, outPx, 255u);
        }
    }

    m_impl->hasActiveGpuPasses = true;
    return true;
}

bool SwCanvas::IsCachedLayerValid(
    keel::u64 layerKey,
    keel::u64 stateHash,
    Vec2 logicalSize,
    keel::f32 scale
) const noexcept {
    if (!m_impl || logicalSize.x <= 0.0f || logicalSize.y <= 0.0f || scale <= 0.0f) return false;
    const Impl* cache = m_impl->CacheOwner();
    OptionalLock lock(m_impl->replayingTile ? &cache->cacheMutex : nullptr);
    const keel::u32 wPx = keel::as<keel::u32>(keel::max(1, keel::ceil_i32(logicalSize.x * scale)));
    const keel::u32 hPx = keel::as<keel::u32>(keel::max(1, keel::ceil_i32(logicalSize.y * scale)));
    for (keel::usize i = 0u; i < cache->layerCache.size(); ++i) {
        const auto& e = cache->layerCache[i];
        if (e.layerKey == layerKey && e.stateHash == stateHash &&
            e.widthPx == wPx && e.heightPx == hPx && keel::abs(e.scale - scale) < 0.001f) {
            return true;
        }
    }
    return false;
}

bool SwCanvas::IsCachedLayerValidScaled(
    keel::u64 layerKey,
    keel::u64 stateHash,
    keel::ValueSink<keel::u32> outBakedPxW,
    keel::ValueSink<keel::u32> outBakedPxH
) const noexcept {
    if (!m_impl) return false;
    const Impl* cache = m_impl->CacheOwner();
    OptionalLock lock(m_impl->replayingTile ? &cache->cacheMutex : nullptr);
    for (keel::usize i = 0u; i < cache->layerCache.size(); ++i) {
        const auto& e = cache->layerCache[i];
        if (e.layerKey == layerKey && e.stateHash == stateHash && !e.pixels.empty()) {
            outBakedPxW.set(e.widthPx);
            outBakedPxH.set(e.heightPx);
            return true;
        }
    }
    return false;
}

bool SwCanvas::DrawCachedLayer(keel::u64 layerKey, keel::u64 stateHash, Rect destRect) {
    if (!m_impl || !m_impl->HasTarget() || destRect.w <= 0.0f || destRect.h <= 0.0f) return false;
    if (m_impl->recording) {
        if (!IsCachedLayerValid(layerKey, stateHash, Vec2{destRect.w, destRect.h}, m_impl->EffScale())) {
            return false;
        }
        m_impl->deferredList.PushCachedLayer(layerKey, stateHash, destRect);
        return true;
    }
    Impl* cache = m_impl->CacheOwner();
    OptionalLock lock(m_impl->replayingTile ? &cache->cacheMutex : nullptr);
    const keel::f32 scale = m_impl->EffScale();
    const keel::u32 wPx = keel::as<keel::u32>(keel::max(1, keel::ceil_i32(destRect.w * scale)));
    const keel::u32 hPx = keel::as<keel::u32>(keel::max(1, keel::ceil_i32(destRect.h * scale)));
    for (keel::usize i = 0u; i < cache->layerCache.size(); ++i) {
        auto& e = cache->layerCache[i];
        if (e.layerKey == layerKey && e.stateHash == stateHash &&
            e.widthPx == wPx && e.heightPx == hPx && !e.pixels.empty()) {
            if (!m_impl->replayingTile) {
                e.lastUsedFrame = cache->frameCounter;
            }
            const Rect rawPx = m_impl->ToPxRect(destRect);
            const Rect snappedPx(
                keel::as<keel::f32>(keel::round_i32(rawPx.x)),
                keel::as<keel::f32>(keel::round_i32(rawPx.y)),
                keel::as<keel::f32>(e.widthPx),
                keel::as<keel::f32>(e.heightPx)
            );
            m_impl->BlitPremulImage(
                e.pixels.data(), e.widthPx, e.heightPx, e.widthPx,
                snappedPx, 0.0f, false, Color(255, 255, 255, 255), 255u, true, e.allOpaque
            );
            return true;
        }
    }
    return false;
}

bool SwCanvas::DrawCachedLayerScaled(
    keel::u64 layerKey,
    keel::u64 stateHash,
    Rect destRect,
    keel::f32 maxScaleRatio
) {
    if (!m_impl || !m_impl->HasTarget() || destRect.w <= 0.0f || destRect.h <= 0.0f || maxScaleRatio < 1.0f) {
        return false;
    }
    if (m_impl->recording) {
        keel::u32 bw = 0u;
        keel::u32 bh = 0u;
        if (!IsCachedLayerValidScaled(layerKey, stateHash, bw, bh) || bw == 0u || bh == 0u) {
            return false;
        }
        const Rect rawPx = m_impl->ToPxRect(destRect);
        const keel::f32 rx = rawPx.w / keel::as<keel::f32>(bw);
        const keel::f32 ry = rawPx.h / keel::as<keel::f32>(bh);
        const keel::f32 invMax = 1.0f / maxScaleRatio;
        if (rx < invMax || rx > maxScaleRatio || ry < invMax || ry > maxScaleRatio) {
            return false;
        }
        m_impl->deferredList.PushCachedLayer(layerKey, stateHash, destRect, maxScaleRatio);
        return true;
    }
    Impl* cache = m_impl->CacheOwner();
    OptionalLock lock(m_impl->replayingTile ? &cache->cacheMutex : nullptr);
    const Rect rawPx = m_impl->ToPxRect(destRect);
    const keel::f32 invMax = 1.0f / maxScaleRatio;
    for (keel::usize i = 0u; i < cache->layerCache.size(); ++i) {
        auto& e = cache->layerCache[i];
        if (e.layerKey == layerKey && e.stateHash == stateHash && !e.pixels.empty() && e.widthPx > 0u && e.heightPx > 0u) {
            const keel::f32 rx = rawPx.w / keel::as<keel::f32>(e.widthPx);
            const keel::f32 ry = rawPx.h / keel::as<keel::f32>(e.heightPx);
            if (rx < invMax || rx > maxScaleRatio || ry < invMax || ry > maxScaleRatio) {
                return false;
            }
            if (!m_impl->replayingTile) {
                e.lastUsedFrame = cache->frameCounter;
            }
            const bool exactSize = (keel::abs(rawPx.w - keel::as<keel::f32>(e.widthPx)) < 0.05f &&
                                    keel::abs(rawPx.h - keel::as<keel::f32>(e.heightPx)) < 0.05f);
            const Rect blitRect = exactSize
                ? Rect(
                    keel::as<keel::f32>(keel::round_i32(rawPx.x)),
                    keel::as<keel::f32>(keel::round_i32(rawPx.y)),
                    keel::as<keel::f32>(e.widthPx),
                    keel::as<keel::f32>(e.heightPx)
                )
                : rawPx;
            m_impl->BlitPremulImage(
                e.pixels.data(), e.widthPx, e.heightPx, e.widthPx,
                blitRect, 0.0f, false, Color(255, 255, 255, 255), 255u, true, e.allOpaque
            );
            return true;
        }
    }
    return false;
}

bool SwCanvas::BakeCachedLayer(
    keel::u64 layerKey,
    keel::u64 stateHash,
    Vec2 logicalSize,
    const DrawList& localCommands
) {
    if (!m_impl || logicalSize.x <= 0.0f || logicalSize.y <= 0.0f) return false;
    const keel::f32 scale = m_impl->EffScale();
    const keel::u32 wPx = keel::as<keel::u32>(keel::max(1, keel::ceil_i32(logicalSize.x * scale)));
    const keel::u32 hPx = keel::as<keel::u32>(keel::max(1, keel::ceil_i32(logicalSize.y * scale)));
    const keel::usize bytes = keel::as<keel::usize>(wPx) * hPx * sizeof(keel::u32);
    if (bytes == 0u || bytes > Impl::kMaxCachedLayerBytes) return false;

    InvalidateCachedLayer(layerKey);
    while (m_impl->layerCache.size() >= Impl::kMaxCachedLayers ||
           (m_impl->layerCacheBytes + bytes > Impl::kMaxCachedLayerBytes && !m_impl->layerCache.empty())) {
        keel::usize oldestIdx = keel::kInvalidIndex;
        for (keel::usize i = 0u; i < m_impl->layerCache.size(); ++i) {
            if (m_impl->layerCache[i].lastUsedFrame == m_impl->frameCounter) continue;
            if (oldestIdx == keel::kInvalidIndex ||
                m_impl->layerCache[i].lastUsedFrame < m_impl->layerCache[oldestIdx].lastUsedFrame) {
                oldestIdx = i;
            }
        }
        if (oldestIdx == keel::kInvalidIndex) break;
        const keel::usize dropBytes = m_impl->layerCache[oldestIdx].pixels.size() * sizeof(keel::u32);
        m_impl->layerCacheBytes = (m_impl->layerCacheBytes >= dropBytes) ? (m_impl->layerCacheBytes - dropBytes) : 0u;
        m_impl->layerCache.erase(oldestIdx);
    }

    CachedLayerEntry entry{};
    entry.layerKey = layerKey;
    entry.stateHash = stateHash;
    entry.widthPx = wPx;
    entry.heightPx = hPx;
    entry.scale = scale;
    entry.lastUsedFrame = m_impl->frameCounter;
    entry.pixels.resize(keel::as<keel::usize>(wPx) * hPx, 0u);

    // Redirect target state temporarily while preserving caller's clip/transform/recording state
    keel::u32* savedTarget = m_impl->target;
    const keel::u32 savedW = m_impl->width;
    const keel::u32 savedH = m_impl->height;
    const keel::u32 savedStride = m_impl->stride;
    const keel::f32 savedScale = m_impl->baseScale;
    const bool savedRecording = m_impl->recording;
    const bool savedUseTileBand = m_impl->useTileBand;
    auto savedTransforms = keel::move(m_impl->transformStack);
    auto savedClips = keel::move(m_impl->clipStack);

    m_impl->target = entry.pixels.data();
    m_impl->width = wPx;
    m_impl->height = hPx;
    m_impl->stride = wPx;
    m_impl->baseScale = scale;
    m_impl->recording = false;
    m_impl->useTileBand = false;
    m_impl->transformStack.clear();
    m_impl->ResetRootClip();

    Submit(localCommands);

    m_impl->target = savedTarget;
    m_impl->width = savedW;
    m_impl->height = savedH;
    m_impl->stride = savedStride;
    m_impl->baseScale = savedScale;
    m_impl->recording = savedRecording;
    m_impl->useTileBand = savedUseTileBand;
    m_impl->transformStack = keel::move(savedTransforms);
    m_impl->clipStack = keel::move(savedClips);

    bool opaque = true;
    for (keel::usize i = 0u; i < entry.pixels.size(); ++i) {
        if ((entry.pixels[i] & 0xFF000000u) != 0xFF000000u) {
            opaque = false;
            break;
        }
    }
    entry.allOpaque = opaque;

    m_impl->layerCacheBytes += bytes;
    m_impl->layerCache.push_back(keel::move(entry));
    return true;
}

void SwCanvas::InvalidateCachedLayer(keel::u64 layerKey) noexcept {
    if (!m_impl) return;
    for (keel::usize i = 0u; i < m_impl->layerCache.size(); ++i) {
        if (m_impl->layerCache[i].layerKey == layerKey) {
            if (m_impl->recording) {
                m_impl->FlushDeferred(*this);
            }
            const keel::usize dropBytes = m_impl->layerCache[i].pixels.size() * sizeof(keel::u32);
            m_impl->layerCacheBytes = (m_impl->layerCacheBytes >= dropBytes) ? (m_impl->layerCacheBytes - dropBytes) : 0u;
            m_impl->layerCache.erase(i);
            return;
        }
    }
}

bool SwCanvas::LoadFontFile(keel::StringRef path, FontStyle style) {
#if defined(GUIKIT_SW_HAS_TEXT_ENGINE) && GUIKIT_SW_HAS_TEXT_ENGINE
    if (!m_impl || !m_impl->textEngine.IsAvailable()) return false;
    keel::Array<keel::u8> bytes;
    if (!LoadBytesFromAssetsOrFs(path, bytes)) return false;
    return m_impl->textEngine.LoadFontMemory(bytes.as_ref(), style, true);
#else
    keel::unused(path, style);
    return false;
#endif
}

bool SwCanvas::LoadFontMemory(
    keel::StringRef name,
    keel::ArrayRef<keel::u8> data,
    FontStyle style,
    keel::StringRef mimeType
) {
    keel::unused(name, mimeType);
#if defined(GUIKIT_SW_HAS_TEXT_ENGINE) && GUIKIT_SW_HAS_TEXT_ENGINE
    if (!m_impl || !m_impl->textEngine.IsAvailable()) return false;
    return m_impl->textEngine.LoadFontMemory(data, style, true);
#else
    keel::unused(data, style);
    return false;
#endif
}

bool SwCanvas::AddFallbackFontMemory(keel::ArrayRef<keel::u8> data, bool copyData) {
#if defined(GUIKIT_SW_HAS_TEXT_ENGINE) && GUIKIT_SW_HAS_TEXT_ENGINE
    if (!m_impl || !m_impl->textEngine.IsAvailable()) return false;
    return m_impl->textEngine.AddFallbackFontMemory(data, copyData);
#else
    keel::unused(data, copyData);
    return false;
#endif
}

void SwCanvas::ClearFallbackFonts() noexcept {
#if defined(GUIKIT_SW_HAS_TEXT_ENGINE) && GUIKIT_SW_HAS_TEXT_ENGINE
    if (m_impl) m_impl->textEngine.ClearFallbackFonts();
#endif
}

void SwCanvas::Begin(keel::u32 width, keel::u32 height, keel::f32 scale) {
    if (!m_impl) return;
    if (m_impl->recording) {
        m_impl->deferredList.Reset();
        m_impl->deferredGpuArena.reset();
        m_impl->recording = false;
    }
    if (m_impl->width == 0u || m_impl->height == 0u) {
        m_impl->width = width;
        m_impl->height = height;
        m_impl->stride = width;
    }
    m_impl->baseScale = (scale > 0.01f) ? scale : 1.0f;
    m_impl->frameStartScale = m_impl->baseScale;
    m_impl->transformStack.clear();
    m_impl->ResetRootClip();
    m_impl->hasActiveGpuPasses = false;
    ++m_impl->frameCounter;
    if (m_impl->parallelFn != nullptr && m_impl->parallelWorkers > 1u && !m_impl->replayingTile) {
        m_impl->deferredList.Reset();
        m_impl->deferredGpuArena.reset();
        m_impl->recording = true;
    }
}

void SwCanvas::End() {
    if (!m_impl) return;
    m_impl->FlushDeferred(*this);
}

keel::f32 SwCanvas::GetScale() const noexcept {
    return m_impl ? m_impl->EffScale() : 1.0f;
}

Transform2D SwCanvas::GetPixelTransform() const noexcept {
    return m_impl ? m_impl->ActiveTransform() : Transform2D{};
}

void SwCanvas::SetScale(keel::f32 scale) {
    if (!m_impl) return;
    if (m_impl->recording) m_impl->FlushDeferred(*this);
    const keel::f32 safe = (scale > 0.01f) ? scale : 1.0f;
    if (m_impl->transformStack.empty()) {
        m_impl->baseScale = safe;
    } else {
        m_impl->transformStack.back().scale = safe;
    }
}

void SwCanvas::PushTransform(const Transform2D& transform) {
    if (!m_impl) return;
    const Transform2D parent = m_impl->ActiveTransform();
    m_impl->transformStack.push_back(parent.Then(transform));
    if (m_impl->recording) {
        m_impl->deferredList.PushTransform(transform);
    }
}

void SwCanvas::PopTransform() {
    if (!m_impl || m_impl->transformStack.empty()) return;
    m_impl->transformStack.pop_back();
    if (m_impl->recording) {
        m_impl->deferredList.PopTransform();
    }
}

keel::StringRef SwCanvas::GetBackendName() const noexcept {
    return "GuiKit SwCanvas (Pure C++20 Software)";
}

void SwCanvas::PushClip(Rect clipRect) {
    if (!m_impl) return;
    m_impl->EnsureRootClip();
    const Rect pr = m_impl->ToPxRect(clipRect);
    detail::ClipState next = m_impl->clipStack.back().Clone();
    const detail::ScissorRect add{
        keel::floor_i32(pr.x),
        keel::floor_i32(pr.y),
        keel::ceil_i32(pr.Right()),
        keel::ceil_i32(pr.Bottom())
    };
    next.scissor = next.scissor.Intersect(add);
    m_impl->clipStack.push_back(keel::move(next));
    if (m_impl->recording) {
        m_impl->deferredList.PushClip(clipRect);
    }
}

void SwCanvas::PushRoundedClip(Rect clipRect, keel::f32 cornerRadius) {
    if (!m_impl) return;
    m_impl->EnsureRootClip();
    const Rect pr = m_impl->ToPxRect(clipRect);
    const keel::f32 eff = m_impl->EffScale();
    const keel::f32 rPx = keel::clamp(cornerRadius * eff, 0.0f, keel::min(pr.w, pr.h) * 0.5f);
    detail::ClipState next = m_impl->clipStack.back().Clone();
    const detail::ScissorRect add{
        keel::floor_i32(pr.x),
        keel::floor_i32(pr.y),
        keel::ceil_i32(pr.Right()),
        keel::ceil_i32(pr.Bottom())
    };
    next.scissor = next.scissor.Intersect(add);
    if (rPx > 0.25f) {
        next.roundedMasks.push_back(detail::RoundedClipMask{
            pr.x + pr.w * 0.5f,
            pr.y + pr.h * 0.5f,
            pr.w * 0.5f,
            pr.h * 0.5f,
            rPx
        });
    }
    m_impl->clipStack.push_back(keel::move(next));
    if (m_impl->recording) {
        m_impl->deferredList.PushClip(clipRect, cornerRadius);
    }
}

void SwCanvas::PopClip() {
    if (!m_impl || m_impl->clipStack.size() <= 1u) return;
    m_impl->clipStack.pop_back();
    if (m_impl->recording) {
        m_impl->deferredList.PopClip();
    }
}

Vec2 SwCanvas::MeasureText(keel::StringRef text, keel::f32 fontSize) {
    return MeasureTextStyled(text, fontSize, FontStyle::Regular);
}

Vec2 SwCanvas::MeasureTextStyled(keel::StringRef text, keel::f32 fontSize, FontStyle style) {
#if defined(GUIKIT_SW_HAS_TEXT_ENGINE) && GUIKIT_SW_HAS_TEXT_ENGINE
    if (!m_impl || text.empty() || fontSize <= 0.0f) {
        return {0.0f, fontSize * 1.25f};
    }
    Impl* cache = m_impl->CacheOwner();
    OptionalLock lock(m_impl->replayingTile ? &cache->cacheMutex : nullptr);
    if (!cache->textEngine.IsAvailable()) {
        return {0.0f, fontSize * 1.25f};
    }
    const keel::f32 eff = m_impl->EffScale();
    const Vec2 px = cache->textEngine.MeasureText(text, fontSize * eff, style, m_impl->textSettings.hinting);
    return Vec2(px.x / eff, px.y / eff);
#else
    keel::unused(style);
    return Vec2(keel::as<keel::f32>(text.size()) * fontSize * 0.55f, fontSize * 1.25f);
#endif
}

keel::f32 SwCanvas::GetLineHeight(keel::f32 fontSize) {
#if defined(GUIKIT_SW_HAS_TEXT_ENGINE) && GUIKIT_SW_HAS_TEXT_ENGINE
    if (m_impl && fontSize > 0.0f) {
        Impl* cache = m_impl->CacheOwner();
        OptionalLock lock(m_impl->replayingTile ? &cache->cacheMutex : nullptr);
        if (cache->textEngine.IsAvailable()) {
            const keel::f32 eff = m_impl->EffScale();
            TextEngine::FontMetrics fm{};
            if (cache->textEngine.GetFontMetrics(fontSize * eff, FontStyle::Regular, m_impl->textSettings.hinting, fm)) {
                return fm.lineHeightPx / eff;
            }
        }
    }
#endif
    return fontSize * 1.25f;
}

void SwCanvas::DrawText(keel::StringRef text, Vec2 pos, keel::f32 fontSize, Color color) {
    DrawTextStyled(text, pos, fontSize, color, FontStyle::Regular, 0.0f);
}

void SwCanvas::DrawTextStyled(
    keel::StringRef text,
    Vec2 pos,
    keel::f32 fontSize,
    Color color,
    FontStyle style,
    keel::f32 angleDeg
) {
#if defined(GUIKIT_SW_HAS_TEXT_ENGINE) && GUIKIT_SW_HAS_TEXT_ENGINE
    if (!m_impl || !m_impl->HasTarget() ||
        text.empty() || color.a == 0u || fontSize <= 0.0f) {
        return;
    }
    if (m_impl->recording) {
        m_impl->deferredList.PushTextStyled(text, pos, fontSize, color, style, angleDeg);
        return;
    }
    Impl* cache = m_impl->CacheOwner();
    const keel::f32 eff = m_impl->EffScale();
    const Vec2 pxPos = m_impl->ToPx(pos);
    const keel::f32 scaledSize = fontSize * eff;
    const auto& clip = m_impl->ActiveClipRef();
    const Rect clipPx = clip.scissor.ToRect();
    if (clipPx.w <= 0.0f || clipPx.h <= 0.0f) return;

    if (keel::abs(angleDeg) < 0.05f) {
        bool multiline = false;
        for (keel::usize i = 0u; i < text.size(); ++i) {
            if (text[i] == '\n') {
                multiline = true;
                break;
            }
        }
        if (!multiline) {
            if (pxPos.y - scaledSize * 0.5f - 4.0f >= clipPx.Bottom() ||
                pxPos.y + scaledSize * 2.2f + 4.0f <= clipPx.y ||
                pxPos.x - 4.0f >= clipPx.Right()) {
                return;
            }
        }
    }

    if (keel::abs(angleDeg) < 0.05f && !clip.HasRoundedClip()) {
        OptionalLock lock(m_impl->replayingTile ? &cache->cacheMutex : nullptr);
        if (!cache->textEngine.IsAvailable()) return;
        keel::discard(cache->textEngine.DrawText(
            m_impl->target, m_impl->width, m_impl->height, m_impl->stride,
            text, pxPos.x, pxPos.y, scaledSize, color, style, clipPx, m_impl->textSettings, eff
        ));
        return;
    }

    // Offscreen local patch for rounded clips or rotated text
    keel::u32 pw = 1u;
    keel::u32 ph = 1u;
    {
        OptionalLock lock(m_impl->replayingTile ? &cache->cacheMutex : nullptr);
        if (!cache->textEngine.IsAvailable()) return;
        const Vec2 szPx = cache->textEngine.MeasureText(text, scaledSize, style, m_impl->textSettings.hinting);
        pw = keel::as<keel::u32>(keel::max(1, keel::ceil_i32(szPx.x) + 4));
        ph = keel::as<keel::u32>(keel::max(1, keel::ceil_i32(szPx.y) + 4));
        m_impl->textPatch.resize(keel::as<keel::usize>(pw) * ph);
        keel::mem_zero(m_impl->textPatch.data(), m_impl->textPatch.size() * sizeof(keel::u32));

        TextRenderSettings patchSettings = m_impl->textSettings;
        patchSettings.smoothing = FontSmoothing::Grayscale;
        keel::discard(cache->textEngine.DrawText(
            m_impl->textPatch.data(), pw, ph, pw,
            text, 1.0f, 1.0f, scaledSize, color, style,
            Rect(0.0f, 0.0f, keel::as<keel::f32>(pw), keel::as<keel::f32>(ph)), patchSettings, eff
        ));
    }

    if (keel::abs(angleDeg) < 0.05f) {
        m_impl->BlitPremulImage(
            m_impl->textPatch.data(), pw, ph, pw,
            Rect(pxPos.x - 1.0f, pxPos.y - 1.0f, keel::as<keel::f32>(pw), keel::as<keel::f32>(ph)),
            0.0f, false, color, 255u, true
        );
        return;
    }

    const keel::f32 rad = angleDeg * (keel::kPiF / 180.0f);
    const keel::f32 c = keel::cos(rad);
    const keel::f32 s = keel::sin(rad);
    const keel::f32 wF = keel::as<keel::f32>(pw);
    const keel::f32 hF = keel::as<keel::f32>(ph);
    const keel::f32 cornersX[4] = {0.0f, wF * c, -hF * s, wF * c - hF * s};
    const keel::f32 cornersY[4] = {0.0f, wF * s, hF * c, wF * s + hF * c};
    keel::f32 minX = cornersX[0], maxX = cornersX[0];
    keel::f32 minY = cornersY[0], maxY = cornersY[0];
    for (keel::usize i = 1u; i < 4u; ++i) {
        minX = keel::min(minX, cornersX[i]);
        maxX = keel::max(maxX, cornersX[i]);
        minY = keel::min(minY, cornersY[i]);
        maxY = keel::max(maxY, cornersY[i]);
    }
    const keel::i32 bx0 = keel::max(clip.scissor.x0, keel::floor_i32(pxPos.x + minX) - 1);
    const keel::i32 by0 = keel::max(clip.scissor.y0, keel::floor_i32(pxPos.y + minY) - 1);
    const keel::i32 bx1 = keel::min(clip.scissor.x1, keel::ceil_i32(pxPos.x + maxX) + 1);
    const keel::i32 by1 = keel::min(clip.scissor.y1, keel::ceil_i32(pxPos.y + maxY) + 1);
    for (keel::i32 y = by0; y < by1; ++y) {
        const keel::f32 dy = (keel::as<keel::f32>(y) + 0.5f) - pxPos.y;
        keel::u32* dstRow = m_impl->target + keel::as<keel::usize>(y) * m_impl->stride;
        for (keel::i32 x = bx0; x < bx1; ++x) {
            const keel::f32 dx = (keel::as<keel::f32>(x) + 0.5f) - pxPos.x;
            const keel::f32 sx = dx * c + dy * s;
            const keel::f32 sy = -dx * s + dy * c;
            if (sx < 0.0f || sy < 0.0f || sx >= wF || sy >= hF) continue;
            const keel::u32 px = BilinearSample(m_impl->textPatch.data(), pw, ph, pw, sx / wF, sy / hF);
            if ((px >> 24u) > 0u) {
                clip.BlendPixel(dstRow + x, x, y, px, 255u);
            }
        }
    }
#else
    keel::unused(text, pos, fontSize, color, style, angleDeg);
#endif
}

void SwCanvas::DrawTextBox(
    keel::StringRef text,
    Rect bounds,
    keel::f32 fontSize,
    Color color,
    keel::f32 alignX,
    keel::f32 alignY
) {
    DrawTextBoxStyled(text, bounds, fontSize, color, FontStyle::Regular, alignX, alignY);
}

void SwCanvas::DrawTextBoxStyled(
    keel::StringRef text,
    Rect bounds,
    keel::f32 fontSize,
    Color color,
    FontStyle style,
    keel::f32 alignX,
    keel::f32 alignY
) {
#if defined(GUIKIT_SW_HAS_TEXT_ENGINE) && GUIKIT_SW_HAS_TEXT_ENGINE
    if (!m_impl || !m_impl->HasTarget() ||
        text.empty() || color.a == 0u || fontSize <= 0.0f || bounds.w <= 0.0f || bounds.h <= 0.0f) {
        return;
    }
    if (m_impl->recording) {
        m_impl->deferredList.PushTextBoxStyled(text, bounds, fontSize, color, style, alignX, alignY);
        return;
    }
    Impl* cache = m_impl->CacheOwner();
    const keel::f32 eff = m_impl->EffScale();
    const Rect bPx = m_impl->ToPxRect(bounds);
    const auto& clip = m_impl->ActiveClipRef();
    const Rect clipPx = clip.scissor.ToRect();
    if (clipPx.w <= 0.0f || clipPx.h <= 0.0f) return;
    const keel::f32 padY = keel::max(6.0f, fontSize * eff * 0.75f);
    if (bPx.Bottom() + padY <= clipPx.y || bPx.y - padY >= clipPx.Bottom() ||
        bPx.Right() + 4.0f <= clipPx.x || bPx.x - 4.0f >= clipPx.Right()) {
        return;
    }

    if (!clip.HasRoundedClip()) {
        OptionalLock lock(m_impl->replayingTile ? &cache->cacheMutex : nullptr);
        if (!cache->textEngine.IsAvailable()) return;
        keel::discard(cache->textEngine.DrawTextBox(
            m_impl->target, m_impl->width, m_impl->height, m_impl->stride,
            text, bPx, fontSize * eff, color, style, alignX, alignY, clipPx, m_impl->textSettings, eff
        ));
        return;
    }

    const Vec2 sz = MeasureTextStyled(text, fontSize, style);
    const keel::f32 tx = bounds.x + (bounds.w - sz.x) * alignX;
    const keel::f32 ty = bounds.y + (bounds.h - sz.y) * alignY;
    DrawTextStyled(text, Vec2(tx, ty), fontSize, color, style, 0.0f);
#else
    keel::unused(text, bounds, fontSize, color, style, alignX, alignY);
#endif
}

keel::StringRef SwCanvas::GetTextEngineName() const noexcept {
#if defined(GUIKIT_SW_HAS_TEXT_ENGINE) && GUIKIT_SW_HAS_TEXT_ENGINE
    return TextEngine::BackendName();
#else
    return "None";
#endif
}

bool SwCanvas::SupportsFontHinting() const noexcept {
#if defined(GUIKIT_SW_HAS_TEXT_ENGINE) && GUIKIT_SW_HAS_TEXT_ENGINE
    return true;
#else
    return false;
#endif
}

void SwCanvas::SetTextRenderSettings(const TextRenderSettings& settings) noexcept {
    if (m_impl) m_impl->textSettings = settings;
}

const TextRenderSettings& SwCanvas::GetTextRenderSettings() const noexcept {
    static constexpr TextRenderSettings kDefault{};
    return m_impl ? m_impl->textSettings : kDefault;
}

Vec2 SwCanvas::GetImageSize(keel::StringRef source) {
    if (!m_impl || source.empty()) return {0.0f, 0.0f};
    Impl* cache = m_impl->CacheOwner();
    OptionalLock lock(m_impl->replayingTile ? &cache->cacheMutex : nullptr);
    return cache->imageCache.ProbeSize(source);
}

bool SwCanvas::DrawImage(keel::StringRef source, Rect destRect, keel::f32 cornerRadius, keel::u8 opacity) {
    if (!m_impl || !m_impl->HasTarget() || source.empty() || opacity == 0u ||
        destRect.w <= 0.0f || destRect.h <= 0.0f) {
        return false;
    }
    Impl* cache = m_impl->CacheOwner();
    if (m_impl->recording) {
        const CachedImageEntry* img = cache->imageCache.ResolvePixels(source);
        if (!img || !img->valid || img->width == 0u || img->height == 0u) return false;
        m_impl->deferredList.PushImage(source, destRect, cornerRadius, opacity);
        return true;
    }
    OptionalLock lock(m_impl->replayingTile ? &cache->cacheMutex : nullptr);
    const CachedImageEntry* img = cache->imageCache.ResolvePixels(source);
    if (!img || !img->valid || img->width == 0u || img->height == 0u) return false;

    const keel::f32 eff = m_impl->EffScale();
    m_impl->BlitPremulImage(
        img->pixels.data(), img->width, img->height, img->width,
        m_impl->ToPxRect(destRect), cornerRadius * eff, false, Color(255, 255, 255, 255), opacity, false
    );
    return true;
}

bool SwCanvas::DrawImageMask(keel::StringRef source, Rect destRect, Color tint, keel::f32 cornerRadius) {
    if (!m_impl || !m_impl->HasTarget() || source.empty() || tint.a == 0u ||
        destRect.w <= 0.0f || destRect.h <= 0.0f) {
        return false;
    }
    Impl* cache = m_impl->CacheOwner();
    if (m_impl->recording) {
        const CachedImageEntry* img = cache->imageCache.ResolvePixels(source);
        if (!img || !img->valid || img->width == 0u || img->height == 0u) return false;
        m_impl->deferredList.PushImageMask(source, destRect, tint, cornerRadius);
        return true;
    }
    OptionalLock lock(m_impl->replayingTile ? &cache->cacheMutex : nullptr);
    const CachedImageEntry* img = cache->imageCache.ResolvePixels(source);
    if (!img || !img->valid || img->width == 0u || img->height == 0u) return false;

    const keel::f32 eff = m_impl->EffScale();
    m_impl->BlitPremulImage(
        img->pixels.data(), img->width, img->height, img->width,
        m_impl->ToPxRect(destRect), cornerRadius * eff, true, tint, 255u, false
    );
    return true;
}

bool SwCanvas::DrawPixels(PixelRef pixels, Rect destRect, keel::f32 cornerRadius, keel::u8 opacity) {
    if (!m_impl || !m_impl->HasTarget() || pixels.Empty() || opacity == 0u ||
        destRect.w <= 0.0f || destRect.h <= 0.0f) {
        return false;
    }
    if (m_impl->recording) {
        m_impl->deferredList.PushPixels(pixels, destRect, cornerRadius, opacity, true);
        return true;
    }
    const keel::f32 eff = m_impl->EffScale();
    m_impl->BlitPremulImage(
        pixels.Flat().data(), pixels.Width(), pixels.Height(), pixels.Width(),
        m_impl->ToPxRect(destRect), cornerRadius * eff, false, Color(255, 255, 255, 255), opacity, false
    );
    return true;
}

bool SwCanvas::IsCachedPixelsValid(
    keel::u64 cacheKey,
    keel::u64 generation,
    keel::u32 width,
    keel::u32 height
) const noexcept {
    if (!m_impl || cacheKey == 0u) return false;
    const Impl* cache = m_impl->CacheOwner();
    OptionalLock lock(m_impl->replayingTile ? &cache->cacheMutex : nullptr);
    for (keel::usize i = 0u; i < cache->pixelCache.size(); ++i) {
        const CachedPixelsEntry& e = cache->pixelCache[i];
        if (e.cacheKey == cacheKey && e.generation == generation) {
            if (width != 0u && e.widthPx != width) return false;
            if (height != 0u && e.heightPx != height) return false;
            return !e.premulPixels.empty();
        }
    }
    return false;
}

bool SwCanvas::DrawCachedPixels(
    keel::u64 cacheKey,
    keel::u64 generation,
    PixelRef pixels,
    Rect destRect,
    keel::f32 cornerRadius,
    keel::u8 opacity
) {
    if (!m_impl || !m_impl->HasTarget() || opacity == 0u ||
        destRect.w <= 0.0f || destRect.h <= 0.0f) {
        return false;
    }
    if (cacheKey == 0u) {
        return DrawPixels(pixels, destRect, cornerRadius, opacity);
    }

    Impl* cache = m_impl->CacheOwner();
    const keel::u32* cachedData = nullptr;
    keel::u32 cachedW = 0u;
    keel::u32 cachedH = 0u;
    bool cachedAllOpaque = false;

    {
        OptionalLock lock(m_impl->replayingTile ? &cache->cacheMutex : nullptr);
        keel::usize matchIdx = keel::kInvalidIndex;
        for (keel::usize i = 0u; i < cache->pixelCache.size(); ++i) {
            if (cache->pixelCache[i].cacheKey == cacheKey) {
                matchIdx = i;
                break;
            }
        }

        const bool wantHit = (matchIdx != keel::kInvalidIndex) &&
                             (cache->pixelCache[matchIdx].generation == generation) &&
                             (pixels.Empty() ||
                              (cache->pixelCache[matchIdx].widthPx == pixels.Width() &&
                               cache->pixelCache[matchIdx].heightPx == pixels.Height()));

        if (wantHit) {
            CachedPixelsEntry& e = cache->pixelCache[matchIdx];
            e.lastUsedFrame = cache->frameCounter;
            cachedData = e.premulPixels.data();
            cachedW = e.widthPx;
            cachedH = e.heightPx;
            cachedAllOpaque = e.allOpaque;
        } else {
            if (pixels.Empty()) {
                return false;
            }
            const keel::u32 w = pixels.Width();
            const keel::u32 h = pixels.Height();
            const auto countOpt = keel::checked_mul(keel::as<keel::usize>(w), keel::as<keel::usize>(h));
            if (!countOpt || *countOpt == 0u) {
                return false;
            }
            const keel::usize count = *countOpt;
            const keel::usize newBytes = count * sizeof(keel::u32);

            if (matchIdx == keel::kInvalidIndex) {
                // Evict oldest unused LRU entry if over count/byte budget (never evict current-frame entries)
                while (cache->pixelCache.size() >= Impl::kMaxCachedPixels ||
                       (cache->pixelCacheBytes + newBytes > Impl::kMaxCachedPixelBytes && !cache->pixelCache.empty())) {
                    keel::usize victim = keel::kInvalidIndex;
                    for (keel::usize i = 0u; i < cache->pixelCache.size(); ++i) {
                        if (cache->pixelCache[i].lastUsedFrame == cache->frameCounter) continue;
                        if (victim == keel::kInvalidIndex ||
                            cache->pixelCache[i].lastUsedFrame < cache->pixelCache[victim].lastUsedFrame) {
                            victim = i;
                        }
                    }
                    if (victim == keel::kInvalidIndex) break;
                    cache->pixelCacheBytes -= cache->pixelCache[victim].premulPixels.size() * sizeof(keel::u32);
                    cache->pixelCache.erase(victim);
                }
                cache->pixelCache.push_back(CachedPixelsEntry{});
                matchIdx = cache->pixelCache.size() - 1u;
            } else {
                const keel::usize oldBytes = cache->pixelCache[matchIdx].premulPixels.size() * sizeof(keel::u32);
                cache->pixelCacheBytes = (cache->pixelCacheBytes >= oldBytes) ? (cache->pixelCacheBytes - oldBytes) : 0u;
            }

            CachedPixelsEntry& e = cache->pixelCache[matchIdx];
            e.cacheKey = cacheKey;
            e.generation = generation;
            e.widthPx = w;
            e.heightPx = h;
            e.lastUsedFrame = cache->frameCounter;
            e.premulPixels.resize(count);
            bool allOpaque = true;
            for (keel::u32 row = 0u; row < h; ++row) {
                const keel::u32* srcRow = pixels.Row(row).data();
                keel::u32* dstRow = e.premulPixels.data() + keel::as<keel::usize>(row) * w;
#if defined(GUIKIT_SW_WITH_HIGHWAY) && GUIKIT_SW_WITH_HIGHWAY
                if (!detail::PremultiplyRowAbgrHwy(srcRow, dstRow, w)) {
                    allOpaque = false;
                }
#else
                for (keel::u32 x = 0u; x < w; ++x) {
                    const keel::u32 s = srcRow[x];
                    if ((s & 0xFF000000u) == 0xFF000000u) {
                        dstRow[x] = s;
                    } else {
                        allOpaque = false;
                        dstRow[x] = detail::PremultiplyColor(Color(
                            keel::as<keel::u8>(s & 0xFFu),
                            keel::as<keel::u8>((s >> 8u) & 0xFFu),
                            keel::as<keel::u8>((s >> 16u) & 0xFFu),
                            keel::as<keel::u8>((s >> 24u) & 0xFFu)
                        ));
                    }
                }
#endif
            }
            e.allOpaque = allOpaque;
            cache->pixelCacheBytes += newBytes;
            cachedData = e.premulPixels.data();
            cachedW = e.widthPx;
            cachedH = e.heightPx;
            cachedAllOpaque = e.allOpaque;
        }
    }

    if (m_impl->recording) {
        // Zero-copy deferred replay: cached premultiplied pixels are already stored in `cache->pixelCache`
        // and protected from eviction for the duration of `frameCounter`.
        m_impl->deferredList.PushCachedPixels(cacheKey, generation, PixelRef{}, destRect, cornerRadius, opacity, false);
        return true;
    }

    if (!cachedData || cachedW == 0u || cachedH == 0u) return false;
    const keel::f32 eff = m_impl->EffScale();
    m_impl->BlitPremulImage(
        cachedData, cachedW, cachedH, cachedW,
        m_impl->ToPxRect(destRect), cornerRadius * eff, false,
        Color(255, 255, 255, 255), opacity, true, cachedAllOpaque
    );
    return true;
}

void SwCanvas::SetParallelExecutor(ParallelTileFn fn, void* userCtx, keel::u32 workerCount) noexcept {
    if (!m_impl) return;
    if (m_impl->recording) {
        m_impl->FlushDeferred(*this);
    }
    m_impl->parallelFn = fn;
    m_impl->parallelUserCtx = userCtx;
    m_impl->parallelWorkers = (fn != nullptr && workerCount > 1u) ? workerCount : 1u;
}

void SwCanvas::TrimCaches() noexcept {
    if (!m_impl) return;
    if (m_impl->recording) {
        m_impl->FlushDeferred(*this);
    }
#if defined(GUIKIT_SW_HAS_TEXT_ENGINE) && GUIKIT_SW_HAS_TEXT_ENGINE
    m_impl->textEngine.TrimCaches();
#endif
    m_impl->imageCache.Clear();
    m_impl->layerCache.clear();
    m_impl->layerCacheBytes = 0u;
    m_impl->pixelCache.clear();
    m_impl->pixelCacheBytes = 0u;
    m_impl->depthBuffer.clear();
    m_impl->deferredIntervals.clear();
    m_impl->tileHasWorkScratch.clear();
    m_impl->replayScratchPath.Clear();
    m_impl->tileWorkers.clear();
    m_impl->idleWorkers.clear();
}

bool SwCanvas::ReadPixelsRgba(
    keel::u32 x,
    keel::u32 y,
    keel::u32 w,
    keel::u32 h,
    keel::MutArrayRef<keel::u32> outRgba
) {
    if (!m_impl || !m_impl->HasTarget() || w == 0u || h == 0u) return false;
    if (x >= m_impl->width || y >= m_impl->height) return false;
    const keel::u32 cw = keel::min(w, m_impl->width - x);
    const keel::u32 ch = keel::min(h, m_impl->height - y);
    const keel::usize needed = keel::as<keel::usize>(cw) * keel::as<keel::usize>(ch);
    if (outRgba.size() < needed) return false;
    if (m_impl->recording) m_impl->FlushDeferred(*this);
    for (keel::u32 row = 0u; row < ch; ++row) {
        const keel::u32* src = m_impl->target + keel::as<keel::usize>(y + row) * m_impl->stride + x;
        keel::u32* dst = outRgba.data() + keel::as<keel::usize>(row) * cw;
        for (keel::u32 col = 0u; col < cw; ++col) {
            const keel::u32 px = src[col];
            const keel::u32 a = (px >> 24u) & 0xFFu;
            if (a == 255u || a == 0u) {
                dst[col] = px;
            } else {
                const keel::u32 r = keel::min<keel::u32>(255u, ((px & 0xFFu) * 255u + (a >> 1u)) / a);
                const keel::u32 g = keel::min<keel::u32>(255u, (((px >> 8u) & 0xFFu) * 255u + (a >> 1u)) / a);
                const keel::u32 b = keel::min<keel::u32>(255u, (((px >> 16u) & 0xFFu) * 255u + (a >> 1u)) / a);
                dst[col] = (a << 24u) | (b << 16u) | (g << 8u) | r;
            }
        }
    }
    return true;
}

keel::UniquePtr<ICanvas> CreateSwCanvas(bool loadDefaultFonts) {
    return keel::make_unique<SwCanvas>(loadDefaultFonts);
}

void RegisterSwVectorBackend() noexcept {
    RegisterDefaultVectorCanvasFactory(&CreateSwCanvas);
}

} // namespace guikit::sw
