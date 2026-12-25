#include "guikit/sw/sw_internal.hpp"
#include "guikit/sw/sw_simd.hpp"

namespace guikit::sw {

namespace {

void FlattenCubicRecursive(
    keel::Array<PathPoint>& out,
    keel::f32 x0, keel::f32 y0,
    keel::f32 x1, keel::f32 y1,
    keel::f32 x2, keel::f32 y2,
    keel::f32 x3, keel::f32 y3,
    keel::f32 tolSq,
    keel::u32 depth
) {
    const keel::f32 dx = x3 - x0;
    const keel::f32 dy = y3 - y0;
    const keel::f32 d1 = keel::abs((x1 - x3) * dy - (y1 - y3) * dx);
    const keel::f32 d2 = keel::abs((x2 - x3) * dy - (y2 - y3) * dx);
    const keel::f32 flatCheck = (d1 + d2) * (d1 + d2);
    const keel::f32 segLenSq = dx * dx + dy * dy;

    if (depth >= 8u || flatCheck <= tolSq * keel::max(1.0f, segLenSq)) {
        out.push_back(PathPoint{x3, y3});
        return;
    }

    const keel::f32 x01 = (x0 + x1) * 0.5f;
    const keel::f32 y01 = (y0 + y1) * 0.5f;
    const keel::f32 x12 = (x1 + x2) * 0.5f;
    const keel::f32 y12 = (y1 + y2) * 0.5f;
    const keel::f32 x23 = (x2 + x3) * 0.5f;
    const keel::f32 y23 = (y2 + y3) * 0.5f;
    const keel::f32 x012 = (x01 + x12) * 0.5f;
    const keel::f32 y012 = (y01 + y12) * 0.5f;
    const keel::f32 x123 = (x12 + x23) * 0.5f;
    const keel::f32 y123 = (y12 + y23) * 0.5f;
    const keel::f32 xm = (x012 + x123) * 0.5f;
    const keel::f32 ym = (y012 + y123) * 0.5f;

    FlattenCubicRecursive(out, x0, y0, x01, y01, x012, y012, xm, ym, tolSq, depth + 1u);
    FlattenCubicRecursive(out, xm, ym, x123, y123, x23, y23, x3, y3, tolSq, depth + 1u);
}

[[nodiscard]] inline keel::f32 EdgeFn(
    keel::f32 ax, keel::f32 ay,
    keel::f32 bx, keel::f32 by,
    keel::f32 px, keel::f32 py
) noexcept {
    return (px - ax) * (by - ay) - (py - ay) * (bx - ax);
}

} // namespace

void SwCanvas::Impl::FillSubpathsAA(
    keel::ArrayRef<PathSubpath> subpaths,
    keel::ArrayRef<PathPoint> pts,
    FillRule rule,
    Color color
) {
    if (!HasTarget() || color.a == 0u || subpaths.empty() || pts.empty()) return;

    edges.clear();
    keel::f32 minX = keel::Limits<keel::f32>::kMax;
    keel::f32 minY = keel::Limits<keel::f32>::kMax;
    keel::f32 maxX = -keel::Limits<keel::f32>::kMax;
    keel::f32 maxY = -keel::Limits<keel::f32>::kMax;

    for (keel::usize si = 0u; si < subpaths.size(); ++si) {
        const PathSubpath& sp = subpaths[si];
        if (sp.count < 2u || sp.start + sp.count > pts.size()) continue;
        for (keel::usize i = 0u; i < sp.count; ++i) {
            const PathPoint& a = pts[sp.start + i];
            const PathPoint& b = (i + 1u < sp.count) ? pts[sp.start + i + 1u] : pts[sp.start];
            if (keel::abs(a.y - b.y) < 1e-6f) continue;

            minX = keel::min(minX, keel::min(a.x, b.x));
            minY = keel::min(minY, keel::min(a.y, b.y));
            maxX = keel::max(maxX, keel::max(a.x, b.x));
            maxY = keel::max(maxY, keel::max(a.y, b.y));

            if (a.y < b.y) {
                edges.push_back(PathEdge{a.x, a.y, b.x, b.y, 1.0f});
            } else {
                edges.push_back(PathEdge{b.x, b.y, a.x, a.y, -1.0f});
            }
        }
    }

    if (edges.empty()) return;

    const auto& clip = ActiveClipRef();
    const keel::i32 bx0 = keel::max(clip.scissor.x0, keel::floor_i32(minX) - 1);
    const keel::i32 by0 = keel::max(clip.scissor.y0, keel::floor_i32(minY) - 1);
    const keel::i32 bx1 = keel::min(clip.scissor.x1, keel::ceil_i32(maxX) + 1);
    const keel::i32 by1 = keel::min(clip.scissor.y1, keel::ceil_i32(maxY) + 1);
    if (bx0 >= bx1 || by0 >= by1) return;

    const keel::usize spanW = keel::as<keel::usize>(bx1 - bx0);
    scanCover.resize(spanW + 1u);
    scanArea.resize(spanW + 1u);
    const keel::u32 srcPremul = detail::PremultiplyColor(color);

    // Analytic signed-trapezoid coverage rasterizer (FreeType smooth / STB-inspired exact AA)
    for (keel::i32 y = by0; y < by1; ++y) {
        keel::mem_zero(scanCover.data(), (spanW + 1u) * sizeof(keel::f32));
        keel::mem_zero(scanArea.data(), (spanW + 1u) * sizeof(keel::f32));

        const keel::f32 scanY0 = keel::as<keel::f32>(y);
        const keel::f32 scanY1 = scanY0 + 1.0f;

        for (keel::usize ei = 0u; ei < edges.size(); ++ei) {
            const PathEdge& e = edges[ei];
            if (e.y1 <= scanY0 || e.y0 >= scanY1) continue;

            const keel::f32 sy0 = keel::max(e.y0, scanY0);
            const keel::f32 sy1 = keel::min(e.y1, scanY1);
            const keel::f32 dyFull = e.y1 - e.y0;
            const keel::f32 invDy = 1.0f / dyFull;
            const keel::f32 dxdy = (e.x1 - e.x0) * invDy;
            const keel::f32 sx0 = e.x0 + (sy0 - e.y0) * dxdy;
            const keel::f32 sx1 = e.x0 + (sy1 - e.y0) * dxdy;
            const keel::f32 dir = e.dir;

            const keel::f32 xMinSeg = keel::min(sx0, sx1) - keel::as<keel::f32>(bx0);
            const keel::f32 xMaxSeg = keel::max(sx0, sx1) - keel::as<keel::f32>(bx0);
            const keel::f32 stepDy = sy1 - sy0;

            keel::i32 ix0 = keel::floor_i32(xMinSeg);
            keel::i32 ix1 = keel::floor_i32(xMaxSeg);

            if (ix0 == ix1) {
                const keel::f32 d = dir * stepDy;
                const keel::f32 xm = 0.5f * (xMinSeg + xMaxSeg) - keel::as<keel::f32>(ix0);
                if (ix0 < 0) {
                    scanCover[0] += d;
                } else if (keel::as<keel::usize>(ix0) < spanW) {
                    const keel::usize idx = keel::as<keel::usize>(ix0);
                    scanCover[idx] += d;
                    scanArea[idx] += d * xm;
                }
            } else {
                const keel::f32 segSpan = keel::max(1e-6f, xMaxSeg - xMinSeg);
                const keel::f32 dydx = stepDy / segSpan;
                keel::f32 curY = 0.0f;
                for (keel::i32 ix = ix0; ix <= ix1; ++ix) {
                    const keel::f32 px0 = keel::max(xMinSeg, keel::as<keel::f32>(ix));
                    const keel::f32 px1 = keel::min(xMaxSeg, keel::as<keel::f32>(ix + 1));
                    const keel::f32 subDx = px1 - px0;
                    const keel::f32 subDy = subDx * dydx;
                    const keel::f32 d = dir * subDy;
                    curY += subDy;
                    keel::unused(curY);
                    if (ix < 0) {
                        scanCover[0] += d;
                    } else if (keel::as<keel::usize>(ix) < spanW) {
                        const keel::usize idx = keel::as<keel::usize>(ix);
                        const keel::f32 midFrac = 0.5f * ((px0 - keel::as<keel::f32>(ix)) + (px1 - keel::as<keel::f32>(ix)));
                        scanCover[idx] += d;
                        scanArea[idx] += d * midFrac;
                    }
                }
            }
        }

        keel::u32* row = target + keel::as<keel::usize>(y) * stride;
#if defined(GUIKIT_SW_WITH_HIGHWAY) && GUIKIT_SW_WITH_HIGHWAY
        if (!clip.HasRoundedClip()) {
            if (rule == FillRule::EvenOdd) {
                detail::CommitScanlineCoverageEvenOddHwy(row, bx0, scanCover.data(), scanArea.data(), spanW, srcPremul);
            } else {
                detail::CommitScanlineCoverageNonZeroHwy(row, bx0, scanCover.data(), scanArea.data(), spanW, srcPremul);
            }
            continue;
        }
#endif
        keel::f32 accum = 0.0f;
        for (keel::usize i = 0u; i < spanW; ++i) {
            const keel::f32 c = scanCover[i];
            const keel::f32 a = scanArea[i];
            const keel::f32 rawW = accum + (c - a);
            accum += c;

            keel::f32 covF = 0.0f;
            if (rule == FillRule::EvenOdd) {
                const keel::f32 absW = keel::abs(rawW);
                const keel::f32 mod2 = absW - 2.0f * keel::floor(absW * 0.5f);
                covF = (mod2 > 1.0f) ? (2.0f - mod2) : mod2;
            } else {
                covF = keel::clamp(keel::abs(rawW), 0.0f, 1.0f);
            }
            const keel::u32 cov = keel::as<keel::u32>(keel::round_i32(covF * 255.0f));
            if (cov > 0u) {
                const keel::i32 px = bx0 + keel::as<keel::i32>(i);
                clip.BlendPixel(row + px, px, y, srcPremul, cov);
            }
        }
    }
}

void SwCanvas::Impl::StrokeSubpathsAA(
    keel::ArrayRef<PathSubpath> subpaths,
    keel::ArrayRef<PathPoint> pts,
    keel::f32 widthPx,
    bool dashed,
    keel::f32 dashOnPx,
    keel::f32 dashOffPx,
    Color color
) {
    if (!HasTarget() || color.a == 0u || widthPx <= 0.0f) return;
    const keel::f32 halfW = keel::max(0.45f, widthPx * 0.5f);
    const keel::f32 onLen = keel::max(1.0f, dashOnPx);
    const keel::f32 offLen = keel::max(0.5f, dashOffPx);
    const keel::f32 cycle = onLen + offLen;

    // Reuse scratch contour buffers across calls (zero per-stroke heap churn).
    strokeContourPts.clear();
    strokeContourSubs.clear();

    auto emitSegmentQuad = [&](PathPoint a, PathPoint b) {
        const keel::f32 dx = b.x - a.x;
        const keel::f32 dy = b.y - a.y;
        const keel::f32 len = keel::sqrt(dx * dx + dy * dy);
        if (len < 1e-4f) return;
        const keel::f32 nx = (-dy / len) * halfW;
        const keel::f32 ny = (dx / len) * halfW;
        const keel::usize start = strokeContourPts.size();
        strokeContourPts.push_back(PathPoint{a.x + nx, a.y + ny});
        strokeContourPts.push_back(PathPoint{b.x + nx, b.y + ny});
        strokeContourPts.push_back(PathPoint{b.x - nx, b.y - ny});
        strokeContourPts.push_back(PathPoint{a.x - nx, a.y - ny});
        strokeContourSubs.push_back(PathSubpath{start, 4u, true});
    };

    // Precomputed 12-gon unit circle with +1.0f screen-space winding matching emitSegmentQuad
    // so NonZero merges overlapping segment quads and round joins seamlessly (zero double-alpha).
    auto emitRoundJoinDisk = [&](PathPoint center) {
        static constexpr keel::usize kSegs = 12u;
        static constexpr keel::f32 kUnitCos[kSegs] = {
            1.0f, 0.86602540f, 0.5f, 0.0f, -0.5f, -0.86602540f,
            -1.0f, -0.86602540f, -0.5f, 0.0f, 0.5f, 0.86602540f
        };
        static constexpr keel::f32 kUnitSin[kSegs] = {
            0.0f, 0.5f, 0.86602540f, 1.0f, 0.86602540f, 0.5f,
            0.0f, -0.5f, -0.86602540f, -1.0f, -0.86602540f, -0.5f
        };
        const keel::usize start = strokeContourPts.size();
        for (keel::usize k = 0u; k < kSegs; ++k) {
            strokeContourPts.push_back(PathPoint{
                center.x + halfW * kUnitCos[k],
                center.y - halfW * kUnitSin[k]
            });
        }
        strokeContourSubs.push_back(PathSubpath{start, kSegs, true});
    };

    const bool emitJoins = !dashed && (halfW >= 0.85f);

    for (keel::usize si = 0u; si < subpaths.size(); ++si) {
        const PathSubpath& sp = subpaths[si];
        if (sp.count < 2u || sp.start + sp.count > pts.size()) continue;

        const keel::usize segCount = sp.closed ? sp.count : (sp.count - 1u);
        keel::f32 dashDist = 0.0f;
        for (keel::usize i = 0u; i < segCount; ++i) {
            const PathPoint a = pts[sp.start + i];
            const PathPoint b = (i + 1u < sp.count) ? pts[sp.start + i + 1u] : pts[sp.start];
            if (!dashed) {
                emitSegmentQuad(a, b);
                if (emitJoins && (sp.closed || i > 0u)) {
                    emitRoundJoinDisk(a);
                }
                continue;
            }
            const keel::f32 dx = b.x - a.x;
            const keel::f32 dy = b.y - a.y;
            const keel::f32 segLen = keel::sqrt(dx * dx + dy * dy);
            if (segLen < 1e-4f) continue;

            keel::f32 traveled = 0.0f;
            while (traveled < segLen) {
                const keel::f32 inCycle = dashDist - cycle * keel::floor(dashDist / cycle);
                const bool drawing = (inCycle < onLen);
                const keel::f32 phaseRemain = drawing ? (onLen - inCycle) : (cycle - inCycle);
                const keel::f32 step = keel::min(segLen - traveled, phaseRemain);
                if (drawing && step > 1e-4f) {
                    const keel::f32 t0 = traveled / segLen;
                    const keel::f32 t1 = (traveled + step) / segLen;
                    emitSegmentQuad(
                        PathPoint{a.x + dx * t0, a.y + dy * t0},
                        PathPoint{a.x + dx * t1, a.y + dy * t1}
                    );
                }
                traveled += step;
                dashDist += step;
            }
        }
    }

    if (!strokeContourSubs.empty()) {
        // NonZero merge prevents double-alpha at join/overlap seams on translucent strokes
        FillSubpathsAA(strokeContourSubs.as_ref(), strokeContourPts.as_ref(), FillRule::NonZero, color);
    }
}

void SwCanvas::DrawPath(const VectorPath& path, const PathPaint& paint) {
    if (!m_impl || !m_impl->HasTarget() || path.Empty()) return;
    if (m_impl->recording) {
        m_impl->deferredList.PushPath(path, paint);
        return;
    }
    const bool doFill = paint.renderFill && paint.fillColor.a > 0u;
    const bool doStroke = paint.renderStroke && paint.strokeColor.a > 0u && paint.strokeWidthPx > 0.0f;
    if (!doFill && !doStroke) return;

    const Transform2D xform = m_impl->ActiveTransform();
    const auto& preClip = m_impl->ActiveClipRef();
    if (!path.points.empty()) {
        keel::f32 minX = path.points[0].x;
        keel::f32 maxX = minX;
        keel::f32 minY = path.points[0].y;
        keel::f32 maxY = minY;
        for (keel::usize i = 1u; i < path.points.size(); ++i) {
            minX = keel::min(minX, path.points[i].x);
            maxX = keel::max(maxX, path.points[i].x);
            minY = keel::min(minY, path.points[i].y);
            maxY = keel::max(maxY, path.points[i].y);
        }
        const keel::f32 padPx = (doStroke ? paint.strokeWidthPx * 0.5f * xform.scale : 0.0f) + 3.0f;
        const Vec2 pMin = xform.Apply(Vec2{minX, minY});
        const Vec2 pMax = xform.Apply(Vec2{maxX, maxY});
        if (pMax.y + padPx < keel::as<keel::f32>(preClip.scissor.y0) ||
            pMin.y - padPx >= keel::as<keel::f32>(preClip.scissor.y1) ||
            pMax.x + padPx < keel::as<keel::f32>(preClip.scissor.x0) ||
            pMin.x - padPx >= keel::as<keel::f32>(preClip.scissor.x1)) {
            return;
        }
    }
    m_impl->pathPts.clear();
    m_impl->pathSubpaths.clear();

    keel::usize ptIdx = 0u;
    const keel::usize numPts = path.points.size();
    bool hasSub = false;
    keel::usize subStart = 0u;
    PathPoint curPt{};
    PathPoint startPt{};

    auto flushSub = [&](bool closed) {
        if (!hasSub) return;
        const keel::usize count = m_impl->pathPts.size() - subStart;
        if (count >= 2u) {
            m_impl->pathSubpaths.push_back(PathSubpath{subStart, count, closed});
        }
        hasSub = false;
    };

    static constexpr keel::f32 kTolSq = 0.25f * 0.25f;
    for (PathVerb verb : path.verbs) {
        switch (verb) {
            case PathVerb::MoveTo:
                if (ptIdx < numPts) {
                    flushSub(false);
                    const Vec2 tp = xform.Apply(path.points[ptIdx++]);
                    subStart = m_impl->pathPts.size();
                    curPt = PathPoint{tp.x, tp.y};
                    startPt = curPt;
                    m_impl->pathPts.push_back(curPt);
                    hasSub = true;
                }
                break;
            case PathVerb::LineTo:
                if (ptIdx < numPts) {
                    const Vec2 tp = xform.Apply(path.points[ptIdx++]);
                    if (!hasSub) {
                        subStart = m_impl->pathPts.size();
                        startPt = PathPoint{tp.x, tp.y};
                        hasSub = true;
                    }
                    curPt = PathPoint{tp.x, tp.y};
                    m_impl->pathPts.push_back(curPt);
                }
                break;
            case PathVerb::CubicTo:
                if (ptIdx + 2u < numPts) {
                    const Vec2 c1 = xform.Apply(path.points[ptIdx]);
                    const Vec2 c2 = xform.Apply(path.points[ptIdx + 1u]);
                    const Vec2 p3 = xform.Apply(path.points[ptIdx + 2u]);
                    ptIdx += 3u;
                    if (!hasSub) {
                        subStart = m_impl->pathPts.size();
                        startPt = PathPoint{p3.x, p3.y};
                        m_impl->pathPts.push_back(startPt);
                        curPt = startPt;
                        hasSub = true;
                    } else {
                        FlattenCubicRecursive(
                            m_impl->pathPts,
                            curPt.x, curPt.y,
                            c1.x, c1.y,
                            c2.x, c2.y,
                            p3.x, p3.y,
                            kTolSq,
                            0u
                        );
                        curPt = PathPoint{p3.x, p3.y};
                    }
                }
                break;
            case PathVerb::Close:
                flushSub(true);
                curPt = startPt;
                break;
        }
    }
    flushSub(false);

    if (doFill) {
        m_impl->FillSubpathsAA(m_impl->pathSubpaths.as_ref(), m_impl->pathPts.as_ref(), paint.fillRule, paint.fillColor);
    }
    if (doStroke) {
        m_impl->StrokeSubpathsAA(
            m_impl->pathSubpaths.as_ref(),
            m_impl->pathPts.as_ref(),
            paint.strokeWidthPx * xform.scale,
            paint.dashed,
            paint.dashOnPx * xform.scale,
            paint.dashOffPx * xform.scale,
            paint.strokeColor
        );
    }
}

void SwCanvas::Impl::RasterizeTriangleGouraud(
    Vec2 p0, Color c0,
    Vec2 p1, Color c1,
    Vec2 p2, Color c2,
    bool withDepth,
    keel::f32 z0, keel::f32 z1, keel::f32 z2,
    bool writeDepth
) {
    if (!HasTarget()) return;
    keel::f32 area = EdgeFn(p0.x, p0.y, p1.x, p1.y, p2.x, p2.y);
    if (keel::abs(area) < 1e-4f) return;

    // Force consistent positive orientation
    if (area < 0.0f) {
        keel::swap(p1, p2);
        keel::swap(c1, c2);
        keel::swap(z1, z2);
        area = -area;
    }

    const auto& clip = ActiveClipRef();
    const keel::i32 x0 = keel::max(clip.scissor.x0, keel::floor_i32(keel::min(p0.x, keel::min(p1.x, p2.x))) - 1);
    const keel::i32 y0 = keel::max(clip.scissor.y0, keel::floor_i32(keel::min(p0.y, keel::min(p1.y, p2.y))) - 1);
    const keel::i32 x1 = keel::min(clip.scissor.x1, keel::ceil_i32(keel::max(p0.x, keel::max(p1.x, p2.x))) + 1);
    const keel::i32 y1 = keel::min(clip.scissor.y1, keel::ceil_i32(keel::max(p0.y, keel::max(p1.y, p2.y))) + 1);
    if (x0 >= x1 || y0 >= y1) return;

    const keel::f32 invArea = 1.0f / area;
    const keel::f32 e0Len = keel::max(1.0f, keel::sqrt((p2.x - p1.x) * (p2.x - p1.x) + (p2.y - p1.y) * (p2.y - p1.y)));
    const keel::f32 e1Len = keel::max(1.0f, keel::sqrt((p0.x - p2.x) * (p0.x - p2.x) + (p0.y - p2.y) * (p0.y - p2.y)));
    const keel::f32 e2Len = keel::max(1.0f, keel::sqrt((p1.x - p0.x) * (p1.x - p0.x) + (p1.y - p0.y) * (p1.y - p0.y)));
    const keel::f32 invE0 = 1.0f / e0Len;
    const keel::f32 invE1 = 1.0f / e1Len;
    const keel::f32 invE2 = 1.0f / e2Len;

    const bool solidColor = (c0 == c1 && c1 == c2);
    const keel::u32 solidPremul = solidColor ? detail::PremultiplyColor(c0) : 0u;
    const bool useDepthBuf = withDepth && depthBuffer.size() >= keel::as<keel::usize>(width) * height;
#if defined(GUIKIT_SW_WITH_HIGHWAY) && GUIKIT_SW_WITH_HIGHWAY
    const bool useHwy2D = !useDepthBuf && !clip.HasRoundedClip();
#endif

    for (keel::i32 y = y0; y < y1; ++y) {
        const keel::f32 py = keel::as<keel::f32>(y) + 0.5f;
        keel::u32* row = target + keel::as<keel::usize>(y) * stride;
#if defined(GUIKIT_SW_WITH_HIGHWAY) && GUIKIT_SW_WITH_HIGHWAY
        if (useHwy2D) {
            detail::RasterizeTriangle2DRowHwy(
                row, x0, x1, py,
                p0.x, p0.y, p1.x, p1.y, p2.x, p2.y,
                invArea, invE0, invE1, invE2,
                solidColor, solidPremul,
                keel::as<keel::f32>(c0.r), keel::as<keel::f32>(c0.g), keel::as<keel::f32>(c0.b), keel::as<keel::f32>(c0.a),
                keel::as<keel::f32>(c1.r), keel::as<keel::f32>(c1.g), keel::as<keel::f32>(c1.b), keel::as<keel::f32>(c1.a),
                keel::as<keel::f32>(c2.r), keel::as<keel::f32>(c2.g), keel::as<keel::f32>(c2.b), keel::as<keel::f32>(c2.a)
            );
            continue;
        }
#endif
        keel::f32* zRow = useDepthBuf ? (depthBuffer.data() + keel::as<keel::usize>(y) * width) : nullptr;
        for (keel::i32 x = x0; x < x1; ++x) {
            const keel::f32 px = keel::as<keel::f32>(x) + 0.5f;
            const keel::f32 w0 = EdgeFn(p1.x, p1.y, p2.x, p2.y, px, py);
            const keel::f32 w1 = EdgeFn(p2.x, p2.y, p0.x, p0.y, px, py);
            const keel::f32 w2 = EdgeFn(p0.x, p0.y, p1.x, p1.y, px, py);

            // Pixel-accurate signed edge distance AA (1px ramp)
            const keel::f32 d0 = w0 * invE0;
            const keel::f32 d1 = w1 * invE1;
            const keel::f32 d2 = w2 * invE2;
            const keel::f32 minD = keel::min(d0, keel::min(d1, d2));
            if (minD <= -0.5f) continue;

            const keel::f32 covF = keel::clamp(minD + 0.5f, 0.0f, 1.0f);
            const keel::u32 cov = keel::as<keel::u32>(keel::round_i32(covF * 255.0f));
            if (cov == 0u) continue;

            const keel::f32 b0 = keel::clamp(w0 * invArea, 0.0f, 1.0f);
            const keel::f32 b1 = keel::clamp(w1 * invArea, 0.0f, 1.0f);
            const keel::f32 b2 = keel::clamp(w2 * invArea, 0.0f, 1.0f);

            if (useDepthBuf) {
                const keel::f32 z = b0 * z0 + b1 * z1 + b2 * z2;
                // Larger depth = closer to observer (per i_canvas.hpp)
                if (z < zRow[x] - 1e-5f) continue;
                if (writeDepth && cov >= 128u) {
                    zRow[x] = z;
                }
            }

            if (solidColor) {
                clip.BlendPixel(row + x, x, y, solidPremul, cov);
            } else {
                const keel::f32 invSum = 1.0f / keel::max(1e-5f, b0 + b1 + b2);
                const keel::f32 n0 = b0 * invSum;
                const keel::f32 n1 = b1 * invSum;
                const keel::f32 n2 = b2 * invSum;
                const Color interp(
                    keel::as<keel::u8>(keel::clamp(keel::round_i32(n0 * c0.r + n1 * c1.r + n2 * c2.r), 0, 255)),
                    keel::as<keel::u8>(keel::clamp(keel::round_i32(n0 * c0.g + n1 * c1.g + n2 * c2.g), 0, 255)),
                    keel::as<keel::u8>(keel::clamp(keel::round_i32(n0 * c0.b + n1 * c1.b + n2 * c2.b), 0, 255)),
                    keel::as<keel::u8>(keel::clamp(keel::round_i32(n0 * c0.a + n1 * c1.a + n2 * c2.a), 0, 255))
                );
                if (interp.a > 0u) {
                    clip.BlendPixel(row + x, x, y, detail::PremultiplyColor(interp), cov);
                }
            }
        }
    }
}

void SwCanvas::Impl::RasterizeLine3D(const Line3D& line) {
    if (!HasTarget() || line.color.a == 0u || line.width <= 0.0f) return;
    const keel::f32 eff = EffScale();
    const Vec2 a = ToPx(line.p0);
    const Vec2 b = ToPx(line.p1);
    const keel::f32 halfW = keel::max(0.5f, line.width * eff * 0.5f);
    const keel::f32 pad = halfW + 1.5f;

    const auto& clip = ActiveClipRef();
    const keel::i32 x0 = keel::max(clip.scissor.x0, keel::floor_i32(keel::min(a.x, b.x) - pad));
    const keel::i32 y0 = keel::max(clip.scissor.y0, keel::floor_i32(keel::min(a.y, b.y) - pad));
    const keel::i32 x1 = keel::min(clip.scissor.x1, keel::ceil_i32(keel::max(a.x, b.x) + pad));
    const keel::i32 y1 = keel::min(clip.scissor.y1, keel::ceil_i32(keel::max(a.y, b.y) + pad));
    if (x0 >= x1 || y0 >= y1) return;

    const keel::f32 vx = b.x - a.x;
    const keel::f32 vy = b.y - a.y;
    const keel::f32 lenSq = vx * vx + vy * vy;
    const keel::f32 invLenSq = (lenSq > 1e-6f) ? (1.0f / lenSq) : 0.0f;
    const keel::u32 srcPremul = detail::PremultiplyColor(line.color);
    const bool useDepth = depthBuffer.size() >= keel::as<keel::usize>(width) * height;

    for (keel::i32 y = y0; y < y1; ++y) {
        const keel::f32 py = keel::as<keel::f32>(y) + 0.5f;
        keel::u32* row = target + keel::as<keel::usize>(y) * stride;
        keel::f32* zRow = useDepth ? (depthBuffer.data() + keel::as<keel::usize>(y) * width) : nullptr;
        for (keel::i32 x = x0; x < x1; ++x) {
            const keel::f32 px = keel::as<keel::f32>(x) + 0.5f;
            const keel::f32 t = (lenSq > 1e-6f) ? keel::clamp(((px - a.x) * vx + (py - a.y) * vy) * invLenSq, 0.0f, 1.0f) : 0.0f;
            const keel::f32 dx = px - (a.x + vx * t);
            const keel::f32 dy = py - (a.y + vy * t);
            const keel::f32 dist = keel::sqrt(dx * dx + dy * dy) - halfW;
            const keel::u32 cov = detail::CoverageFromSdf(dist);
            if (cov == 0u) continue;
            if (useDepth) {
                const keel::f32 z = line.depth0 + t * (line.depth1 - line.depth0) + 1e-4f;
                if (z < zRow[x]) continue;
            }
            clip.BlendPixel(row + x, x, y, srcPremul, cov);
        }
    }
}

void SwCanvas::DrawTriangle(
    Vec2 p1,
    Vec2 p2,
    Vec2 p3,
    Color fill,
    Color stroke,
    keel::f32 strokeWidth
) {
    if (!m_impl || !m_impl->HasTarget()) return;
    if (m_impl->recording) {
        m_impl->deferredList.PushTriangle(p1, p2, p3, fill, stroke, strokeWidth);
        return;
    }
    if (fill.a > 0u) {
        m_impl->RasterizeTriangleGouraud(
            m_impl->ToPx(p1), fill,
            m_impl->ToPx(p2), fill,
            m_impl->ToPx(p3), fill,
            false, 0.0f, 0.0f, 0.0f, false
        );
    }
    if (stroke.a > 0u && strokeWidth > 0.0f) {
        DrawLine(p1, p2, stroke, strokeWidth);
        DrawLine(p2, p3, stroke, strokeWidth);
        DrawLine(p3, p1, stroke, strokeWidth);
    }
}

void SwCanvas::DrawTriangles(keel::ArrayRef<ColoredVertex2D> vertices) {
    if (!m_impl || !m_impl->HasTarget()) return;
    if (m_impl->recording) {
        m_impl->deferredList.PushTriangles(vertices);
        return;
    }
    const keel::usize n = vertices.size();
    for (keel::usize i = 0u; i + 2u < n; i += 3u) {
        const ColoredVertex2D& v0 = vertices[i];
        const ColoredVertex2D& v1 = vertices[i + 1u];
        const ColoredVertex2D& v2 = vertices[i + 2u];
        if (v0.color.a == 0u && v1.color.a == 0u && v2.color.a == 0u) continue;
        m_impl->RasterizeTriangleGouraud(
            m_impl->ToPx(v0.pos), v0.color,
            m_impl->ToPx(v1.pos), v1.color,
            m_impl->ToPx(v2.pos), v2.color,
            false, 0.0f, 0.0f, 0.0f, false
        );
    }
}

void SwCanvas::DrawScene3D(const Scene3DPassDesc& scene) {
    if (!m_impl || !m_impl->HasTarget()) return;
    if (scene.opaqueVertices.empty() && scene.lines.empty() && scene.translucentTris.empty()) return;
    if (m_impl->recording) {
        m_impl->deferredList.PushScene3D(scene);
        return;
    }

    const keel::usize totalPx = keel::as<keel::usize>(m_impl->width) * m_impl->height;
    m_impl->depthBuffer.resize(totalPx);

    // Clear only the clipped viewport region of the depth buffer
    const Rect vpPx = m_impl->ToPxRect(scene.viewportRect);
    const auto& curClip = m_impl->ActiveClipRef();
    const keel::i32 vx0 = keel::max(curClip.scissor.x0, keel::floor_i32(vpPx.x));
    const keel::i32 vy0 = keel::max(curClip.scissor.y0, keel::floor_i32(vpPx.y));
    const keel::i32 vx1 = keel::min(curClip.scissor.x1, keel::ceil_i32(vpPx.Right()));
    const keel::i32 vy1 = keel::min(curClip.scissor.y1, keel::ceil_i32(vpPx.Bottom()));
    if (vx0 >= vx1 || vy0 >= vy1) return;

    const keel::f32 kFarDepth = -keel::Limits<keel::f32>::kMax;
    for (keel::i32 y = vy0; y < vy1; ++y) {
        keel::f32* zRow = m_impl->depthBuffer.data() + keel::as<keel::usize>(y) * m_impl->width;
        for (keel::i32 x = vx0; x < vx1; ++x) {
            zRow[x] = kFarDepth;
        }
    }

    PushClip(scene.viewportRect);

    // 1. Opaque triangles (depth test + depth write)
    if (!scene.opaqueIndices.empty()) {
        const keel::usize idxCount = scene.opaqueIndices.size();
        const keel::usize vtxCount = scene.opaqueVertices.size();
        for (keel::usize i = 0u; i + 2u < idxCount; i += 3u) {
            const keel::u32 i0 = scene.opaqueIndices[i];
            const keel::u32 i1 = scene.opaqueIndices[i + 1u];
            const keel::u32 i2 = scene.opaqueIndices[i + 2u];
            if (i0 >= vtxCount || i1 >= vtxCount || i2 >= vtxCount) continue;
            const Vertex3D& v0 = scene.opaqueVertices[i0];
            const Vertex3D& v1 = scene.opaqueVertices[i1];
            const Vertex3D& v2 = scene.opaqueVertices[i2];
            m_impl->RasterizeTriangleGouraud(
                m_impl->ToPx(v0.pos), v0.color,
                m_impl->ToPx(v1.pos), v1.color,
                m_impl->ToPx(v2.pos), v2.color,
                true, v0.depth, v1.depth, v2.depth, true
            );
        }
    } else {
        const keel::usize vtxCount = scene.opaqueVertices.size();
        for (keel::usize i = 0u; i + 2u < vtxCount; i += 3u) {
            const Vertex3D& v0 = scene.opaqueVertices[i];
            const Vertex3D& v1 = scene.opaqueVertices[i + 1u];
            const Vertex3D& v2 = scene.opaqueVertices[i + 2u];
            m_impl->RasterizeTriangleGouraud(
                m_impl->ToPx(v0.pos), v0.color,
                m_impl->ToPx(v1.pos), v1.color,
                m_impl->ToPx(v2.pos), v2.color,
                true, v0.depth, v1.depth, v2.depth, true
            );
        }
    }

    // 2. Depth-tested AA 3D lines
    for (keel::usize i = 0u; i < scene.lines.size(); ++i) {
        m_impl->RasterizeLine3D(scene.lines[i]);
    }

    // 3. Translucent triangles (depth test, no depth write)
    const keel::usize tCount = scene.translucentTris.size();
    for (keel::usize i = 0u; i + 2u < tCount; i += 3u) {
        const Vertex3D& v0 = scene.translucentTris[i];
        const Vertex3D& v1 = scene.translucentTris[i + 1u];
        const Vertex3D& v2 = scene.translucentTris[i + 2u];
        m_impl->RasterizeTriangleGouraud(
            m_impl->ToPx(v0.pos), v0.color,
            m_impl->ToPx(v1.pos), v1.color,
            m_impl->ToPx(v2.pos), v2.color,
            true, v0.depth, v1.depth, v2.depth, false
        );
    }

    PopClip();
}

} // namespace guikit::sw
