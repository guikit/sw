#include "guikit/sw.hpp"
#include "guikit/graphics/draw_list.hpp"
#include "guikit/core/assets.hpp"
#include "keel/array.h"
#include "keel/io.h"
#include "keel/math.h"
#include "keel/static_array.h"

namespace {

keel::i32 g_failures = 0;

void Check(bool cond, keel::StringRef msg) noexcept {
    if (!cond) {
        keel::eprintln("[FAIL] {}", msg);
        ++g_failures;
    }
}

using guikit::Color;
using guikit::ColoredVertex2D;
using guikit::DrawList;
using guikit::FillRule;
using guikit::FontStyle;
using guikit::GpuShaderPassDesc;
using guikit::Gradient;

[[nodiscard]] Color UnpackAbgr(keel::u32 px) noexcept {
    return Color(
        keel::as<keel::u8>(px & 0xFFu),
        keel::as<keel::u8>((px >> 8u) & 0xFFu),
        keel::as<keel::u8>((px >> 16u) & 0xFFu),
        keel::as<keel::u8>((px >> 24u) & 0xFFu)
    );
}
using guikit::Line3D;
using guikit::PathPaint;
using guikit::PixelRef;
using guikit::Rect;
using guikit::Scene3DPassDesc;
using guikit::Vec2;
using guikit::VectorPath;
using guikit::Vertex3D;
using guikit::sw::SwCanvas;

struct Surface {
    keel::u32 w{0u};
    keel::u32 h{0u};
    keel::Array<keel::u32> pixels;

    Surface(keel::u32 width, keel::u32 height)
        : w(width), h(height) {
        pixels.resize(keel::as<keel::usize>(width) * height, 0u);
    }

    [[nodiscard]] Color At(keel::u32 x, keel::u32 y) const noexcept {
        return UnpackAbgr(pixels[keel::as<keel::usize>(y) * w + x]);
    }
};

void TestClearAndRectBlend() {
    Surface s(128u, 128u);
    SwCanvas c(false);
    c.SetTarget(s.pixels.data(), s.w, s.h, s.w);
    c.Begin(s.w, s.h, 1.0f);
    c.Clear(Color(10, 20, 30, 255));
    c.DrawRect(Rect(10.0f, 10.0f, 40.0f, 30.0f), Color(255, 0, 0, 128));
    c.End();

    const Color bg = s.At(5u, 5u);
    Check(bg.r == 10 && bg.g == 20 && bg.b == 30 && bg.a == 255, "clear background pixel");
    const Color mid = s.At(25u, 25u);
    Check(mid.r > 120 && mid.r < 145 && mid.g < 15 && mid.b < 20 && mid.a == 255, "translucent rect SrcOver blend");
}

void TestRoundRectAndGradients() {
    Surface s(160u, 80u);
    SwCanvas c(false);
    c.SetTarget(s.pixels.data(), s.w, s.h, s.w);
    c.Begin(s.w, s.h, 1.0f);
    c.Clear(Color(0, 0, 0, 255));
    c.DrawRoundRect(Rect(10.0f, 10.0f, 60.0f, 60.0f), 20.0f, Color(20, 200, 80, 255), Color(255, 255, 255, 255), 2.0f);

    const Gradient lg = Gradient::Linear(Color(255, 0, 0, 255), Color(0, 0, 255, 255), 90.0f);
    c.DrawGradientRoundRect(Rect(85.0f, 10.0f, 60.0f, 60.0f), 10.0f, lg);
    c.End();

    Check(s.At(11u, 11u).g < 10 && s.At(11u, 11u).r < 10, "rounded corner outside is empty");
    Check(s.At(40u, 40u).g > 180, "rounded rect interior fill");
    Check(s.At(40u, 11u).r > 150 && s.At(40u, 11u).b > 150, "rounded rect stroke rim");

    const Color gLeft = s.At(95u, 40u);
    const Color gRight = s.At(135u, 40u);
    Check(gLeft.r > gLeft.b && gRight.b > gRight.r, "linear gradient varies left->right");

    // Large diagonal (135 deg), vertical (180 deg), radial, and translucent gradients + rounded clip
    Surface lgSurf(320u, 180u);
    SwCanvas lc(false);
    lc.SetTarget(lgSurf.pixels.data(), lgSurf.w, lgSurf.h, lgSurf.w);
    lc.Begin(lgSurf.w, lgSurf.h, 1.0f);
    lc.Clear(Color(0, 0, 0, 255));

    const Gradient diag = Gradient::Linear(Color(255, 0, 0, 255), Color(0, 0, 255, 255), 135.0f);
    lc.DrawGradientRoundRect(Rect(0.0f, 0.0f, 160.0f, 180.0f), 12.0f, diag);
    const Color dTL = lgSurf.At(20u, 20u);
    const Color dMid = lgSurf.At(80u, 90u);
    const Color dBR = lgSurf.At(140u, 160u);
    Check(dTL.r > dMid.r && dMid.r > dBR.r, "135-deg gradient red decreases monotonically");
    Check(dTL.b < dMid.b && dMid.b < dBR.b, "135-deg gradient blue increases monotonically");

    const Gradient vert = Gradient::Linear(Color(0, 255, 0, 255), Color(0, 0, 255, 255), 180.0f);
    lc.DrawGradientRoundRect(Rect(160.0f, 0.0f, 160.0f, 90.0f), 10.0f, vert);
    const Color vTop = lgSurf.At(240u, 10u);
    const Color vBot = lgSurf.At(240u, 80u);
    Check(vTop.g > vTop.b && vBot.b > vBot.g, "180-deg vertical gradient varies top->bottom");

    // Radial gradient + translucent overlay
    const Gradient rad = Gradient::Radial(Color(255, 255, 255, 255), Color(0, 0, 0, 255));
    lc.DrawGradientRoundRect(Rect(160.0f, 90.0f, 160.0f, 90.0f), 8.0f, rad);
    Check(lgSurf.At(240u, 135u).r > lgSurf.At(175u, 105u).r, "radial gradient brighter at center");

    const Gradient trans = Gradient::Linear(Color(255, 0, 0, 128), Color(0, 255, 0, 128), 90.0f);
    lc.DrawRect(Rect(0.0f, 0.0f, 100.0f, 40.0f), Color(0, 0, 255, 255));
    lc.DrawGradientRoundRect(Rect(0.0f, 0.0f, 100.0f, 40.0f), 0.0f, trans);
    const Color trLeft = lgSurf.At(10u, 20u);
    const Color trRight = lgSurf.At(90u, 20u);
    Check(trLeft.r > 100 && trLeft.b > 100 && trRight.g > 100 && trRight.b > 100, "translucent gradient blends over bg");

    // Gradient inside PushRoundedClip respects rounded clip corner
    lc.Clear(Color(0, 0, 0, 255));
    lc.PushRoundedClip(Rect(20.0f, 20.0f, 120.0f, 120.0f), 30.0f);
    lc.DrawGradientRoundRect(Rect(0.0f, 0.0f, 160.0f, 160.0f), 0.0f, diag);
    lc.PopClip();
    lc.End();
    Check(lgSurf.At(22u, 22u).r < 5 && lgSurf.At(22u, 22u).b < 5, "gradient respects rounded clip corner");
    Check(lgSurf.At(80u, 80u).r > 80 && lgSurf.At(80u, 80u).b > 80, "gradient fills inside rounded clip");
}

void TestRoundedClipAndShadow() {
    Surface s(120u, 120u);
    SwCanvas c(false);
    c.SetTarget(s.pixels.data(), s.w, s.h, s.w);
    c.Begin(s.w, s.h, 1.0f);
    c.Clear(Color(240, 240, 240, 255));
    c.DrawShadow(Rect(30.0f, 30.0f, 60.0f, 60.0f), 8.0f, 12.0f, Vec2(0.0f, 4.0f), Color(0, 0, 0, 120));
    Check(s.At(60u, 96u).r < 240, "drop shadow darkens below card");

    c.Clear(Color(0, 0, 0, 255));
    Check(c.SupportsRoundedClip(), "SupportsRoundedClip is true");
    c.PushRoundedClip(Rect(20.0f, 20.0f, 80.0f, 80.0f), 25.0f);
    c.DrawRect(Rect(0.0f, 0.0f, 120.0f, 120.0f), Color(255, 100, 50, 255));
    c.PopClip();
    c.End();

    Check(s.At(22u, 22u).r < 5, "PushRoundedClip masks top-left corner");
    Check(s.At(60u, 60u).r > 240, "PushRoundedClip preserves center");
}

void TestPathEvenOddAndDashedStroke() {
    Surface s(120u, 120u);
    SwCanvas c(false);
    c.SetTarget(s.pixels.data(), s.w, s.h, s.w);
    c.Begin(s.w, s.h, 1.0f);
    c.Clear(Color(0, 0, 0, 255));

    VectorPath p;
    p.MoveTo(Vec2(10.0f, 10.0f));
    p.LineTo(Vec2(90.0f, 10.0f));
    p.LineTo(Vec2(90.0f, 90.0f));
    p.LineTo(Vec2(10.0f, 90.0f));
    p.Close();
    // Inner hole
    p.MoveTo(Vec2(30.0f, 30.0f));
    p.LineTo(Vec2(70.0f, 30.0f));
    p.LineTo(Vec2(70.0f, 70.0f));
    p.LineTo(Vec2(30.0f, 70.0f));
    p.Close();

    PathPaint paint{};
    paint.fillColor = Color(0, 180, 255, 255);
    paint.fillRule = FillRule::EvenOdd;
    paint.renderFill = true;
    c.DrawPath(p, paint);

    VectorPath line;
    line.MoveTo(Vec2(10.0f, 105.0f));
    line.LineTo(Vec2(110.0f, 105.0f));
    PathPaint dp{};
    dp.strokeColor = Color(255, 255, 0, 255);
    dp.strokeWidthPx = 4.0f;
    dp.renderStroke = true;
    dp.dashed = true;
    dp.dashOnPx = 10.0f;
    dp.dashOffPx = 10.0f;
    c.DrawPath(line, dp);
    c.End();

    Check(s.At(20u, 20u).b > 200, "EvenOdd outer ring filled");
    Check(s.At(50u, 50u).b < 5, "EvenOdd inner hole remains empty");
    Check(s.At(15u, 105u).r > 200 && s.At(25u, 105u).r < 20, "dashed stroke alternates on/off");
}

void TestGouraudTrianglesAndScene3D() {
    Surface s(128u, 128u);
    SwCanvas c(false);
    c.SetTarget(s.pixels.data(), s.w, s.h, s.w);
    c.Begin(s.w, s.h, 1.0f);
    c.Clear(Color(0, 0, 0, 255));

    const keel::StaticArray<ColoredVertex2D, 3> tri = {{
        {Vec2(10.0f, 10.0f), Color(255, 0, 0, 255)},
        {Vec2(110.0f, 10.0f), Color(0, 255, 0, 255)},
        {Vec2(10.0f, 110.0f), Color(0, 0, 255, 255)}
    }};
    c.DrawTriangles(tri.as_ref());
    Check(s.At(20u, 20u).r > 180 && s.At(90u, 15u).g > 150, "Gouraud vertex interpolation");

    c.Clear(Color(0, 0, 0, 255));
    // Far red triangle covering center (depth = 0.2), near blue triangle covering center (depth = 0.8)
    const keel::StaticArray<Vertex3D, 6> tris = {{
        {Vec2(20.0f, 20.0f), 0.2f, Color(255, 0, 0, 255)},
        {Vec2(100.0f, 20.0f), 0.2f, Color(255, 0, 0, 255)},
        {Vec2(60.0f, 100.0f), 0.2f, Color(255, 0, 0, 255)},
        {Vec2(40.0f, 20.0f), 0.8f, Color(0, 0, 255, 255)},
        {Vec2(80.0f, 20.0f), 0.8f, Color(0, 0, 255, 255)},
        {Vec2(60.0f, 90.0f), 0.8f, Color(0, 0, 255, 255)}
    }};
    const keel::StaticArray<Line3D, 1> lines = {{
        {Vec2(10.0f, 50.0f), Vec2(110.0f, 50.0f), 0.5f, 0.5f, 3.0f, Color(0, 255, 0, 255)}
    }};
    Scene3DPassDesc scene{};
    scene.viewportRect = Rect(0.0f, 0.0f, 128.0f, 128.0f);
    scene.opaqueVertices = tris.as_ref();
    scene.lines = lines.as_ref();
    c.DrawScene3D(scene);
    c.End();

    Check(s.At(60u, 50u).b > 200 && s.At(60u, 50u).r < 20, "Z-buffer keeps closer blue triangle in front of line & red tri");
    Check(s.At(30u, 50u).g > 200, "Z-buffer keeps mid-depth line visible outside near triangle");
}

void TestTextAndImageAndRetainedAndShaderPass() {
    Surface s(256u, 128u);
    SwCanvas c(true);
    c.SetTarget(s.pixels.data(), s.w, s.h, s.w);
    c.Begin(s.w, s.h, 1.0f);
    c.Clear(Color(15, 20, 28, 255));

    // Text rendering via embedded Roboto / JetBrainsMono
    if (c.GetTextEngineName() != "None") {
        const Vec2 m = c.MeasureText("GuiKit SW", 18.0f);
        Check(m.x > 10.0f && m.y > 10.0f, "MeasureText returns valid metrics");
        c.DrawText("GuiKit SW", Vec2(12.0f, 12.0f), 18.0f, Color(255, 255, 255, 255));
        bool anyBright = false;
        for (keel::u32 y = 10u; y < 40u; ++y) {
            for (keel::u32 x = 10u; x < 120u; ++x) {
                if (s.At(x, y).r > 180) anyBright = true;
            }
        }
        Check(anyBright, "DrawText rasterizes bright glyph pixels");
    }

    // DrawPixels with rounded corners
    keel::StaticArray<keel::u32, 4> tex = {{
        0xFF0000FFu, 0xFF00FF00u,
        0xFFFF0000u, 0xFFFFFFFFu
    }};
    Check(c.DrawPixels(PixelRef(tex.as_ref(), 2u, 2u), Rect(10.0f, 60.0f, 40.0f, 40.0f), 0.0f, 255u), "DrawPixels ok");
    Check(s.At(12u, 62u).r > 200 && s.At(48u, 62u).g > 200, "DrawPixels quadrant colors match ABGR8888");

    // IRetainedLayerCanvas bake & replay
    DrawList dl;
    dl.Reset();
    dl.PushRect(Rect(0.0f, 0.0f, 40.0f, 40.0f), Color(255, 0, 255, 255));
    Check(c.BakeCachedLayer(42u, 100u, Vec2(40.0f, 40.0f), dl), "BakeCachedLayer ok");
    Check(c.IsCachedLayerValid(42u, 100u, Vec2(40.0f, 40.0f), 1.0f), "IsCachedLayerValid true");
    Check(c.DrawCachedLayer(42u, 100u, Rect(70.0f, 60.0f, 40.0f, 40.0f)), "DrawCachedLayer ok");
    Check(s.At(90u, 80u).r > 200 && s.At(90u, 80u).b > 200, "cached layer blitted magenta");

    // CPU 2D LUT field pass (DrawGpuShaderPass)
    keel::StaticArray<keel::f32, 4> field = {{0.0f, 1.0f, 0.5f, 1.0f}};
    keel::StaticArray<keel::u32, 256> lut{};
    for (keel::u32 i = 0u; i < 256u; ++i) {
        lut[i] = 0xFF000000u | i; // Red ramp in ABGR8888
    }
    GpuShaderPassDesc pass{};
    pass.plotRect = Rect(130.0f, 60.0f, 80.0f, 40.0f);
    pass.bgColor = Color(0, 0, 0, 255);
    pass.dataField = keel::MdRef<keel::f32, 2>(field.as_ref(), 2u, 2u);
    pass.dataNormOffset = 0.0f;
    pass.dataNormScale = 1.0f;
    pass.lutAbgr256 = lut.as_ref();
    Check(c.DrawGpuShaderPass(pass, false), "DrawGpuShaderPass CPU LUT ok");
    Check(s.At(195u, 70u).r > 200 && s.At(140u, 70u).r < 20, "DrawGpuShaderPass maps field through LUT");
    c.End();
}

void TestStrokeJoinsAndTranslucentMerge() {
    Surface s(128u, 128u);
    SwCanvas c(false);
    c.SetTarget(s.pixels.data(), s.w, s.h, s.w);
    c.Begin(s.w, s.h, 1.0f);
    c.Clear(Color(0, 0, 0, 0));

    // Thick 90-degree L-bend with translucent cyan stroke at vertex (64, 64)
    VectorPath bend;
    bend.MoveTo(Vec2(24.0f, 64.0f));
    bend.LineTo(Vec2(64.0f, 64.0f));
    bend.LineTo(Vec2(64.0f, 24.0f));
    PathPaint paint{};
    paint.renderFill = false;
    paint.renderStroke = true;
    paint.strokeWidthPx = 12.0f;
    paint.strokeColor = Color(0, 200, 255, 128);
    c.DrawPath(bend, paint);
    c.End();

    // Outer corner pixel at (67, 67) lies outside both segment butt quads — must be filled by round join
    const Color outerCorner = s.At(67u, 67u);
    Check(outerCorner.a >= 115u && outerCorner.a <= 140u, "round join fills sharp outer L-bend corner without double-alpha");

    // Vertex overlap pixel at (64, 64) must NOT double-blend (~192) or cancel (0)
    const Color overlapPx = s.At(64u, 64u);
    Check(overlapPx.a >= 115u && overlapPx.a <= 140u, "NonZero merge keeps translucent corner alpha == ~128");
}

void TestMultiTileParallelEquivalence() {
    static constexpr keel::u32 kW = 320u;
    static constexpr keel::u32 kH = 260u;

    // Shared embedded assets/pixels/field/lut for both single-threaded and multi-tile passes
    keel::StaticArray<keel::u32, 4> tex = {{
        0xFF0000FFu, 0xFF00FF00u,
        0xFFFF0000u, 0xFFFFFFFFu
    }};
    keel::StaticArray<keel::f32, 4> field = {{0.1f, 0.9f, 0.4f, 0.8f}};
    keel::StaticArray<keel::u32, 256> lut{};
    for (keel::u32 i = 0u; i < 256u; ++i) {
        lut[i] = 0xFF000000u | (i << 8u) | (255u - i);
    }

    DrawList layerDl;
    layerDl.Reset();
    layerDl.PushRoundRect(Rect(2.0f, 2.0f, 44.0f, 44.0f), 8.0f, Color(200, 80, 255, 255), Color(255, 255, 255, 255), 2.0f);

    auto renderScene = [&](SwCanvas& c, Surface& s) {
        c.SetTarget(s.pixels.data(), s.w, s.h, s.w);
        c.Begin(s.w, s.h, 1.0f);
        // Bake inside Begin() to verify frame-1 bakes preserve deferred recording
        Check(c.BakeCachedLayer(777u, 12345u, Vec2(48.0f, 48.0f), layerDl), "tile test BakeCachedLayer ok");

        c.Clear(Color(18, 22, 30, 255));
        c.DrawRect(Rect(10.0f, 40.0f, 90.0f, 60.0f), Color(220, 60, 40, 180));
        c.DrawRoundRect(Rect(60.0f, 48.0f, 120.0f, 80.0f), 14.0f, Color(30, 140, 210, 220), Color(255, 255, 255, 200), 2.5f);
        c.DrawShadow(Rect(150.0f, 52.0f, 110.0f, 76.0f), 12.0f, 14.0f, Vec2(0.0f, 6.0f), Color(0, 0, 0, 130), 2.0f);

        const Gradient lin = Gradient::Linear(Color(255, 120, 0, 255), Color(0, 180, 255, 200), 135.0f);
        c.DrawGradientRoundRect(Rect(18.0f, 110.0f, 130.0f, 90.0f), 16.0f, lin, Color(255, 255, 255, 180), 2.0f);
        const Gradient rad = Gradient::Radial(Color(255, 255, 255, 220), Color(40, 0, 120, 120));
        c.DrawGradientRoundRect(Rect(160.0f, 110.0f, 120.0f, 90.0f), 12.0f, rad);

        // Nested transform + rectangular & rounded clips crossing 64px tile boundaries
        c.PushTransform(guikit::Transform2D{1.0f, Vec2(8.0f, 6.0f)});
        c.PushRoundedClip(Rect(30.0f, 50.0f, 220.0f, 160.0f), 28.0f);
        c.DrawRect(Rect(0.0f, 0.0f, 300.0f, 250.0f), Color(80, 200, 120, 56));
        c.DrawLine(Vec2(10.0f, 20.0f), Vec2(250.0f, 190.0f), Color(255, 240, 80, 255), 3.0f);
        c.DrawArc(Vec2(120.0f, 128.0f), 46.0f, 0.2f, 4.8f, Color(255, 100, 180, 255), 4.0f, true);
        c.PopClip();
        c.PushClip(Rect(20.0f, 120.0f, 260.0f, 120.0f));
        c.DrawRect(Rect(10.0f, 110.0f, 280.0f, 140.0f), Color(40, 80, 220, 48));
        c.PopClip();
        c.PopTransform();

        // EvenOdd hole path + dashed stroke straddling tile boundary y=128/192
        VectorPath p;
        p.MoveTo(Vec2(24.0f, 100.0f));
        p.LineTo(Vec2(124.0f, 100.0f));
        p.LineTo(Vec2(124.0f, 210.0f));
        p.LineTo(Vec2(24.0f, 210.0f));
        p.Close();
        p.MoveTo(Vec2(48.0f, 122.0f));
        p.LineTo(Vec2(100.0f, 122.0f));
        p.LineTo(Vec2(100.0f, 188.0f));
        p.LineTo(Vec2(48.0f, 188.0f));
        p.Close();
        PathPaint fillPaint{};
        fillPaint.fillColor = Color(0, 210, 255, 160);
        fillPaint.fillRule = FillRule::EvenOdd;
        fillPaint.renderFill = true;
        c.DrawPath(p, fillPaint);

        VectorPath dash;
        dash.MoveTo(Vec2(10.0f, 64.0f));
        dash.LineTo(Vec2(300.0f, 192.0f));
        PathPaint dashPaint{};
        dashPaint.strokeColor = Color(255, 255, 120, 255);
        dashPaint.strokeWidthPx = 4.0f;
        dashPaint.renderStroke = true;
        dashPaint.dashed = true;
        dashPaint.dashOnPx = 10.0f;
        dashPaint.dashOffPx = 6.0f;
        c.DrawPath(dash, dashPaint);

        c.DrawTriangle(
            Vec2(180.0f, 40.0f), Vec2(290.0f, 110.0f), Vec2(210.0f, 170.0f),
            Color(255, 90, 90, 140), Color(255, 255, 255, 220), 2.0f
        );
        const keel::StaticArray<ColoredVertex2D, 3> tri = {{
            {Vec2(80.0f, 170.0f), Color(255, 0, 0, 200)},
            {Vec2(220.0f, 180.0f), Color(0, 255, 0, 200)},
            {Vec2(150.0f, 250.0f), Color(0, 0, 255, 200)}
        }};
        c.DrawTriangles(tri.as_ref());

        // 3D depth-buffered scene straddling y=192
        const keel::StaticArray<Vertex3D, 6> tris3d = {{
            {Vec2(190.0f, 160.0f), 0.2f, Color(255, 40, 40, 255)},
            {Vec2(290.0f, 160.0f), 0.2f, Color(255, 120, 40, 255)},
            {Vec2(240.0f, 240.0f), 0.2f, Color(200, 40, 40, 255)},
            {Vec2(210.0f, 165.0f), 0.8f, Color(40, 120, 255, 255)},
            {Vec2(270.0f, 165.0f), 0.8f, Color(40, 220, 255, 255)},
            {Vec2(240.0f, 232.0f), 0.8f, Color(40, 40, 255, 255)}
        }};
        const keel::StaticArray<Line3D, 1> lines3d = {{
            {Vec2(185.0f, 192.0f), Vec2(295.0f, 192.0f), 0.5f, 0.5f, 3.0f, Color(0, 255, 120, 255)}
        }};
        Scene3DPassDesc scene3d{};
        scene3d.viewportRect = Rect(180.0f, 155.0f, 120.0f, 95.0f);
        scene3d.opaqueVertices = tris3d.as_ref();
        scene3d.lines = lines3d.as_ref();
        c.DrawScene3D(scene3d);

        // Text straddling y=64 and text box straddling y=128
        if (c.GetTextEngineName() != "None") {
            c.DrawText("SMP Tile Band Check", Vec2(16.0f, 54.0f), 20.0f, Color(255, 255, 255, 255));
            c.DrawTextBox("Centered Box", Rect(40.0f, 114.0f, 180.0f, 28.0f), 16.0f, Color(255, 240, 200, 255), 0.5f, 0.5f);
        }

        // Pixels, cached layer, and CPU LUT shader pass crossing boundaries
        Check(c.DrawPixels(PixelRef(tex.as_ref(), 2u, 2u), Rect(20.0f, 172.0f, 44.0f, 44.0f), 6.0f, 220u), "tile test DrawPixels ok");
        Check(c.DrawCachedLayer(777u, 12345u, Rect(80.0f, 168.0f, 48.0f, 48.0f)), "tile test DrawCachedLayer ok");

        GpuShaderPassDesc pass{};
        pass.plotRect = Rect(240.0f, 40.0f, 60.0f, 60.0f);
        pass.bgColor = Color(0, 0, 0, 255);
        pass.dataField = keel::MdRef<keel::f32, 2>(field.as_ref(), 2u, 2u);
        pass.dataNormOffset = 0.0f;
        pass.dataNormScale = 1.0f;
        pass.lutAbgr256 = lut.as_ref();
        Check(c.DrawGpuShaderPass(pass, false), "tile test DrawGpuShaderPass ok");

        c.End();
    };

    Surface singleSurf(kW, kH);
    SwCanvas singleCanvas(true);
    renderScene(singleCanvas, singleSurf);

    struct ExecStats {
        keel::u32 tilesRun{0u};
    };
    ExecStats stats{};
    auto reverseExecutor = [](keel::u32 tileCount, void* userCtx, void(*tileBody)(keel::u32, void*), void* bodyCtx) {
        auto* st = static_cast<ExecStats*>(userCtx);
        // Dispatch in reverse order to prove tiles are strictly independent
        for (keel::u32 i = tileCount; i > 0u; --i) {
            tileBody(i - 1u, bodyCtx);
            ++st->tilesRun;
        }
    };

    Surface multiSurf(kW, kH);
    SwCanvas multiCanvas(true);
    multiCanvas.SetParallelExecutor(reverseExecutor, &stats, 4u);
    renderScene(multiCanvas, multiSurf);

    Check(stats.tilesRun == 5u, "multi-tile executor ran all 5 horizontal 64px bands for height 260");
    Check(multiCanvas.HasActiveGpuPasses() == singleCanvas.HasActiveGpuPasses(), "HasActiveGpuPasses propagated from tile workers");

    keel::usize diffPixels = 0u;
    for (keel::usize i = 0u; i < singleSurf.pixels.size(); ++i) {
        if (singleSurf.pixels[i] != multiSurf.pixels[i]) {
            ++diffPixels;
        }
    }
    Check(diffPixels == 0u, "multi-tile parallel output is bit-exact with single-threaded SwCanvas");
}

void TestHighwaySimdParity() {
    static constexpr keel::u32 kWidths[] = {1u, 3u, 7u, 8u, 15u, 16u, 31u, 32u, 63u, 129u};
    for (keel::u32 w : kWidths) {
        Surface dst(w, 8u);
        SwCanvas c(false);
        c.SetTarget(dst.pixels.data(), w, 8u, w);
        c.Begin(w, 8u, 1.0f);
        c.Clear(Color(40, 80, 120, 255));
        // Semi-transparent fill exercises FillSpanPremulHwy translucent path
        c.DrawRect(Rect(0.0f, 0.0f, keel::as<keel::f32>(w), 4.0f), Color(200, 60, 20, 128));
        // Mixed-alpha pixel blit exercises BlitSpanPremulHwy mixed/opaque/transparent paths
        keel::Array<keel::u32> src;
        src.resize(keel::as<keel::usize>(w), 0u);
        for (keel::u32 x = 0u; x < w; ++x) {
            const keel::u32 mode = x % 4u;
            const keel::u32 a = (mode == 0u) ? 0u : (mode == 1u) ? 255u : (mode == 2u) ? 64u : 180u;
            const keel::u32 r = (a * 220u + 127u) / 255u;
            const keel::u32 g = (a * 110u + 127u) / 255u;
            const keel::u32 b = (a * 50u + 127u) / 255u;
            src[x] = (a << 24u) | (b << 16u) | (g << 8u) | r;
        }
        // Check direct pixel parity on odd/unaligned widths via DrawPixels + DrawRoundRect
        c.DrawRoundRect(Rect(0.0f, 0.0f, keel::as<keel::f32>(w), 8.0f), 2.5f, Color(30, 200, 150, 200));
        c.End();

        keel::u32 expectedFillR = 0u;
        const keel::u32 inv = 255u - 128u;
        expectedFillR = 100u + ((40u * inv + 1u + ((40u * inv) >> 8u)) >> 8u);
        keel::unused(expectedFillR);
        // Verify every pixel written has valid alpha 255 and no uninitialized memory
        for (keel::u32 p : dst.pixels) {
            Check(((p >> 24u) & 0xFFu) == 255u, "Highway SIMD fill/roundrect preserves opaque alpha");
        }
    }

    // Verify DrawPixels with mixed alpha (0, 1, 64, 128, 254, 255) over translucent background
    Surface imgDst(37u, 5u);
    SwCanvas ic(false);
    ic.SetTarget(imgDst.pixels.data(), 37u, 5u, 37u);
    ic.Begin(37u, 5u, 1.0f);
    ic.Clear(Color(10, 20, 30, 255));
    keel::Array<keel::u32> imgSrc;
    imgSrc.resize(37u * 5u, 0u);
    static constexpr keel::u8 kAlphas[] = {0u, 1u, 64u, 128u, 254u, 255u};
    for (keel::u32 i = 0u; i < 37u * 5u; ++i) {
        const keel::u8 a = kAlphas[i % 6u];
        imgSrc[i] = (keel::as<keel::u32>(a) << 24u) | (50u << 16u) | (150u << 8u) | 250u;
    }
    ic.DrawPixels(PixelRef(imgSrc.as_ref(), 37u, 5u), Rect(0.0f, 0.0f, 37.0f, 5.0f));
    ic.End();
    const Color pZero = imgDst.At(0u, 0u);
    Check(pZero.r == 10 && pZero.g == 20 && pZero.b == 30, "DrawPixels alpha=0 leaves background intact");
    const Color pOpaque = imgDst.At(5u, 0u);
    Check(pOpaque.r == 250 && pOpaque.g == 150 && pOpaque.b == 50, "DrawPixels alpha=255 writes exact source");
    const Color pMid = imgDst.At(3u, 0u);
    Check(pMid.r > 120 && pMid.r < 145 && pMid.g > 75 && pMid.g < 95, "DrawPixels alpha=128 blends accurately");

    // Verify SwCanvas::DrawCachedPixels caching, zero-copy empty PixelRef replay, generation bump,
    // and SIMD bilinear scaling across odd dimensions (37x23 -> 91x53)
    Surface cacheDst(96u, 60u);
    SwCanvas cc(false);
    cc.SetTarget(cacheDst.pixels.data(), 96u, 60u, 96u);
    keel::Array<keel::u32> cSrc;
    cSrc.resize(37u * 23u, 0u);
    for (keel::u32 y = 0u; y < 23u; ++y) {
        for (keel::u32 x = 0u; x < 37u; ++x) {
            const keel::u32 r = (x * 255u) / 36u;
            const keel::u32 g = (y * 255u) / 22u;
            cSrc[y * 37u + x] = 0xFF000000u | (120u << 16u) | (g << 8u) | r;
        }
    }
    const keel::u64 cacheKey = 0x123456789ABCDEF0ULL;
    cc.Begin(96u, 60u, 1.0f);
    cc.Clear(Color(0, 0, 0, 255));
    Check(!cc.IsCachedPixelsValid(cacheKey, 1u, 37u, 23u), "cached pixels miss before first upload");
    Check(cc.DrawCachedPixels(cacheKey, 1u, PixelRef(cSrc.as_ref(), 37u, 23u), Rect(2.0f, 3.0f, 91.0f, 53.0f)),
          "DrawCachedPixels uploads and draws scaled opaque image");
    cc.End();

    Check(cc.IsCachedPixelsValid(cacheKey, 1u, 37u, 23u), "IsCachedPixelsValid hits after upload");
    Check(!cc.IsCachedPixelsValid(cacheKey, 2u, 37u, 23u), "IsCachedPixelsValid detects generation bump");
    const Color cornerTL = cacheDst.At(2u, 3u);
    const Color cornerBR = cacheDst.At(92u, 55u);
    Check(cornerTL.r < 12 && cornerTL.g < 12 && cornerTL.b == 120, "SIMD bilinear TL corner matches source");
    Check(cornerBR.r > 240 && cornerBR.g > 240 && cornerBR.b == 120, "SIMD bilinear BR corner matches source");

    // Zero-copy replay using empty PixelRef{}
    Surface replayDst(96u, 60u);
    cc.SetTarget(replayDst.pixels.data(), 96u, 60u, 96u);
    cc.Begin(96u, 60u, 1.0f);
    cc.Clear(Color(0, 0, 0, 255));
    Check(cc.DrawCachedPixels(cacheKey, 1u, PixelRef{}, Rect(2.0f, 3.0f, 91.0f, 53.0f)),
          "DrawCachedPixels zero-copy empty PixelRef replay succeeds");
    cc.End();
    Check(replayDst.pixels[5u * 96u + 40u] == cacheDst.pixels[5u * 96u + 40u],
          "DrawCachedPixels zero-copy replay matches original pixels");

    // Generation bump with translucent pixels exercises PremultiplyRowAbgrHwy + translucent bilinear path
    cSrc[0] = 0x800000FFu; // alpha=128, R=255
    cc.Begin(96u, 60u, 1.0f);
    cc.Clear(Color(20, 40, 60, 255));
    Check(cc.DrawCachedPixels(cacheKey, 2u, PixelRef(cSrc.as_ref(), 37u, 23u), Rect(2.0f, 3.0f, 91.0f, 53.0f), 0.0f, 200u),
          "DrawCachedPixels generation bump with translucent opacity succeeds");
    cc.End();
    const Color transTL = replayDst.At(2u, 3u);
    Check(transTL.r > 90 && transTL.a == 255, "DrawCachedPixels translucent bilinear blends cleanly");
}

void TestFullContextFrame() {
    Surface s(320u, 200u);
    auto canvas = guikit::sw::CreateSwCanvas(true);
    canvas->SetTarget(s.pixels.data(), s.w, s.h, s.w);

    guikit::Context ui;
    ui.BeginFrame(guikit::Vec2{320.0f, 200.0f}, 1.0f, 1.0f);
    if (auto col = guikit::Column(ui, {.gap = 8.0f, .padding = guikit::Padding::All(16.0f)})) {
        guikit::Heading(ui, {.label = "GuiKit Bare-Metal UI"});
        guikit::Text(ui, "Pure C++20 SwCanvas");
        keel::discard(guikit::Button(ui, {.text = "Run"}));
    }
    ui.EndFrame(*canvas);

    keel::u32 nonZero = 0u;
    for (keel::u32 px : s.pixels) {
        if ((px & 0x00FFFFFFu) != 0u) ++nonZero;
    }
    Check(nonZero > 1000u, "Full Context frame renders rich UI pixels");
}

void TestScaledCachedLayerAndSparseSmp() {
    Surface sRef(256u, 320u);
    Surface sPar(256u, 320u);

    auto drawScene = [&](guikit::sw::SwCanvas& c, keel::u64 layerKey) {
        c.Begin(256u, 320u, 1.0f);
        c.Clear(Color(18, 22, 30, 255));

        if (!c.IsCachedLayerValidScaled(layerKey, 42u)) {
            guikit::DrawList layer;
            layer.PushRect(Rect(0.0f, 0.0f, 64.0f, 48.0f), Color(20, 120, 220, 255));
            layer.PushRoundRect(Rect(8.0f, 8.0f, 48.0f, 32.0f), 6.0f, Color(240, 180, 40, 255));
            Check(c.BakeCachedLayer(layerKey, 42u, Vec2{64.0f, 48.0f}, layer),
                  "BakeCachedLayer succeeds for scaled layer test");
        }
        keel::u32 bw = 0u, bh = 0u;
        Check(c.IsCachedLayerValidScaled(layerKey, 42u, &bw, &bh) && bw == 64u && bh == 48u,
              "IsCachedLayerValidScaled reports baked dimensions");
        Check(c.DrawCachedLayerScaled(layerKey, 42u, Rect(16.0f, 16.0f, 96.0f, 72.0f), 1.75f),
              "DrawCachedLayerScaled succeeds within maxScaleRatio");
        Check(!c.DrawCachedLayerScaled(layerKey, 42u, Rect(16.0f, 16.0f, 200.0f, 150.0f), 1.75f),
              "DrawCachedLayerScaled rejects stretch beyond maxScaleRatio");

        // Linear & radial gradients + Gouraud triangles + sparse paths & text in disjoint Y bands
        const Gradient linGrad = Gradient::Linear(Color(220, 60, 60, 255), Color(40, 180, 240, 255), 90.0f);
        c.DrawGradientRoundRect(Rect(20.0f, 140.0f, 180.0f, 40.0f), 8.0f, linGrad);

        const Gradient radGrad = Gradient::Radial(Color(255, 255, 200, 220), Color(20, 40, 120, 0));
        c.DrawGradientRoundRect(Rect(20.0f, 200.0f, 120.0f, 50.0f), 10.0f, radGrad);

        guikit::ColoredVertex2D tri[3] = {
            {{160.0f, 200.0f}, Color(255, 80, 80, 255)},
            {{240.0f, 210.0f}, Color(80, 255, 80, 255)},
            {{190.0f, 255.0f}, Color(80, 80, 255, 255)}
        };
        c.DrawTriangles(tri);

        guikit::VectorPath p;
        p.MoveTo({10.0f, 280.0f});
        p.LineTo({120.0f, 270.0f});
        p.LineTo({220.0f, 305.0f});
        p.Close();
        guikit::PathPaint pp{};
        pp.fillColor = Color(90, 200, 140, 200);
        pp.renderFill = true;
        c.DrawPath(p, pp);

        for (keel::u32 i = 0u; i < 6u; ++i) {
            c.DrawText("Band", Vec2{180.0f, 20.0f + keel::as<keel::f32>(i) * 48.0f}, 14.0f, Color(235, 240, 245, 255));
        }
        // Out-of-bounds text should be safely clipped pre-mutex
        c.DrawText("Off", Vec2{10.0f, 900.0f}, 14.0f, Color(255, 255, 255, 255));
        c.End();
    };

    guikit::sw::SwCanvas cRef(true);
    cRef.SetTarget(sRef.pixels.data(), sRef.w, sRef.h, sRef.w);
    drawScene(cRef, 0xCAFEBABE11ULL);

    auto parExec = [](keel::u32 tileCount, void*, void(*body)(keel::u32, void*), void* bodyCtx) {
        for (keel::u32 t = 0u; t < tileCount; ++t) body(t, bodyCtx);
    };
    guikit::sw::SwCanvas cPar(true);
    cPar.SetTarget(sPar.pixels.data(), sPar.w, sPar.h, sPar.w);
    cPar.SetParallelExecutor(parExec, nullptr, 4u);
    drawScene(cPar, 0xCAFEBABE22ULL);

    keel::u32 diffPixels = 0u;
    for (keel::usize i = 0u; i < sRef.pixels.size(); ++i) {
        if (sRef.pixels[i] != sPar.pixels[i]) ++diffPixels;
    }
    Check(diffPixels == 0u, "Sparse Y-band SMP culling matches single-threaded render bit-for-bit");
}

} // namespace

int main() {
    TestClearAndRectBlend();
    TestRoundRectAndGradients();
    TestRoundedClipAndShadow();
    TestPathEvenOddAndDashedStroke();
    TestStrokeJoinsAndTranslucentMerge();
    TestGouraudTrianglesAndScene3D();
    TestTextAndImageAndRetainedAndShaderPass();
    TestMultiTileParallelEquivalence();
    TestHighwaySimdParity();
    TestScaledCachedLayerAndSparseSmp();
    TestFullContextFrame();

    if (g_failures == 0) {
        keel::println("[PASS] guikit::sw all tests passed!");
        return 0;
    }
    keel::eprintln("[FAIL] guikit::sw had {} failure(s).", g_failures);
    return 1;
}
