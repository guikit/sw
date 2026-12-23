#pragma once

// ==============================================================================
// GuiKit Pure C++20 Software Vector Canvas Module (zero OS / GPU / STL deps)
// Built on guikit::core + optional guikit::text (keel::font)
// ==============================================================================

#include "guikit/core.hpp"
#include "guikit/sw/sw_canvas.hpp"

namespace guikit::sw {

/// Instantiates a pure C++20 `SwCanvas` software renderer (`ABGR8888_Premul`).
[[nodiscard]] keel::UniquePtr<ICanvas> CreateSwCanvas(bool loadDefaultFonts = true);

/// Registers `SwCanvas` as the default `guikit::CreateVectorCanvas()` / `CreateOffscreenVectorCanvas()` factory.
void RegisterSwVectorBackend() noexcept;

} // namespace guikit::sw
