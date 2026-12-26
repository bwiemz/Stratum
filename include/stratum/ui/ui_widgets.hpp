#pragma once

#include "stratum/ui/font_atlas.hpp"
#include "stratum/ui/ui_tree.hpp"
#include "stratum/ui/ui_types.hpp"

#include <cstdint>

namespace stratum::ui {

// Emits an exact 9-quad corner-preserving border split for a NineSlice panel at any
// destination rect and scale factor. Borders clamp proportionally if target rect is smaller
// than border_px.horizontal() or border_px.vertical().
void emit_nineslice_quads(UiDrawList& draw_list,
                          const UiRect& dest_rect,
                          const UiNineSlice& ns,
                          float scale,
                          const UiColor& color_mod,
                          const UiColor& border_tint,
                          const UiRect& clip_rect,
                          int32_t z_order = 0);

// Walks the laid-out UiTree in deterministic z-order and emits clipped quads & SDF text
// into `out_draw_list`.
void build_ui_draw_list(const UiTree& tree,
                        const FontAtlas& font,
                        float ui_scale,
                        uint32_t fb_width,
                        uint32_t fb_height,
                        UiDrawList& out_draw_list);

} // namespace stratum::ui
