#include "stratum/test/visual_regression.hpp"
#include "stratum/assets/asset_database.hpp"
#include "stratum/assets/asset_registry.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/plugin/plugin_manager.hpp"
#include "stratum/rhi/debug_view.hpp"
#include "stratum/rhi/software_rhi_backend.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/scene/scene_transaction.hpp"
#include "stratum/ui/font_atlas.hpp"
#include "stratum/ui/ui_context.hpp"
#include "stratum/ui/ui_types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace stratum::test {

namespace {

float smoothstep_f(float edge0, float edge1, float x) noexcept {
    if (edge1 <= edge0) {
        return x >= edge1 ? 1.0f : 0.0f;
    }
    const float t = std::clamp((x - edge0) / (edge1 - edge0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

float sample_r8_bilinear(std::span<const uint8_t> buf,
                         uint32_t w,
                         uint32_t h,
                         float u,
                         float v) noexcept {
    if (w == 0u || h == 0u || buf.size() < static_cast<size_t>(w) * static_cast<size_t>(h)) {
        return 0.0f;
    }
    const float fx = std::clamp(u, 0.0f, 1.0f) * static_cast<float>(w - 1u);
    const float fy = std::clamp(v, 0.0f, 1.0f) * static_cast<float>(h - 1u);
    const uint32_t x0 = static_cast<uint32_t>(std::floor(fx));
    const uint32_t y0 = static_cast<uint32_t>(std::floor(fy));
    const uint32_t x1 = std::min(w - 1u, x0 + 1u);
    const uint32_t y1 = std::min(h - 1u, y0 + 1u);
    const float tx = fx - static_cast<float>(x0);
    const float ty = fy - static_cast<float>(y0);

    const auto at = [&](uint32_t x, uint32_t y) noexcept -> float {
        return static_cast<float>(buf[static_cast<size_t>(y) * w + x]) * (1.0f / 255.0f);
    };
    const float c00 = at(x0, y0);
    const float c10 = at(x1, y0);
    const float c01 = at(x0, y1);
    const float c11 = at(x1, y1);
    const float c0 = c00 + (c10 - c00) * tx;
    const float c1 = c01 + (c11 - c01) * tx;
    return c0 + (c1 - c0) * ty;
}

void unpack_rgba8(uint32_t packed, float& r, float& g, float& b, float& a) noexcept {
    r = static_cast<float>(packed & 0xFFu) * (1.0f / 255.0f);
    g = static_cast<float>((packed >> 8u) & 0xFFu) * (1.0f / 255.0f);
    b = static_cast<float>((packed >> 16u) & 0xFFu) * (1.0f / 255.0f);
    a = static_cast<float>((packed >> 24u) & 0xFFu) * (1.0f / 255.0f);
}

void blend_pixel_rgb(PpmImage& img,
                     uint32_t px,
                     uint32_t py,
                     float sr,
                     float sg,
                     float sb,
                     float sa) noexcept {
    if (px >= img.width || py >= img.height || sa <= 0.0f) {
        return;
    }
    const size_t off = (static_cast<size_t>(py) * img.width + px) * 3u;
    const float a = std::clamp(sa, 0.0f, 1.0f);
    const float inv_a = 1.0f - a;
    const float dr = static_cast<float>(img.rgb[off + 0u]) * (1.0f / 255.0f);
    const float dg = static_cast<float>(img.rgb[off + 1u]) * (1.0f / 255.0f);
    const float db = static_cast<float>(img.rgb[off + 2u]) * (1.0f / 255.0f);
    img.rgb[off + 0u] = static_cast<uint8_t>(std::clamp(std::lround((sr * a + dr * inv_a) * 255.0f), 0L, 255L));
    img.rgb[off + 1u] = static_cast<uint8_t>(std::clamp(std::lround((sg * a + dg * inv_a) * 255.0f), 0L, 255L));
    img.rgb[off + 2u] = static_cast<uint8_t>(std::clamp(std::lround((sb * a + db * inv_a) * 255.0f), 0L, 255L));
}

std::vector<std::filesystem::path> discover_case_project_plugins(const std::filesystem::path& base_dir) {
    std::vector<std::filesystem::path> found;
    if (base_dir.empty()) {
        return found;
    }
    std::error_code ec;
    const std::filesystem::path abs_base = std::filesystem::weakly_canonical(base_dir, ec);
    const std::filesystem::path sdir = !ec ? abs_base : base_dir;
    const std::filesystem::path pdir = (sdir.filename() == "scenes" && sdir.has_parent_path())
        ? sdir.parent_path()
        : sdir;
    const std::string ext(core::os_shared_library_extension());

    auto scan_dir = [&](const std::filesystem::path& dir) {
        std::error_code lec;
        if (dir.empty() || !std::filesystem::is_directory(dir, lec)) {
            return;
        }
        std::vector<std::filesystem::path> hits;
        for (const auto& entry : std::filesystem::directory_iterator(dir, lec)) {
            if (entry.is_regular_file(lec) && entry.path().extension() == ext) {
                hits.push_back(entry.path());
            }
        }
        std::sort(hits.begin(), hits.end());
        for (const auto& h : hits) {
            const auto fname = h.filename();
            const bool dup = std::any_of(found.begin(), found.end(), [&](const std::filesystem::path& ex) {
                return ex == h || ex.filename() == fname;
            });
            if (!dup) {
                found.push_back(h);
            }
        }
    };

    scan_dir(sdir / "plugins");
    scan_dir(pdir / "plugins");

    if (found.empty() && !pdir.empty()) {
        const std::string proj_name = pdir.filename().string();
        if (!proj_name.empty()) {
            const std::filesystem::path self_exe = core::os_executable_path();
            std::filesystem::path probe = self_exe.parent_path();
            for (int up = 0; up < 5 && !probe.empty(); ++up) {
                scan_dir(probe / "samples" / proj_name / "plugins");
                if (found.empty()) {
                    scan_dir(probe / "samples" / proj_name);
                }
                if (!found.empty() || probe == probe.parent_path()) {
                    break;
                }
                probe = probe.parent_path();
            }
        }
    }
    return found;
}

} // namespace

Status populate_golden_ui_overlay(ui::UiContext& ui_ctx,
                                  uint32_t width,
                                  uint32_t height,
                                  std::string_view title) {
    if (!ui_ctx.is_initialized()) {
        if (auto st = ui_ctx.init(32u, 5.0f); !st) {
            return st;
        }
    }
    ui_ctx.clear_widgets();
    ui_ctx.scaler().reference_resolution = Float2{640.0f, 360.0f};
    ui_ctx.scaler().mode = ui::ScaleMode::ScaleWithScreenMin;
    ui_ctx.scaler().min_scale = 0.25f;
    ui_ctx.scaler().max_scale = 4.0f;

    auto& tree = ui_ctx.tree();
    const ui::UiNodeId root = tree.root();

    // 1. Top status header banner
    const ui::UiNodeId header = tree.create_panel("HeaderBanner", root);
    if (auto* n = tree.get(header)) {
        n->layout.anchor_min = {0.0f, 0.0f};
        n->layout.anchor_max = {1.0f, 0.0f};
        n->layout.offset_min = {16.0f, 12.0f};
        n->layout.offset_max = {16.0f, 0.0f};
        n->layout.size = {0.0f, 40.0f};
        n->style.bg_color = ui::UiColor::from_rgba8(16, 24, 38, 224);
        n->style.border_color = ui::UiColor::from_rgba8(64, 198, 255, 255);
        n->style.border_width = 2.0f;
    }

    const ui::UiNodeId title_lbl = tree.create_label("TitleLabel", title, 20.0f, header);
    if (auto* n = tree.get(title_lbl)) {
        n->layout.anchor_min = {0.0f, 0.0f};
        n->layout.anchor_max = {1.0f, 1.0f};
        n->layout.offset_min = {12.0f, 2.0f};
        n->layout.offset_max = {12.0f, 2.0f};
        n->text_align_h = ui::UiTextAlignH::Center;
        n->text_align_v = ui::UiTextAlignV::Center;
        n->style.text_color = ui::UiColor::from_rgba8(236, 248, 255, 255);
    }

    // 2. Left HUD status panel (Health & Aether bars)
    const ui::UiNodeId hud_panel = tree.create_panel("HudBarsPanel", root);
    if (auto* n = tree.get(hud_panel)) {
        n->layout.anchor_min = {0.0f, 0.0f};
        n->layout.anchor_max = {0.0f, 0.0f};
        n->layout.offset_min = {16.0f, 66.0f};
        n->layout.size = {216.0f, 76.0f};
        n->style.bg_color = ui::UiColor::from_rgba8(18, 24, 34, 210);
        n->style.border_color = ui::UiColor::from_rgba8(96, 122, 160, 240);
        n->style.border_width = 2.0f;
    }

    const ui::UiNodeId hp_lbl = tree.create_label("HpLabel", "HP 82", 14.0f, hud_panel);
    if (auto* n = tree.get(hp_lbl)) {
        n->layout.offset_min = {10.0f, 8.0f};
        n->layout.size = {64.0f, 20.0f};
        n->style.text_color = ui::UiColor::from_rgba8(255, 190, 190, 255);
    }

    const ui::UiNodeId hp_bar = tree.create_progress_bar("HpBar", 0.82f, hud_panel);
    if (auto* n = tree.get(hp_bar)) {
        n->layout.offset_min = {76.0f, 10.0f};
        n->layout.size = {128.0f, 18.0f};
        n->style.bg_color = ui::UiColor::from_rgba8(48, 20, 24, 240);
        n->style.fill_color = ui::UiColor::from_rgba8(232, 68, 72, 255);
        n->style.border_color = ui::UiColor::from_rgba8(255, 140, 140, 255);
        n->style.border_width = 1.5f;
    }

    const ui::UiNodeId mp_lbl = tree.create_label("MpLabel", "MP 65", 14.0f, hud_panel);
    if (auto* n = tree.get(mp_lbl)) {
        n->layout.offset_min = {10.0f, 42.0f};
        n->layout.size = {64.0f, 20.0f};
        n->style.text_color = ui::UiColor::from_rgba8(180, 236, 255, 255);
    }

    const ui::UiNodeId mp_bar = tree.create_progress_bar("MpBar", 0.65f, hud_panel);
    if (auto* n = tree.get(mp_bar)) {
        n->layout.offset_min = {76.0f, 44.0f};
        n->layout.size = {128.0f, 18.0f};
        n->style.bg_color = ui::UiColor::from_rgba8(18, 38, 54, 240);
        n->style.fill_color = ui::UiColor::from_rgba8(44, 192, 245, 255);
        n->style.border_color = ui::UiColor::from_rgba8(136, 224, 255, 255);
        n->style.border_width = 1.5f;
    }

    // 3. Bottom action bar buttons
    const ui::UiNodeId btn_play = tree.create_button("PlayButton", "PLAY", root);
    if (auto* n = tree.get(btn_play)) {
        n->layout.anchor_min = {0.0f, 1.0f};
        n->layout.anchor_max = {0.0f, 1.0f};
        n->layout.pivot = {0.0f, 1.0f};
        n->layout.offset_min = {16.0f, -14.0f};
        n->layout.size = {112.0f, 38.0f};
        n->font_size = 16.0f;
        n->style.bg_color = ui::UiColor::from_rgba8(32, 146, 92, 242);
        n->style.border_color = ui::UiColor::from_rgba8(116, 240, 178, 255);
        n->style.border_width = 2.0f;
    }

    const ui::UiNodeId btn_reset = tree.create_button("ResetButton", "RESET", root);
    if (auto* n = tree.get(btn_reset)) {
        n->layout.anchor_min = {0.0f, 1.0f};
        n->layout.anchor_max = {0.0f, 1.0f};
        n->layout.pivot = {0.0f, 1.0f};
        n->layout.offset_min = {140.0f, -14.0f};
        n->layout.size = {112.0f, 38.0f};
        n->font_size = 16.0f;
        n->style.bg_color = ui::UiColor::from_rgba8(52, 66, 92, 238);
        n->style.border_color = ui::UiColor::from_rgba8(146, 170, 210, 255);
        n->style.border_width = 2.0f;
    }

    // 4. Right corner radar card
    const ui::UiNodeId radar = tree.create_panel("RadarBox", root);
    if (auto* n = tree.get(radar)) {
        n->layout.anchor_min = {1.0f, 1.0f};
        n->layout.anchor_max = {1.0f, 1.0f};
        n->layout.pivot = {1.0f, 1.0f};
        n->layout.offset_min = {-16.0f, -14.0f};
        n->layout.size = {96.0f, 96.0f};
        n->style.bg_color = ui::UiColor::from_rgba8(14, 28, 32, 218);
        n->style.border_color = ui::UiColor::from_rgba8(68, 224, 152, 255);
        n->style.border_width = 2.0f;
    }

    const ui::UiNodeId beacon = tree.create_panel("RadarBeacon", radar);
    if (auto* n = tree.get(beacon)) {
        n->layout.anchor_min = {0.5f, 0.5f};
        n->layout.anchor_max = {0.5f, 0.5f};
        n->layout.pivot = {0.5f, 0.5f};
        n->layout.size = {14.0f, 14.0f};
        n->style.bg_color = ui::UiColor::from_rgba8(255, 214, 64, 255);
        n->style.border_color = ui::UiColor::from_rgba8(255, 255, 220, 255);
        n->style.border_width = 1.0f;
    }

    ui_ctx.layout_and_build(std::max(1u, width), std::max(1u, height));
    return {};
}

Status composite_ui_draw_list_cpu(PpmImage& target_img,
                                  const ui::UiDrawList& draw_list,
                                  const ui::FontAtlas& font_atlas,
                                  const assets::AssetRegistry* assets) {
    if (target_img.width == 0u || target_img.height == 0u ||
        target_img.rgb.size() != static_cast<size_t>(target_img.width) * target_img.height * 3u) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid target PpmImage for UI composite"));
    }

    const auto& verts = draw_list.vertices();
    const auto& idxs = draw_list.indices();
    const auto sdf_r8 = font_atlas.sdf_r8();
    const uint32_t sdf_w = font_atlas.width();
    const uint32_t sdf_h = font_atlas.height();

    for (const ui::UiDrawCmd& cmd : draw_list.commands()) {
        if (cmd.index_count == 0u) continue;
        const int32_t clip_x0 = std::max<int32_t>(0, static_cast<int32_t>(std::floor(cmd.clip_rect.x)));
        const int32_t clip_y0 = std::max<int32_t>(0, static_cast<int32_t>(std::floor(cmd.clip_rect.y)));
        const int32_t clip_x1 = std::min<int32_t>(
            static_cast<int32_t>(target_img.width),
            static_cast<int32_t>(std::ceil(cmd.clip_rect.right())));
        const int32_t clip_y1 = std::min<int32_t>(
            static_cast<int32_t>(target_img.height),
            static_cast<int32_t>(std::ceil(cmd.clip_rect.bottom())));
        if (clip_x0 >= clip_x1 || clip_y0 >= clip_y1) {
            continue;
        }

        const assets::TextureData* tex = (assets && cmd.texture_id != 0ULL)
            ? assets->get_texture(cmd.texture_id)
            : nullptr;

        const uint32_t end_idx = std::min<uint32_t>(
            static_cast<uint32_t>(idxs.size()), cmd.index_offset + cmd.index_count);
        for (uint32_t ii = cmd.index_offset; ii + 2u < end_idx; ii += 3u) {
            const uint32_t i0 = idxs[ii + 0u];
            const uint32_t i1 = idxs[ii + 1u];
            const uint32_t i2 = idxs[ii + 2u];
            if (i0 >= verts.size() || i1 >= verts.size() || i2 >= verts.size()) {
                continue;
            }
            ui::UiVertex v0 = verts[i0];
            ui::UiVertex v1 = verts[i1];
            ui::UiVertex v2 = verts[i2];

            float area = (v1.pos[0] - v0.pos[0]) * (v2.pos[1] - v0.pos[1]) -
                         (v1.pos[1] - v0.pos[1]) * (v2.pos[0] - v0.pos[0]);
            if (std::abs(area) < 1e-5f) {
                continue;
            }
            if (area < 0.0f) {
                std::swap(v1, v2);
                area = -area;
            }
            const float x0 = v0.pos[0], y0 = v0.pos[1];
            const float x1 = v1.pos[0], y1 = v1.pos[1];
            const float x2 = v2.pos[0], y2 = v2.pos[1];
            const float inv_area = 1.0f / area;

            // Standard top-left fill rule for positive-area Y-down screen-space triangles so
            // shared diagonals between adjacent translucent UI triangles are never blended twice.
            auto is_top_left = [](float ax, float ay, float bx, float by) noexcept -> bool {
                return (by < ay) || (by == ay && bx > ax);
            };
            const bool tl0 = is_top_left(x1, y1, x2, y2);
            const bool tl1 = is_top_left(x2, y2, x0, y0);
            const bool tl2 = is_top_left(x0, y0, x1, y1);

            const int32_t min_x = std::max(clip_x0, static_cast<int32_t>(std::floor(std::min({x0, x1, x2}))));
            const int32_t max_x = std::min(clip_x1 - 1, static_cast<int32_t>(std::ceil(std::max({x0, x1, x2}))));
            const int32_t min_y = std::max(clip_y0, static_cast<int32_t>(std::floor(std::min({y0, y1, y2}))));
            const int32_t max_y = std::min(clip_y1 - 1, static_cast<int32_t>(std::ceil(std::max({y0, y1, y2}))));
            if (min_x > max_x || min_y > max_y) {
                continue;
            }

            float r0 = 0.0f, g0 = 0.0f, b0 = 0.0f, a0 = 0.0f;
            float r1 = 0.0f, g1 = 0.0f, b1 = 0.0f, a1 = 0.0f;
            float r2 = 0.0f, g2 = 0.0f, b2 = 0.0f, a2 = 0.0f;
            unpack_rgba8(v0.color, r0, g0, b0, a0);
            unpack_rgba8(v1.color, r1, g1, b1, a1);
            unpack_rgba8(v2.color, r2, g2, b2, a2);

            // Screen-space UV partial derivatives for exact SDF anti-aliasing matching fwidth(dist)
            const float dudx = ((y1 - y2) * v0.uv[0] + (y2 - y0) * v1.uv[0] + (y0 - y1) * v2.uv[0]) * inv_area;
            const float dvdy = ((x2 - x1) * v0.uv[1] + (x0 - x2) * v1.uv[1] + (x1 - x0) * v2.uv[1]) * inv_area;
            const float du_step = std::abs(dudx);
            const float dv_step = std::abs(dvdy);

            for (int32_t py = min_y; py <= max_y; ++py) {
                const float fy = static_cast<float>(py) + 0.5f;
                for (int32_t px = min_x; px <= max_x; ++px) {
                    const float fx = static_cast<float>(px) + 0.5f;
                    const float e0 = (x2 - x1) * (fy - y1) - (y2 - y1) * (fx - x1);
                    const float e1 = (x0 - x2) * (fy - y2) - (y0 - y2) * (fx - x2);
                    const float e2 = (x1 - x0) * (fy - y0) - (y1 - y0) * (fx - x0);
                    const bool in0 = tl0 ? (e0 >= 0.0f) : (e0 > 0.0f);
                    const bool in1 = tl1 ? (e1 >= 0.0f) : (e1 > 0.0f);
                    const bool in2 = tl2 ? (e2 >= 0.0f) : (e2 > 0.0f);
                    if (!in0 || !in1 || !in2) {
                        continue;
                    }
                    const float w0 = e0 * inv_area;
                    const float w1 = e1 * inv_area;
                    const float w2 = 1.0f - w0 - w1;

                    float sr = w0 * r0 + w1 * r1 + w2 * r2;
                    float sg = w0 * g0 + w1 * g1 + w2 * g2;
                    float sb = w0 * b0 + w1 * b1 + w2 * b2;
                    float sa = w0 * a0 + w1 * a1 + w2 * a2;

                    if (v0.flags == ui::kUiFlagSdfGlyph) {
                        const float u = w0 * v0.uv[0] + w1 * v1.uv[0] + w2 * v2.uv[0];
                        const float v = w0 * v0.uv[1] + w1 * v1.uv[1] + w2 * v2.uv[1];
                        const float dist = sample_r8_bilinear(sdf_r8, sdf_w, sdf_h, u, v);
                        const float dx = sample_r8_bilinear(sdf_r8, sdf_w, sdf_h, u + du_step, v) - dist;
                        const float dy = sample_r8_bilinear(sdf_r8, sdf_w, sdf_h, u, v + dv_step) - dist;
                        const float aa = std::max(std::abs(dx) + std::abs(dy), 0.02f);
                        sa *= smoothstep_f(0.5f - aa, 0.5f + aa, dist);
                    } else if (v0.flags == ui::kUiFlagTextured && tex && !tex->rgba8.empty()) {
                        const float u = std::clamp(w0 * v0.uv[0] + w1 * v1.uv[0] + w2 * v2.uv[0], 0.0f, 1.0f);
                        const float v = std::clamp(w0 * v0.uv[1] + w1 * v1.uv[1] + w2 * v2.uv[1], 0.0f, 1.0f);
                        const uint32_t tx = std::min(tex->width - 1u, static_cast<uint32_t>(u * static_cast<float>(tex->width)));
                        const uint32_t ty = std::min(tex->height - 1u, static_cast<uint32_t>(v * static_cast<float>(tex->height)));
                        const size_t toff = (static_cast<size_t>(ty) * tex->width + tx) * 4u;
                        sr *= static_cast<float>(tex->rgba8[toff + 0u]) * (1.0f / 255.0f);
                        sg *= static_cast<float>(tex->rgba8[toff + 1u]) * (1.0f / 255.0f);
                        sb *= static_cast<float>(tex->rgba8[toff + 2u]) * (1.0f / 255.0f);
                        sa *= static_cast<float>(tex->rgba8[toff + 3u]) * (1.0f / 255.0f);
                    }

                    blend_pixel_rgb(target_img,
                                    static_cast<uint32_t>(px),
                                    static_cast<uint32_t>(py),
                                    sr, sg, sb, sa);
                }
            }
        }
    }

    return {};
}

Result<PpmImage> render_golden_case_software(const GoldenCaseSpec& spec,
                                             const std::filesystem::path& manifest_dir,
                                             const scene::SceneDocument* doc_override,
                                             std::span<const std::filesystem::path> plugin_paths,
                                             bool auto_discover_plugins) {
    scene::SceneDocument doc{};
    std::filesystem::path base_dir = manifest_dir;
    if (doc_override != nullptr) {
        doc = *doc_override;
    } else {
        if (auto st = resolve_golden_case_scene(spec, manifest_dir, doc, base_dir); !st) {
            return std::unexpected(st.error());
        }
    }

    plugin::PluginManager pm;
    std::vector<std::filesystem::path> load_plugins(plugin_paths.begin(), plugin_paths.end());
    if (load_plugins.empty() && auto_discover_plugins && spec.scene_type == "file" && !base_dir.empty()) {
        load_plugins = discover_case_project_plugins(base_dir);
    }
    for (const std::filesystem::path& pp : load_plugins) {
        if (auto pres = pm.load_plugin(pp); !pres) {
            pm.unload_all();
            return std::unexpected(pres.error());
        }
    }

    assets::AssetRegistry assets;
    assets::AssetDatabase asset_db;
    bool using_db = false;
    if (spec.scene_type == "file" && !base_dir.empty()) {
        std::error_code ec;
        std::filesystem::path scan_root = base_dir;
        if (scan_root.filename() == "scenes" && scan_root.has_parent_path()) {
            scan_root = scan_root.parent_path();
        }
        if (std::filesystem::is_directory(scan_root, ec) && !ec) {
            if (asset_db.scan(scan_root, false)) {
                assets.set_asset_database(&asset_db);
                using_db = true;
            }
        }
    }

    auto cleanup = [&]() noexcept {
        if (using_db) {
            assets.set_asset_database(nullptr);
        }
        pm.unload_all();
    };

    auto staged = scene::StagedScene::stage_document(doc, assets, base_dir, true);
    if (!staged) {
        cleanup();
        return std::unexpected(staged.error());
    }

    ecs::World world;
    auto map_res = staged->commit_instantiate(world);
    if (!map_res) {
        staged->rollback();
        cleanup();
        return std::unexpected(map_res.error());
    }
    ecs::propagate_transforms(world);

    rhi::SoftwareRhiBackend sw;
    rhi::RhiDeviceConfig cfg{};
    cfg.preferred_backend = rhi::RhiBackendKind::Software;
    cfg.headless = true;
    cfg.width = spec.width;
    cfg.height = spec.height;
    cfg.shadow_map_size = 1024u;
    cfg.ambient_color = doc.settings.ambient;
    cfg.enable_pbr_maps = spec.enable_nextgen;
    cfg.enable_bloom = spec.enable_bloom;
    cfg.enable_atmosphere = spec.enable_atmosphere;
    if (auto st = sw.init(cfg); !st) {
        cleanup();
        return std::unexpected(st.error());
    }
    if (!spec.debug_view_mode.empty()) {
        if (auto dm = rhi::parse_debug_view_mode(spec.debug_view_mode)) {
            sw.set_debug_view_mode(*dm);
        }
    }

    const uint32_t frame_count = std::max<uint32_t>(spec.frames, 1u);
    for (uint32_t f = 0u; f < frame_count; ++f) {
        auto rres = sw.render_world(world, assets);
        if (!rres) {
            sw.shutdown();
            cleanup();
            return std::unexpected(rres.error());
        }
    }

    std::vector<uint8_t> rgba8;
    uint32_t rw = 0u, rh = 0u;
    if (auto st = sw.readback_rgba8(rgba8, rw, rh); !st) {
        sw.shutdown();
        cleanup();
        return std::unexpected(st.error());
    }
    sw.shutdown();

    auto ppm_res = ppm_from_rgba8(rgba8, rw, rh);
    if (!ppm_res) {
        cleanup();
        return std::unexpected(ppm_res.error());
    }

    if (spec.enable_ui_overlay) {
        ui::UiContext ui_ctx;
        if (auto st = populate_golden_ui_overlay(ui_ctx, rw, rh); !st) {
            ui_ctx.shutdown();
            cleanup();
            return std::unexpected(st.error());
        }
        if (auto st = composite_ui_draw_list_cpu(*ppm_res, ui_ctx.draw_list(), ui_ctx.font(), &assets); !st) {
            ui_ctx.shutdown();
            cleanup();
            return std::unexpected(st.error());
        }
        ui_ctx.shutdown();
    }

    cleanup();
    return ppm_res;
}

VisualTestReport run_golden_manifest_software(const GoldenManifest& manifest,
                                              const std::filesystem::path& manifest_dir,
                                              const VisualEvalOptions& eval_opts,
                                              std::string_view case_filter) {
    VisualTestReport rep{};
    rep.backend = "software";
    rep.update_golden = eval_opts.update_golden;

    VisualEvalOptions sw_opts = eval_opts;
    sw_opts.use_gpu_thresholds = false;

    for (const GoldenCaseSpec& spec : manifest.cases) {
        if (!case_filter.empty() && spec.name != case_filter) {
            continue;
        }
        if (spec.backend != "all" && spec.backend != "software") {
            continue;
        }

        auto img_res = render_golden_case_software(
            spec, manifest_dir, nullptr, eval_opts.plugin_paths, eval_opts.auto_discover_plugins);
        if (!img_res) {
            VisualCaseResult cr{};
            cr.name = spec.name;
            cr.backend = "software";
            cr.width = spec.width;
            cr.height = spec.height;
            cr.golden_path = resolve_golden_image_path(spec, manifest_dir).string();
            cr.passed = false;
            cr.failure_reasons.push_back("Software render failed: " + img_res.error().message);
            rep.cases.push_back(std::move(cr));
        } else {
            VisualCaseResult cr = evaluate_visual_case(
                spec, manifest_dir, "software", *img_res, sw_opts);
            rep.cases.push_back(std::move(cr));
        }
    }

    rep.total_cases = static_cast<uint32_t>(rep.cases.size());
    for (const VisualCaseResult& cr : rep.cases) {
        if (cr.passed) {
            ++rep.passed_cases;
        } else {
            ++rep.failed_cases;
        }
    }
    rep.leaked_bytes_after_teardown = MemoryTracker::total_live_bytes();
    rep.passed = (rep.total_cases > 0u) && (rep.failed_cases == 0u) && (rep.leaked_bytes_after_teardown == 0ULL);
    return rep;
}

} // namespace stratum::test
