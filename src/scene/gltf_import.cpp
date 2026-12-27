#include "stratum/scene/gltf_import.hpp"

#include "stratum/assets/asset_database.hpp"
#include "stratum/assets/texture_compress.hpp"
#include "stratum/core/os.hpp"
#include "stratum/scene/prefab.hpp"
#include "stratum/scene/scene.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <format>
#include <fstream>
#include <unordered_map>
#include <unordered_set>

namespace stratum::scene {

namespace {

std::string sanitize_identifier(std::string_view raw, std::string_view fallback) {
    std::string out;
    out.reserve(raw.size());
    for (char c : raw) {
        if (std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-') {
            out.push_back(c);
        } else {
            out.push_back('_');
        }
    }
    // Collapse leading/trailing underscores lightly while keeping deterministic names
    if (out.empty()) {
        return std::string(fallback);
    }
    return out;
}

Status atomic_write_text(const std::filesystem::path& path, std::string_view content) {
    if (path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
        if (ec) {
            return std::unexpected(make_error(ErrorCode::IoError,
                                              "Failed creating output directory: " + ec.message()));
        }
    }

    static std::atomic<uint64_t> s_seq{0};
    const uint64_t seq = s_seq.fetch_add(1, std::memory_order_relaxed);
    std::filesystem::path tmp = path;
    tmp += std::format(".{}.{}.tmp", core::os_pid(), seq);

    {
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            return std::unexpected(make_error(ErrorCode::IoError,
                                              "Failed opening temporary output file: " + tmp.string()));
        }
        ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
        ofs.flush();
        if (!ofs.good()) {
            std::error_code rm_ec;
            std::filesystem::remove(tmp, rm_ec);
            return std::unexpected(make_error(ErrorCode::IoError,
                                              "Failed writing temporary output file: " + tmp.string()));
        }
    }

    if (auto st = core::os_atomic_replace_file(tmp, path); !st) {
        std::error_code rm_ec;
        std::filesystem::remove(tmp, rm_ec);
        return std::unexpected(make_error(ErrorCode::IoError,
                                          "Atomic rename failed for '" + path.string() + "': " + st.error().message));
    }
    return {};
}

Status copy_file_atomic(const std::filesystem::path& src, const std::filesystem::path& dst) {
    std::error_code ec;
    if (dst.has_parent_path()) {
        std::filesystem::create_directories(dst.parent_path(), ec);
        if (ec) {
            return std::unexpected(make_error(ErrorCode::IoError,
                                              "Failed creating rig directory: " + ec.message()));
        }
    }
    // Skip self-copy if input already lives at destination
    if (std::filesystem::exists(dst, ec) && std::filesystem::equivalent(src, dst, ec)) {
        return {};
    }
    static std::atomic<uint64_t> s_copy_seq{0};
    const uint64_t seq = s_copy_seq.fetch_add(1, std::memory_order_relaxed);
    std::filesystem::path tmp = dst;
    tmp += std::format(".{}.{}.tmp", core::os_pid(), seq);

    std::filesystem::copy_file(src, tmp, std::filesystem::copy_options::overwrite_existing, ec);
    if (ec) {
        std::error_code rm_ec;
        std::filesystem::remove(tmp, rm_ec);
        return std::unexpected(make_error(ErrorCode::IoError,
                                          "Failed copying '" + src.string() + "': " + ec.message()));
    }
    if (auto st = core::os_atomic_replace_file(tmp, dst); !st) {
        std::error_code rm_ec;
        std::filesystem::remove(tmp, rm_ec);
        return std::unexpected(make_error(ErrorCode::IoError,
                                          "Failed renaming copied file '" + dst.string() + "': " + st.error().message));
    }
    return {};
}

assets::TextureCompression slot_compression(assets::TextureCompression requested,
                                            bool is_normal_map) noexcept {
    if (requested == assets::TextureCompression::None) {
        return assets::TextureCompression::None;
    }
    if (is_normal_map) {
        return assets::TextureCompression::BC5;
    }
    // BC5 is 2-channel RG only; preserve all 3 RGB channels for albedo/emissive/ORM via BC3.
    if (requested == assets::TextureCompression::BC5) {
        return assets::TextureCompression::BC3;
    }
    return requested;
}

std::string build_entity_path(const std::vector<SceneEntity>& entities, size_t idx) {
    std::unordered_map<std::string_view, size_t> by_name;
    by_name.reserve(entities.size());
    for (size_t i = 0; i < entities.size(); ++i) {
        by_name.emplace(entities[i].name, i);
    }

    std::vector<std::string_view> chain;
    size_t cur = idx;
    std::unordered_set<size_t> guard;
    while (guard.insert(cur).second) {
        chain.push_back(entities[cur].name);
        if (entities[cur].parent.empty()) break;
        auto it = by_name.find(entities[cur].parent);
        if (it == by_name.end()) break;
        cur = it->second;
    }
    std::string path;
    for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
        if (!path.empty()) path.push_back('/');
        path.append(*it);
    }
    return path;
}

std::string make_unique_name(std::string base, std::unordered_set<std::string>& used) {
    if (used.insert(base).second) {
        return base;
    }
    for (uint32_t suffix = 2u;; ++suffix) {
        std::string candidate = std::format("{}_{}", base, suffix);
        if (used.insert(candidate).second) {
            return candidate;
        }
    }
}

bool subtree_has_renderable_content(const assets::GltfSceneDocument& gltf,
                                    int32_t node_idx,
                                    std::unordered_set<int32_t>& guard) {
    if (node_idx < 0 || static_cast<size_t>(node_idx) >= gltf.nodes.size()) return false;
    if (!guard.insert(node_idx).second) return false;
    const assets::GltfNode& n = gltf.nodes[static_cast<size_t>(node_idx)];
    if (n.mesh_index >= 0 && !gltf.meshes[static_cast<size_t>(n.mesh_index)].primitives.empty()) {
        return true;
    }
    for (int32_t c : n.children) {
        if (subtree_has_renderable_content(gltf, c, guard)) {
            return true;
        }
    }
    return false;
}

} // namespace

Result<GltfImportResult> import_gltf_asset(const std::filesystem::path& input_path,
                                           const GltfImportOptions& options) {
    auto gltf_res = assets::load_gltf_scene(input_path);
    if (!gltf_res) {
        return std::unexpected(gltf_res.error());
    }
    const assets::GltfSceneDocument& gltf = *gltf_res;

    const std::filesystem::path out_dir = options.out_dir.empty()
        ? (input_path.has_parent_path() ? input_path.parent_path() : std::filesystem::path("."))
        : options.out_dir;

    const std::string raw_name = !options.asset_name.empty()
        ? options.asset_name
        : (!input_path.stem().empty() ? input_path.stem().string() : gltf.name);
    const std::string safe_name = sanitize_identifier(raw_name, "ImportedAsset");

    const std::filesystem::path meshes_dir = out_dir / "assets" / "meshes";
    const std::filesystem::path textures_dir = out_dir / "assets" / "textures";
    const std::filesystem::path rigs_dir = out_dir / "assets" / "rigs";

    GltfImportResult result{};
    result.target = options.target;
    result.asset_name = safe_name;
    result.skin_count = gltf.skin_count;
    result.animation_count = gltf.animation_count;
    result.output_path = out_dir / (safe_name + (options.target == GltfImportTarget::Scene ? ".stscene" : ".stprefab"));

    // 1. Check existing output document so reimport preserves persistent EntityIds
    std::unordered_map<std::string, EntityId> existing_ids_by_path;
    std::unordered_map<std::string, EntityId> existing_ids_by_name;
    {
        std::error_code ec;
        if (std::filesystem::exists(result.output_path, ec) &&
            std::filesystem::is_regular_file(result.output_path, ec)) {
            result.was_reimport = true;
            if (options.preserve_existing_ids) {
                if (options.target == GltfImportTarget::Scene) {
                    if (auto prev = load_stscene(result.output_path)) {
                        for (size_t i = 0; i < prev->entities.size(); ++i) {
                            if (prev->entities[i].id.is_valid()) {
                                existing_ids_by_path.emplace(build_entity_path(prev->entities, i), prev->entities[i].id);
                                existing_ids_by_name.emplace(prev->entities[i].name, prev->entities[i].id);
                            }
                        }
                    }
                } else {
                    if (auto prev = load_stprefab(result.output_path)) {
                        for (size_t i = 0; i < prev->entities.size(); ++i) {
                            if (prev->entities[i].id.is_valid()) {
                                existing_ids_by_path.emplace(build_entity_path(prev->entities, i), prev->entities[i].id);
                                existing_ids_by_name.emplace(prev->entities[i].name, prev->entities[i].id);
                            }
                        }
                    }
                }
            }
        }
    }

    // 2. Write cooked .stmesh files for every primitive
    // Key: (mesh_index, prim_index) -> relative URI
    std::vector<std::vector<std::string>> prim_mesh_uris(gltf.meshes.size());
    for (size_t mi = 0; mi < gltf.meshes.size(); ++mi) {
        const assets::GltfMesh& gm = gltf.meshes[mi];
        prim_mesh_uris[mi].resize(gm.primitives.size());
        for (size_t pi = 0; pi < gm.primitives.size(); ++pi) {
            const std::string filename = std::format("{}_m{}_p{}.stmesh", safe_name, mi, pi);
            const std::filesystem::path dst = meshes_dir / filename;
            if (auto st = assets::save_stmesh(dst, gm.primitives[pi].mesh); !st) {
                return std::unexpected(st.error());
            }
            prim_mesh_uris[mi][pi] = "assets/meshes/" + filename;
            result.mesh_files.push_back(dst);
            ++result.mesh_count;
        }
    }

    // 3. Decode, pack ORM, optionally compress, and write .sttex files for materials
    struct EmittedTexMeta {
        std::filesystem::path abs_path;
        assets::TextureImportSettings settings{};
    };
    std::vector<EmittedTexMeta> emitted_tex_metas;

    // Cache decoded RGBA8 images by (image_index << 1 | srgb_bit)
    std::unordered_map<uint64_t, assets::TextureData> decoded_cache;
    auto get_decoded_image = [&](int32_t img_idx, bool srgb) -> Result<const assets::TextureData*> {
        if (img_idx < 0 || static_cast<size_t>(img_idx) >= gltf.images.size()) {
            return std::unexpected(make_error(ErrorCode::ParseError, "glTF image index out of range"));
        }
        const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(img_idx)) << 1u) | (srgb ? 1ULL : 0ULL);
        auto it = decoded_cache.find(key);
        if (it == decoded_cache.end()) {
            auto dec = assets::decode_gltf_image(gltf.images[static_cast<size_t>(img_idx)], srgb);
            if (!dec) {
                return std::unexpected(dec.error());
            }
            it = decoded_cache.emplace(key, std::move(*dec)).first;
        }
        return &it->second;
    };

    auto save_cooked_texture = [&](const assets::TextureData& src_rgba,
                                   const std::string& filename,
                                   bool srgb,
                                   bool is_normal_map) -> Result<std::string> {
        assets::TextureImportSettings tset{};
        tset.srgb = is_normal_map ? false : srgb;
        tset.generate_mipmaps = options.generate_mipmaps;
        tset.flip_y = false;
        tset.is_normal_map = is_normal_map;
        tset.compression = slot_compression(options.compression, is_normal_map);
        tset.max_size = options.max_texture_size;

        assets::TextureData cooked{};
        if (tset.compression != assets::TextureCompression::None || tset.max_size > 0u) {
            auto comp = assets::compress_texture_mipchain(src_rgba, tset);
            if (!comp) {
                return std::unexpected(comp.error());
            }
            cooked = std::move(*comp);
        } else {
            cooked = src_rgba;
            cooked.srgb = tset.srgb;
            cooked.mip_levels = tset.generate_mipmaps
                ? assets::compute_mip_levels(cooked.width, cooked.height)
                : 1u;
        }

        const std::filesystem::path dst = textures_dir / filename;
        if (auto st = assets::save_sttex(dst, cooked); !st) {
            return std::unexpected(st.error());
        }
        result.texture_files.push_back(dst);
        emitted_tex_metas.push_back(EmittedTexMeta{dst, tset});
        ++result.texture_count;
        return std::string("assets/textures/") + filename;
    };

    std::unordered_map<std::string, std::string> single_tex_uri_cache;
    auto emit_image_slot = [&](int32_t img_idx,
                               std::string_view slot_tag,
                               bool srgb,
                               bool is_normal) -> Result<std::string> {
        const std::string cache_key = std::format("{}_{}_{}", slot_tag, img_idx, srgb ? 1 : 0);
        auto it = single_tex_uri_cache.find(cache_key);
        if (it != single_tex_uri_cache.end()) {
            return it->second;
        }
        auto dec = get_decoded_image(img_idx, srgb);
        if (!dec) {
            return std::unexpected(dec.error());
        }
        const std::string filename = std::format("{}_{}_img{}.sttex", safe_name, slot_tag, img_idx);
        auto uri = save_cooked_texture(**dec, filename, srgb, is_normal);
        if (!uri) {
            return std::unexpected(uri.error());
        }
        single_tex_uri_cache.emplace(cache_key, *uri);
        return *uri;
    };

    std::vector<SceneMaterial> scene_materials(gltf.materials.size());
    for (size_t mi = 0; mi < gltf.materials.size(); ++mi) {
        const assets::GltfMaterial& gm = gltf.materials[mi];
        SceneMaterial sm{};
        sm.albedo = gm.base_color_factor;
        sm.metallic = std::clamp(gm.metallic_factor, 0.0f, 1.0f);
        sm.roughness = std::clamp(gm.roughness_factor, 0.0f, 1.0f);
        sm.emissive = std::max({gm.emissive_factor.x, gm.emissive_factor.y, gm.emissive_factor.z, 0.0f});
        sm.flags = assets::encode_gltf_material_flags(gm.alpha_mode, gm.alpha_cutoff, gm.double_sided);
        sm.alpha_mode = static_cast<uint8_t>(gm.alpha_mode);
        sm.alpha_cutoff = std::clamp(gm.alpha_cutoff, 0.0f, 1.0f);

        if (gm.base_color_texture.valid()) {
            auto uri = emit_image_slot(gm.base_color_texture.image_index, "albedo", true, false);
            if (!uri) return std::unexpected(uri.error());
            sm.albedo_tex = std::move(*uri);
        }
        if (gm.normal_texture.valid()) {
            auto uri = emit_image_slot(gm.normal_texture.image_index, "normal", false, true);
            if (!uri) return std::unexpected(uri.error());
            sm.normal_tex = std::move(*uri);
        }
        if (gm.emissive_texture.valid()) {
            auto uri = emit_image_slot(gm.emissive_texture.image_index, "emissive", true, false);
            if (!uri) return std::unexpected(uri.error());
            sm.emissive_tex = std::move(*uri);
        }
        if (gm.occlusion_texture.valid() || gm.metallic_roughness_texture.valid()) {
            const assets::TextureData* occ_ptr = nullptr;
            const assets::TextureData* mr_ptr = nullptr;
            if (gm.occlusion_texture.valid()) {
                auto dec = get_decoded_image(gm.occlusion_texture.image_index, false);
                if (!dec) return std::unexpected(dec.error());
                occ_ptr = *dec;
            }
            if (gm.metallic_roughness_texture.valid()) {
                auto dec = get_decoded_image(gm.metallic_roughness_texture.image_index, false);
                if (!dec) return std::unexpected(dec.error());
                mr_ptr = *dec;
            }
            auto orm_res = assets::pack_orm_texture(occ_ptr, gm.occlusion_texture.strength, mr_ptr);
            if (!orm_res) {
                return std::unexpected(orm_res.error());
            }
            const std::string orm_file = std::format("{}_orm_mat{}.sttex", safe_name, mi);
            auto uri = save_cooked_texture(*orm_res, orm_file, false, false);
            if (!uri) return std::unexpected(uri.error());
            sm.orm_tex = std::move(*uri);
        }

        scene_materials[mi] = std::move(sm);
    }

    // 4. Copy skeleton rig container (.glb or .gltf + external .bin files) when skins exist
    std::string rig_rel_uri;
    if (gltf.skin_count > 0) {
        std::string ext = input_path.extension().string();
        for (char& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (ext != ".glb" && ext != ".gltf") {
            ext = gltf.is_glb ? ".glb" : ".gltf";
        }
        const std::string rig_file = safe_name + ext;
        const std::filesystem::path rig_dst = rigs_dir / rig_file;
        if (auto st = copy_file_atomic(input_path, rig_dst); !st) {
            return std::unexpected(st.error());
        }
        rig_rel_uri = "assets/rigs/" + rig_file;
        result.skeleton_files.push_back(rig_dst);

        if (ext == ".gltf" && !gltf.external_buffer_uris.empty()) {
            const std::filesystem::path src_base = input_path.parent_path();
            for (const std::string& buf_uri : gltf.external_buffer_uris) {
                // URL-decode %XX before validating relative path containment
                std::string decoded;
                decoded.reserve(buf_uri.size());
                auto hex_nib = [](char ch) noexcept -> int {
                    if (ch >= '0' && ch <= '9') return ch - '0';
                    if (ch >= 'a' && ch <= 'f') return 10 + (ch - 'a');
                    if (ch >= 'A' && ch <= 'F') return 10 + (ch - 'A');
                    return -1;
                };
                for (size_t i = 0; i < buf_uri.size(); ++i) {
                    if (buf_uri[i] == '%' && i + 2 < buf_uri.size()) {
                        const int hi = hex_nib(buf_uri[i + 1]);
                        const int lo = hex_nib(buf_uri[i + 2]);
                        if (hi >= 0 && lo >= 0) {
                            decoded.push_back(static_cast<char>((hi << 4) | lo));
                            i += 2;
                            continue;
                        }
                    }
                    decoded.push_back(buf_uri[i]);
                }
                const std::filesystem::path rel_buf(decoded);
                if (rel_buf.is_absolute() || rel_buf.has_root_path() || rel_buf.has_root_name()) {
                    continue;
                }
                bool escapes = false;
                for (const auto& part : rel_buf.lexically_normal()) {
                    if (part == "..") {
                        escapes = true;
                        break;
                    }
                }
                if (escapes) {
                    continue;
                }
                const std::filesystem::path src_buf = src_base / rel_buf.lexically_normal();
                const std::filesystem::path dst_buf = rigs_dir / rel_buf.lexically_normal();
                std::error_code ec;
                if (std::filesystem::exists(src_buf, ec) && std::filesystem::is_regular_file(src_buf, ec)) {
                    if (auto st = copy_file_atomic(src_buf, dst_buf); !st) {
                        return std::unexpected(st.error());
                    }
                    result.skeleton_files.push_back(dst_buf);
                }
            }
        }
    }

    // 5. Traverse glTF node hierarchy -> emit SceneEntities, SceneCameras, SceneLights
    std::vector<SceneEntity> entities;
    std::vector<SceneCamera> cameras;
    std::vector<SceneLight> lights;
    std::unordered_set<std::string> used_entity_names;
    std::unordered_set<std::string> used_cam_names;
    std::unordered_set<std::string> used_light_names;
    std::unordered_set<int32_t> visited_nodes;

    auto traverse = [&](auto& self,
                        int32_t node_idx,
                        const std::string& parent_entity_name,
                        const Mat4& parent_world_mat,
                        const Quat& parent_world_rot) -> void {
        if (node_idx < 0 || static_cast<size_t>(node_idx) >= gltf.nodes.size()) return;
        if (!visited_nodes.insert(node_idx).second) return;

        const assets::GltfNode& node = gltf.nodes[static_cast<size_t>(node_idx)];
        const Mat4 local_mat = Mat4::trs(Vec3(node.translation), node.rotation, Vec3(node.scale));
        const Mat4 world_mat = parent_world_mat * local_mat;
        const Quat world_rot = (parent_world_rot * node.rotation).normalized();
        const Float3 world_pos = world_mat.transform_point(Vec3::zero()).to_float3();

        // Extract Camera if attached to node
        if (node.camera_index >= 0 && static_cast<size_t>(node.camera_index) < gltf.cameras.size()) {
            const assets::GltfCamera& gc = gltf.cameras[static_cast<size_t>(node.camera_index)];
            const std::string raw_cam = !gc.name.empty() ? gc.name
                : (!node.name.empty() ? node.name : std::format("Camera_{}", node.camera_index));
            SceneCamera sc{};
            sc.name = make_unique_name(sanitize_identifier(raw_cam, "Camera"), used_cam_names);
            sc.pos = world_pos;
            const Vec3 fwd = normalize(world_rot.rotate(Vec3(0.0f, 0.0f, -1.0f)));
            sc.look_at = (Vec3(world_pos) + fwd * 5.0f).to_float3();
            sc.fov = gc.fov_y_deg;
            sc.near_z = gc.near_z;
            sc.far_z = gc.far_z;
            sc.primary = cameras.empty();
            cameras.push_back(std::move(sc));
        }

        // Extract KHR_lights_punctual Light if attached to node
        if (node.light_index >= 0 && static_cast<size_t>(node.light_index) < gltf.lights.size()) {
            const assets::GltfLight& gl = gltf.lights[static_cast<size_t>(node.light_index)];
            const std::string raw_lt = !gl.name.empty() ? gl.name
                : (!node.name.empty() ? node.name : std::format("Light_{}", node.light_index));
            SceneLight sl{};
            sl.name = make_unique_name(sanitize_identifier(raw_lt, "Light"), used_light_names);
            if (gl.type == assets::GltfLightType::Point) sl.type = "point";
            else if (gl.type == assets::GltfLightType::Spot) sl.type = "spot";
            else sl.type = "directional";
            sl.cast_shadows = (sl.type == "directional");

            Vec3 light_dir = world_rot.rotate(Vec3(0.0f, 0.0f, -1.0f));
            if (length_sq(light_dir) <= 1e-12f) {
                light_dir = Vec3(0.0f, -1.0f, 0.0f);
            } else {
                light_dir = normalize(light_dir);
            }
            sl.dir = light_dir.to_float3();
            sl.pos = world_pos;
            sl.color = gl.color;
            sl.intensity = gl.intensity;
            sl.range = gl.range;
            sl.inner_cone_deg = degrees(gl.inner_cone_angle);
            sl.outer_cone_deg = degrees(gl.outer_cone_angle);
            lights.push_back(std::move(sl));
        }

        // Determine if this node should emit a SceneEntity (mesh node, or group node with renderable descendants)
        const bool has_mesh = (node.mesh_index >= 0 &&
                               static_cast<size_t>(node.mesh_index) < gltf.meshes.size() &&
                               !gltf.meshes[static_cast<size_t>(node.mesh_index)].primitives.empty());
        bool has_renderable_child = false;
        for (int32_t cidx : node.children) {
            std::unordered_set<int32_t> probe;
            if (subtree_has_renderable_content(gltf, cidx, probe)) {
                has_renderable_child = true;
                break;
            }
        }
        const bool is_cam_or_light_only = !has_mesh && !has_renderable_child &&
                                          (node.camera_index >= 0 || node.light_index >= 0);

        std::string next_parent = parent_entity_name;
        if (has_mesh || has_renderable_child || (!is_cam_or_light_only && gltf.skin_count == 0)) {
            const std::string base_nm = !node.name.empty()
                ? sanitize_identifier(node.name, std::format("Node_{}", node_idx))
                : std::format("Node_{}", node_idx);
            const std::string ent_name = make_unique_name(base_nm, used_entity_names);

            SceneEntity ent{};
            ent.name = ent_name;
            ent.parent = parent_entity_name;
            ent.pos = node.translation;
            ent.rot = assets::quat_to_euler_xyz_deg(node.rotation);
            ent.scale = node.scale;
            ent.visible = true;

            if (has_mesh) {
                const assets::GltfMesh& gm = gltf.meshes[static_cast<size_t>(node.mesh_index)];
                if (gm.primitives.size() == 1u) {
                    const assets::GltfPrimitive& prim = gm.primitives[0];
                    ent.mesh = prim_mesh_uris[static_cast<size_t>(node.mesh_index)][0];
                    if (prim.material_index >= 0 &&
                        static_cast<size_t>(prim.material_index) < scene_materials.size()) {
                        ent.material = scene_materials[static_cast<size_t>(prim.material_index)];
                    } else {
                        ent.material = SceneMaterial{};
                    }
                    if (node.skin_index >= 0 && !rig_rel_uri.empty()) {
                        ent.skeleton = SceneSkeleton{
                            .uri = rig_rel_uri,
                            .clip = 0u,
                            .speed = 1.0f,
                            .playing = true,
                            .looping = true,
                            .anim_graph_uri = {}
                        };
                    }
                    entities.push_back(std::move(ent));
                } else {
                    // Multi-primitive mesh: emit parent transform node + one child entity per primitive
                    entities.push_back(std::move(ent));
                    for (size_t pi = 0; pi < gm.primitives.size(); ++pi) {
                        const assets::GltfPrimitive& prim = gm.primitives[pi];
                        SceneEntity sub{};
                        sub.name = make_unique_name(std::format("{}_prim{}", ent_name, pi), used_entity_names);
                        sub.parent = ent_name;
                        sub.pos = {0.0f, 0.0f, 0.0f};
                        sub.rot = {0.0f, 0.0f, 0.0f};
                        sub.scale = {1.0f, 1.0f, 1.0f};
                        sub.visible = true;
                        sub.mesh = prim_mesh_uris[static_cast<size_t>(node.mesh_index)][pi];
                        if (prim.material_index >= 0 &&
                            static_cast<size_t>(prim.material_index) < scene_materials.size()) {
                            sub.material = scene_materials[static_cast<size_t>(prim.material_index)];
                        } else {
                            sub.material = SceneMaterial{};
                        }
                        if (node.skin_index >= 0 && !rig_rel_uri.empty()) {
                            sub.skeleton = SceneSkeleton{
                                .uri = rig_rel_uri,
                                .clip = 0u,
                                .speed = 1.0f,
                                .playing = true,
                                .looping = true,
                                .anim_graph_uri = {}
                            };
                        }
                        entities.push_back(std::move(sub));
                    }
                }
            } else {
                entities.push_back(std::move(ent));
            }
            next_parent = ent_name;
        }

        for (int32_t cidx : node.children) {
            self(self, cidx, next_parent, world_mat, world_rot);
        }
    };

    for (int32_t root_idx : gltf.root_nodes) {
        traverse(traverse, root_idx, {}, Mat4::identity(), Quat::identity());
    }

    // Fallback: if a glTF had meshes[] but empty nodes[]/scenes[], emit direct entities for each mesh
    if (entities.empty() && !gltf.meshes.empty()) {
        for (size_t mi = 0; mi < gltf.meshes.size(); ++mi) {
            const assets::GltfMesh& gm = gltf.meshes[mi];
            const std::string base_nm = !gm.name.empty()
                ? sanitize_identifier(gm.name, std::format("Mesh_{}", mi))
                : std::format("Mesh_{}", mi);
            for (size_t pi = 0; pi < gm.primitives.size(); ++pi) {
                SceneEntity ent{};
                ent.name = make_unique_name(
                    gm.primitives.size() == 1u ? base_nm : std::format("{}_prim{}", base_nm, pi),
                    used_entity_names);
                ent.mesh = prim_mesh_uris[mi][pi];
                const int32_t mat_idx = gm.primitives[pi].material_index;
                if (mat_idx >= 0 && static_cast<size_t>(mat_idx) < scene_materials.size()) {
                    ent.material = scene_materials[static_cast<size_t>(mat_idx)];
                } else {
                    ent.material = SceneMaterial{};
                }
                entities.push_back(std::move(ent));
            }
        }
    }

    // 6. Assign deterministic, reimport-stable persistent EntityIds
    std::unordered_set<EntityId> claimed_ids;
    claimed_ids.reserve(entities.size());
    for (size_t i = 0; i < entities.size(); ++i) {
        const std::string lpath = build_entity_path(entities, i);
        EntityId assigned{};
        if (options.preserve_existing_ids) {
            if (auto it = existing_ids_by_path.find(lpath);
                it != existing_ids_by_path.end() && !claimed_ids.contains(it->second)) {
                assigned = it->second;
            } else if (auto it2 = existing_ids_by_name.find(entities[i].name);
                       it2 != existing_ids_by_name.end() && !claimed_ids.contains(it2->second)) {
                assigned = it2->second;
            }
        }
        if (!assigned.is_valid()) {
            assigned = EntityId::from_path(safe_name, lpath);
            uint32_t salt = 1u;
            while (claimed_ids.contains(assigned)) {
                assigned = EntityId::from_path(safe_name, std::format("{}#{}", lpath, salt++));
            }
        }
        claimed_ids.insert(assigned);
        entities[i].id = assigned;
    }

    result.entity_count = static_cast<uint32_t>(entities.size());
    result.camera_count = static_cast<uint32_t>(cameras.size());
    result.light_count = static_cast<uint32_t>(lights.size());

    // 7. Write schema v2 .stscene or .stprefab atomically
    if (options.target == GltfImportTarget::Scene) {
        SceneDocument sdoc{};
        sdoc.schema_version = kCurrentSceneSchemaVersion;
        sdoc.name = safe_name;
        sdoc.cameras = std::move(cameras);
        sdoc.lights = std::move(lights);
        sdoc.entities = std::move(entities);
        ensure_scene_entity_ids(sdoc);
        if (auto vst = validate_scene(sdoc); !vst) {
            return std::unexpected(vst.error());
        }
        if (auto wst = atomic_write_text(result.output_path, format_stscene(sdoc)); !wst) {
            return std::unexpected(wst.error());
        }
    } else {
        PrefabDocument pdoc{};
        pdoc.schema_version = kCurrentSceneSchemaVersion;
        pdoc.name = safe_name;
        pdoc.entities = std::move(entities);
        ensure_prefab_entity_ids(pdoc);
        if (auto vst = validate_prefab(pdoc); !vst) {
            return std::unexpected(vst.error());
        }
        if (auto wst = atomic_write_text(result.output_path, format_stprefab(pdoc)); !wst) {
            return std::unexpected(wst.error());
        }
    }

    // 8. Scan & update .stmeta UUID sidecars via AssetDatabase (preserving existing UUIDs on reimport!)
    if (options.write_meta) {
        assets::AssetDatabase db;
        db.set_scene_dependency_extractor([](const std::filesystem::path& sp) {
            return extract_scene_dependencies(sp);
        });
        db.set_prefab_dependency_extractor([](const std::filesystem::path& pp) {
            return extract_prefab_dependencies(pp);
        });
        if (auto sst = db.scan(out_dir, true); !sst) {
            return std::unexpected(sst.error());
        }

        // Sync exact texture import settings (srgb, normal_map, compression) into emitted .sttex .stmeta
        for (const EmittedTexMeta& tm : emitted_tex_metas) {
            if (const assets::AssetRecord* rec = db.find_by_path(tm.abs_path)) {
                if (rec->meta.texture != tm.settings) {
                    if (auto rst = db.reimport(rec->uuid.to_string(), tm.settings, std::nullopt); !rst) {
                        return std::unexpected(rst.error());
                    }
                }
            }
        }

        if (const assets::AssetRecord* out_rec = db.find_by_path(result.output_path)) {
            result.output_uuid = out_rec->uuid;
        }
    }

    return result;
}

} // namespace stratum::scene
