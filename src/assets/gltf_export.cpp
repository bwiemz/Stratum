#include "stratum/assets/gltf_export.hpp"

#include "stratum/core/hash.hpp"
#include "stratum/core/os.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <format>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace stratum::assets {

namespace {

float sanitize_f32(float v, float fallback = 0.0f) noexcept {
    if (!std::isfinite(v)) return fallback;
    if (v == 0.0f) return 0.0f; // canonicalize -0.0f -> +0.0f
    return v;
}

std::string fmt_f32(float v) {
    const float clean = sanitize_f32(v, 0.0f);
    char buf[48];
    // Locale-independent shortest exact round-trip representation for IEEE-754 float32
    const auto res = std::to_chars(buf, buf + sizeof(buf), clean);
    if (res.ec == std::errc{}) {
        std::string out(buf, static_cast<size_t>(res.ptr - buf));
        if (out == "-0") return "0";
        return out;
    }
    return "0";
}

Quat safe_unit_quat(Quat q) noexcept {
    if (!std::isfinite(q.x) || !std::isfinite(q.y) ||
        !std::isfinite(q.z) || !std::isfinite(q.w)) {
        return Quat::identity();
    }
    const double dx = static_cast<double>(q.x);
    const double dy = static_cast<double>(q.y);
    const double dz = static_cast<double>(q.z);
    const double dw = static_cast<double>(q.w);
    const double len = std::sqrt(dx * dx + dy * dy + dz * dz + dw * dw);
    if (!std::isfinite(len) || len <= 1e-12) {
        return Quat::identity();
    }
    const double inv = 1.0 / len;
    const Quat out{
        sanitize_f32(static_cast<float>(dx * inv)),
        sanitize_f32(static_cast<float>(dy * inv)),
        sanitize_f32(static_cast<float>(dz * inv)),
        sanitize_f32(static_cast<float>(dw * inv))
    };
    const float norm_sq = out.x * out.x + out.y * out.y + out.z * out.z + out.w * out.w;
    if (!std::isfinite(norm_sq) || norm_sq <= 1e-6f) {
        return Quat::identity();
    }
    return out;
}

std::string json_quote(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 2u);
    out.push_back('"');
    for (char ch : s) {
        const unsigned char c = static_cast<unsigned char>(ch);
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    out += std::format("\\u{:04x}", static_cast<uint32_t>(c));
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out.push_back('"');
    return out;
}

struct BufferViewSpec {
    size_t byte_offset = 0;
    size_t byte_length = 0;
    uint32_t target = 0; // 34962 ARRAY_BUFFER, 34963 ELEMENT_ARRAY_BUFFER, 0 none
};

struct AccessorSpec {
    uint32_t buffer_view = 0;
    uint32_t component_type = 5126; // 5126 FLOAT, 5123 UNSIGNED_SHORT, 5125 UNSIGNED_INT
    size_t count = 0;
    std::string type; // "SCALAR" | "VEC2" | "VEC3" | "VEC4"
    bool has_min_max = false;
    std::array<float, 3> min_v{0.0f, 0.0f, 0.0f};
    std::array<float, 3> max_v{0.0f, 0.0f, 0.0f};
};

class BinBuilder {
public:
    uint32_t append_view(const void* data, size_t byte_len, uint32_t target = 0) {
        align4();
        const size_t offset = bytes.size();
        if (byte_len > 0u) {
            const auto* src = static_cast<const uint8_t*>(data);
            bytes.insert(bytes.end(), src, src + byte_len);
        }
        align4();
        const uint32_t idx = static_cast<uint32_t>(views.size());
        views.push_back(BufferViewSpec{offset, byte_len, target});
        return idx;
    }

    uint32_t add_vec2_f32(const std::vector<Float2>& data) {
        const uint32_t bv = append_view(data.data(), data.size() * sizeof(Float2), 34962u);
        const uint32_t idx = static_cast<uint32_t>(accessors.size());
        accessors.push_back(AccessorSpec{bv, 5126u, data.size(), "VEC2", false, {}, {}});
        return idx;
    }

    uint32_t add_vec3_f32(const std::vector<Float3>& data, bool emit_bounds) {
        const uint32_t bv = append_view(data.data(), data.size() * sizeof(Float3), 34962u);
        AccessorSpec acc{};
        acc.buffer_view = bv;
        acc.component_type = 5126u;
        acc.count = data.size();
        acc.type = "VEC3";
        if (emit_bounds && !data.empty()) {
            acc.has_min_max = true;
            acc.min_v = {data[0].x, data[0].y, data[0].z};
            acc.max_v = {data[0].x, data[0].y, data[0].z};
            for (const Float3& v : data) {
                acc.min_v[0] = std::min(acc.min_v[0], v.x);
                acc.min_v[1] = std::min(acc.min_v[1], v.y);
                acc.min_v[2] = std::min(acc.min_v[2], v.z);
                acc.max_v[0] = std::max(acc.max_v[0], v.x);
                acc.max_v[1] = std::max(acc.max_v[1], v.y);
                acc.max_v[2] = std::max(acc.max_v[2], v.z);
            }
        }
        const uint32_t idx = static_cast<uint32_t>(accessors.size());
        accessors.push_back(std::move(acc));
        return idx;
    }

    uint32_t add_vec4_f32(const std::vector<Float4>& data) {
        const uint32_t bv = append_view(data.data(), data.size() * sizeof(Float4), 34962u);
        const uint32_t idx = static_cast<uint32_t>(accessors.size());
        accessors.push_back(AccessorSpec{bv, 5126u, data.size(), "VEC4", false, {}, {}});
        return idx;
    }

    uint32_t add_indices(const std::vector<uint32_t>& indices, size_t vertex_count) {
        if (vertex_count <= 65535u) {
            std::vector<uint16_t> idx16(indices.size());
            for (size_t i = 0; i < indices.size(); ++i) {
                idx16[i] = static_cast<uint16_t>(indices[i]);
            }
            const uint32_t bv = append_view(idx16.data(), idx16.size() * sizeof(uint16_t), 34963u);
            const uint32_t idx = static_cast<uint32_t>(accessors.size());
            accessors.push_back(AccessorSpec{bv, 5123u, idx16.size(), "SCALAR", false, {}, {}});
            return idx;
        }
        const uint32_t bv = append_view(indices.data(), indices.size() * sizeof(uint32_t), 34963u);
        const uint32_t idx = static_cast<uint32_t>(accessors.size());
        accessors.push_back(AccessorSpec{bv, 5125u, indices.size(), "SCALAR", false, {}, {}});
        return idx;
    }

    void align4() {
        while ((bytes.size() & 3u) != 0u) {
            bytes.push_back(0u);
        }
    }

    std::vector<uint8_t> bytes;
    std::vector<BufferViewSpec> views;
    std::vector<AccessorSpec> accessors;
};

void write_stratum_extras_object(std::ostringstream& oss, const GltfStratumExtras& ex) {
    oss << "{\"stratum\":{";
    bool first = true;
    auto sep = [&]() {
        if (!first) oss << ",";
        first = false;
    };
    if (!ex.anim_graph_uri.empty()) {
        sep();
        oss << "\"anim_graph_uri\":" << json_quote(ex.anim_graph_uri);
    }
    if (!ex.entity_id.empty()) {
        sep();
        oss << "\"entity_id\":" << json_quote(ex.entity_id);
    }
    if (!ex.export_scope.empty()) {
        sep();
        oss << "\"export_scope\":" << json_quote(ex.export_scope);
    }
    if (!ex.material_graph_uri.empty()) {
        sep();
        oss << "\"material_graph_uri\":" << json_quote(ex.material_graph_uri);
    }
    if (!ex.physics_body.empty()) {
        sep();
        oss << "\"physics_body\":" << json_quote(ex.physics_body);
    }
    if (ex.physics_collision_layer != 0u) {
        sep();
        oss << "\"physics_collision_layer\":" << ex.physics_collision_layer;
    }
    if (ex.physics_collision_mask != 0u) {
        sep();
        oss << "\"physics_collision_mask\":" << ex.physics_collision_mask;
    }
    if (ex.has_physics_ccd) {
        sep();
        oss << "\"physics_enable_ccd\":" << (ex.physics_enable_ccd ? "true" : "false");
    }
    if (ex.physics_friction >= 0.0f) {
        sep();
        oss << "\"physics_friction\":" << fmt_f32(ex.physics_friction);
    }
    if (ex.has_physics_trigger) {
        sep();
        oss << "\"physics_is_trigger\":" << (ex.physics_is_trigger ? "true" : "false");
    }
    if (ex.physics_mass >= 0.0f) {
        sep();
        oss << "\"physics_mass\":" << fmt_f32(ex.physics_mass);
    }
    if (ex.physics_restitution >= 0.0f) {
        sep();
        oss << "\"physics_restitution\":" << fmt_f32(ex.physics_restitution);
    }
    if (!ex.prefab_uri.empty()) {
        sep();
        oss << "\"prefab_uri\":" << json_quote(ex.prefab_uri);
    }
    if (!ex.scene_revision.empty()) {
        sep();
        oss << "\"scene_revision\":" << json_quote(ex.scene_revision);
    }
    if (!ex.custom_props.empty()) {
        std::vector<std::pair<std::string, std::string>> sorted = ex.custom_props;
        std::sort(sorted.begin(), sorted.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        for (const auto& [k, v] : sorted) {
            sep();
            oss << json_quote(k) << ":" << json_quote(v);
        }
    }
    oss << "}}";
}

Float3 safe_norm(Float3 v, Float3 fb = {0.0f, 1.0f, 0.0f}) noexcept {
    const float x = sanitize_f32(v.x, 0.0f);
    const float y = sanitize_f32(v.y, 0.0f);
    const float z = sanitize_f32(v.z, 0.0f);
    const float lsq = x * x + y * y + z * z;
    if (!std::isfinite(lsq) || lsq <= 1e-20f) return fb;
    const float inv = 1.0f / std::sqrt(lsq);
    return {sanitize_f32(x * inv), sanitize_f32(y * inv), sanitize_f32(z * inv)};
}

Float3 ortho_tangent_for(Float3 n) noexcept {
    const Vec3 nv(n);
    const Vec3 up = (std::abs(nv.y) < 0.99f) ? Vec3(0.0f, 1.0f, 0.0f) : Vec3(1.0f, 0.0f, 0.0f);
    return safe_norm(cross(up, nv).to_float3(), {1.0f, 0.0f, 0.0f});
}

void push_le32(std::vector<uint8_t>& out, uint32_t v) {
    uint8_t b[4];
    std::memcpy(b, &v, 4);
    out.insert(out.end(), b, b + 4);
}

Status atomic_write_binary(const std::filesystem::path& path, std::span<const uint8_t> data) {
    if (path.empty()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Empty GLB output path"));
    }
    if (path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
        if (ec) {
            return std::unexpected(make_error(ErrorCode::IoError,
                                              "Failed creating GLB output directory: " + ec.message()));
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
                                              "Failed opening temporary GLB file: " + tmp.string()));
        }
        if (!data.empty()) {
            ofs.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
        }
        ofs.flush();
        if (!ofs.good()) {
            std::error_code rm_ec;
            std::filesystem::remove(tmp, rm_ec);
            return std::unexpected(make_error(ErrorCode::IoError,
                                              "Failed writing temporary GLB file: " + tmp.string()));
        }
    }

    if (auto st = core::os_atomic_replace_file(tmp, path); !st) {
        std::error_code rm_ec;
        std::filesystem::remove(tmp, rm_ec);
        return std::unexpected(make_error(ErrorCode::IoError,
                                          "Atomic replace failed for GLB '" + path.string() + "': " + st.error().message));
    }
    return {};
}

} // namespace

Result<std::vector<uint8_t>> serialize_gltf_to_glb(const GltfSceneDocument& doc,
                                                   const GltfGlbWriteOptions& options) {
    BinBuilder bin{};
    std::set<std::string> extensions_used;

    // 1. Pack embedded images into BIN chunk bufferViews
    struct EncodedImageView {
        int32_t buffer_view = -1;
        std::string mime_type;
        std::string name;
    };
    std::vector<EncodedImageView> image_views(doc.images.size());
    std::vector<int32_t> image_to_texture(doc.images.size(), -1);
    uint32_t texture_count = 0;

    for (size_t ii = 0; ii < doc.images.size(); ++ii) {
        const GltfImage& img = doc.images[ii];
        if (img.encoded_bytes.empty()) {
            continue;
        }
        const uint32_t bv = bin.append_view(img.encoded_bytes.data(), img.encoded_bytes.size(), 0u);
        image_views[ii].buffer_view = static_cast<int32_t>(bv);
        image_views[ii].mime_type = img.mime_type.empty() ? std::string("image/png") : img.mime_type;
        image_views[ii].name = img.name;
        image_to_texture[ii] = static_cast<int32_t>(texture_count++);
    }

    auto resolve_tex_idx = [&](const GltfTextureRef& ref) -> int32_t {
        if (!ref.valid() || static_cast<size_t>(ref.image_index) >= image_to_texture.size()) {
            return -1;
        }
        return image_to_texture[static_cast<size_t>(ref.image_index)];
    };

    // 2. Pack mesh primitives & optional morph targets into BIN chunk accessors
    struct BuiltMorphTarget {
        int32_t pos_acc = -1;
        int32_t nrm_acc = -1;
    };
    struct BuiltPrimitive {
        int32_t pos_acc = -1;
        int32_t nrm_acc = -1;
        int32_t tan_acc = -1;
        int32_t uv_acc = -1;
        int32_t idx_acc = -1;
        int32_t material_index = -1;
        std::vector<BuiltMorphTarget> targets;
    };
    struct BuiltMesh {
        std::string name;
        std::vector<BuiltPrimitive> primitives;
        std::vector<float> morph_weights;
        std::vector<std::string> morph_target_names;
    };

    std::vector<BuiltMesh> emitted_meshes;
    emitted_meshes.reserve(doc.meshes.size());
    std::vector<int32_t> mesh_remap(doc.meshes.size(), -1);
    for (size_t mi = 0; mi < doc.meshes.size(); ++mi) {
        const GltfMesh& src_m = doc.meshes[mi];
        BuiltMesh dst_m{};
        dst_m.name = src_m.name;
        dst_m.morph_weights.reserve(src_m.morph_weights.size());
        for (float w : src_m.morph_weights) {
            dst_m.morph_weights.push_back(sanitize_f32(w, 0.0f));
        }
        dst_m.morph_target_names = src_m.morph_target_names;

        for (const GltfPrimitive& src_p : src_m.primitives) {
            const size_t n_verts = src_p.mesh.vertices.size();
            const size_t tri_idx_count = (src_p.mesh.indices.size() / 3u) * 3u;
            if (n_verts == 0u || tri_idx_count < 3u) {
                continue;
            }
            for (size_t ii = 0; ii < tri_idx_count; ++ii) {
                if (src_p.mesh.indices[ii] >= n_verts) {
                    return std::unexpected(make_error(ErrorCode::ValidationError,
                                                      "GLB export mesh index out of vertex bounds"));
                }
            }
            std::vector<uint32_t> clean_indices(
                src_p.mesh.indices.begin(),
                src_p.mesh.indices.begin() + static_cast<ptrdiff_t>(tri_idx_count));

            std::vector<Float3> positions(n_verts);
            std::vector<Float3> normals(n_verts);
            std::vector<Float4> tangents;
            if (options.include_tangents) {
                tangents.resize(n_verts);
            }
            std::vector<Float2> uvs(n_verts);

            for (size_t v = 0; v < n_verts; ++v) {
                const PackedVertex& pv = src_p.mesh.vertices[v];
                positions[v] = {
                    sanitize_f32(pv.pos[0]),
                    sanitize_f32(pv.pos[1]),
                    sanitize_f32(pv.pos[2])
                };
                normals[v] = safe_norm(decode_oct_snorm16x2(pv.normal_oct));
                if (options.include_tangents) {
                    const Float3 t_raw = decode_oct_snorm16x2(pv.tangent_oct);
                    const Vec3 n_vec(normals[v]);
                    Vec3 t_vec = Vec3(t_raw) - n_vec * dot(n_vec, Vec3(t_raw));
                    Float3 t_unit = (length_sq(t_vec) > 1e-12f)
                        ? safe_norm(t_vec.to_float3())
                        : ortho_tangent_for(normals[v]);
                    tangents[v] = {t_unit.x, t_unit.y, t_unit.z, 1.0f};
                }
                uvs[v] = {
                    sanitize_f32(f16_to_float(pv.uv[0])),
                    sanitize_f32(f16_to_float(pv.uv[1]))
                };
            }

            BuiltPrimitive bp{};
            bp.pos_acc = static_cast<int32_t>(bin.add_vec3_f32(positions, true));
            bp.nrm_acc = static_cast<int32_t>(bin.add_vec3_f32(normals, false));
            if (options.include_tangents) {
                bp.tan_acc = static_cast<int32_t>(bin.add_vec4_f32(tangents));
            }
            bp.uv_acc = static_cast<int32_t>(bin.add_vec2_f32(uvs));
            bp.idx_acc = static_cast<int32_t>(bin.add_indices(clean_indices, n_verts));
            if (src_p.material_index >= 0 && static_cast<size_t>(src_p.material_index) < doc.materials.size()) {
                bp.material_index = src_p.material_index;
            }

            for (const GltfMorphTarget& mt : src_p.morph_targets) {
                if (mt.position_deltas.size() != n_verts) {
                    return std::unexpected(make_error(ErrorCode::ValidationError,
                                                      "GLB export morph target delta count mismatch"));
                }
                std::vector<Float3> clean_pos_d(n_verts);
                for (size_t v = 0; v < n_verts; ++v) {
                    clean_pos_d[v] = {
                        sanitize_f32(mt.position_deltas[v].x),
                        sanitize_f32(mt.position_deltas[v].y),
                        sanitize_f32(mt.position_deltas[v].z)
                    };
                }
                BuiltMorphTarget bmt{};
                bmt.pos_acc = static_cast<int32_t>(bin.add_vec3_f32(clean_pos_d, true));
                if (mt.normal_deltas.size() == n_verts) {
                    bool any_nrm = false;
                    std::vector<Float3> clean_nrm_d(n_verts);
                    for (size_t v = 0; v < n_verts; ++v) {
                        clean_nrm_d[v] = {
                            sanitize_f32(mt.normal_deltas[v].x),
                            sanitize_f32(mt.normal_deltas[v].y),
                            sanitize_f32(mt.normal_deltas[v].z)
                        };
                        if (clean_nrm_d[v].x != 0.0f || clean_nrm_d[v].y != 0.0f || clean_nrm_d[v].z != 0.0f) {
                            any_nrm = true;
                        }
                    }
                    if (any_nrm) {
                        bmt.nrm_acc = static_cast<int32_t>(bin.add_vec3_f32(clean_nrm_d, false));
                    }
                }
                bp.targets.push_back(bmt);
            }

            dst_m.primitives.push_back(std::move(bp));
        }
        // glTF 2.0 spec requires mesh.primitives minItems >= 1; skip empty meshes & remap node indices
        if (!dst_m.primitives.empty()) {
            mesh_remap[mi] = static_cast<int32_t>(emitted_meshes.size());
            emitted_meshes.push_back(std::move(dst_m));
        }
    }

    // 3. Scan extensions actually used
    if (!doc.lights.empty()) {
        extensions_used.insert("KHR_lights_punctual");
    }
    for (const GltfMaterial& mat : doc.materials) {
        const float em_peak = std::max({
            sanitize_f32(mat.emissive_factor.x),
            sanitize_f32(mat.emissive_factor.y),
            sanitize_f32(mat.emissive_factor.z),
            0.0f
        });
        if (em_peak > 1.0f + 1e-6f) {
            extensions_used.insert("KHR_materials_emissive_strength");
        }
        if (mat.has_clearcoat || sanitize_f32(mat.clearcoat_factor, 0.0f) > 0.0f) {
            extensions_used.insert("KHR_materials_clearcoat");
        }
        const float sh_peak = std::max({
            sanitize_f32(mat.sheen_color_factor.x),
            sanitize_f32(mat.sheen_color_factor.y),
            sanitize_f32(mat.sheen_color_factor.z),
            0.0f
        });
        if (mat.has_sheen || sh_peak > 0.0f) {
            extensions_used.insert("KHR_materials_sheen");
        }
    }

    // 4. Emit canonical, deterministic glTF 2.0 JSON
    std::ostringstream js;
    js << "{\"asset\":{\"generator\":" << json_quote(options.generator) << ",\"version\":\"2.0\"}";

    if (!extensions_used.empty()) {
        js << ",\"extensionsUsed\":[";
        bool first = true;
        for (const std::string& ext : extensions_used) {
            if (!first) js << ",";
            first = false;
            js << json_quote(ext);
        }
        js << "]";
    }

    // Scene & root nodes
    std::vector<int32_t> roots = doc.root_nodes;
    if (roots.empty() && !doc.nodes.empty()) {
        for (size_t ni = 0; ni < doc.nodes.size(); ++ni) {
            if (doc.nodes[ni].parent_index < 0) {
                roots.push_back(static_cast<int32_t>(ni));
            }
        }
    }

    js << ",\"scene\":0,\"scenes\":[{";
    bool sc_first = true;
    if (!doc.name.empty()) {
        js << "\"name\":" << json_quote(doc.name);
        sc_first = false;
    }
    if (!roots.empty()) {
        if (!sc_first) js << ",";
        sc_first = false;
        js << "\"nodes\":[";
        for (size_t i = 0; i < roots.size(); ++i) {
            if (i > 0) js << ",";
            js << roots[i];
        }
        js << "]";
    }
    if (options.include_stratum_extras && !doc.stratum_extras.empty()) {
        if (!sc_first) js << ",";
        js << "\"extras\":";
        write_stratum_extras_object(js, doc.stratum_extras);
    }
    js << "}]";

    // Nodes
    if (!doc.nodes.empty()) {
        js << ",\"nodes\":[";
        for (size_t ni = 0; ni < doc.nodes.size(); ++ni) {
            if (ni > 0) js << ",";
            const GltfNode& n = doc.nodes[ni];
            js << "{";
            bool nf = true;
            auto nsep = [&]() {
                if (!nf) js << ",";
                nf = false;
            };
            if (!n.name.empty()) {
                nsep();
                js << "\"name\":" << json_quote(n.name);
            }
            if (!n.children.empty()) {
                nsep();
                js << "\"children\":[";
                for (size_t ci = 0; ci < n.children.size(); ++ci) {
                    if (ci > 0) js << ",";
                    js << n.children[ci];
                }
                js << "]";
            }
            if (n.camera_index >= 0 && static_cast<size_t>(n.camera_index) < doc.cameras.size()) {
                nsep();
                js << "\"camera\":" << n.camera_index;
            }
            if (n.mesh_index >= 0 && static_cast<size_t>(n.mesh_index) < mesh_remap.size() &&
                mesh_remap[static_cast<size_t>(n.mesh_index)] >= 0) {
                nsep();
                js << "\"mesh\":" << mesh_remap[static_cast<size_t>(n.mesh_index)];
            }
            const Float3 tr{sanitize_f32(n.translation.x), sanitize_f32(n.translation.y), sanitize_f32(n.translation.z)};
            if (tr.x != 0.0f || tr.y != 0.0f || tr.z != 0.0f) {
                nsep();
                js << "\"translation\":[" << fmt_f32(tr.x) << "," << fmt_f32(tr.y) << "," << fmt_f32(tr.z) << "]";
            }
            const Quat rq = safe_unit_quat(n.rotation);
            if (std::abs(rq.x) > 1e-6f || std::abs(rq.y) > 1e-6f ||
                std::abs(rq.z) > 1e-6f || std::abs(rq.w - 1.0f) > 1e-6f) {
                nsep();
                js << "\"rotation\":[" << fmt_f32(rq.x) << "," << fmt_f32(rq.y) << ","
                   << fmt_f32(rq.z) << "," << fmt_f32(rq.w) << "]";
            }
            const Float3 sc{sanitize_f32(n.scale.x, 1.0f), sanitize_f32(n.scale.y, 1.0f), sanitize_f32(n.scale.z, 1.0f)};
            if (std::abs(sc.x - 1.0f) > 1e-6f || std::abs(sc.y - 1.0f) > 1e-6f || std::abs(sc.z - 1.0f) > 1e-6f) {
                nsep();
                js << "\"scale\":[" << fmt_f32(sc.x) << "," << fmt_f32(sc.y) << "," << fmt_f32(sc.z) << "]";
            }
            if (!n.morph_weights.empty()) {
                nsep();
                js << "\"weights\":[";
                for (size_t wi = 0; wi < n.morph_weights.size(); ++wi) {
                    if (wi > 0) js << ",";
                    js << fmt_f32(sanitize_f32(n.morph_weights[wi], 0.0f));
                }
                js << "]";
            }
            if (n.light_index >= 0 && static_cast<size_t>(n.light_index) < doc.lights.size()) {
                nsep();
                js << "\"extensions\":{\"KHR_lights_punctual\":{\"light\":" << n.light_index << "}}";
            }
            if (options.include_stratum_extras && !n.stratum_extras.empty()) {
                nsep();
                js << "\"extras\":";
                write_stratum_extras_object(js, n.stratum_extras);
            }
            js << "}";
        }
        js << "]";
    }

    // Meshes
    if (!emitted_meshes.empty()) {
        js << ",\"meshes\":[";
        for (size_t mi = 0; mi < emitted_meshes.size(); ++mi) {
            if (mi > 0) js << ",";
            const BuiltMesh& bm = emitted_meshes[mi];
            js << "{";
            bool mf = true;
            auto msep = [&]() {
                if (!mf) js << ",";
                mf = false;
            };
            if (!bm.name.empty()) {
                msep();
                js << "\"name\":" << json_quote(bm.name);
            }
            msep();
            js << "\"primitives\":[";
            for (size_t pi = 0; pi < bm.primitives.size(); ++pi) {
                if (pi > 0) js << ",";
                const BuiltPrimitive& bp = bm.primitives[pi];
                js << "{\"attributes\":{\"NORMAL\":" << bp.nrm_acc
                   << ",\"POSITION\":" << bp.pos_acc;
                if (bp.tan_acc >= 0) {
                    js << ",\"TANGENT\":" << bp.tan_acc;
                }
                js << ",\"TEXCOORD_0\":" << bp.uv_acc
                   << "},\"indices\":" << bp.idx_acc;
                if (bp.material_index >= 0) {
                    js << ",\"material\":" << bp.material_index;
                }
                if (!bp.targets.empty()) {
                    js << ",\"targets\":[";
                    for (size_t ti = 0; ti < bp.targets.size(); ++ti) {
                        if (ti > 0) js << ",";
                        js << "{";
                        bool tf = true;
                        if (bp.targets[ti].nrm_acc >= 0) {
                            js << "\"NORMAL\":" << bp.targets[ti].nrm_acc;
                            tf = false;
                        }
                        if (bp.targets[ti].pos_acc >= 0) {
                            if (!tf) js << ",";
                            js << "\"POSITION\":" << bp.targets[ti].pos_acc;
                        }
                        js << "}";
                    }
                    js << "]";
                }
                js << "}";
            }
            js << "]";
            if (!bm.morph_weights.empty()) {
                js << ",\"weights\":[";
                for (size_t wi = 0; wi < bm.morph_weights.size(); ++wi) {
                    if (wi > 0) js << ",";
                    js << fmt_f32(bm.morph_weights[wi]);
                }
                js << "]";
            }
            if (!bm.morph_target_names.empty()) {
                js << ",\"extras\":{\"targetNames\":[";
                for (size_t ti = 0; ti < bm.morph_target_names.size(); ++ti) {
                    if (ti > 0) js << ",";
                    js << json_quote(bm.morph_target_names[ti]);
                }
                js << "]}";
            }
            js << "}";
        }
        js << "]";
    }

    // Materials
    if (!doc.materials.empty()) {
        js << ",\"materials\":[";
        for (size_t mi = 0; mi < doc.materials.size(); ++mi) {
            if (mi > 0) js << ",";
            const GltfMaterial& m = doc.materials[mi];
            js << "{";
            bool mf = true;
            auto msep = [&]() {
                if (!mf) js << ",";
                mf = false;
            };
            if (!m.name.empty()) {
                msep();
                js << "\"name\":" << json_quote(m.name);
            }
            msep();
            js << "\"pbrMetallicRoughness\":{"
               << "\"baseColorFactor\":["
               << fmt_f32(std::clamp(sanitize_f32(m.base_color_factor.x, 1.0f), 0.0f, 1.0f)) << ","
               << fmt_f32(std::clamp(sanitize_f32(m.base_color_factor.y, 1.0f), 0.0f, 1.0f)) << ","
               << fmt_f32(std::clamp(sanitize_f32(m.base_color_factor.z, 1.0f), 0.0f, 1.0f)) << ","
               << fmt_f32(std::clamp(sanitize_f32(m.base_color_factor.w, 1.0f), 0.0f, 1.0f)) << "],"
               << "\"metallicFactor\":" << fmt_f32(std::clamp(sanitize_f32(m.metallic_factor, 0.0f), 0.0f, 1.0f)) << ","
               << "\"roughnessFactor\":" << fmt_f32(std::clamp(sanitize_f32(m.roughness_factor, 1.0f), 0.0f, 1.0f));
            if (const int32_t ti = resolve_tex_idx(m.base_color_texture); ti >= 0) {
                js << ",\"baseColorTexture\":{\"index\":" << ti << "}";
            }
            if (const int32_t ti = resolve_tex_idx(m.metallic_roughness_texture); ti >= 0) {
                js << ",\"metallicRoughnessTexture\":{\"index\":" << ti << "}";
            }
            js << "}";

            if (const int32_t ti = resolve_tex_idx(m.normal_texture); ti >= 0) {
                const float nscale = sanitize_f32(m.normal_texture.scale, 1.0f);
                js << ",\"normalTexture\":{\"index\":" << ti;
                if (std::abs(nscale - 1.0f) > 1e-6f) {
                    js << ",\"scale\":" << fmt_f32(nscale);
                }
                js << "}";
            }
            if (const int32_t ti = resolve_tex_idx(m.occlusion_texture); ti >= 0) {
                const float ostr = std::clamp(sanitize_f32(m.occlusion_texture.strength, 1.0f), 0.0f, 1.0f);
                js << ",\"occlusionTexture\":{\"index\":" << ti;
                if (std::abs(ostr - 1.0f) > 1e-6f) {
                    js << ",\"strength\":" << fmt_f32(ostr);
                }
                js << "}";
            }
            if (const int32_t ti = resolve_tex_idx(m.emissive_texture); ti >= 0) {
                js << ",\"emissiveTexture\":{\"index\":" << ti << "}";
            }

            // Full RGB emissiveFactor in [0,1] + KHR_materials_emissive_strength when > 1.0
            const Float3 raw_em{
                std::max(0.0f, sanitize_f32(m.emissive_factor.x)),
                std::max(0.0f, sanitize_f32(m.emissive_factor.y)),
                std::max(0.0f, sanitize_f32(m.emissive_factor.z))
            };
            const float em_peak = std::max({raw_em.x, raw_em.y, raw_em.z});
            float em_strength_out = 1.0f;
            if (em_peak > 0.0f) {
                Float3 em_norm = raw_em;
                if (em_peak > 1.0f + 1e-6f) {
                    em_strength_out = em_peak;
                    em_norm = {raw_em.x / em_peak, raw_em.y / em_peak, raw_em.z / em_peak};
                }
                js << ",\"emissiveFactor\":["
                   << fmt_f32(std::clamp(em_norm.x, 0.0f, 1.0f)) << ","
                   << fmt_f32(std::clamp(em_norm.y, 0.0f, 1.0f)) << ","
                   << fmt_f32(std::clamp(em_norm.z, 0.0f, 1.0f)) << "]";
            }

            if (m.alpha_mode == GltfAlphaMode::Mask) {
                js << ",\"alphaMode\":\"MASK\",\"alphaCutoff\":"
                   << fmt_f32(std::clamp(sanitize_f32(m.alpha_cutoff, 0.5f), 0.0f, 1.0f));
            } else if (m.alpha_mode == GltfAlphaMode::Blend) {
                js << ",\"alphaMode\":\"BLEND\"";
            }
            if (m.double_sided) {
                js << ",\"doubleSided\":true";
            }

            const float cc_factor = std::clamp(sanitize_f32(m.clearcoat_factor, 0.0f), 0.0f, 1.0f);
            const float cc_rough = std::clamp(sanitize_f32(m.clearcoat_roughness_factor, 0.0f), 0.0f, 1.0f);
            const bool emit_cc = m.has_clearcoat || cc_factor > 0.0f;
            const bool emit_em_str = em_strength_out > 1.0f + 1e-6f;
            const Float3 sh_col{
                std::clamp(sanitize_f32(m.sheen_color_factor.x, 0.0f), 0.0f, 1.0f),
                std::clamp(sanitize_f32(m.sheen_color_factor.y, 0.0f), 0.0f, 1.0f),
                std::clamp(sanitize_f32(m.sheen_color_factor.z, 0.0f), 0.0f, 1.0f)
            };
            const float sh_rough = std::clamp(sanitize_f32(m.sheen_roughness_factor, 0.0f), 0.0f, 1.0f);
            const float sh_peak = std::max({sh_col.x, sh_col.y, sh_col.z});
            const bool emit_sh = m.has_sheen || sh_peak > 0.0f;

            if (emit_cc || emit_em_str || emit_sh) {
                js << ",\"extensions\":{";
                bool ef = true;
                if (emit_cc) {
                    ef = false;
                    js << "\"KHR_materials_clearcoat\":{"
                       << "\"clearcoatFactor\":" << fmt_f32(cc_factor) << ","
                       << "\"clearcoatRoughnessFactor\":" << fmt_f32(cc_rough);
                    if (const int32_t ti = resolve_tex_idx(m.clearcoat_texture); ti >= 0) {
                        js << ",\"clearcoatTexture\":{\"index\":" << ti << "}";
                    }
                    if (const int32_t ti = resolve_tex_idx(m.clearcoat_roughness_texture); ti >= 0) {
                        js << ",\"clearcoatRoughnessTexture\":{\"index\":" << ti << "}";
                    }
                    if (const int32_t ti = resolve_tex_idx(m.clearcoat_normal_texture); ti >= 0) {
                        js << ",\"clearcoatNormalTexture\":{\"index\":" << ti << "}";
                    }
                    js << "}";
                }
                if (emit_em_str) {
                    if (!ef) js << ",";
                    ef = false;
                    js << "\"KHR_materials_emissive_strength\":{\"emissiveStrength\":"
                       << fmt_f32(em_strength_out) << "}";
                }
                if (emit_sh) {
                    if (!ef) js << ",";
                    js << "\"KHR_materials_sheen\":{"
                       << "\"sheenColorFactor\":["
                       << fmt_f32(sh_col.x) << ","
                       << fmt_f32(sh_col.y) << ","
                       << fmt_f32(sh_col.z) << "],"
                       << "\"sheenRoughnessFactor\":" << fmt_f32(sh_rough);
                    if (const int32_t ti = resolve_tex_idx(m.sheen_color_texture); ti >= 0) {
                        js << ",\"sheenColorTexture\":{\"index\":" << ti << "}";
                    }
                    if (const int32_t ti = resolve_tex_idx(m.sheen_roughness_texture); ti >= 0) {
                        js << ",\"sheenRoughnessTexture\":{\"index\":" << ti << "}";
                    }
                    js << "}";
                }
                js << "}";
            }

            if (options.include_stratum_extras && !m.stratum_extras.empty()) {
                js << ",\"extras\":";
                write_stratum_extras_object(js, m.stratum_extras);
            }
            js << "}";
        }
        js << "]";
    }

    // Samplers, Textures, Images
    if (texture_count > 0u) {
        js << ",\"samplers\":[{\"magFilter\":9729,\"minFilter\":9987,\"wrapS\":10497,\"wrapT\":10497}]";
        js << ",\"textures\":[";
        bool tf = true;
        uint32_t emitted_img_idx = 0;
        std::vector<uint32_t> img_remap(doc.images.size(), 0u);
        for (size_t ii = 0; ii < image_views.size(); ++ii) {
            if (image_views[ii].buffer_view < 0) continue;
            img_remap[ii] = emitted_img_idx++;
            if (!tf) js << ",";
            tf = false;
            js << "{\"sampler\":0,\"source\":" << img_remap[ii] << "}";
        }
        js << "],\"images\":[";
        bool imf = true;
        for (size_t ii = 0; ii < image_views.size(); ++ii) {
            if (image_views[ii].buffer_view < 0) continue;
            if (!imf) js << ",";
            imf = false;
            js << "{\"bufferView\":" << image_views[ii].buffer_view
               << ",\"mimeType\":" << json_quote(image_views[ii].mime_type);
            if (!image_views[ii].name.empty()) {
                js << ",\"name\":" << json_quote(image_views[ii].name);
            }
            js << "}";
        }
        js << "]";
    }

    // Cameras
    if (!doc.cameras.empty()) {
        js << ",\"cameras\":[";
        for (size_t ci = 0; ci < doc.cameras.size(); ++ci) {
            if (ci > 0) js << ",";
            const GltfCamera& cam = doc.cameras[ci];
            const float fov_deg = std::clamp(sanitize_f32(cam.fov_y_deg, 60.0f), 5.0f, 175.0f);
            const float znear = std::max(sanitize_f32(cam.near_z, 0.1f), 1e-4f);
            const float zfar = std::max(sanitize_f32(cam.far_z, 500.0f), znear + 0.1f);
            js << "{";
            if (!cam.name.empty()) {
                js << "\"name\":" << json_quote(cam.name) << ",";
            }
            const float aspect = sanitize_f32(cam.aspect_ratio, 0.0f);
            js << "\"type\":\"perspective\",\"perspective\":{";
            if (aspect > 0.0f) {
                js << "\"aspectRatio\":" << fmt_f32(aspect) << ",";
            }
            js << "\"yfov\":" << fmt_f32(radians(fov_deg))
               << ",\"zfar\":" << fmt_f32(zfar)
               << ",\"znear\":" << fmt_f32(znear)
               << "}}";
        }
        js << "]";
    }

    // Top-level Extensions (KHR_lights_punctual)
    if (!doc.lights.empty()) {
        js << ",\"extensions\":{\"KHR_lights_punctual\":{\"lights\":[";
        for (size_t li = 0; li < doc.lights.size(); ++li) {
            if (li > 0) js << ",";
            const GltfLight& lt = doc.lights[li];
            const float col_r = std::clamp(sanitize_f32(lt.color.x, 1.0f), 0.0f, 1.0f);
            const float col_g = std::clamp(sanitize_f32(lt.color.y, 1.0f), 0.0f, 1.0f);
            const float col_b = std::clamp(sanitize_f32(lt.color.z, 1.0f), 0.0f, 1.0f);
            const float intensity = std::max(0.0f, sanitize_f32(lt.intensity, 1.0f));
            const float range = sanitize_f32(lt.range, 0.0f);
            js << "{";
            if (!lt.name.empty()) {
                js << "\"name\":" << json_quote(lt.name) << ",";
            }
            js << "\"color\":["
               << fmt_f32(col_r) << ","
               << fmt_f32(col_g) << ","
               << fmt_f32(col_b) << "],"
               << "\"intensity\":" << fmt_f32(intensity) << ",";
            if (lt.type == GltfLightType::Point) {
                js << "\"type\":\"point\"";
                if (range > 0.0f) {
                    js << ",\"range\":" << fmt_f32(range);
                }
            } else if (lt.type == GltfLightType::Spot) {
                const float inner = std::clamp(sanitize_f32(lt.inner_cone_angle, 0.0f), 0.0f, kHalfPi - 1e-4f);
                const float outer = std::clamp(sanitize_f32(lt.outer_cone_angle, kPi * 0.25f), inner + 1e-4f, kHalfPi);
                js << "\"type\":\"spot\"";
                if (range > 0.0f) {
                    js << ",\"range\":" << fmt_f32(range);
                }
                js << ",\"spot\":{\"innerConeAngle\":" << fmt_f32(inner)
                   << ",\"outerConeAngle\":" << fmt_f32(outer) << "}";
            } else {
                js << "\"type\":\"directional\"";
            }
            js << "}";
        }
        js << "]}}";
    }

    // Buffers, BufferViews, Accessors
    if (!bin.bytes.empty()) {
        bin.align4();
        js << ",\"buffers\":[{\"byteLength\":" << bin.bytes.size() << "}]";
    }
    if (!bin.views.empty()) {
        js << ",\"bufferViews\":[";
        for (size_t vi = 0; vi < bin.views.size(); ++vi) {
            if (vi > 0) js << ",";
            const BufferViewSpec& bv = bin.views[vi];
            js << "{\"buffer\":0,\"byteLength\":" << bv.byte_length
               << ",\"byteOffset\":" << bv.byte_offset;
            if (bv.target != 0u) {
                js << ",\"target\":" << bv.target;
            }
            js << "}";
        }
        js << "]";
    }
    if (!bin.accessors.empty()) {
        js << ",\"accessors\":[";
        for (size_t ai = 0; ai < bin.accessors.size(); ++ai) {
            if (ai > 0) js << ",";
            const AccessorSpec& acc = bin.accessors[ai];
            js << "{\"bufferView\":" << acc.buffer_view
               << ",\"componentType\":" << acc.component_type
               << ",\"count\":" << acc.count;
            if (acc.has_min_max) {
                js << ",\"max\":[" << fmt_f32(acc.max_v[0]) << "," << fmt_f32(acc.max_v[1]) << "," << fmt_f32(acc.max_v[2]) << "]"
                   << ",\"min\":[" << fmt_f32(acc.min_v[0]) << "," << fmt_f32(acc.min_v[1]) << "," << fmt_f32(acc.min_v[2]) << "]";
            }
            js << ",\"type\":" << json_quote(acc.type) << "}";
        }
        js << "]";
    }

    js << "}";
    std::string json_str = js.str();
    while ((json_str.size() & 3u) != 0u) {
        json_str.push_back(' '); // GLB JSON chunk must be 4-byte padded with ASCII space 0x20
    }

    const uint64_t json_chunk_len = static_cast<uint64_t>(json_str.size());
    const uint64_t bin_chunk_len = static_cast<uint64_t>(bin.bytes.size());
    const uint64_t total_len = 12ULL + 8ULL + json_chunk_len +
                               (bin_chunk_len > 0ULL ? (8ULL + bin_chunk_len) : 0ULL);
    if (total_len > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return std::unexpected(make_error(ErrorCode::ValidationError, "Exported GLB exceeds 4 GiB container limit"));
    }

    std::vector<uint8_t> glb;
    glb.reserve(static_cast<size_t>(total_len));
    push_le32(glb, kGlbMagic);
    push_le32(glb, kGlbVersion2);
    push_le32(glb, static_cast<uint32_t>(total_len));

    push_le32(glb, static_cast<uint32_t>(json_chunk_len));
    push_le32(glb, kGlbChunkTypeJson);
    glb.insert(glb.end(), json_str.begin(), json_str.end());

    if (bin_chunk_len > 0ULL) {
        push_le32(glb, static_cast<uint32_t>(bin_chunk_len));
        push_le32(glb, kGlbChunkTypeBin);
        glb.insert(glb.end(), bin.bytes.begin(), bin.bytes.end());
    }

    return glb;
}

Result<GltfExportResult> save_gltf_to_glb(const GltfSceneDocument& doc,
                                          const std::filesystem::path& output_path,
                                          const GltfGlbWriteOptions& options) {
    auto bytes = serialize_gltf_to_glb(doc, options);
    if (!bytes) {
        return std::unexpected(bytes.error());
    }
    if (auto st = atomic_write_binary(output_path, *bytes); !st) {
        return std::unexpected(st.error());
    }

    GltfExportResult res{};
    res.output_path = output_path;
    res.bytes_written = static_cast<uint64_t>(bytes->size());
    res.glb_hash = hash_bytes(bytes->data(), bytes->size());
    res.node_count = static_cast<uint32_t>(doc.nodes.size());
    uint32_t emitted_mesh_count = 0u;
    for (const GltfMesh& gm : doc.meshes) {
        for (const GltfPrimitive& gp : gm.primitives) {
            if (!gp.mesh.vertices.empty() && gp.mesh.indices.size() >= 3u) {
                ++emitted_mesh_count;
                break;
            }
        }
    }
    res.mesh_count = emitted_mesh_count;
    res.material_count = static_cast<uint32_t>(doc.materials.size());
    for (const GltfImage& img : doc.images) {
        if (!img.encoded_bytes.empty()) ++res.texture_count;
    }
    res.camera_count = static_cast<uint32_t>(doc.cameras.size());
    res.light_count = static_cast<uint32_t>(doc.lights.size());
    res.scene_revision = doc.stratum_extras.scene_revision;
    res.is_selection_export = (doc.stratum_extras.export_scope == "selection");
    return res;
}

} // namespace stratum::assets
