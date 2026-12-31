#include "stratum/render/lighting.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace stratum::render {

namespace {

Vec3 unproject_ndc_to_view(const Mat4& inv_proj, float ndc_x, float ndc_y, float ndc_z) noexcept {
    const Vec4 clip(ndc_x, ndc_y, ndc_z, 1.0f);
    const Vec4 v = inv_proj * clip;
    const float inv_w = (std::abs(v.w) > 1e-7f) ? (1.0f / v.w) : 1.0f;
    return Vec3(v.x * inv_w, v.y * inv_w, v.z * inv_w);
}

Vec3 ray_intersect_z_plane(Vec3 ray_dir_view, float target_z) noexcept {
    // View space looks down -Z so target_z is negative (e.g. -near_z .. -far_z).
    const float denom = (std::abs(ray_dir_view.z) > 1e-6f) ? ray_dir_view.z : -1e-6f;
    const float t = target_z / denom;
    return ray_dir_view * t;
}

Vec3 transform_point_mat4(const Mat4& m, Vec3 p) noexcept {
    const Vec4 r = m * Vec4(p, 1.0f);
    return r.xyz();
}

Vec3 transform_dir_mat4(const Mat4& m, Vec3 d) noexcept {
    const Vec4 r = m * Vec4(d, 0.0f);
    return normalize(r.xyz());
}

Vec3 min_vec(Vec3 a, Vec3 b) noexcept {
    return Vec3(std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z));
}

Vec3 max_vec(Vec3 a, Vec3 b) noexcept {
    return Vec3(std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z));
}

Vec3 clamp_vec(Vec3 v, Vec3 lo, Vec3 hi) noexcept {
    return Vec3(std::clamp(v.x, lo.x, hi.x),
                std::clamp(v.y, lo.y, hi.y),
                std::clamp(v.z, lo.z, hi.z));
}

} // namespace

void orthonormalize_area_light_basis(Vec3& normal, Vec3& right, Vec3& up) noexcept {
    if (length_sq(normal) <= 1e-8f) {
        normal = Vec3(0.0f, -1.0f, 0.0f);
    } else {
        normal = normalize(normal);
    }

    right = right - normal * dot(right, normal);
    if (length_sq(right) <= 1e-8f) {
        const Vec3 fallback = (std::abs(normal.y) > 0.95f) ? Vec3(1.0f, 0.0f, 0.0f) : Vec3(0.0f, 1.0f, 0.0f);
        right = cross(fallback, normal);
    }
    right = normalize(right);

    Vec3 derived_up = cross(normal, right);
    if (dot(derived_up, up) < 0.0f && length_sq(up) > 1e-8f) {
        derived_up = -derived_up;
        right = -right;
    }
    up = normalize(derived_up);
}

std::array<float, kMaxCascades> compute_pssm_splits(float near_z,
                                                    float far_z,
                                                    float lambda) noexcept {
    const float n = std::max(near_z, 0.01f);
    const float f = std::max(far_z, n + 0.1f);
    const float lam = std::clamp(lambda, 0.0f, 1.0f);

    std::array<float, kMaxCascades> splits{};
    const float ratio = f / n;
    for (uint32_t i = 0; i < kMaxCascades; ++i) {
        const float p = static_cast<float>(i + 1u) / static_cast<float>(kMaxCascades);
        const float log_split = n * std::pow(ratio, p);
        const float uni_split = n + (f - n) * p;
        splits[i] = lam * log_split + (1.0f - lam) * uni_split;
    }
    splits[kMaxCascades - 1u] = f;
    return splits;
}

CsmCascadeData compute_csm_cascades(const Mat4& cam_view,
                                    const Mat4& cam_proj,
                                    float near_z,
                                    float far_z,
                                    Vec3 sun_dir,
                                    uint32_t shadow_res,
                                    float lambda,
                                    float max_shadow_dist) noexcept {
    CsmCascadeData out{};
    const float n = std::max(near_z, 0.01f);
    const float clamped_far = std::max(n + 1.0f, std::min(far_z, std::max(max_shadow_dist, n + 1.0f)));
    out.splits = compute_pssm_splits(n, clamped_far, lambda);

    Vec3 dir = (length_sq(sun_dir) > 1e-8f) ? normalize(sun_dir) : normalize(Vec3(-0.4f, -1.0f, -0.3f));
    const Vec3 light_up = (std::abs(dot(dir, Vec3(0.0f, 1.0f, 0.0f))) > 0.98f)
        ? Vec3(0.0f, 0.0f, 1.0f)
        : Vec3(0.0f, 1.0f, 0.0f);

    const Mat4 inv_cam_view = cam_view.inverse();
    const Mat4 inv_cam_proj = cam_proj.inverse();
    const uint32_t res = std::max(shadow_res, 64u);

    // Precompute the 4 view-space rays through the frustum corners at NDC z=1
    const Vec3 corner_rays[4] = {
        unproject_ndc_to_view(inv_cam_proj, -1.0f, -1.0f, 1.0f),
        unproject_ndc_to_view(inv_cam_proj,  1.0f, -1.0f, 1.0f),
        unproject_ndc_to_view(inv_cam_proj, -1.0f,  1.0f, 1.0f),
        unproject_ndc_to_view(inv_cam_proj,  1.0f,  1.0f, 1.0f),
    };

    float slice_near = n;
    for (uint32_t c = 0; c < kMaxCascades; ++c) {
        const float slice_far = out.splits[c];
        Vec3 world_corners[8]{};
        Vec3 center = Vec3::zero();
        for (uint32_t i = 0; i < 4; ++i) {
            const Vec3 vn = ray_intersect_z_plane(corner_rays[i], -slice_near);
            const Vec3 vf = ray_intersect_z_plane(corner_rays[i], -slice_far);
            world_corners[i] = transform_point_mat4(inv_cam_view, vn);
            world_corners[i + 4] = transform_point_mat4(inv_cam_view, vf);
            center = center + world_corners[i] + world_corners[i + 4];
        }
        center = center * (1.0f / 8.0f);

        // Rotationally invariant bounding sphere radius avoids shadow swimming on camera turn
        float radius = 0.0f;
        for (uint32_t i = 0; i < 8; ++i) {
            radius = std::max(radius, length(world_corners[i] - center));
        }
        // Round radius up slightly to 1/16m increments for extra temporal stability
        radius = std::max(1.0f, std::ceil(radius * 16.0f) / 16.0f);

        const float texel_world = (2.0f * radius) / static_cast<float>(res);
        out.world_texel_sizes[c] = texel_world;

        // Build provisional light view centered at origin to snap `center` onto texel increments
        const Mat4 base_light_view = Mat4::look_at(Vec3::zero(), dir, light_up);
        const Vec3 center_ls = transform_point_mat4(base_light_view, center);
        const float snapped_x = std::floor(center_ls.x / texel_world) * texel_world;
        const float snapped_y = std::floor(center_ls.y / texel_world) * texel_world;

        // Reconstruct snapped world center along light X/Y while preserving light Z
        const Mat4 inv_base_light_view = base_light_view.inverse();
        const Vec3 snapped_center = transform_point_mat4(
            inv_base_light_view, Vec3(snapped_x, snapped_y, center_ls.z));

        const float back_pull = std::max(radius * 3.0f, 50.0f);
        const float depth_range = back_pull + radius * 2.0f;
        const Mat4 light_view = Mat4::look_at(snapped_center - dir * back_pull, snapped_center, light_up);
        const Mat4 light_proj = Mat4::ortho_vk(-radius, radius, -radius, radius, 0.1f, depth_range);

        out.view_proj[c] = light_proj * light_view;
        out.frustums[c] = Frustum::from_view_proj(out.view_proj[c]);
        slice_near = slice_far;
    }

    return out;
}

Mat4 compute_spot_shadow_matrix(Vec3 pos,
                                Vec3 dir,
                                float outer_cone_deg,
                                float range,
                                float near_z) noexcept {
    const Vec3 d = (length_sq(dir) > 1e-8f) ? normalize(dir) : Vec3(0.0f, -1.0f, 0.0f);
    const Vec3 up = (std::abs(dot(d, Vec3(0.0f, 1.0f, 0.0f))) > 0.98f)
        ? Vec3(0.0f, 0.0f, 1.0f)
        : Vec3(0.0f, 1.0f, 0.0f);
    const float fov_deg = std::clamp(outer_cone_deg * 2.0f, 5.0f, 170.0f);
    const float n = std::max(near_z, 0.05f);
    const float f = std::max(range, n + 0.5f);
    const Mat4 v = Mat4::look_at(pos, pos + d, up);
    const Mat4 p = Mat4::perspective_vk(radians(fov_deg), 1.0f, n, f);
    return p * v;
}

std::array<Mat4, 6> compute_point_shadow_matrices(Vec3 pos,
                                                  float range,
                                                  float near_z) noexcept {
    const float n = std::max(near_z, 0.05f);
    const float f = std::max(range, n + 0.5f);
    const Mat4 p = Mat4::perspective_vk(radians(90.0f), 1.0f, n, f);

    // Face order: 0:+X, 1:-X, 2:+Y, 3:-Y, 4:+Z, 5:-Z
    const Vec3 dirs[6] = {
        Vec3( 1.0f,  0.0f,  0.0f),
        Vec3(-1.0f,  0.0f,  0.0f),
        Vec3( 0.0f,  1.0f,  0.0f),
        Vec3( 0.0f, -1.0f,  0.0f),
        Vec3( 0.0f,  0.0f,  1.0f),
        Vec3( 0.0f,  0.0f, -1.0f),
    };
    const Vec3 ups[6] = {
        Vec3( 0.0f,  1.0f,  0.0f),
        Vec3( 0.0f,  1.0f,  0.0f),
        Vec3( 0.0f,  0.0f, -1.0f),
        Vec3( 0.0f,  0.0f,  1.0f),
        Vec3( 0.0f,  1.0f,  0.0f),
        Vec3( 0.0f,  1.0f,  0.0f),
    };

    std::array<Mat4, 6> out{};
    for (uint32_t i = 0; i < 6; ++i) {
        out[i] = p * Mat4::look_at(pos, pos + dirs[i], ups[i]);
    }
    return out;
}

uint32_t select_point_shadow_face(Vec3 light_to_frag) noexcept {
    const float ax = std::abs(light_to_frag.x);
    const float ay = std::abs(light_to_frag.y);
    const float az = std::abs(light_to_frag.z);
    if (ax >= ay && ax >= az) {
        return (light_to_frag.x >= 0.0f) ? 0u : 1u;
    }
    if (ay >= ax && ay >= az) {
        return (light_to_frag.y >= 0.0f) ? 2u : 3u;
    }
    return (light_to_frag.z >= 0.0f) ? 4u : 5u;
}

ClusterAabb compute_cluster_view_aabb(uint32_t cx,
                                      uint32_t cy,
                                      uint32_t cz,
                                      const Mat4& inv_proj,
                                      float near_z,
                                      float far_z) noexcept {
    const float n = std::max(near_z, 0.01f);
    const float f = std::max(far_z, n + 0.1f);
    const uint32_t x = std::min(cx, kClusterX - 1u);
    const uint32_t y = std::min(cy, kClusterY - 1u);
    const uint32_t z = std::min(cz, kClusterZ - 1u);

    // Vulkan NDC: x in [-1, 1] left->right, y in [-1, 1] top->bottom (matched to perspective_vk)
    const float ndc_x0 = (static_cast<float>(x) / static_cast<float>(kClusterX)) * 2.0f - 1.0f;
    const float ndc_x1 = (static_cast<float>(x + 1u) / static_cast<float>(kClusterX)) * 2.0f - 1.0f;
    const float ndc_y0 = (static_cast<float>(y) / static_cast<float>(kClusterY)) * 2.0f - 1.0f;
    const float ndc_y1 = (static_cast<float>(y + 1u) / static_cast<float>(kClusterY)) * 2.0f - 1.0f;

    const float ratio = f / n;
    const float z0 = -n * std::pow(ratio, static_cast<float>(z) / static_cast<float>(kClusterZ));
    const float z1 = -n * std::pow(ratio, static_cast<float>(z + 1u) / static_cast<float>(kClusterZ));

    const Vec3 rays[4] = {
        unproject_ndc_to_view(inv_proj, ndc_x0, ndc_y0, 1.0f),
        unproject_ndc_to_view(inv_proj, ndc_x1, ndc_y0, 1.0f),
        unproject_ndc_to_view(inv_proj, ndc_x0, ndc_y1, 1.0f),
        unproject_ndc_to_view(inv_proj, ndc_x1, ndc_y1, 1.0f),
    };

    Vec3 bmin(std::numeric_limits<float>::max());
    Vec3 bmax(-std::numeric_limits<float>::max());
    for (int i = 0; i < 4; ++i) {
        const Vec3 p0 = ray_intersect_z_plane(rays[i], z0);
        const Vec3 p1 = ray_intersect_z_plane(rays[i], z1);
        bmin = min_vec(bmin, min_vec(p0, p1));
        bmax = max_vec(bmax, max_vec(p0, p1));
    }

    ClusterAabb aabb{};
    aabb.min_pt = Float4{bmin.x, bmin.y, bmin.z, 0.0f};
    aabb.max_pt = Float4{bmax.x, bmax.y, bmax.z, 0.0f};
    return aabb;
}

uint32_t cluster_depth_slice(float linear_depth, float near_z, float far_z) noexcept {
    const float n = std::max(near_z, 0.01f);
    const float f = std::max(far_z, n + 0.1f);
    const float d = std::clamp(linear_depth, n, f);
    const float log_ratio = std::log(f / n);
    if (log_ratio <= 1e-6f) {
        return 0u;
    }
    const float s = std::log(d / n) / log_ratio * static_cast<float>(kClusterZ);
    const int32_t idx = static_cast<int32_t>(std::floor(s));
    return static_cast<uint32_t>(std::clamp(idx, 0, static_cast<int32_t>(kClusterZ - 1u)));
}

bool sphere_intersects_aabb(Vec3 center, float radius, Vec3 aabb_min, Vec3 aabb_max) noexcept {
    const Vec3 closest = clamp_vec(center, aabb_min, aabb_max);
    const Vec3 delta = center - closest;
    return length_sq(delta) <= radius * radius;
}

bool cone_intersects_aabb(Vec3 apex,
                          Vec3 dir,
                          float range,
                          float outer_cone_rad,
                          Vec3 aabb_min,
                          Vec3 aabb_max) noexcept {
    if (range <= 0.0f) return false;
    // Fast reject against bounding sphere centered at apex with radius `range`
    if (!sphere_intersects_aabb(apex, range, aabb_min, aabb_max)) {
        return false;
    }

    // Bounding sphere of the AABB tested against the finite spotlight cone
    const Vec3 center = (aabb_min + aabb_max) * 0.5f;
    const float sphere_r = length(aabb_max - center);
    const Vec3 v = center - apex;
    const float v_len_sq = length_sq(v);
    const float v1_len = dot(v, dir);

    if (v1_len < -sphere_r) {
        return false;
    }
    if (v1_len - sphere_r > range) {
        return false;
    }

    const float sin_a = std::sin(std::clamp(outer_cone_rad, 0.0f, kPi * 0.495f));
    const float cos_a = std::cos(std::clamp(outer_cone_rad, 0.0f, kPi * 0.495f));
    const float dist_closest = cos_a * std::sqrt(std::max(0.0f, v_len_sq - v1_len * v1_len)) - v1_len * sin_a;
    return dist_closest <= sphere_r;
}

bool light_intersects_cluster_aabb(const GpuLightData& light,
                                   const Mat4& view,
                                   const ClusterAabb& aabb) noexcept {
    const float range = light.pos_range.w;
    if (range <= 0.0f || light.color_intensity.w <= 0.0f) {
        return false;
    }
    const Vec3 bmin(aabb.min_pt.x, aabb.min_pt.y, aabb.min_pt.z);
    const Vec3 bmax(aabb.max_pt.x, aabb.max_pt.y, aabb.max_pt.z);
    const Vec3 pos_v = transform_point_mat4(view, Vec3(light.pos_range.x, light.pos_range.y, light.pos_range.z));
    const uint32_t ltype = static_cast<uint32_t>(std::round(light.dir_type.w));

    if (ltype == static_cast<uint32_t>(LightType::Spot)) {
        const Vec3 dir_v = transform_dir_mat4(view, Vec3(light.dir_type.x, light.dir_type.y, light.dir_type.z));
        const float cos_outer = std::clamp(light.spot_area_params.y, -1.0f, 1.0f);
        const float outer_rad = std::acos(cos_outer);
        return cone_intersects_aabb(pos_v, dir_v, range, outer_rad, bmin, bmax);
    }

    if (ltype == static_cast<uint32_t>(LightType::Area)) {
        const float half_diag = 0.5f * std::sqrt(
            light.spot_area_params.x * light.spot_area_params.x +
            light.spot_area_params.y * light.spot_area_params.y);
        return sphere_intersects_aabb(pos_v, range + half_diag, bmin, bmax);
    }

    return sphere_intersects_aabb(pos_v, range, bmin, bmax);
}

void assign_lights_to_clusters_cpu(const Mat4& view,
                                   const Mat4& inv_proj,
                                   float near_z,
                                   float far_z,
                                   std::span<const GpuLightData> lights,
                                   std::vector<GpuClusterHeader>& out_headers,
                                   std::vector<uint32_t>& out_indices) {
    out_headers.assign(kTotalClusters, GpuClusterHeader{});
    out_indices.assign(static_cast<size_t>(kTotalClusters) * kMaxLightsPerCluster, 0u);

    const uint32_t count = std::min<uint32_t>(static_cast<uint32_t>(lights.size()), kMaxLights);
    for (uint32_t cz = 0; cz < kClusterZ; ++cz) {
        for (uint32_t cy = 0; cy < kClusterY; ++cy) {
            for (uint32_t cx = 0; cx < kClusterX; ++cx) {
                const uint32_t cidx = cx + cy * kClusterX + cz * (kClusterX * kClusterY);
                const ClusterAabb aabb = compute_cluster_view_aabb(cx, cy, cz, inv_proj, near_z, far_z);
                const uint32_t base_offset = cidx * kMaxLightsPerCluster;
                uint32_t local_count = 0u;
                for (uint32_t li = 0; li < count && local_count < kMaxLightsPerCluster; ++li) {
                    if (light_intersects_cluster_aabb(lights[li], view, aabb)) {
                        out_indices[base_offset + local_count] = li;
                        ++local_count;
                    }
                }
                out_headers[cidx] = GpuClusterHeader{base_offset, local_count, 0u, 0u};
            }
        }
    }
}

float smooth_distance_attenuation(float dist, float range) noexcept {
    if (range <= 1e-5f || dist >= range) {
        return 0.0f;
    }
    const float d = std::max(dist, 0.0f);
    const float ratio = d / range;
    const float r2 = ratio * ratio;
    const float r4 = r2 * r2;
    const float window = std::max(1.0f - r4, 0.0f);
    return (window * window) / (d * d + 1.0f);
}

float spot_cone_attenuation(Vec3 light_to_point_dir,
                            Vec3 spot_dir,
                            float cos_inner,
                            float cos_outer) noexcept {
    const float cd = dot(normalize(light_to_point_dir), normalize(spot_dir));
    const float inner = std::max(cos_inner, cos_outer + 1e-4f);
    const float t = std::clamp((cd - cos_outer) / (inner - cos_outer), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

Vec3 eval_area_light_representative_point(Vec3 surface_pos,
                                          Vec3 reflect_dir,
                                          Vec3 light_pos,
                                          Vec3 light_normal,
                                          Vec3 light_right,
                                          Vec3 light_up,
                                          float width,
                                          float height) noexcept {
    Vec3 n = light_normal;
    Vec3 r = light_right;
    Vec3 u = light_up;
    orthonormalize_area_light_basis(n, r, u);

    const Vec3 R = (length_sq(reflect_dir) > 1e-8f) ? normalize(reflect_dir) : -n;
    const float denom = dot(R, n);
    Vec3 plane_pt = light_pos;
    if (std::abs(denom) > 1e-4f) {
        const float t = dot(light_pos - surface_pos, n) / denom;
        if (t > 0.0f) {
            plane_pt = surface_pos + R * t;
        } else {
            // Reflection points away from light plane -> project surface point onto plane
            const float d_surf = dot(surface_pos - light_pos, n);
            plane_pt = surface_pos - n * d_surf;
        }
    } else {
        const float d_surf = dot(surface_pos - light_pos, n);
        plane_pt = surface_pos - n * d_surf;
    }

    const Vec3 local = plane_pt - light_pos;
    const float hw = std::max(width * 0.5f, 1e-4f);
    const float hh = std::max(height * 0.5f, 1e-4f);
    const float lx = std::clamp(dot(local, r), -hw, hw);
    const float ly = std::clamp(dot(local, u), -hh, hh);
    return light_pos + r * lx + u * ly;
}

float eval_exponential_height_fog(Vec3 cam_pos,
                                  Vec3 world_pos,
                                  float density,
                                  float height_falloff,
                                  float start_dist,
                                  float max_opacity) noexcept {
    if (density <= 0.0f || !std::isfinite(density)) {
        return 0.0f;
    }
    const Vec3 delta = world_pos - cam_pos;
    const float dist = length(delta);
    if (dist <= start_dist || dist <= 1e-5f) {
        return 0.0f;
    }

    const float eff_dist = dist - std::max(start_dist, 0.0f);
    const float falloff = std::max(height_falloff, 0.0f);
    const float ray_y = delta.y / dist;
    const float start_y = cam_pos.y + ray_y * std::max(start_dist, 0.0f);

    float optical_depth = 0.0f;
    if (falloff <= 1e-5f) {
        optical_depth = density * eff_dist;
    } else {
        const float b = falloff;
        const float exp_start = std::exp(-std::clamp(b * start_y, -40.0f, 40.0f));
        const float dy_scaled = b * (ray_y * eff_dist);
        if (std::abs(dy_scaled) < 1e-4f) {
            optical_depth = density * exp_start * eff_dist;
        } else {
            const float factor = (1.0f - std::exp(-std::clamp(dy_scaled, -40.0f, 40.0f))) / dy_scaled;
            optical_depth = density * exp_start * eff_dist * factor;
        }
    }

    const float fog = 1.0f - std::exp(-std::max(optical_depth, 0.0f));
    return std::clamp(fog, 0.0f, std::clamp(max_opacity, 0.0f, 1.0f));
}

void extract_world_lighting(const ecs::World& world,
                            FrameLightingExtract& out,
                            bool camera_relative,
                            WorldCoord3 cam_world_m,
                            WorldCoord3 world_origin_m) {
    out.lights.clear();
    out.local_shadows.clear();
    out.environment = ecs::EnvironmentComponent{};
    out.has_environment = false;

    auto resolve_light_pos = [&](ecs::Entity e, const ecs::TransformComponent& tf) noexcept -> Vec3 {
        if (!camera_relative) {
            return tf.dirty ? Vec3(tf.position) : tf.world_matrix.cols[3].xyz();
        }
        std::array<ecs::Entity, 64> chain{};
        size_t chain_len = 0u;
        ecs::Entity cur = e;
        ecs::Entity wc_anchor = ecs::Entity::null();
        const ecs::WorldCoordComponent* anchor_wc = nullptr;
        while (cur.is_valid() && chain_len < chain.size()) {
            if (const auto* wc = world.get<ecs::WorldCoordComponent>(cur)) {
                wc_anchor = cur;
                anchor_wc = wc;
                break;
            }
            chain[chain_len++] = cur;
            const auto* hc = world.get<ecs::HierarchyComponent>(cur);
            if (!hc || !hc->parent.is_valid() || !world.is_alive(hc->parent)) {
                break;
            }
            cur = hc->parent;
        }
        if (anchor_wc != nullptr) {
            Mat4 rel_m = Mat4::identity();
            if (const auto* atf = world.get<ecs::TransformComponent>(wc_anchor)) {
                rel_m = Mat4::trs(Vec3::zero(), atf->rotation, Vec3(atf->scale));
            }
            for (size_t k = chain_len; k > 0u; --k) {
                if (const auto* ctf = world.get<ecs::TransformComponent>(chain[k - 1u])) {
                    rel_m = rel_m * Mat4::trs(Vec3(ctf->position), ctf->rotation, Vec3(ctf->scale));
                }
            }
            const WorldCoord3 ent_world = anchor_wc->position + WorldCoord3(rel_m.cols[3].xyz());
            return world_to_local(ent_world, cam_world_m);
        }
        const Vec3 local_pos = tf.dirty ? Vec3(tf.position) : tf.world_matrix.cols[3].xyz();
        const WorldCoord3 ent_world = local_to_world(local_pos, world_origin_m);
        return world_to_local(ent_world, cam_world_m);
    };

    world.each<ecs::EnvironmentComponent>(
        [&](ecs::Entity, const ecs::EnvironmentComponent& env) {
            if (!out.has_environment) {
                out.environment = env;
                out.has_environment = true;
            }
        });

    auto alloc_atlas_slot = [&](uint32_t light_idx, const Mat4& vp) -> int32_t {
        if (out.local_shadows.size() >= kMaxLocalShadowSlots) {
            return -1;
        }
        const uint32_t slot = static_cast<uint32_t>(out.local_shadows.size());
        const uint32_t col = slot % kLocalShadowAtlasGrid;
        const uint32_t row = slot / kLocalShadowAtlasGrid;
        const float inv_grid = 1.0f / static_cast<float>(kLocalShadowAtlasGrid);
        LocalShadowSlotDesc desc{};
        desc.slot = slot;
        desc.light_index = light_idx;
        desc.tile_x = col * kLocalShadowTileSize;
        desc.tile_y = row * kLocalShadowTileSize;
        desc.tile_size = kLocalShadowTileSize;
        desc.view_proj = vp;
        desc.uv_rect = Float4{
            static_cast<float>(col) * inv_grid,
            static_cast<float>(row) * inv_grid,
            inv_grid,
            inv_grid
        };
        out.local_shadows.push_back(desc);
        return static_cast<int32_t>(slot);
    };

    // 1. Point lights
    world.each<ecs::TransformComponent, ecs::PointLightComponent>(
        [&](ecs::Entity e, const ecs::TransformComponent& tf, const ecs::PointLightComponent& pl) {
            if (out.lights.size() >= kMaxLights || pl.intensity <= 0.0f || pl.range <= 0.0f) return;
            const Vec3 pos = resolve_light_pos(e, tf);
            const uint32_t lidx = static_cast<uint32_t>(out.lights.size());

            int32_t shadow_base = -1;
            if (pl.cast_shadows && out.local_shadows.size() + 6u <= kMaxLocalShadowSlots) {
                const auto mats = compute_point_shadow_matrices(pos, pl.range);
                shadow_base = static_cast<int32_t>(out.local_shadows.size());
                for (uint32_t face = 0; face < 6u; ++face) {
                    (void)alloc_atlas_slot(lidx, mats[face]);
                }
            }

            GpuLightData gd{};
            gd.pos_range = Float4{pos.x, pos.y, pos.z, pl.range};
            gd.dir_type = Float4{0.0f, -1.0f, 0.0f, static_cast<float>(LightType::Point)};
            gd.color_intensity = Float4{pl.color.x, pl.color.y, pl.color.z, pl.intensity};
            gd.spot_area_params = Float4{1.0f, 0.0f, 0.0f, 0.0f};
            gd.area_right = Float4{1.0f, 0.0f, 0.0f, static_cast<float>(shadow_base)};
            gd.area_up = Float4{0.0f, 1.0f, 0.0f, 0.004f};
            out.lights.push_back(gd);
        });

    // 2. Spot lights
    world.each<ecs::TransformComponent, ecs::SpotLightComponent>(
        [&](ecs::Entity e, const ecs::TransformComponent& tf, const ecs::SpotLightComponent& sl) {
            if (out.lights.size() >= kMaxLights || sl.intensity <= 0.0f || sl.range <= 0.0f) return;
            const Vec3 pos = resolve_light_pos(e, tf);
            const Vec3 dir = (length_sq(Vec3(sl.direction)) > 1e-8f)
                ? normalize(Vec3(sl.direction))
                : Vec3(0.0f, -1.0f, 0.0f);
            const float outer_deg = std::clamp(sl.outer_cone_deg, 1.0f, 89.0f);
            const float inner_deg = std::clamp(sl.inner_cone_deg, 0.0f, outer_deg);
            const uint32_t lidx = static_cast<uint32_t>(out.lights.size());

            int32_t shadow_slot = -1;
            if (sl.cast_shadows && out.local_shadows.size() < kMaxLocalShadowSlots) {
                const Mat4 vp = compute_spot_shadow_matrix(pos, dir, outer_deg, sl.range);
                shadow_slot = alloc_atlas_slot(lidx, vp);
            }

            GpuLightData gd{};
            gd.pos_range = Float4{pos.x, pos.y, pos.z, sl.range};
            gd.dir_type = Float4{dir.x, dir.y, dir.z, static_cast<float>(LightType::Spot)};
            gd.color_intensity = Float4{sl.color.x, sl.color.y, sl.color.z, sl.intensity};
            gd.spot_area_params = Float4{
                std::cos(radians(inner_deg)),
                std::cos(radians(outer_deg)),
                0.0f,
                0.0f
            };
            gd.area_right = Float4{1.0f, 0.0f, 0.0f, static_cast<float>(shadow_slot)};
            gd.area_up = Float4{0.0f, 1.0f, 0.0f, 0.0025f};
            out.lights.push_back(gd);
        });

    // 3. Rectangular Area lights
    world.each<ecs::TransformComponent, ecs::AreaLightComponent>(
        [&](ecs::Entity e, const ecs::TransformComponent& tf, const ecs::AreaLightComponent& al) {
            if (out.lights.size() >= kMaxLights || al.intensity <= 0.0f || al.range <= 0.0f) return;
            const Vec3 pos = resolve_light_pos(e, tf);
            Vec3 r = Vec3(al.right);
            Vec3 u = Vec3(al.up);
            Vec3 n = cross(r, u);
            if (length_sq(n) <= 1e-8f) {
                n = Vec3(0.0f, -1.0f, 0.0f);
            }
            orthonormalize_area_light_basis(n, r, u);

            GpuLightData gd{};
            gd.pos_range = Float4{pos.x, pos.y, pos.z, al.range};
            gd.dir_type = Float4{n.x, n.y, n.z, static_cast<float>(LightType::Area)};
            gd.color_intensity = Float4{al.color.x, al.color.y, al.color.z, al.intensity};
            gd.spot_area_params = Float4{
                std::max(al.width, 0.05f),
                std::max(al.height, 0.05f),
                0.0f,
                0.0f
            };
            gd.area_right = Float4{r.x, r.y, r.z, -1.0f};
            gd.area_up = Float4{u.x, u.y, u.z, 0.002f};
            out.lights.push_back(gd);
        });
}

} // namespace stratum::render
