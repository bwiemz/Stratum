#include "stratum/editor/gizmo.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum_editor_shaders.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <unordered_set>

namespace stratum::editor {

namespace {

constexpr uint32_t pack_color(uint8_t r, uint8_t g, uint8_t b, uint8_t a = 255) noexcept {
    return (static_cast<uint32_t>(a) << 24) |
           (static_cast<uint32_t>(b) << 16) |
           (static_cast<uint32_t>(g) << 8) |
           static_cast<uint32_t>(r);
}

struct GizmoPush {
    Mat4 view_proj{};
};

VkShaderModule create_shader_mod(const rhi::VkContext& ctx, const uint32_t* code, size_t bytes) {
    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = bytes;
    smci.pCode = code;
    VkShaderModule mod = VK_NULL_HANDLE;
    if (ctx.vk().create_shader_module(ctx.device(), &smci, nullptr, &mod) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    return mod;
}

float ray_segment_distance(const Ray& ray, Vec3 seg_a, Vec3 seg_b, float& out_ray_t) noexcept {
    const Vec3 u = ray.direction;
    const Vec3 v = seg_b - seg_a;
    const Vec3 w = ray.origin - seg_a;

    const float a = dot(u, u);
    const float b = dot(u, v);
    const float c = dot(v, v);
    const float d = dot(u, w);
    const float e = dot(v, w);
    const float denom = a * c - b * b;

    float sc = 0.0f;
    float tc = 0.0f;

    if (denom < 1e-6f) {
        sc = 0.0f;
        tc = (b > c) ? (d / b) : (e / std::max(c, 1e-6f));
    } else {
        sc = (b * e - c * d) / denom;
        tc = (a * e - b * d) / denom;
    }

    if (sc < 0.0f) {
        sc = 0.0f;
        tc = std::clamp(e / std::max(c, 1e-6f), 0.0f, 1.0f);
    } else {
        tc = std::clamp(tc, 0.0f, 1.0f);
        sc = std::max(0.0f, (tc * b - d) / std::max(a, 1e-6f));
    }

    out_ray_t = sc;
    const Vec3 closest_ray = ray.origin + u * sc;
    const Vec3 closest_seg = seg_a + v * tc;
    return length(closest_ray - closest_seg);
}

bool intersect_ray_plane(const Ray& ray, Vec3 plane_pt, Vec3 plane_n, float& out_t, Vec3& out_hit) noexcept {
    const float denom = dot(ray.direction, plane_n);
    if (std::abs(denom) < 1e-6f) {
        return false;
    }
    const float t = dot(plane_pt - ray.origin, plane_n) / denom;
    if (t < 0.0f) {
        return false;
    }
    out_t = t;
    out_hit = ray.origin + ray.direction * t;
    return true;
}

void basis_from_axis(Vec3 axis, Vec3& out_u, Vec3& out_v) noexcept {
    const Vec3 up = (std::abs(dot(axis, Vec3::unit_y())) > 0.95f) ? Vec3::unit_x() : Vec3::unit_y();
    out_u = normalize(cross(axis, up));
    out_v = cross(axis, out_u);
}

void push_tri(std::vector<GizmoVertex>& verts, Vec3 a, Vec3 b, Vec3 c, uint32_t col) {
    verts.push_back(GizmoVertex{a.x, a.y, a.z, col});
    verts.push_back(GizmoVertex{b.x, b.y, b.z, col});
    verts.push_back(GizmoVertex{c.x, c.y, c.z, col});
}

void push_prism(std::vector<GizmoVertex>& verts, Vec3 p0, Vec3 p1, float radius, uint32_t col, int sides = 6) {
    Vec3 dir = p1 - p0;
    if (length_sq(dir) < 1e-12f) return;
    dir = normalize(dir);
    Vec3 u, v;
    basis_from_axis(dir, u, v);

    for (int i = 0; i < sides; ++i) {
        const float a0 = (static_cast<float>(i) / static_cast<float>(sides)) * kTwoPi;
        const float a1 = (static_cast<float>(i + 1) / static_cast<float>(sides)) * kTwoPi;
        const Vec3 o0 = (u * std::cos(a0) + v * std::sin(a0)) * radius;
        const Vec3 o1 = (u * std::cos(a1) + v * std::sin(a1)) * radius;

        push_tri(verts, p0 + o0, p0 + o1, p1 + o1, col);
        push_tri(verts, p0 + o0, p1 + o1, p1 + o0, col);
    }
}

void push_cone(std::vector<GizmoVertex>& verts, Vec3 base, Vec3 tip, float radius, uint32_t col, int sides = 8) {
    Vec3 dir = tip - base;
    if (length_sq(dir) < 1e-12f) return;
    dir = normalize(dir);
    Vec3 u, v;
    basis_from_axis(dir, u, v);

    for (int i = 0; i < sides; ++i) {
        const float a0 = (static_cast<float>(i) / static_cast<float>(sides)) * kTwoPi;
        const float a1 = (static_cast<float>(i + 1) / static_cast<float>(sides)) * kTwoPi;
        const Vec3 p0 = base + (u * std::cos(a0) + v * std::sin(a0)) * radius;
        const Vec3 p1 = base + (u * std::cos(a1) + v * std::sin(a1)) * radius;

        push_tri(verts, p0, p1, tip, col);
        push_tri(verts, base, p1, p0, col);
    }
}

void push_box(std::vector<GizmoVertex>& verts, Vec3 center, Vec3 ax, Vec3 ay, Vec3 az, float half_sz, uint32_t col) {
    const Vec3 hx = ax * half_sz;
    const Vec3 hy = ay * half_sz;
    const Vec3 hz = az * half_sz;

    const Vec3 c000 = center - hx - hy - hz;
    const Vec3 c100 = center + hx - hy - hz;
    const Vec3 c110 = center + hx + hy - hz;
    const Vec3 c010 = center - hx + hy - hz;
    const Vec3 c001 = center - hx - hy + hz;
    const Vec3 c101 = center + hx - hy + hz;
    const Vec3 c111 = center + hx + hy + hz;
    const Vec3 c011 = center - hx + hy + hz;

    auto quad = [&](Vec3 a, Vec3 b, Vec3 c, Vec3 d) {
        push_tri(verts, a, b, c, col);
        push_tri(verts, a, c, d, col);
    };
    quad(c001, c101, c111, c011);
    quad(c100, c000, c010, c110);
    quad(c101, c100, c110, c111);
    quad(c000, c001, c011, c010);
    quad(c011, c111, c110, c010);
    quad(c000, c100, c101, c001);
}

void push_ring(std::vector<GizmoVertex>& verts, Vec3 center, Vec3 axis, float major_r, float minor_r, uint32_t col, int segs = 32) {
    Vec3 u, v;
    basis_from_axis(axis, u, v);
    for (int i = 0; i < segs; ++i) {
        const float a0 = (static_cast<float>(i) / static_cast<float>(segs)) * kTwoPi;
        const float a1 = (static_cast<float>(i + 1) / static_cast<float>(segs)) * kTwoPi;
        const Vec3 r0 = u * std::cos(a0) + v * std::sin(a0);
        const Vec3 r1 = u * std::cos(a1) + v * std::sin(a1);
        const Vec3 p0 = center + r0 * major_r;
        const Vec3 p1 = center + r1 * major_r;

        const Vec3 i0 = p0 - r0 * minor_r;
        const Vec3 o0 = p0 + r0 * minor_r;
        const Vec3 i1 = p1 - r1 * minor_r;
        const Vec3 o1 = p1 + r1 * minor_r;

        push_tri(verts, i0, o0, o1, col);
        push_tri(verts, i0, o1, i1, col);

        const Vec3 f0 = p0 + axis * minor_r;
        const Vec3 b0 = p0 - axis * minor_r;
        const Vec3 f1 = p1 + axis * minor_r;
        const Vec3 b1 = p1 - axis * minor_r;
        push_tri(verts, b0, f0, f1, col);
        push_tri(verts, b0, f1, b1, col);
    }
}

Vec3 axis_unit_vector(GizmoAxis axis) noexcept {
    switch (axis) {
        case GizmoAxis::X: return Vec3::unit_x();
        case GizmoAxis::Y: return Vec3::unit_y();
        case GizmoAxis::Z: return Vec3::unit_z();
        default: return Vec3::unit_x();
    }
}

} // namespace

TransformGizmo::~TransformGizmo() {
    shutdown();
}

Status TransformGizmo::init(rhi::VkContext* ctx, VkFormat color_format, VkFormat depth_format) {
    shutdown();

    if (!ctx || !ctx->is_initialized()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "TransformGizmo requires initialized VkContext"));
    }
    ctx_ = ctx;

    const VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(GizmoPush)};
    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    if (ctx_->vk().create_pipeline_layout(ctx_->device(), &plci, nullptr, &pipe_layout_) != VK_SUCCESS) {
        shutdown();
        return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create gizmo pipeline layout"));
    }

    if (color_format != VK_FORMAT_UNDEFINED) {
        if (auto st = ensure_pipeline(color_format, depth_format, false); !st) {
            shutdown();
            return st;
        }
        if (depth_format != VK_FORMAT_UNDEFINED) {
            if (auto st = ensure_pipeline(color_format, depth_format, true); !st) {
                shutdown();
                return st;
            }
        }
    }

    for (FrameBuffer& fb : frame_buffers_) {
        if (auto st = ensure_vtx_buffer(fb, 2048); !st) {
            shutdown();
            return st;
        }
    }

    initialized_ = true;
    return {};
}

Status TransformGizmo::ensure_pipeline(VkFormat color_format, VkFormat depth_format, bool with_depth) {
    if (!with_depth && overlay_pipeline_ != VK_NULL_HANDLE && overlay_color_fmt_ == color_format) {
        return {};
    }
    if (with_depth && depth_pipeline_ != VK_NULL_HANDLE &&
        depth_color_fmt_ == color_format && depth_fmt_ == depth_format) {
        return {};
    }

    const auto& vk = ctx_->vk();
    VkDevice dev = ctx_->device();

    VkShaderModule vert_mod = create_shader_mod(*ctx_, shaders::editor_gizmo_vert_spv, shaders::editor_gizmo_vert_spv_size);
    VkShaderModule frag_mod = create_shader_mod(*ctx_, shaders::editor_gizmo_frag_spv, shaders::editor_gizmo_frag_spv_size);
    if (!vert_mod || !frag_mod) {
        if (vert_mod) vk.destroy_shader_module(dev, vert_mod, nullptr);
        if (frag_mod) vk.destroy_shader_module(dev, frag_mod, nullptr);
        return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create gizmo shader modules"));
    }

    const VkPipelineShaderStageCreateInfo stages[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vert_mod, "main", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, frag_mod, "main", nullptr},
    };

    const VkVertexInputBindingDescription vbind{0, sizeof(GizmoVertex), VK_VERTEX_INPUT_RATE_VERTEX};
    const VkVertexInputAttributeDescription vattrs[2] = {
        {0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0},
        {1, 0, VK_FORMAT_R32_UINT, 12},
    };
    VkPipelineVertexInputStateCreateInfo visci{};
    visci.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    visci.vertexBindingDescriptionCount = 1;
    visci.pVertexBindingDescriptions = &vbind;
    visci.vertexAttributeDescriptionCount = 2;
    visci.pVertexAttributeDescriptions = vattrs;

    VkPipelineInputAssemblyStateCreateInfo iasci{};
    iasci.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    iasci.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineViewportStateCreateInfo vsci{};
    vsci.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vsci.viewportCount = 1;
    vsci.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo rsci{};
    rsci.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rsci.polygonMode = VK_POLYGON_MODE_FILL;
    rsci.cullMode = VK_CULL_MODE_NONE;
    rsci.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rsci.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo msci{};
    msci.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    msci.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo dssci{};
    dssci.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    dssci.depthTestEnable = with_depth ? VK_TRUE : VK_FALSE;
    dssci.depthWriteEnable = VK_FALSE;
    dssci.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;

    VkPipelineColorBlendAttachmentState cba{};
    cba.blendEnable = VK_TRUE;
    cba.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
    cba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    cba.colorBlendOp = VK_BLEND_OP_ADD;
    cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    cba.alphaBlendOp = VK_BLEND_OP_ADD;
    cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                         VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;

    VkPipelineColorBlendStateCreateInfo cbsci{};
    cbsci.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cbsci.attachmentCount = 1;
    cbsci.pAttachments = &cba;

    const VkDynamicState dyn_states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dsci{};
    dsci.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dsci.dynamicStateCount = 2;
    dsci.pDynamicStates = dyn_states;

    VkPipelineRenderingCreateInfo prci{};
    prci.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    prci.colorAttachmentCount = 1;
    prci.pColorAttachmentFormats = &color_format;
    prci.depthAttachmentFormat = with_depth ? depth_format : VK_FORMAT_UNDEFINED;

    VkGraphicsPipelineCreateInfo gpci{};
    gpci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gpci.pNext = &prci;
    gpci.stageCount = 2;
    gpci.pStages = stages;
    gpci.pVertexInputState = &visci;
    gpci.pInputAssemblyState = &iasci;
    gpci.pViewportState = &vsci;
    gpci.pRasterizationState = &rsci;
    gpci.pMultisampleState = &msci;
    gpci.pDepthStencilState = &dssci;
    gpci.pColorBlendState = &cbsci;
    gpci.pDynamicState = &dsci;
    gpci.layout = pipe_layout_;

    VkPipeline& target = with_depth ? depth_pipeline_ : overlay_pipeline_;
    if (target != VK_NULL_HANDLE) {
        vk.device_wait_idle(dev);
        vk.destroy_pipeline(dev, target, nullptr);
        target = VK_NULL_HANDLE;
    }

    const VkResult res = vk.create_graphics_pipelines(dev, ctx_->pipeline_cache(), 1, &gpci, nullptr, &target);
    vk.destroy_shader_module(dev, vert_mod, nullptr);
    vk.destroy_shader_module(dev, frag_mod, nullptr);

    if (res != VK_SUCCESS) {
        return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create gizmo graphics pipeline"));
    }
    if (with_depth) {
        depth_color_fmt_ = color_format;
        depth_fmt_ = depth_format;
    } else {
        overlay_color_fmt_ = color_format;
    }
    return {};
}

Status TransformGizmo::ensure_vtx_buffer(FrameBuffer& fb, size_t count) {
    if (count <= fb.capacity) {
        return {};
    }
    const size_t new_cap = std::max<size_t>(count, std::max<size_t>(2048, fb.capacity * 2));
    ctx_->destroy_buffer(fb.vtx_buf);
    auto res = ctx_->create_buffer(
        new_cap * sizeof(GizmoVertex),
        VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!res) {
        return std::unexpected(res.error());
    }
    fb.vtx_buf = *res;
    fb.capacity = new_cap;
    return {};
}

void TransformGizmo::shutdown() noexcept {
    if (ctx_ && ctx_->is_initialized()) {
        const auto& vk = ctx_->vk();
        VkDevice dev = ctx_->device();
        if (vk.device_wait_idle) {
            vk.device_wait_idle(dev);
        }

        for (FrameBuffer& fb : frame_buffers_) {
            ctx_->destroy_buffer(fb.vtx_buf);
            fb.capacity = 0;
        }
        if (overlay_pipeline_ != VK_NULL_HANDLE && vk.destroy_pipeline) {
            vk.destroy_pipeline(dev, overlay_pipeline_, nullptr);
            overlay_pipeline_ = VK_NULL_HANDLE;
        }
        if (depth_pipeline_ != VK_NULL_HANDLE && vk.destroy_pipeline) {
            vk.destroy_pipeline(dev, depth_pipeline_, nullptr);
            depth_pipeline_ = VK_NULL_HANDLE;
        }
        if (pipe_layout_ != VK_NULL_HANDLE && vk.destroy_pipeline_layout) {
            vk.destroy_pipeline_layout(dev, pipe_layout_, nullptr);
            pipe_layout_ = VK_NULL_HANDLE;
        }
    }

    if (tracked_cpu_bytes_ > 0) {
        MemoryTracker::record_free(MemoryTag::Editor, tracked_cpu_bytes_);
        tracked_cpu_bytes_ = 0;
    }

    vertices_.clear();
    vertices_.shrink_to_fit();
    multi_targets_.clear();
    multi_targets_.shrink_to_fit();
    overlay_color_fmt_ = VK_FORMAT_UNDEFINED;
    depth_color_fmt_ = VK_FORMAT_UNDEFINED;
    depth_fmt_ = VK_FORMAT_UNDEFINED;
    ctx_ = nullptr;
    dragging = false;
    active_axis = GizmoAxis::None;
    hovered_axis = GizmoAxis::None;
    initialized_ = false;
}

float TransformGizmo::compute_scale(Vec3 gizmo_pos, Vec3 camera_pos) const noexcept {
    const float dist = length(gizmo_pos - camera_pos);
    return std::clamp(dist * 0.18f, 0.75f, 15.0f);
}

GizmoAxis TransformGizmo::hit_test(const Ray& ray,
                                   Vec3 gizmo_pos,
                                   Quat gizmo_rot,
                                   float gizmo_scale) const noexcept {
    const GizmoAxis axes[3] = {GizmoAxis::X, GizmoAxis::Y, GizmoAxis::Z};
    GizmoAxis best = GizmoAxis::None;

    if (mode == GizmoMode::Rotate) {
        float best_t = std::numeric_limits<float>::max();
        const float ring_r = 0.90f * gizmo_scale;
        const float tol = 0.18f * gizmo_scale;
        for (GizmoAxis ax : axes) {
            const Vec3 n = normalize(gizmo_rot.rotate(axis_unit_vector(ax)));
            float t = 0.0f;
            Vec3 hit{};
            if (intersect_ray_plane(ray, gizmo_pos, n, t, hit)) {
                const float r = length(hit - gizmo_pos);
                if (std::abs(r - ring_r) <= tol && t < best_t) {
                    best_t = t;
                    best = ax;
                }
            }
        }
        return best;
    }

    float best_dist = 0.18f * gizmo_scale;
    float best_ray_t = std::numeric_limits<float>::max();
    for (GizmoAxis ax : axes) {
        const Vec3 dir = normalize(gizmo_rot.rotate(axis_unit_vector(ax)));
        const Vec3 seg_a = gizmo_pos + dir * (0.10f * gizmo_scale);
        const Vec3 seg_b = gizmo_pos + dir * (1.05f * gizmo_scale);
        float ray_t = 0.0f;
        const float d = ray_segment_distance(ray, seg_a, seg_b, ray_t);
        if (d <= best_dist && (d < best_dist - 1e-4f || ray_t < best_ray_t)) {
            best_dist = d;
            best_ray_t = ray_t;
            best = ax;
        }
    }
    return best;
}

bool TransformGizmo::begin_drag(const Ray& ray,
                                ecs::World& world,
                                ecs::Entity entity,
                                Vec3 camera_pos) {
    if (!world.is_alive(entity)) {
        return false;
    }
    const auto* tf = world.get<ecs::TransformComponent>(entity);
    if (!tf) {
        return false;
    }

    const Mat4 wm = tf->dirty
        ? Mat4::trs(Vec3(tf->position), tf->rotation, Vec3(tf->scale))
        : tf->world_matrix;
    const Vec3 gizmo_pos = wm.cols[3].xyz();
    const Quat gizmo_rot = tf->rotation;
    const float gscale = compute_scale(gizmo_pos, camera_pos);

    if (active_axis == GizmoAxis::None) {
        active_axis = hit_test(ray, gizmo_pos, gizmo_rot, gscale);
    }
    if (active_axis == GizmoAxis::None) {
        return false;
    }

    dragging = true;
    drag_origin_world_ = gizmo_pos;
    drag_axis_world_ = normalize(gizmo_rot.rotate(axis_unit_vector(active_axis)));

    if (mode == GizmoMode::Rotate) {
        drag_plane_normal_ = drag_axis_world_;
    } else {
        const Vec3 view_dir = normalize(camera_pos - drag_origin_world_);
        Vec3 tangent = cross(drag_axis_world_, view_dir);
        if (length_sq(tangent) < 1e-6f) {
            Vec3 alt = (std::abs(drag_axis_world_.y) < 0.9f) ? Vec3::unit_y() : Vec3::unit_x();
            tangent = cross(drag_axis_world_, alt);
        }
        drag_plane_normal_ = normalize(cross(tangent, drag_axis_world_));
    }

    float hit_t = 0.0f;
    if (!intersect_ray_plane(ray, drag_origin_world_, drag_plane_normal_, hit_t, drag_start_hit_)) {
        drag_start_hit_ = drag_origin_world_;
    }

    drag_start_local_pos_ = tf->position;
    drag_start_local_rot_ = tf->rotation;
    drag_start_local_scale_ = tf->scale;

    drag_has_parent_ = false;
    drag_parent_inv_world_ = Mat4::identity();
    if (const auto* hc = world.get<ecs::HierarchyComponent>(entity)) {
        if (hc->parent.is_valid() && world.is_alive(hc->parent)) {
            if (const auto* ptf = world.get<ecs::TransformComponent>(hc->parent)) {
                const Mat4 pwm = ptf->dirty
                    ? Mat4::trs(Vec3(ptf->position), ptf->rotation, Vec3(ptf->scale))
                    : ptf->world_matrix;
                drag_parent_inv_world_ = pwm.inverse();
                drag_has_parent_ = true;
            }
        }
    }

    return true;
}

bool TransformGizmo::update_drag(const Ray& ray, ecs::World& world, ecs::Entity entity) {
    if (!dragging || active_axis == GizmoAxis::None || !world.is_alive(entity)) {
        return false;
    }
    auto* tf = world.get<ecs::TransformComponent>(entity);
    if (!tf) {
        return false;
    }

    float hit_t = 0.0f;
    Vec3 curr_hit{};
    if (!intersect_ray_plane(ray, drag_origin_world_, drag_plane_normal_, hit_t, curr_hit)) {
        return false;
    }

    if (mode == GizmoMode::Translate) {
        float axis_delta = dot(curr_hit - drag_start_hit_, drag_axis_world_);
        if (snap_enabled && translate_snap > 1e-4f) {
            axis_delta = std::round(axis_delta / translate_snap) * translate_snap;
        }
        const Vec3 world_delta = drag_axis_world_ * axis_delta;
        const Vec3 local_delta = drag_has_parent_
            ? drag_parent_inv_world_.transform_vector(world_delta)
            : world_delta;
        tf->position = (Vec3(drag_start_local_pos_) + local_delta).to_float3();
        tf->dirty = true;
    } else if (mode == GizmoMode::Scale) {
        float delta_s = dot(curr_hit - drag_start_hit_, drag_axis_world_);
        if (snap_enabled && scale_snap > 1e-4f) {
            delta_s = std::round(delta_s / scale_snap) * scale_snap;
        }
        Float3 s = drag_start_local_scale_;
        if (active_axis == GizmoAxis::X) s.x = std::max(0.01f, s.x + delta_s);
        if (active_axis == GizmoAxis::Y) s.y = std::max(0.01f, s.y + delta_s);
        if (active_axis == GizmoAxis::Z) s.z = std::max(0.01f, s.z + delta_s);
        tf->scale = s;
        tf->dirty = true;
    } else if (mode == GizmoMode::Rotate) {
        const Vec3 v0 = drag_start_hit_ - drag_origin_world_;
        const Vec3 v1 = curr_hit - drag_origin_world_;
        if (length_sq(v0) > 1e-8f && length_sq(v1) > 1e-8f) {
            const Vec3 n0 = normalize(v0);
            const Vec3 n1 = normalize(v1);
            float angle = std::atan2(dot(drag_axis_world_, cross(n0, n1)), dot(n0, n1));
            if (snap_enabled && rotate_snap_deg > 1e-4f) {
                const float step = radians(rotate_snap_deg);
                angle = std::round(angle / step) * step;
            }
            const Vec3 rot_axis = drag_has_parent_
                ? normalize(drag_parent_inv_world_.transform_vector(drag_axis_world_))
                : drag_axis_world_;
            tf->rotation = (Quat::from_axis_angle(rot_axis, angle) * drag_start_local_rot_).normalized();
            tf->dirty = true;
        }
    }

    ecs::propagate_transforms(world);
    return true;
}

void TransformGizmo::end_drag() noexcept {
    dragging = false;
    active_axis = GizmoAxis::None;
    multi_targets_.clear();
}

bool TransformGizmo::compute_selection_gizmo_pose(const ecs::World& world,
                                                  std::span<const ecs::Entity> entities,
                                                  Vec3& out_pos,
                                                  Quat& out_rot) const noexcept {
    Vec3 sum = Vec3::zero();
    uint32_t count = 0;
    Quat single_rot = Quat::identity();

    for (ecs::Entity e : entities) {
        if (!world.is_alive(e)) {
            continue;
        }
        const auto* tf = world.get<ecs::TransformComponent>(e);
        if (!tf) {
            continue;
        }
        const Mat4 wm = tf->dirty
            ? Mat4::trs(Vec3(tf->position), tf->rotation, Vec3(tf->scale))
            : tf->world_matrix;
        sum += wm.cols[3].xyz();
        if (count == 0) {
            single_rot = tf->rotation;
        }
        ++count;
    }

    if (count == 0) {
        return false;
    }
    out_pos = sum / static_cast<float>(count);
    out_rot = (count == 1) ? single_rot : Quat::identity();
    return true;
}

bool TransformGizmo::begin_drag_multi(const Ray& ray,
                                      ecs::World& world,
                                      std::span<const ecs::Entity> entities,
                                      Vec3 camera_pos) {
    if (entities.empty()) {
        return false;
    }

    Vec3 gizmo_pos = Vec3::zero();
    Quat gizmo_rot = Quat::identity();
    if (!compute_selection_gizmo_pose(world, entities, gizmo_pos, gizmo_rot)) {
        return false;
    }

    const float gscale = compute_scale(gizmo_pos, camera_pos);
    if (active_axis == GizmoAxis::None) {
        active_axis = hit_test(ray, gizmo_pos, gizmo_rot, gscale);
    }
    if (active_axis == GizmoAxis::None) {
        return false;
    }

    std::unordered_set<uint64_t> selected_packed;
    selected_packed.reserve(entities.size());
    for (ecs::Entity e : entities) {
        if (world.is_alive(e)) {
            selected_packed.insert(e.packed());
        }
    }

    multi_targets_.clear();
    multi_targets_.reserve(entities.size());
    for (ecs::Entity e : entities) {
        if (!world.is_alive(e)) {
            continue;
        }
        const auto* tf = world.get<ecs::TransformComponent>(e);
        if (!tf) {
            continue;
        }

        // Skip descendants whose ancestor is also in the selection so parent+child
        // do not receive double translation/rotation.
        bool ancestor_selected = false;
        if (const auto* hc = world.get<ecs::HierarchyComponent>(e)) {
            ecs::Entity cur = hc->parent;
            uint32_t hops = 0;
            while (cur.is_valid() && world.is_alive(cur) && hops < 64u) {
                if (selected_packed.contains(cur.packed())) {
                    ancestor_selected = true;
                    break;
                }
                const auto* phc = world.get<ecs::HierarchyComponent>(cur);
                cur = phc ? phc->parent : ecs::Entity::null();
                ++hops;
            }
        }
        if (ancestor_selected) {
            continue;
        }

        const Mat4 wm = tf->dirty
            ? Mat4::trs(Vec3(tf->position), tf->rotation, Vec3(tf->scale))
            : tf->world_matrix;
        DragTarget tgt{};
        tgt.entity = e;
        tgt.start_local_pos = tf->position;
        tgt.start_local_rot = tf->rotation;
        tgt.start_local_scale = tf->scale;
        tgt.start_world_pos = wm.cols[3].xyz();
        tgt.parent_inv_world = Mat4::identity();
        tgt.has_parent = false;
        if (const auto* hc = world.get<ecs::HierarchyComponent>(e)) {
            if (hc->parent.is_valid() && world.is_alive(hc->parent)) {
                if (const auto* ptf = world.get<ecs::TransformComponent>(hc->parent)) {
                    const Mat4 pwm = ptf->dirty
                        ? Mat4::trs(Vec3(ptf->position), ptf->rotation, Vec3(ptf->scale))
                        : ptf->world_matrix;
                    tgt.parent_inv_world = pwm.inverse();
                    tgt.has_parent = true;
                }
            }
        }
        multi_targets_.push_back(tgt);
    }

    if (multi_targets_.empty()) {
        active_axis = GizmoAxis::None;
        return false;
    }

    dragging = true;
    drag_origin_world_ = gizmo_pos;
    drag_axis_world_ = normalize(gizmo_rot.rotate(axis_unit_vector(active_axis)));

    if (mode == GizmoMode::Rotate) {
        drag_plane_normal_ = drag_axis_world_;
    } else {
        const Vec3 view_dir = normalize(camera_pos - drag_origin_world_);
        Vec3 tangent = cross(drag_axis_world_, view_dir);
        if (length_sq(tangent) < 1e-6f) {
            Vec3 alt = (std::abs(drag_axis_world_.y) < 0.9f) ? Vec3::unit_y() : Vec3::unit_x();
            tangent = cross(drag_axis_world_, alt);
        }
        drag_plane_normal_ = normalize(cross(tangent, drag_axis_world_));
    }

    float hit_t = 0.0f;
    if (!intersect_ray_plane(ray, drag_origin_world_, drag_plane_normal_, hit_t, drag_start_hit_)) {
        drag_start_hit_ = drag_origin_world_;
    }
    return true;
}

bool TransformGizmo::update_drag_multi(const Ray& ray, ecs::World& world) {
    if (!dragging || active_axis == GizmoAxis::None || multi_targets_.empty()) {
        return false;
    }

    float hit_t = 0.0f;
    Vec3 curr_hit{};
    if (!intersect_ray_plane(ray, drag_origin_world_, drag_plane_normal_, hit_t, curr_hit)) {
        return false;
    }

    if (mode == GizmoMode::Translate) {
        float axis_delta = dot(curr_hit - drag_start_hit_, drag_axis_world_);
        if (snap_enabled && translate_snap > 1e-4f) {
            axis_delta = std::round(axis_delta / translate_snap) * translate_snap;
        }
        const Vec3 world_delta = drag_axis_world_ * axis_delta;
        for (const DragTarget& tgt : multi_targets_) {
            if (!world.is_alive(tgt.entity)) continue;
            auto* tf = world.get<ecs::TransformComponent>(tgt.entity);
            if (!tf) continue;
            const Vec3 local_delta = tgt.has_parent
                ? tgt.parent_inv_world.transform_vector(world_delta)
                : world_delta;
            tf->position = (Vec3(tgt.start_local_pos) + local_delta).to_float3();
            tf->dirty = true;
        }
    } else if (mode == GizmoMode::Scale) {
        float delta_s = dot(curr_hit - drag_start_hit_, drag_axis_world_);
        if (snap_enabled && scale_snap > 1e-4f) {
            delta_s = std::round(delta_s / scale_snap) * scale_snap;
        }
        for (const DragTarget& tgt : multi_targets_) {
            if (!world.is_alive(tgt.entity)) continue;
            auto* tf = world.get<ecs::TransformComponent>(tgt.entity);
            if (!tf) continue;
            Float3 s = tgt.start_local_scale;
            if (active_axis == GizmoAxis::X) s.x = std::max(0.01f, s.x + delta_s);
            if (active_axis == GizmoAxis::Y) s.y = std::max(0.01f, s.y + delta_s);
            if (active_axis == GizmoAxis::Z) s.z = std::max(0.01f, s.z + delta_s);
            tf->scale = s;
            tf->dirty = true;
        }
    } else if (mode == GizmoMode::Rotate) {
        const Vec3 v0 = drag_start_hit_ - drag_origin_world_;
        const Vec3 v1 = curr_hit - drag_origin_world_;
        if (length_sq(v0) > 1e-8f && length_sq(v1) > 1e-8f) {
            const Vec3 n0 = normalize(v0);
            const Vec3 n1 = normalize(v1);
            float angle = std::atan2(dot(drag_axis_world_, cross(n0, n1)), dot(n0, n1));
            if (snap_enabled && rotate_snap_deg > 1e-4f) {
                const float step = radians(rotate_snap_deg);
                angle = std::round(angle / step) * step;
            }
            const Quat dq_world = Quat::from_axis_angle(drag_axis_world_, angle);
            for (const DragTarget& tgt : multi_targets_) {
                if (!world.is_alive(tgt.entity)) continue;
                auto* tf = world.get<ecs::TransformComponent>(tgt.entity);
                if (!tf) continue;
                const Vec3 offset = tgt.start_world_pos - drag_origin_world_;
                const Vec3 rotated_world = drag_origin_world_ + dq_world.rotate(offset);
                const Vec3 world_delta = rotated_world - tgt.start_world_pos;
                const Vec3 local_delta = tgt.has_parent
                    ? tgt.parent_inv_world.transform_vector(world_delta)
                    : world_delta;
                const Vec3 rot_axis = tgt.has_parent
                    ? normalize(tgt.parent_inv_world.transform_vector(drag_axis_world_))
                    : drag_axis_world_;
                tf->position = (Vec3(tgt.start_local_pos) + local_delta).to_float3();
                tf->rotation = (Quat::from_axis_angle(rot_axis, angle) * tgt.start_local_rot).normalized();
                tf->dirty = true;
            }
        }
    }

    ecs::propagate_transforms(world);
    return true;
}

void TransformGizmo::build_geometry(Vec3 gizmo_pos, Quat gizmo_rot, float scale) {
    vertices_.clear();

    const Vec3 ax = normalize(gizmo_rot.rotate(Vec3::unit_x()));
    const Vec3 ay = normalize(gizmo_rot.rotate(Vec3::unit_y()));
    const Vec3 az = normalize(gizmo_rot.rotate(Vec3::unit_z()));

    auto axis_color = [&](GizmoAxis axis, uint8_t r, uint8_t g, uint8_t b) -> uint32_t {
        if (active_axis == axis || hovered_axis == axis) {
            return pack_color(255, 235, 65, 255);
        }
        return pack_color(r, g, b, 245);
    };

    const uint32_t cx = axis_color(GizmoAxis::X, 235, 65, 65);
    const uint32_t cy = axis_color(GizmoAxis::Y, 75, 225, 85);
    const uint32_t cz = axis_color(GizmoAxis::Z, 70, 145, 250);

    if (mode == GizmoMode::Translate) {
        const float shaft_len = 0.85f * scale;
        const float tip_len = 1.05f * scale;
        const float shaft_r = 0.028f * scale;
        const float cone_r = 0.075f * scale;

        push_prism(vertices_, gizmo_pos, gizmo_pos + ax * shaft_len, shaft_r, cx);
        push_cone(vertices_, gizmo_pos + ax * shaft_len, gizmo_pos + ax * tip_len, cone_r, cx);

        push_prism(vertices_, gizmo_pos, gizmo_pos + ay * shaft_len, shaft_r, cy);
        push_cone(vertices_, gizmo_pos + ay * shaft_len, gizmo_pos + ay * tip_len, cone_r, cy);

        push_prism(vertices_, gizmo_pos, gizmo_pos + az * shaft_len, shaft_r, cz);
        push_cone(vertices_, gizmo_pos + az * shaft_len, gizmo_pos + az * tip_len, cone_r, cz);

        push_box(vertices_, gizmo_pos, ax, ay, az, 0.07f * scale, pack_color(240, 240, 240, 255));
    } else if (mode == GizmoMode::Scale) {
        const float shaft_len = 0.90f * scale;
        const float shaft_r = 0.026f * scale;
        const float box_h = 0.065f * scale;

        push_prism(vertices_, gizmo_pos, gizmo_pos + ax * shaft_len, shaft_r, cx);
        push_box(vertices_, gizmo_pos + ax * shaft_len, ax, ay, az, box_h, cx);

        push_prism(vertices_, gizmo_pos, gizmo_pos + ay * shaft_len, shaft_r, cy);
        push_box(vertices_, gizmo_pos + ay * shaft_len, ax, ay, az, box_h, cy);

        push_prism(vertices_, gizmo_pos, gizmo_pos + az * shaft_len, shaft_r, cz);
        push_box(vertices_, gizmo_pos + az * shaft_len, ax, ay, az, box_h, cz);

        push_box(vertices_, gizmo_pos, ax, ay, az, 0.075f * scale, pack_color(240, 240, 240, 255));
    } else {
        const float major_r = 0.90f * scale;
        const float minor_r = 0.025f * scale;
        push_ring(vertices_, gizmo_pos, ax, major_r, minor_r, cx);
        push_ring(vertices_, gizmo_pos, ay, major_r, minor_r, cy);
        push_ring(vertices_, gizmo_pos, az, major_r, minor_r, cz);
    }

    const uint64_t new_bytes = static_cast<uint64_t>(vertices_.capacity()) * sizeof(GizmoVertex);
    if (new_bytes > tracked_cpu_bytes_) {
        MemoryTracker::record_alloc(MemoryTag::Editor, static_cast<size_t>(new_bytes - tracked_cpu_bytes_));
        tracked_cpu_bytes_ = new_bytes;
    } else if (new_bytes < tracked_cpu_bytes_) {
        MemoryTracker::record_free(MemoryTag::Editor, static_cast<size_t>(tracked_cpu_bytes_ - new_bytes));
        tracked_cpu_bytes_ = new_bytes;
    }
}

Status TransformGizmo::render(const render::OverlayRenderContext& ctx,
                              Vec3 gizmo_pos,
                              Quat gizmo_rot,
                              Vec3 camera_pos,
                              uint32_t frame_slot) {
    if (!initialized_ || !ctx_ || ctx.cmd == VK_NULL_HANDLE || ctx.target_view == VK_NULL_HANDLE) {
        return {};
    }

    const float scale = compute_scale(gizmo_pos, camera_pos);
    build_geometry(gizmo_pos, gizmo_rot, scale);
    if (vertices_.empty()) {
        return {};
    }

    const bool use_depth = depth_test &&
                           ctx.depth_view != VK_NULL_HANDLE &&
                           ctx.depth_format != VK_FORMAT_UNDEFINED;
    if (auto st = ensure_pipeline(ctx.color_format, ctx.depth_format, use_depth); !st) {
        return st;
    }

    const uint32_t slot = frame_slot % kMaxFramesInFlight;
    FrameBuffer& fb = frame_buffers_[slot];
    if (auto st = ensure_vtx_buffer(fb, vertices_.size()); !st) {
        return st;
    }

    std::memcpy(fb.vtx_buf.alloc.mapped, vertices_.data(), vertices_.size() * sizeof(GizmoVertex));

    const auto& vk = ctx_->vk();

    VkRenderingAttachmentInfo color_att{};
    color_att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    color_att.imageView = ctx.target_view;
    color_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    color_att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    color_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

    VkRenderingAttachmentInfo depth_att{};
    depth_att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    depth_att.imageView = ctx.depth_view;
    depth_att.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
    depth_att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    depth_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

    VkRenderingInfo ri{};
    ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    ri.renderArea = VkRect2D{{0, 0}, {ctx.width, ctx.height}};
    ri.layerCount = 1;
    ri.colorAttachmentCount = 1;
    ri.pColorAttachments = &color_att;
    ri.pDepthAttachment = use_depth ? &depth_att : nullptr;

    vk.cmd_begin_rendering(ctx.cmd, &ri);
    vk.cmd_bind_pipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                         use_depth ? depth_pipeline_ : overlay_pipeline_);

    const GizmoPush push{ctx.view_proj};
    vk.cmd_push_constants(ctx.cmd, pipe_layout_, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(push), &push);

    const VkViewport vp{0.0f, 0.0f, static_cast<float>(ctx.width), static_cast<float>(ctx.height), 0.0f, 1.0f};
    const VkRect2D sc{{0, 0}, {ctx.width, ctx.height}};
    vk.cmd_set_viewport(ctx.cmd, 0, 1, &vp);
    vk.cmd_set_scissor(ctx.cmd, 0, 1, &sc);

    const VkDeviceSize zero_off = 0;
    vk.cmd_bind_vertex_buffers(ctx.cmd, 0, 1, &fb.vtx_buf.buffer, &zero_off);
    vk.cmd_draw(ctx.cmd, static_cast<uint32_t>(vertices_.size()), 1, 0, 0);

    vk.cmd_end_rendering(ctx.cmd);
    return {};
}

} // namespace stratum::editor
