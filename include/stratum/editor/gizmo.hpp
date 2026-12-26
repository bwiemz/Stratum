#pragma once

#include "stratum/core/error.hpp"
#include "stratum/core/math.hpp"
#include "stratum/ecs/entity.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/editor/editor_viewport.hpp"
#include "stratum/render/renderer.hpp"
#include "stratum/rhi/vk_abi.hpp"
#include "stratum/rhi/vk_device.hpp"

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace stratum::editor {

enum class GizmoMode : uint8_t {
    Translate = 0,
    Rotate = 1,
    Scale = 2
};

enum class GizmoAxis : uint8_t {
    None = 0,
    X = 1,
    Y = 2,
    Z = 3
};

struct GizmoVertex {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    uint32_t color = 0xFFFFFFFFu;
};
static_assert(sizeof(GizmoVertex) == 16);

class TransformGizmo {
public:
    static constexpr uint32_t kMaxFramesInFlight = 2;

    GizmoMode mode = GizmoMode::Translate;
    GizmoAxis hovered_axis = GizmoAxis::None;
    GizmoAxis active_axis = GizmoAxis::None;
    bool dragging = false;
    bool snap_enabled = false;
    float translate_snap = 0.5f;
    float rotate_snap_deg = 15.0f;
    float scale_snap = 0.1f;
    bool depth_test = false;

    TransformGizmo() = default;
    ~TransformGizmo();

    TransformGizmo(const TransformGizmo&) = delete;
    TransformGizmo& operator=(const TransformGizmo&) = delete;

    [[nodiscard]] Status init(rhi::VkContext* ctx,
                              VkFormat color_format = VK_FORMAT_R8G8B8A8_UNORM,
                              VkFormat depth_format = VK_FORMAT_UNDEFINED);
    void shutdown() noexcept;

    [[nodiscard]] float compute_scale(Vec3 gizmo_pos, Vec3 camera_pos) const noexcept;

    [[nodiscard]] GizmoAxis hit_test(const Ray& ray,
                                     Vec3 gizmo_pos,
                                     Quat gizmo_rot,
                                     float gizmo_scale) const noexcept;

    [[nodiscard]] bool compute_selection_gizmo_pose(const ecs::World& world,
                                                    std::span<const ecs::Entity> entities,
                                                    Vec3& out_pos,
                                                    Quat& out_rot) const noexcept;

    [[nodiscard]] bool begin_drag(const Ray& ray,
                                  ecs::World& world,
                                  ecs::Entity entity,
                                  Vec3 camera_pos);

    bool update_drag(const Ray& ray, ecs::World& world, ecs::Entity entity);

    // Multi-entity gizmo drag operating around the selection centroid and applying
    // shared translation/rotation/scale deltas to top-level selected entities.
    [[nodiscard]] bool begin_drag_multi(const Ray& ray,
                                        ecs::World& world,
                                        std::span<const ecs::Entity> entities,
                                        Vec3 camera_pos);

    bool update_drag_multi(const Ray& ray, ecs::World& world);

    void end_drag() noexcept;

    [[nodiscard]] Status render(const render::OverlayRenderContext& ctx,
                                Vec3 gizmo_pos,
                                Quat gizmo_rot,
                                Vec3 camera_pos,
                                uint32_t frame_slot = 0);

    [[nodiscard]] bool is_initialized() const noexcept { return initialized_; }
    [[nodiscard]] size_t last_vertex_count() const noexcept { return vertices_.size(); }

private:
    struct FrameBuffer {
        rhi::GpuBuffer vtx_buf{};
        size_t capacity = 0;
    };

    [[nodiscard]] Status ensure_pipeline(VkFormat color_format, VkFormat depth_format, bool with_depth);
    [[nodiscard]] Status ensure_vtx_buffer(FrameBuffer& fb, size_t count);
    void build_geometry(Vec3 gizmo_pos, Quat gizmo_rot, float scale);

    rhi::VkContext* ctx_ = nullptr;
    VkPipelineLayout pipe_layout_ = VK_NULL_HANDLE;
    VkPipeline overlay_pipeline_ = VK_NULL_HANDLE;
    VkPipeline depth_pipeline_ = VK_NULL_HANDLE;
    VkFormat overlay_color_fmt_ = VK_FORMAT_UNDEFINED;
    VkFormat depth_color_fmt_ = VK_FORMAT_UNDEFINED;
    VkFormat depth_fmt_ = VK_FORMAT_UNDEFINED;

    std::array<FrameBuffer, kMaxFramesInFlight> frame_buffers_{};
    std::vector<GizmoVertex> vertices_;
    uint64_t tracked_cpu_bytes_ = 0;

    struct DragTarget {
        ecs::Entity entity = ecs::Entity::null();
        Float3 start_local_pos{0.0f, 0.0f, 0.0f};
        Quat start_local_rot{Quat::identity()};
        Float3 start_local_scale{1.0f, 1.0f, 1.0f};
        Vec3 start_world_pos{0.0f, 0.0f, 0.0f};
        Mat4 parent_inv_world{Mat4::identity()};
        bool has_parent = false;
    };

    // Active drag state
    Vec3 drag_origin_world_{0.0f, 0.0f, 0.0f};
    Vec3 drag_axis_world_{1.0f, 0.0f, 0.0f};
    Vec3 drag_plane_normal_{0.0f, 1.0f, 0.0f};
    Vec3 drag_start_hit_{0.0f, 0.0f, 0.0f};
    Float3 drag_start_local_pos_{0.0f, 0.0f, 0.0f};
    Quat drag_start_local_rot_{Quat::identity()};
    Float3 drag_start_local_scale_{1.0f, 1.0f, 1.0f};
    Mat4 drag_parent_inv_world_{Mat4::identity()};
    bool drag_has_parent_ = false;
    std::vector<DragTarget> multi_targets_;
    bool initialized_ = false;
};

} // namespace stratum::editor
