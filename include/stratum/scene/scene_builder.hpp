#pragma once

#include "stratum/core/error.hpp"
#include "stratum/core/math.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/scene/scene.hpp"

#include <cstdint>
#include <string>
#include <string_view>

namespace stratum::scene {

class SceneBuilder {
public:
    explicit SceneBuilder(std::string_view scene_name = "Untitled");

    SceneBuilder& settings(Float3 gravity, Float3 ambient = {0.08f, 0.10f, 0.14f});
    SceneBuilder& gravity(Float3 g);
    SceneBuilder& ambient(Float3 a);

    SceneBuilder& camera(std::string_view name,
                         Float3 pos,
                         Float3 look_at,
                         float fov_deg = 60.0f,
                         float near_z = 0.1f,
                         float far_z = 500.0f,
                         bool primary = true);

    SceneBuilder& light(std::string_view name,
                        Float3 dir,
                        Float3 color = {1.0f, 1.0f, 1.0f},
                        float intensity = 3.0f,
                        std::string_view type = "directional");

    SceneBuilder& entity(std::string_view name);
    SceneBuilder& parent(std::string_view parent_name);
    SceneBuilder& pos(Float3 p);
    SceneBuilder& pos(float x, float y, float z);
    SceneBuilder& rot(Float3 euler_deg);
    SceneBuilder& rot(float rx_deg, float ry_deg, float rz_deg);
    SceneBuilder& scale(Float3 s);
    SceneBuilder& scale(float sx, float sy, float sz);
    SceneBuilder& scale(float uniform);
    SceneBuilder& visible(bool v);
    SceneBuilder& mesh(std::string_view uri);

    SceneBuilder& pbr(Float3 albedo,
                      float roughness = 0.5f,
                      float metallic = 0.0f,
                      float emissive = 0.0f);
    SceneBuilder& material(const SceneMaterial& mat);

    SceneBuilder& physics(const ScenePhysics& phys);
    SceneBuilder& box_physics(ecs::BodyType body = ecs::BodyType::Dynamic,
                              float mass = 1.0f,
                              Float3 half_extents = {0.5f, 0.5f, 0.5f},
                              float restitution = 0.2f,
                              float friction = 0.6f);
    SceneBuilder& sphere_physics(ecs::BodyType body = ecs::BodyType::Dynamic,
                                 float mass = 1.0f,
                                 float radius = 0.5f,
                                 float restitution = 0.2f,
                                 float friction = 0.6f);
    SceneBuilder& capsule_physics(ecs::BodyType body = ecs::BodyType::Dynamic,
                                  float mass = 1.0f,
                                  float radius = 0.5f,
                                  float half_height = 0.5f,
                                  float restitution = 0.2f,
                                  float friction = 0.6f);
    SceneBuilder& plane_physics(Float3 normal = {0.0f, 1.0f, 0.0f},
                                float offset = 0.0f,
                                float restitution = 0.2f,
                                float friction = 0.6f);
    SceneBuilder& character_controller(const SceneCharacterController& cc);
    SceneBuilder& nav_agent(const SceneNavAgent& agent);
    SceneBuilder& nav_obstacle(const SceneNavObstacle& obstacle);
    SceneBuilder& particle_emitter(const SceneParticleEmitter& emitter);

    [[nodiscard]] Result<SceneDocument> build() const;
    [[nodiscard]] const SceneDocument& document() const noexcept { return doc_; }
    [[nodiscard]] SceneDocument take_document() noexcept { return std::move(doc_); }

private:
    SceneEntity& current_entity();

    SceneDocument doc_;
};

} // namespace stratum::scene
