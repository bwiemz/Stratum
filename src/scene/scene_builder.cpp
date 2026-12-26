#include "stratum/scene/scene_builder.hpp"

#include <cassert>

namespace stratum::scene {

SceneBuilder::SceneBuilder(std::string_view scene_name) {
    doc_.name = std::string(scene_name);
}

SceneBuilder& SceneBuilder::settings(Float3 gravity, Float3 ambient) {
    doc_.settings.gravity = gravity;
    doc_.settings.ambient = ambient;
    return *this;
}

SceneBuilder& SceneBuilder::gravity(Float3 g) {
    doc_.settings.gravity = g;
    return *this;
}

SceneBuilder& SceneBuilder::ambient(Float3 a) {
    doc_.settings.ambient = a;
    return *this;
}

SceneBuilder& SceneBuilder::camera(std::string_view name,
                                   Float3 pos,
                                   Float3 look_at,
                                   float fov_deg,
                                   float near_z,
                                   float far_z,
                                   bool primary) {
    SceneCamera cam;
    cam.name = std::string(name);
    cam.pos = pos;
    cam.look_at = look_at;
    cam.fov = fov_deg;
    cam.near_z = near_z;
    cam.far_z = far_z;
    cam.primary = primary;
    doc_.cameras.push_back(std::move(cam));
    return *this;
}

SceneBuilder& SceneBuilder::light(std::string_view name,
                                  Float3 dir,
                                  Float3 color,
                                  float intensity,
                                  std::string_view type) {
    SceneLight l;
    l.name = std::string(name);
    l.type = std::string(type);
    l.dir = dir;
    l.color = color;
    l.intensity = intensity;
    doc_.lights.push_back(std::move(l));
    return *this;
}

SceneBuilder& SceneBuilder::entity(std::string_view name) {
    SceneEntity e;
    e.name = std::string(name);
    doc_.entities.push_back(std::move(e));
    return *this;
}

SceneEntity& SceneBuilder::current_entity() {
    assert(!doc_.entities.empty() && "SceneBuilder: call entity(name) before setting entity properties");
    return doc_.entities.back();
}

SceneBuilder& SceneBuilder::parent(std::string_view parent_name) {
    current_entity().parent = std::string(parent_name);
    return *this;
}

SceneBuilder& SceneBuilder::pos(Float3 p) {
    current_entity().pos = p;
    return *this;
}

SceneBuilder& SceneBuilder::pos(float x, float y, float z) {
    return pos({x, y, z});
}

SceneBuilder& SceneBuilder::rot(Float3 euler_deg) {
    current_entity().rot = euler_deg;
    return *this;
}

SceneBuilder& SceneBuilder::rot(float rx_deg, float ry_deg, float rz_deg) {
    return rot({rx_deg, ry_deg, rz_deg});
}

SceneBuilder& SceneBuilder::scale(Float3 s) {
    current_entity().scale = s;
    return *this;
}

SceneBuilder& SceneBuilder::scale(float sx, float sy, float sz) {
    return scale({sx, sy, sz});
}

SceneBuilder& SceneBuilder::scale(float uniform) {
    return scale({uniform, uniform, uniform});
}

SceneBuilder& SceneBuilder::visible(bool v) {
    current_entity().visible = v;
    return *this;
}

SceneBuilder& SceneBuilder::mesh(std::string_view uri) {
    current_entity().mesh = std::string(uri);
    return *this;
}

SceneBuilder& SceneBuilder::pbr(Float3 albedo, float roughness, float metallic, float emissive) {
    SceneMaterial mat;
    mat.albedo = {albedo.x, albedo.y, albedo.z, 1.0f};
    mat.roughness = roughness;
    mat.metallic = metallic;
    mat.emissive = emissive;
    current_entity().material = mat;
    return *this;
}

SceneBuilder& SceneBuilder::material(const SceneMaterial& mat) {
    current_entity().material = mat;
    return *this;
}

SceneBuilder& SceneBuilder::physics(const ScenePhysics& phys) {
    current_entity().physics = phys;
    return *this;
}

SceneBuilder& SceneBuilder::box_physics(ecs::BodyType body,
                                        float mass,
                                        Float3 half_extents,
                                        float restitution,
                                        float friction) {
    ScenePhysics phys;
    phys.body = body;
    phys.mass = mass;
    phys.shape = ecs::ShapeType::Box;
    phys.half_extents = half_extents;
    phys.restitution = restitution;
    phys.friction = friction;
    current_entity().physics = phys;
    return *this;
}

SceneBuilder& SceneBuilder::sphere_physics(ecs::BodyType body,
                                           float mass,
                                           float radius,
                                           float restitution,
                                           float friction) {
    ScenePhysics phys;
    phys.body = body;
    phys.mass = mass;
    phys.shape = ecs::ShapeType::Sphere;
    phys.radius = radius;
    phys.restitution = restitution;
    phys.friction = friction;
    current_entity().physics = phys;
    return *this;
}

SceneBuilder& SceneBuilder::capsule_physics(ecs::BodyType body,
                                            float mass,
                                            float radius,
                                            float half_height,
                                            float restitution,
                                            float friction) {
    ScenePhysics phys;
    phys.body = body;
    phys.mass = mass;
    phys.shape = ecs::ShapeType::Capsule;
    phys.radius = radius;
    phys.half_height = half_height;
    phys.restitution = restitution;
    phys.friction = friction;
    current_entity().physics = phys;
    return *this;
}

SceneBuilder& SceneBuilder::plane_physics(Float3 normal,
                                          float offset,
                                          float restitution,
                                          float friction) {
    ScenePhysics phys;
    phys.body = ecs::BodyType::Static;
    phys.mass = 0.0f;
    phys.shape = ecs::ShapeType::Plane;
    phys.plane_normal = normal;
    phys.plane_offset = offset;
    phys.restitution = restitution;
    phys.friction = friction;
    current_entity().physics = phys;
    return *this;
}

SceneBuilder& SceneBuilder::character_controller(const SceneCharacterController& cc) {
    current_entity().character_controller = cc;
    return *this;
}

SceneBuilder& SceneBuilder::nav_agent(const SceneNavAgent& agent) {
    current_entity().nav_agent = agent;
    return *this;
}

SceneBuilder& SceneBuilder::nav_obstacle(const SceneNavObstacle& obstacle) {
    current_entity().nav_obstacle = obstacle;
    return *this;
}

SceneBuilder& SceneBuilder::particle_emitter(const SceneParticleEmitter& emitter) {
    current_entity().particle_emitter = emitter;
    return *this;
}

Result<SceneDocument> SceneBuilder::build() const {
    SceneDocument out = doc_;
    ensure_scene_entity_ids(out);
    if (auto st = validate_scene(out); !st) {
        return std::unexpected(st.error());
    }
    return out;
}

} // namespace stratum::scene
