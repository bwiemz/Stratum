#include "stratum/animation/gltf_skin.hpp"
#include "stratum/assets/asset_database.hpp"
#include "stratum/assets/asset_meta.hpp"
#include "stratum/assets/asset_registry.hpp"
#include "stratum/assets/gltf_export.hpp"
#include "stratum/assets/gltf_scene.hpp"
#include "stratum/assets/mesh.hpp"
#include "stratum/assets/texture.hpp"
#include "stratum/assets/texture_compress.hpp"
#include "stratum/cli/scene_cli.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/editor/editor_commands.hpp"
#include "stratum/mcp/authoring_api.hpp"
#include "stratum/scene/gltf_import.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/scene/scene_revision.hpp"
#include "stratum/test/test_harness.hpp"
#if !defined(STRATUM_NO_VULKAN)
#include "stratum/editor/editor_app.hpp"
#include "stratum/rhi/vk_rhi_backend.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;

namespace {

struct NvmeTempDir {
    fs::path path;
    explicit NvmeTempDir(const char* prefix) {
        static uint64_t seq = 0;
        const fs::path base = fs::path(STRATUM_TEST_BINARY_DIR) / "_tmp_blender_rt";
        path = base / (std::string(prefix) + "_" +
                       std::to_string(stratum::core::os_pid()) + "_" +
                       std::to_string(++seq));
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path, ec);
    }
    ~NvmeTempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
        // Remove empty parent scratch folder if unused
        fs::remove(path.parent_path(), ec);
    }
};

std::vector<uint8_t> read_bytes(const fs::path& p) {
    std::ifstream ifs(p, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) return {};
    const auto sz = ifs.tellg();
    if (sz <= 0) return {};
    std::vector<uint8_t> out(static_cast<size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    ifs.read(reinterpret_cast<char*>(out.data()), sz);
    return out;
}

void write_text(const fs::path& p, std::string_view text) {
    if (p.has_parent_path()) {
        std::error_code ec;
        fs::create_directories(p.parent_path(), ec);
    }
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
}

stratum::assets::TextureData make_checker_rgba(uint32_t w, uint32_t h, bool srgb,
                                               uint8_t r0, uint8_t g0, uint8_t b0,
                                               uint8_t r1, uint8_t g1, uint8_t b1) {
    stratum::assets::TextureData t{};
    t.width = w;
    t.height = h;
    t.mip_levels = stratum::assets::compute_mip_levels(w, h);
    t.srgb = srgb;
    t.format = stratum::assets::TextureFormat::RGBA8;
    t.rgba8.resize(static_cast<size_t>(w) * h * 4u);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            const bool odd = (((x / 2u) + (y / 2u)) & 1u) != 0u;
            const size_t i = (static_cast<size_t>(y) * w + x) * 4u;
            t.rgba8[i + 0] = odd ? r1 : r0;
            t.rgba8[i + 1] = odd ? g1 : g0;
            t.rgba8[i + 2] = odd ? b1 : b0;
            t.rgba8[i + 3] = 255u;
        }
    }
    return t;
}

const stratum::scene::SceneEntity* find_ent(const stratum::scene::SceneDocument& doc, std::string_view name) {
    for (const auto& e : doc.entities) {
        if (e.name == name) return &e;
    }
    return nullptr;
}

} // namespace

STRATUM_TEST(glb_export_determinism_alignment_pbr_colliders_and_extras) {
    NvmeTempDir tmp("export_det");
    const fs::path scene_dir = tmp.path / "project";
    fs::create_directories(scene_dir / "assets");

    // Create a real BC3-compressed .sttex + PNG normal map to verify decompression & PNG embedding
    auto alb_src = make_checker_rgba(8u, 8u, true, 220, 90, 40, 60, 140, 230);
    stratum::assets::TextureImportSettings bc3_set{};
    bc3_set.srgb = true;
    bc3_set.compression = stratum::assets::TextureCompression::BC3;
    auto alb_bc3 = stratum::assets::compress_texture_mipchain(alb_src, bc3_set);
    STRATUM_EXPECT_TRUE(alb_bc3.has_value());
    STRATUM_EXPECT_TRUE(stratum::assets::save_sttex(scene_dir / "assets" / "albedo_bc3.sttex", *alb_bc3).has_value());

    auto orm_src = make_checker_rgba(8u, 8u, false, 200, 110, 190, 200, 110, 190);
    STRATUM_EXPECT_TRUE(stratum::assets::save_sttex(scene_dir / "assets" / "orm.sttex", orm_src).has_value());

    stratum::scene::SceneDocument doc{};
    doc.schema_version = stratum::scene::kCurrentSceneSchemaVersion;
    doc.name = "ExportDetScene";
    doc.cameras.push_back(stratum::scene::SceneCamera{
        .name = "MainCam",
        .pos = {0.0f, 4.0f, 10.0f},
        .look_at = {0.0f, 1.0f, 0.0f},
        .fov = 55.0f,
        .near_z = 0.1f,
        .far_z = 300.0f,
        .primary = true
    });
    doc.lights.push_back(stratum::scene::SceneLight{
        .name = "Sun",
        .type = "directional",
        .dir = {-0.4f, -1.0f, -0.3f},
        .color = {1.0f, 0.95f, 0.88f},
        .intensity = 3.2f
    });
    doc.lights.push_back(stratum::scene::SceneLight{
        .name = "Torch",
        .type = "point",
        .pos = {2.5f, 2.0f, 1.0f},
        .color = {1.0f, 0.55f, 0.15f},
        .intensity = 18.0f,
        .range = 14.0f
    });

    stratum::scene::SceneEntity crate{};
    crate.id = stratum::scene::EntityId::from_path("ExportDetScene", "HeroCrate");
    crate.name = "HeroCrate";
    crate.pos = {1.0f, 1.5f, -2.0f};
    crate.rot = {0.0f, 30.0f, 0.0f};
    crate.scale = {2.0f, 1.0f, 2.0f};
    crate.mesh = "proc://cube";
    crate.material_graph_uri = "assets/hero.stmat";
    stratum::scene::SceneMaterial crate_mat{};
    crate_mat.albedo = {0.85f, 0.45f, 0.25f, 1.0f};
    crate_mat.roughness = 0.32f;
    crate_mat.metallic = 0.65f;
    crate_mat.emissive = 3.2f;
    crate_mat.albedo_tex = "assets/albedo_bc3.sttex";
    crate_mat.orm_tex = "assets/orm.sttex";
    crate_mat.clearcoat = 0.75f;
    crate_mat.clearcoat_roughness = 0.12f;
    crate_mat.sheen = 0.60f;
    crate_mat.sheen_color = {1.0f, 0.50f, 0.25f};
    crate_mat.emissive_color = {0.25f, 0.50f, 1.0f};
    crate.material = std::move(crate_mat);
    crate.physics = stratum::scene::ScenePhysics{
        .body = stratum::ecs::BodyType::Dynamic,
        .mass = 4.5f,
        .restitution = 0.35f,
        .friction = 0.72f,
        .shape = stratum::ecs::ShapeType::Box,
        .half_extents = {1.0f, 0.5f, 1.0f}
    };
    doc.entities.push_back(crate);

    stratum::scene::SceneEntity orb{};
    orb.id = stratum::scene::EntityId::from_path("ExportDetScene", "HeroCrate/OrbChild");
    orb.name = "OrbChild";
    orb.parent = "HeroCrate";
    orb.pos = {0.0f, 1.2f, 0.0f};
    orb.mesh = "proc://sphere";
    orb.physics = stratum::scene::ScenePhysics{
        .body = stratum::ecs::BodyType::Static,
        .mass = 0.0f,
        .shape = stratum::ecs::ShapeType::Sphere,
        .radius = 0.65f
    };
    doc.entities.push_back(orb);

    stratum::assets::GltfExportOptions exp_opts{};
    exp_opts.base_dir = scene_dir;
    exp_opts.include_colliders = true;
    exp_opts.embed_textures = true;
    exp_opts.include_cameras = true;
    exp_opts.include_lights = true;
    exp_opts.include_stratum_extras = true;

    const fs::path glb_a = tmp.path / "out_a.glb";
    const fs::path glb_b = tmp.path / "out_b.glb";
    auto res_a = stratum::assets::export_scene_to_glb(doc, glb_a, exp_opts);
    auto res_b = stratum::assets::export_scene_to_glb(doc, glb_b, exp_opts);
    STRATUM_EXPECT_TRUE(res_a.has_value());
    STRATUM_EXPECT_TRUE(res_b.has_value());
    if (!res_a || !res_b) return;

    // 1. Deterministic repeat export MUST produce byte-for-byte identical GLB 2.0 files!
    const auto bytes_a = read_bytes(glb_a);
    const auto bytes_b = read_bytes(glb_b);
    STRATUM_EXPECT_EQ(bytes_a.size(), bytes_b.size());
    STRATUM_EXPECT_TRUE(bytes_a == bytes_b);
    STRATUM_EXPECT_EQ(res_a->glb_hash, res_b->glb_hash);
    STRATUM_EXPECT_EQ(bytes_a.size() % 4u, 0u);
    STRATUM_EXPECT_EQ(res_a->collider_count, 2u);
    STRATUM_EXPECT_EQ(res_a->texture_count, 2u); // albedo PNG + ORM PNG
    STRATUM_EXPECT_EQ(res_a->camera_count, 1u);
    STRATUM_EXPECT_EQ(res_a->light_count, 2u);

    // 2. Unpack & verify GLB 2.0 4-byte chunk alignment + parsed extras/PBR/colliders
    auto chunks = stratum::assets::unpack_glb(bytes_a);
    STRATUM_EXPECT_TRUE(chunks.has_value());
    if (chunks) {
        STRATUM_EXPECT_EQ(chunks->json.size() % 4u, 0u);
        STRATUM_EXPECT_EQ(chunks->bin.size() % 4u, 0u);
    }

    auto parsed = stratum::assets::load_gltf_scene(glb_a);
    STRATUM_EXPECT_TRUE(parsed.has_value());
    if (!parsed) return;
    STRATUM_EXPECT_EQ(parsed->stratum_extras.scene_revision, res_a->scene_revision);
    STRATUM_EXPECT_EQ(parsed->stratum_extras.export_scope, std::string("full"));
    STRATUM_EXPECT_EQ(parsed->cameras.size(), 1u);
    STRATUM_EXPECT_EQ(parsed->lights.size(), 2u);
    STRATUM_EXPECT_EQ(parsed->images.size(), 2u);

    bool found_crate = false;
    bool found_ubx = false;
    bool found_usp = false;
    for (const auto& n : parsed->nodes) {
        if (n.name == "HeroCrate") {
            found_crate = true;
            STRATUM_EXPECT_EQ(n.stratum_extras.entity_id, crate.id.to_string());
            STRATUM_EXPECT_EQ(n.stratum_extras.material_graph_uri, std::string("assets/hero.stmat"));
        } else if (n.name == "UBX_HeroCrate") {
            found_ubx = true;
            STRATUM_EXPECT_EQ(n.stratum_extras.physics_body, std::string("dynamic"));
            STRATUM_EXPECT_NEAR(n.stratum_extras.physics_mass, 4.5f, 1e-4f);
        } else if (n.name == "USP_OrbChild") {
            found_usp = true;
        }
    }
    STRATUM_EXPECT_TRUE(found_crate);
    STRATUM_EXPECT_TRUE(found_ubx);
    STRATUM_EXPECT_TRUE(found_usp);

    // Verify PBR extensions (clearcoat, sheen, full RGB emissive * strength)
    STRATUM_EXPECT_FALSE(parsed->materials.empty());
    const auto& gm = parsed->materials[0];
    STRATUM_EXPECT_TRUE(gm.has_clearcoat);
    STRATUM_EXPECT_NEAR(gm.clearcoat_factor, 0.75f, 1e-4f);
    STRATUM_EXPECT_NEAR(gm.clearcoat_roughness_factor, 0.12f, 1e-4f);
    STRATUM_EXPECT_TRUE(gm.has_sheen);
    STRATUM_EXPECT_NEAR(gm.sheen_color_factor.x, 0.60f, 1e-4f);
    STRATUM_EXPECT_NEAR(gm.sheen_color_factor.y, 0.30f, 1e-4f);
    STRATUM_EXPECT_NEAR(gm.sheen_color_factor.z, 0.15f, 1e-4f);
    STRATUM_EXPECT_NEAR(gm.emissive_factor.x, 0.80f, 1e-3f);
    STRATUM_EXPECT_NEAR(gm.emissive_factor.y, 1.60f, 1e-3f);
    STRATUM_EXPECT_NEAR(gm.emissive_factor.z, 3.20f, 1e-3f);

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(full_blender_roundtrip_3way_merge_colliders_overrides_and_stmeta) {
    NvmeTempDir tmp("full_rt_3way");
    const fs::path proj_dir = tmp.path / "proj";
    fs::create_directories(proj_dir / "scripts");
    fs::create_directories(proj_dir / "materials");
    fs::create_directories(proj_dir / "animations");
    fs::create_directories(proj_dir / "ai");

    // 1. Build a rich Stratum-authored .stscene with EVERY override type
    stratum::scene::SceneDocument orig{};
    orig.schema_version = stratum::scene::kCurrentSceneSchemaVersion;
    orig.name = "CitadelPropRoom";
    orig.settings.sky_hdr = "proc://sky_citadel";
    orig.settings.fog_density = 0.025f;
    orig.cameras.push_back(stratum::scene::SceneCamera{
        .name = "MainCam", .pos = {0, 4, 10}, .look_at = {0, 1, 0}, .fov = 52.0f, .primary = true
    });
    {
        stratum::scene::SceneLight area_lt{};
        area_lt.name = "SkylightArea";
        area_lt.type = "area";
        area_lt.pos = {0.0f, 5.0f, 0.0f};
        area_lt.intensity = 15.0f;
        area_lt.size = {4.0f, 2.0f};
        orig.lights.push_back(std::move(area_lt));
    }

    stratum::scene::SceneEntity guardian{};
    guardian.id = stratum::scene::EntityId::from_path("CitadelPropRoom", "GuardianStatue");
    guardian.name = "GuardianStatue";
    guardian.pos = {0.0f, 1.0f, 0.0f};
    guardian.scale = {2.0f, 3.0f, 2.0f};
    guardian.mesh = "proc://cube";
    guardian.material_graph_uri = "materials/arcane_marble.stmat";
    {
        stratum::scene::SceneMaterial gm{};
        gm.albedo = {0.6f, 0.6f, 0.65f, 1.0f};
        gm.roughness = 0.55f;
        gm.metallic = 0.1f;
        guardian.material = std::move(gm);
    }
    guardian.physics = stratum::scene::ScenePhysics{
        .body = stratum::ecs::BodyType::Dynamic,
        .mass = 12.0f,
        .restitution = 0.15f,
        .friction = 0.85f,
        .shape = stratum::ecs::ShapeType::Box,
        .half_extents = {1.0f, 1.5f, 1.0f},
        .collision_layer = 2u,
        .collision_mask = 7u,
        .is_trigger = false,
        .enable_ccd = true
    };
    guardian.script = stratum::scene::SceneScript{.uri = "scripts/guardian.stscript", .kind = "vm", .enabled = true};
    guardian.audio = stratum::scene::SceneAudio{.uri = "audio://sine/440", .volume = 0.7f, .looping = true};
    guardian.skeleton = stratum::scene::SceneSkeleton{
        .uri = "assets/rigs/guardian.glb",
        .clip = 1u,
        .speed = 1.25f,
        .anim_graph_uri = "animations/guardian.stanim"
    };
    guardian.ai_agent = stratum::scene::SceneAiAgent{
        .behavior_tree_uri = "ai/patrol.stbt", .sight_range = 24.0f, .team_id = 3u
    };
    {
        stratum::scene::SceneParticleEmitter pe{};
        pe.seed = 4242u;
        pe.max_particles = 128u;
        pe.spawn_rate = 30.0f;
        guardian.particle_emitter = std::move(pe);
    }
    stratum::scene::JsonValue custom_bag = stratum::scene::JsonValue::make_object();
    custom_bag.set("relic_power", 9001.0);
    custom_bag.set("faction", "Aether");
    guardian.set_custom_component("RelicMetadata", std::move(custom_bag));
    orig.entities.push_back(guardian);

    stratum::scene::SceneEntity pillar{};
    pillar.id = stratum::scene::EntityId::from_path("CitadelPropRoom", "PillarCap");
    pillar.name = "PillarCap";
    pillar.pos = {4.0f, 1.0f, 0.0f};
    pillar.mesh = "proc://cylinder";
    orig.entities.push_back(pillar);

    stratum::scene::SceneEntity convex_prop{};
    convex_prop.id = stratum::scene::EntityId::from_path("CitadelPropRoom", "ConvexRock");
    convex_prop.name = "ConvexRock";
    convex_prop.pos = {-4.0f, 0.5f, 0.0f};
    convex_prop.mesh = "proc://cube";
    orig.entities.push_back(convex_prop);

    // Pure Stratum-only gameplay VFX entity (no mesh)
    stratum::scene::SceneEntity vfx_only{};
    vfx_only.id = stratum::scene::EntityId::from_path("CitadelPropRoom", "AmbientSporesVfx");
    vfx_only.name = "AmbientSporesVfx";
    vfx_only.pos = {0.0f, 3.0f, 0.0f};
    {
        stratum::scene::SceneParticleEmitter vpe{};
        vpe.seed = 777u;
        vpe.max_particles = 64u;
        vfx_only.particle_emitter = std::move(vpe);
    }
    orig.entities.push_back(vfx_only);

    const fs::path scene_path = proj_dir / "CitadelPropRoom.stscene";
    STRATUM_EXPECT_TRUE(stratum::scene::save_stscene(scene_path, orig).has_value());

    // 2. Export .stscene -> .glb
    const fs::path glb_v1 = tmp.path / "blender_edit.glb";
    stratum::assets::GltfExportOptions eopts{};
    eopts.base_dir = proj_dir;
    eopts.include_colliders = true;
    auto exp1 = stratum::assets::export_scene_to_glb(scene_path, glb_v1, eopts);
    STRATUM_EXPECT_TRUE(exp1.has_value());
    if (!exp1) return;

    // 3. Mutate the exported GLB in memory (simulating Blender edits):
    //    - Update GuardianStatue geometry/scale, clearcoat, sheen, full RGB emissive
    //    - Replace UBX_GuardianStatue with updated box extents (clearing Stratum physics_meta so 3-way merge preserves mass/CCD!)
    //    - Add UCP_PillarCap (capsule collider child)
    //    - Add USP_NewOrb (sphere collider) on a newly added child entity "NewOrb" under GuardianStatue
    //    - Add top-level sibling UCX_ConvexRock_01 convex collider proxy
    auto parsed_res = stratum::assets::load_gltf_scene(glb_v1);
    STRATUM_EXPECT_TRUE(parsed_res.has_value());
    if (!parsed_res) return;
    stratum::assets::GltfSceneDocument edited = std::move(*parsed_res);

    // Mutate GuardianStatue material: clearcoat + sheen + full RGB emissive (0.5, 2.0, 1.0)
    int32_t guardian_node_idx = -1;
    int32_t pillar_node_idx = -1;
    for (size_t ni = 0; ni < edited.nodes.size(); ++ni) {
        if (edited.nodes[ni].name == "GuardianStatue") {
            guardian_node_idx = static_cast<int32_t>(ni);
            edited.nodes[ni].translation = {0.5f, 1.25f, 0.0f};
            const int32_t mi = edited.nodes[ni].mesh_index;
            STRATUM_EXPECT_TRUE(mi >= 0);
            const int32_t mati = edited.meshes[static_cast<size_t>(mi)].primitives[0].material_index;
            STRATUM_EXPECT_TRUE(mati >= 0);
            auto& gm = edited.materials[static_cast<size_t>(mati)];
            gm.clearcoat_factor = 0.88f;
            gm.clearcoat_roughness_factor = 0.09f;
            gm.has_clearcoat = true;
            gm.has_sheen = true;
            gm.sheen_color_factor = {0.90f, 0.45f, 0.18f};
            gm.sheen_roughness_factor = 0.4f;
            gm.emissive_factor = {0.50f, 2.00f, 1.00f};
        } else if (edited.nodes[ni].name == "UBX_GuardianStatue") {
            // Artist resized collider in Blender and wiped Stratum physics extras -> shape updates, Stratum mass/CCD preserved!
            edited.nodes[ni].scale = {1.5f, 1.0f, 1.5f}; // world half_ext = 0.5 * (2*1.5, 3*1.0, 2*1.5) = (1.5, 1.5, 1.5)
            edited.nodes[ni].stratum_extras = {};
        } else if (edited.nodes[ni].name == "PillarCap") {
            pillar_node_idx = static_cast<int32_t>(ni);
        }
    }
    STRATUM_EXPECT_TRUE(guardian_node_idx >= 0);
    STRATUM_EXPECT_TRUE(pillar_node_idx >= 0);

    // Add UCP_PillarCap capsule collider child
    {
        stratum::assets::GltfMesh cap_m{};
        cap_m.name = "CapColMesh";
        stratum::assets::GltfPrimitive cap_p{};
        cap_p.mesh = stratum::assets::make_capsule_mesh(0.45f, 0.85f, 12u, 4u);
        cap_m.primitives.push_back(std::move(cap_p));
        const int32_t cap_mi = static_cast<int32_t>(edited.meshes.size());
        edited.meshes.push_back(std::move(cap_m));

        stratum::assets::GltfNode cap_node{};
        cap_node.name = "UCP_PillarCap";
        cap_node.mesh_index = cap_mi;
        cap_node.parent_index = pillar_node_idx;
        const int32_t cap_ni = static_cast<int32_t>(edited.nodes.size());
        edited.nodes.push_back(std::move(cap_node));
        edited.nodes[static_cast<size_t>(pillar_node_idx)].children.push_back(cap_ni);
    }

    // Add newly sculpted child entity "NewOrb" under GuardianStatue with USP_NewOrb sphere collider
    {
        stratum::assets::GltfMesh orb_m{};
        orb_m.name = "NewOrbMesh";
        stratum::assets::GltfPrimitive orb_p{};
        orb_p.mesh = stratum::assets::make_sphere_mesh(10u, 16u);
        orb_m.primitives.push_back(std::move(orb_p));
        const int32_t orb_mi = static_cast<int32_t>(edited.meshes.size());
        edited.meshes.push_back(std::move(orb_m));

        stratum::assets::GltfNode new_orb{};
        new_orb.name = "NewOrb";
        new_orb.mesh_index = orb_mi;
        new_orb.parent_index = guardian_node_idx;
        new_orb.translation = {0.0f, 1.5f, 0.0f};
        const int32_t new_orb_ni = static_cast<int32_t>(edited.nodes.size());
        edited.nodes.push_back(std::move(new_orb));
        edited.nodes[static_cast<size_t>(guardian_node_idx)].children.push_back(new_orb_ni);

        stratum::assets::GltfNode usp{};
        usp.name = "USP_NewOrb";
        usp.mesh_index = orb_mi; // sphere radius 0.5 -> scaled by (1/2, 1/3, 1/2) * 2 -> world radius 0.5
        usp.scale = {0.5f, 1.0f / 3.0f, 0.5f}; // parent GuardianStatue scale=(2,3,2), so world_scale=(1,1,1) -> r=0.5
        usp.parent_index = new_orb_ni;
        const int32_t usp_ni = static_cast<int32_t>(edited.nodes.size());
        edited.nodes.push_back(std::move(usp));
        edited.nodes[static_cast<size_t>(new_orb_ni)].children.push_back(usp_ni);
    }

    // Add top-level sibling convex hull collider UCX_ConvexRock_01
    {
        stratum::assets::GltfMesh hull_m{};
        hull_m.name = "HullMesh";
        stratum::assets::GltfPrimitive hull_p{};
        hull_p.mesh = stratum::assets::make_cube_mesh();
        hull_m.primitives.push_back(std::move(hull_p));
        const int32_t hull_mi = static_cast<int32_t>(edited.meshes.size());
        edited.meshes.push_back(std::move(hull_m));

        stratum::assets::GltfNode ucx{};
        ucx.name = "UCX_ConvexRock_01";
        ucx.mesh_index = hull_mi;
        ucx.scale = {1.8f, 1.2f, 1.4f}; // half_extents = (0.9, 0.6, 0.7)
        const int32_t ucx_ni = static_cast<int32_t>(edited.nodes.size());
        edited.nodes.push_back(std::move(ucx));
        edited.root_nodes.push_back(ucx_ni);
    }

    const fs::path glb_v2 = tmp.path / "blender_edit_v2.glb";
    auto save_v2 = stratum::assets::save_gltf_to_glb(edited, glb_v2);
    STRATUM_EXPECT_TRUE(save_v2.has_value());

    // 4. Dry-run preview_reimport_diff() MUST NOT modify scene_path on disk!
    const auto scene_bytes_before = read_bytes(scene_path);
    stratum::scene::GltfImportOptions iopts{};
    iopts.out_dir = proj_dir;
    iopts.target = stratum::scene::GltfImportTarget::Scene;
    iopts.asset_name = "CitadelPropRoom";
    iopts.preserve_authored_overrides = true;
    iopts.extract_colliders = true;

    auto diff_preview = stratum::scene::preview_reimport_diff(glb_v2, iopts);
    STRATUM_EXPECT_TRUE(diff_preview.has_value());
    if (!diff_preview) return;
    STRATUM_EXPECT_TRUE(read_bytes(scene_path) == scene_bytes_before); // pure dry-run!
    STRATUM_EXPECT_TRUE(diff_preview->is_reimport);
    STRATUM_EXPECT_TRUE(diff_preview->has_changes());
    STRATUM_EXPECT_EQ(diff_preview->added_entities.size(), 1u);
    STRATUM_EXPECT_EQ(diff_preview->added_entities[0], std::string("NewOrb"));
    STRATUM_EXPECT_TRUE(diff_preview->collider_changes >= 3u);
    STRATUM_EXPECT_TRUE(diff_preview->material_changes >= 1u);
    STRATUM_EXPECT_TRUE(diff_preview->preserved_override_count >= 8u);

    // 5. Execute 3-way override-preserving import_gltf_scene()
    auto imp = stratum::scene::import_gltf_scene(glb_v2, iopts);
    STRATUM_EXPECT_TRUE(imp.has_value());
    if (!imp) return;
    STRATUM_EXPECT_TRUE(imp->was_reimport);
    STRATUM_EXPECT_EQ(imp->collider_count, 4u); // UBX + UCP + USP + UCX!

    auto merged_doc_res = stratum::scene::load_stscene(scene_path);
    STRATUM_EXPECT_TRUE(merged_doc_res.has_value());
    if (!merged_doc_res) return;
    const auto& mdoc = *merged_doc_res;
    STRATUM_EXPECT_TRUE(stratum::scene::validate_scene(mdoc).has_value());

    // Collider proxy nodes MUST NOT appear as rendered mesh entities!
    STRATUM_EXPECT_TRUE(find_ent(mdoc, "UBX_GuardianStatue") == nullptr);
    STRATUM_EXPECT_TRUE(find_ent(mdoc, "UCP_PillarCap") == nullptr);
    STRATUM_EXPECT_TRUE(find_ent(mdoc, "USP_NewOrb") == nullptr);
    STRATUM_EXPECT_TRUE(find_ent(mdoc, "UCX_ConvexRock_01") == nullptr);

    // Verify ZERO loss of Stratum-authored components, EntityId, settings, and area light!
    STRATUM_EXPECT_EQ(mdoc.settings.sky_hdr, std::string("proc://sky_citadel"));
    STRATUM_EXPECT_NEAR(mdoc.settings.fog_density, 0.025f, 1e-5f);
    STRATUM_EXPECT_EQ(mdoc.lights.size(), 1u);
    STRATUM_EXPECT_EQ(mdoc.lights[0].type, std::string("area"));
    STRATUM_EXPECT_NEAR(mdoc.lights[0].size.x, 4.0f, 1e-4f);

    const auto* mg = find_ent(mdoc, "GuardianStatue");
    STRATUM_EXPECT_TRUE(mg != nullptr);
    if (!mg) return;
    STRATUM_EXPECT_EQ(mg->id, guardian.id); // Exact EntityId survived!
    STRATUM_EXPECT_NEAR(mg->pos.x, 0.5f, 1e-4f); // Blender transform propagated!
    STRATUM_EXPECT_EQ(mg->material_graph_uri, std::string("materials/arcane_marble.stmat"));
    STRATUM_EXPECT_TRUE(mg->script.has_value() && mg->script->uri == "scripts/guardian.stscript");
    STRATUM_EXPECT_TRUE(mg->audio.has_value() && mg->audio->uri == "audio://sine/440");
    STRATUM_EXPECT_TRUE(mg->skeleton.has_value() && mg->skeleton->anim_graph_uri == "animations/guardian.stanim");
    STRATUM_EXPECT_TRUE(mg->ai_agent.has_value() && mg->ai_agent->behavior_tree_uri == "ai/patrol.stbt");
    STRATUM_EXPECT_TRUE(mg->particle_emitter.has_value() && mg->particle_emitter->seed == 4242u);
    const auto* rc = mg->find_custom_component("RelicMetadata");
    STRATUM_EXPECT_TRUE(rc != nullptr && rc->find("relic_power")->number_val == 9001.0);

    // Verify 3-way physics merge: new UBX half_extents (1.5, 1.5, 1.5) + preserved Dynamic/mass=12/CCD/layers!
    STRATUM_EXPECT_TRUE(mg->physics.has_value());
    STRATUM_EXPECT_EQ(mg->physics->shape, stratum::ecs::ShapeType::Box);
    STRATUM_EXPECT_NEAR(mg->physics->half_extents.x, 1.5f, 1e-3f);
    STRATUM_EXPECT_NEAR(mg->physics->half_extents.y, 1.5f, 1e-3f);
    STRATUM_EXPECT_NEAR(mg->physics->half_extents.z, 1.5f, 1e-3f);
    STRATUM_EXPECT_EQ(mg->physics->body, stratum::ecs::BodyType::Dynamic);
    STRATUM_EXPECT_NEAR(mg->physics->mass, 12.0f, 1e-4f);
    STRATUM_EXPECT_TRUE(mg->physics->enable_ccd);
    STRATUM_EXPECT_EQ(mg->physics->collision_layer, 2u);

    // Verify updated PBR clearcoat, sheen, and full RGB emissive!
    STRATUM_EXPECT_TRUE(mg->material.has_value());
    STRATUM_EXPECT_NEAR(mg->material->clearcoat, 0.88f, 1e-4f);
    STRATUM_EXPECT_NEAR(mg->material->clearcoat_roughness, 0.09f, 1e-4f);
    STRATUM_EXPECT_NEAR(mg->material->sheen, 0.90f, 1e-4f);
    STRATUM_EXPECT_NEAR(mg->material->sheen_color.x, 1.0f, 1e-4f);
    STRATUM_EXPECT_NEAR(mg->material->sheen_color.y, 0.50f, 1e-4f);
    STRATUM_EXPECT_NEAR(mg->material->sheen_color.z, 0.20f, 1e-4f);
    STRATUM_EXPECT_NEAR(mg->material->emissive, 2.0f, 1e-4f);
    STRATUM_EXPECT_NEAR(mg->material->emissive_color.x, 0.25f, 1e-4f);
    STRATUM_EXPECT_NEAR(mg->material->emissive_color.y, 1.00f, 1e-4f);
    STRATUM_EXPECT_NEAR(mg->material->emissive_color.z, 0.50f, 1e-4f);

    // Verify UCP_PillarCap capsule collider, USP_NewOrb sphere collider, UCX_ConvexRock_01 convex box collider
    const auto* mp = find_ent(mdoc, "PillarCap");
    STRATUM_EXPECT_TRUE(mp != nullptr && mp->physics.has_value());
    if (mp && mp->physics) {
        STRATUM_EXPECT_EQ(mp->physics->shape, stratum::ecs::ShapeType::Capsule);
        STRATUM_EXPECT_NEAR(mp->physics->radius, 0.45f, 2e-2f);
        STRATUM_EXPECT_NEAR(mp->physics->half_height, 0.85f, 3e-2f);
    }

    const auto* mo = find_ent(mdoc, "NewOrb");
    STRATUM_EXPECT_TRUE(mo != nullptr && mo->parent == "GuardianStatue" && mo->physics.has_value());
    if (mo && mo->physics) {
        STRATUM_EXPECT_EQ(mo->physics->shape, stratum::ecs::ShapeType::Sphere);
        STRATUM_EXPECT_NEAR(mo->physics->radius, 0.50f, 2e-2f);
    }

    const auto* mc = find_ent(mdoc, "ConvexRock");
    STRATUM_EXPECT_TRUE(mc != nullptr && mc->physics.has_value());
    if (mc && mc->physics) {
        STRATUM_EXPECT_EQ(mc->physics->shape, stratum::ecs::ShapeType::Box);
        STRATUM_EXPECT_NEAR(mc->physics->half_extents.x, 0.90f, 1e-3f);
        STRATUM_EXPECT_NEAR(mc->physics->half_extents.y, 0.60f, 1e-3f);
        STRATUM_EXPECT_NEAR(mc->physics->half_extents.z, 0.70f, 1e-3f);
    }

    // Pure Stratum-only entity survived intact!
    const auto* mvfx = find_ent(mdoc, "AmbientSporesVfx");
    STRATUM_EXPECT_TRUE(mvfx != nullptr && mvfx->id == vfx_only.id && mvfx->particle_emitter.has_value());

    // Verify .stmeta persisted source GLB path & source content hash!
    auto meta_res = stratum::assets::load_asset_meta(stratum::assets::meta_path_for(scene_path));
    STRATUM_EXPECT_TRUE(meta_res.has_value());
    if (meta_res) {
        STRATUM_EXPECT_FALSE(meta_res->import_source_path.empty());
        STRATUM_EXPECT_EQ(meta_res->import_source_hash, imp->source_hash);
        STRATUM_EXPECT_NE(meta_res->import_source_hash, 0ULL);
    }

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(selection_export_non_skinned_morphs_and_malformed_glb_rejection) {
    NvmeTempDir tmp("sel_morph_fuzz");

    // 1. Selection subtree export -> mutate -> reimport keeps unselected entities & parent hierarchy!
    {
        const fs::path pdir = tmp.path / "sel";
        stratum::scene::SceneDocument doc{};
        doc.schema_version = stratum::scene::kCurrentSceneSchemaVersion;
        doc.name = "SelScene";

        stratum::scene::SceneEntity root{};
        root.id = stratum::scene::EntityId::from_path("SelScene", "RoomRoot");
        root.name = "RoomRoot";
        root.mesh = "proc://plane";
        doc.entities.push_back(root);

        stratum::scene::SceneEntity table{};
        table.id = stratum::scene::EntityId::from_path("SelScene", "RoomRoot/Table");
        table.name = "Table";
        table.parent = "RoomRoot";
        table.pos = {1.0f, 0.0f, 0.0f};
        table.mesh = "proc://cube";
        stratum::scene::SceneMaterial tmat{};
        tmat.roughness = 0.8f;
        table.material = std::move(tmat);
        doc.entities.push_back(table);

        stratum::scene::SceneEntity mug{};
        mug.id = stratum::scene::EntityId::from_path("SelScene", "RoomRoot/Table/Mug");
        mug.name = "Mug";
        mug.parent = "Table";
        mug.pos = {0.0f, 0.8f, 0.0f};
        mug.mesh = "proc://cylinder";
        doc.entities.push_back(mug);

        stratum::scene::SceneEntity lamp{};
        lamp.id = stratum::scene::EntityId::from_path("SelScene", "Lamp");
        lamp.name = "Lamp";
        lamp.pos = {-3.0f, 1.0f, 0.0f};
        lamp.mesh = "proc://sphere";
        doc.entities.push_back(lamp);

        const fs::path spath = pdir / "SelScene.stscene";
        STRATUM_EXPECT_TRUE(stratum::scene::save_stscene(spath, doc).has_value());

        const fs::path sub_glb = tmp.path / "table_only.glb";
        stratum::assets::GltfExportOptions eopts{};
        eopts.base_dir = pdir;
        eopts.entity_filter = {"Table"};
        auto eres = stratum::assets::export_scene_to_glb(spath, sub_glb, eopts);
        STRATUM_EXPECT_TRUE(eres.has_value());
        STRATUM_EXPECT_TRUE(eres->is_selection_export);
        STRATUM_EXPECT_EQ(eres->node_count, 2u); // Table + Mug only

        // Edit Table roughness in selection GLB and reimport with preserve_authored_overrides=true
        auto parsed = stratum::assets::load_gltf_scene(sub_glb);
        STRATUM_EXPECT_TRUE(parsed.has_value());
        parsed->materials[0].roughness_factor = 0.22f;
        STRATUM_EXPECT_TRUE(stratum::assets::save_gltf_to_glb(*parsed, sub_glb).has_value());

        stratum::scene::GltfImportOptions iopts{};
        iopts.out_dir = pdir;
        iopts.target = stratum::scene::GltfImportTarget::Scene;
        iopts.asset_name = "SelScene";
        iopts.preserve_authored_overrides = true;
        auto imp = stratum::scene::import_gltf_scene(sub_glb, iopts);
        STRATUM_EXPECT_TRUE(imp.has_value());
        STRATUM_EXPECT_TRUE(imp->diff.removed_entities.empty()); // selection export never deletes unselected!
        STRATUM_EXPECT_EQ(imp->diff.preserved_stratum_only_entities.size(), 2u); // RoomRoot + Lamp

        auto after = stratum::scene::load_stscene(spath);
        STRATUM_EXPECT_TRUE(after.has_value());
        STRATUM_EXPECT_EQ(after->entities.size(), 4u);
        const auto* t_after = find_ent(*after, "Table");
        STRATUM_EXPECT_TRUE(t_after != nullptr);
        STRATUM_EXPECT_EQ(t_after->parent, std::string("RoomRoot")); // parent link outside selection preserved!
        STRATUM_EXPECT_NEAR(t_after->material->roughness, 0.22f, 1e-4f);
    }

    // 2. Non-skinned mesh with morph targets -> parses, cooks morphed .stmesh, copies rig, loads via load_gltf_skinned!
    {
        stratum::assets::GltfSceneDocument mdoc{};
        mdoc.name = "MorphProp";
        stratum::assets::GltfMesh gm{};
        gm.name = "FaceQuad";
        gm.morph_weights = {0.5f, 0.25f};
        gm.morph_target_names = {"RaiseTop", "ShiftRight"};

        stratum::assets::GltfPrimitive prim{};
        prim.mesh = stratum::assets::make_plane_mesh(1.0f, 1u);
        const size_t nv = prim.mesh.vertices.size();

        stratum::assets::GltfMorphTarget t0{};
        t0.name = "RaiseTop";
        t0.position_deltas.assign(nv, {0.0f, 2.0f, 0.0f});
        t0.normal_deltas.assign(nv, {0.0f, 0.0f, 0.0f});

        stratum::assets::GltfMorphTarget t1{};
        t1.name = "ShiftRight";
        t1.position_deltas.assign(nv, {4.0f, 0.0f, 0.0f});
        t1.normal_deltas.assign(nv, {0.0f, 0.0f, 0.0f});

        prim.morph_targets.push_back(std::move(t0));
        prim.morph_targets.push_back(std::move(t1));
        prim.morph_target_count = 2u;
        gm.primitives.push_back(std::move(prim));
        mdoc.meshes.push_back(std::move(gm));

        stratum::assets::GltfNode n{};
        n.name = "MorphQuad";
        n.mesh_index = 0;
        mdoc.nodes.push_back(std::move(n));
        mdoc.root_nodes.push_back(0);

        const fs::path morph_glb = tmp.path / "morph_only.glb";
        STRATUM_EXPECT_TRUE(stratum::assets::save_gltf_to_glb(mdoc, morph_glb).has_value());

        const fs::path morph_out = tmp.path / "morph_imported";
        stratum::scene::GltfImportOptions mopts{};
        mopts.out_dir = morph_out;
        mopts.target = stratum::scene::GltfImportTarget::Scene;
        auto mimp = stratum::scene::import_gltf_scene(morph_glb, mopts);
        STRATUM_EXPECT_TRUE(mimp.has_value());
        if (mimp) {
            STRATUM_EXPECT_EQ(mimp->skin_count, 0u);
            STRATUM_EXPECT_EQ(mimp->morph_target_count, 2u);
            STRATUM_EXPECT_FALSE(mimp->skeleton_files.empty());

            auto sdoc = stratum::scene::load_stscene(mimp->output_path);
            STRATUM_EXPECT_TRUE(sdoc.has_value());
            const auto* me = find_ent(*sdoc, "MorphQuad");
            STRATUM_EXPECT_TRUE(me != nullptr && me->skeleton.has_value());
            if (me && me->skeleton) {
                // Verify cooked static .stmesh baked default morph weights: +0.5*2.0 = +1.0 Y, +0.25*4.0 = +1.0 X
                auto cooked_m = stratum::assets::load_stmesh(morph_out / me->mesh);
                STRATUM_EXPECT_TRUE(cooked_m.has_value());
                if (cooked_m) {
                    STRATUM_EXPECT_NEAR(cooked_m->aabb_min.y, 1.0f, 1e-3f);
                    STRATUM_EXPECT_NEAR(cooked_m->aabb_max.y, 1.0f, 1e-3f);
                }

                // Verify runtime animation loader accepts morph-only non-skinned GLB cleanly!
                auto sk_res = stratum::animation::load_gltf_skinned(morph_out / me->skeleton->uri);
                STRATUM_EXPECT_TRUE(sk_res.has_value());
                if (sk_res) {
                    STRATUM_EXPECT_EQ(sk_res->skeleton.joints.size(), 1u);
                    STRATUM_EXPECT_EQ(sk_res->morph_targets.target_count, 2u);
                    STRATUM_EXPECT_EQ(sk_res->morph_targets.target_names[0], std::string("RaiseTop"));
                    STRATUM_EXPECT_NEAR(sk_res->morph_targets.default_weights[0], 0.5f, 1e-4f);
                    STRATUM_EXPECT_NEAR(sk_res->morph_targets.default_weights[1], 0.25f, 1e-4f);
                }
            }
        }
    }

    // 3. Malformed GLB bounds rejection
    {
        // Truncated buffer
        STRATUM_EXPECT_FALSE(stratum::assets::unpack_glb(std::vector<uint8_t>{0x67, 0x6C, 0x54, 0x46}).has_value());

        // Invalid magic
        std::vector<uint8_t> bad_magic(28u, 0u);
        STRATUM_EXPECT_FALSE(stratum::assets::unpack_glb(bad_magic).has_value());

        // Declared total_len > buffer size
        std::vector<uint8_t> bad_len(28u, 0u);
        uint32_t magic = stratum::assets::kGlbMagic;
        uint32_t ver = 2u;
        uint32_t oversized = 0x00FFFFFFu;
        std::memcpy(bad_len.data() + 0, &magic, 4);
        std::memcpy(bad_len.data() + 4, &ver, 4);
        std::memcpy(bad_len.data() + 8, &oversized, 4);
        STRATUM_EXPECT_FALSE(stratum::assets::unpack_glb(bad_len).has_value());

        // Out-of-bounds bufferView in JSON
        const std::string bad_json =
            R"({"asset":{"version":"2.0"},"buffers":[{"byteLength":4}],"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":4096}]})";
        const std::vector<uint8_t> tiny_bin(4u, 0u);
        STRATUM_EXPECT_FALSE(stratum::assets::parse_gltf_scene(bad_json, {}, tiny_bin).has_value());

        // Oversized morph target count (> 256)
        std::string many_targets = R"({"asset":{"version":"2.0"},"buffers":[{"byteLength":36}],"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36}],"accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}],"meshes":[{"primitives":[{"attributes":{"POSITION":0},"targets":[)";
        for (int i = 0; i < 260; ++i) {
            if (i > 0) many_targets += ",";
            many_targets += "{}";
        }
        many_targets += "]}]}]}";
        const std::vector<uint8_t> bin36(36u, 0u);
        STRATUM_EXPECT_FALSE(stratum::assets::parse_gltf_scene(many_targets, {}, bin36).has_value());
    }

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(mcp_export_gltf_reimport_diff_and_cpu_undo_command) {
    NvmeTempDir tmp("mcp_cpu_undo");
    const fs::path proj = tmp.path / "proj";
    const fs::path scene_path = proj / "workshop.stscene";
    write_text(scene_path, R"stscene(
scene "Workshop" {
  version: 2
  settings { gravity: [0, -9.81, 0], ambient: [0.1, 0.12, 0.16] }
  camera "MainCam" { pos: [0, 4, 10], look_at: [0, 0, 0], fov: 55 }
  light "Sun" { type: directional, dir: [-0.4, -1, -0.3], color: [1, 1, 1], intensity: 3 }
  entity "Workbench" {
    pos: [0, 0.5, 0], scale: [2, 1, 1]
    mesh: "proc://cube"
    material: { albedo: [0.55, 0.35, 0.22, 1.0], roughness: 0.65, metallic: 0.05 }
    physics: { body: static, mass: 0, shape: box, half_extents: [1.0, 0.5, 0.5] }
    audio: { uri: "audio://sine/220", volume: 0.4 }
  }
}
)stscene");

    {
        stratum::mcp::AuthoringSession sess;
        stratum::mcp::AuthoringSessionConfig cfg{};
        cfg.project_dir = proj;
        cfg.scene_path = scene_path;
        auto init_st = sess.init(cfg);
        STRATUM_EXPECT_TRUE(init_st.has_value());
        if (!init_st) return;

        // 1. Live MCP `asset.export_gltf`
        const fs::path glb_out = tmp.path / "workshop_export.glb";
        auto exp_args = stratum::scene::JsonValue::make_object();
        exp_args.set("out_path", glb_out.string());
        exp_args.set("include_colliders", true);
        auto exp_res = sess.call_tool("asset.export_gltf", exp_args);
        STRATUM_EXPECT_TRUE(exp_res.has_value());
        if (!exp_res) return;
        STRATUM_EXPECT_TRUE(exp_res->find("ok")->bool_val);
        STRATUM_EXPECT_TRUE(exp_res->find("bytes_written")->number_val > 100.0);
        STRATUM_EXPECT_EQ(exp_res->find("collider_count")->number_val, 1.0);

        // Mutate Workbench roughness & add a child tool in the exported GLB
        auto gdoc = stratum::assets::load_gltf_scene(glb_out);
        STRATUM_EXPECT_TRUE(gdoc.has_value());
        gdoc->materials[0].roughness_factor = 0.20f;
        gdoc->materials[0].has_clearcoat = true;
        gdoc->materials[0].clearcoat_factor = 0.65f;
        stratum::assets::GltfNode hammer{};
        hammer.name = "Hammer";
        hammer.mesh_index = 0;
        hammer.parent_index = 0;
        hammer.translation = {0.4f, 0.7f, 0.0f};
        const int32_t hi = static_cast<int32_t>(gdoc->nodes.size());
        gdoc->nodes.push_back(std::move(hammer));
        gdoc->nodes[0].children.push_back(hi);
        STRATUM_EXPECT_TRUE(stratum::assets::save_gltf_to_glb(*gdoc, glb_out).has_value());

        // 2. Live MCP `asset.reimport_diff` dry-run preview
        auto diff_args = stratum::scene::JsonValue::make_object();
        diff_args.set("path", glb_out.string());
        diff_args.set("preserve_overrides", true);
        diff_args.set("apply", false);
        auto dry_res = sess.call_tool("asset.reimport_diff", diff_args);
        STRATUM_EXPECT_TRUE(dry_res.has_value());
        if (!dry_res) return;
        STRATUM_EXPECT_FALSE(dry_res->find("applied")->bool_val);
        STRATUM_EXPECT_EQ(sess.scene_doc().entities.size(), 1u); // dry-run untouched!
        const auto* dj = dry_res->find("diff");
        STRATUM_EXPECT_TRUE(dj != nullptr);
        if (!dj) return;
        STRATUM_EXPECT_EQ(dj->find("added_entities")->array_val.size(), 1u);
        STRATUM_EXPECT_TRUE(dj->find("material_changes")->number_val >= 1.0);

        // 3. Live MCP `asset.reimport_diff` apply=true + `editor.undo` full rollback!
        diff_args.set("apply", true);
        auto app_res = sess.call_tool("asset.reimport_diff", diff_args);
        STRATUM_EXPECT_TRUE(app_res.has_value());
        if (!app_res) return;
        STRATUM_EXPECT_TRUE(app_res->find("applied")->bool_val);
        STRATUM_EXPECT_EQ(sess.scene_doc().entities.size(), 2u);
        const auto* wb_after = find_ent(sess.scene_doc(), "Workbench");
        STRATUM_EXPECT_TRUE(wb_after != nullptr && wb_after->audio.has_value());
        STRATUM_EXPECT_NEAR(wb_after->material->clearcoat, 0.65f, 1e-4f);

        auto undo_args = stratum::scene::JsonValue::make_object();
        undo_args.set("direction", "undo");
        auto ures = sess.call_tool("editor.undo", undo_args);
        STRATUM_EXPECT_TRUE(ures.has_value());
        STRATUM_EXPECT_EQ(sess.scene_doc().entities.size(), 1u);
        STRATUM_EXPECT_NEAR(sess.scene_doc().entities[0].material->roughness, 0.65f, 1e-4f);
    }

    // 4. Pure-CPU ReimportGltfCommand undo/redo rollback of SceneDocument + ECS + Selection
    {
        auto before_doc = stratum::scene::load_stscene(scene_path);
        STRATUM_EXPECT_TRUE(before_doc.has_value());
        stratum::scene::SceneDocument doc = *before_doc;
        stratum::scene::SceneDocument after_doc = *before_doc;
        stratum::scene::SceneEntity added{};
        added.id = stratum::scene::EntityId::from_path("Workshop", "Anvil");
        added.name = "Anvil";
        added.pos = {2.0f, 0.5f, 0.0f};
        added.mesh = "proc://cube";
        after_doc.entities.push_back(added);

        stratum::ecs::World world;
        stratum::assets::AssetRegistry reg;
        auto emap = stratum::scene::instantiate_scene(doc, world, reg, proj);
        STRATUM_EXPECT_TRUE(emap.has_value());

        std::vector<std::string> sel{"Workbench"};
        stratum::editor::EditorCommandContext ctx{};
        ctx.doc = &doc;
        ctx.world = &world;
        ctx.assets = &reg;
        ctx.entity_map = &(*emap);
        ctx.base_dir = proj;
        ctx.selected_names = &sel;

        stratum::editor::UndoStack stack;
        auto cmd = std::make_unique<stratum::editor::ReimportGltfCommand>(
            *before_doc, after_doc, sel, std::vector<std::string>{"Workbench", "Anvil"});
        STRATUM_EXPECT_TRUE(stack.execute_and_push(std::move(cmd), ctx).has_value());
        STRATUM_EXPECT_EQ(doc.entities.size(), 2u);
        STRATUM_EXPECT_EQ(emap->entities.size(), 2u);
        STRATUM_EXPECT_EQ(sel.size(), 2u);

        STRATUM_EXPECT_TRUE(stack.undo(ctx).has_value());
        STRATUM_EXPECT_EQ(doc.entities.size(), 1u);
        STRATUM_EXPECT_EQ(emap->entities.size(), 1u);
        STRATUM_EXPECT_EQ(sel.size(), 1u);
        STRATUM_EXPECT_EQ(sel[0], std::string("Workbench"));

        STRATUM_EXPECT_TRUE(stack.redo(ctx).has_value());
        STRATUM_EXPECT_EQ(doc.entities.size(), 2u);
        STRATUM_EXPECT_EQ(emap->entities.size(), 2u);
        STRATUM_EXPECT_EQ(sel.size(), 2u);
    }

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

#if !defined(STRATUM_NO_VULKAN)
STRATUM_TEST(editor_app_glb_roundtrip_diff_ui_and_full_undo_redo_rollback) {
    const char* req_vk_env = std::getenv("STRATUM_REQUIRE_VK_VALIDATION");
    const bool require_vk = (req_vk_env != nullptr && std::string_view(req_vk_env) == "1");
    if (!require_vk && !stratum::rhi::probe_vulkan_backend().runtime_available) {
        std::fprintf(stdout,
                     "  [SKIP] Vulkan runtime unavailable on host; skipping EditorApp GPU roundtrip subtest\n");
        return;
    }

    NvmeTempDir tmp("editor_rt_gpu");
    const fs::path proj = tmp.path / "proj";
    const fs::path scene_path = proj / "editor_rt.stscene";
    write_text(scene_path, R"stscene(
scene "EditorRoundtrip" {
  version: 2
  settings { gravity: [0, -9.81, 0], ambient: [0.1, 0.12, 0.16] }
  camera "MainCam" { pos: [0, 4, 10], look_at: [0, 1, 0], fov: 55 }
  light "Sun" { type: directional, dir: [-0.4, -1, -0.3], color: [1, 1, 1], intensity: 3 }
  entity "Pedestal" {
    pos: [0, 0.5, 0], scale: [1.5, 1.0, 1.5]
    mesh: "proc://cube"
    material: { albedo: [0.45, 0.52, 0.65, 1.0], roughness: 0.60, metallic: 0.25 }
    physics: { body: static, mass: 0, shape: box, half_extents: [0.75, 0.5, 0.75] }
    audio: { uri: "audio://sine/330", volume: 0.5 }
  }
}
)stscene");

    {
        stratum::editor::EditorApp app;
        stratum::editor::EditorConfig cfg{};
        cfg.headless = true;
        cfg.width = 1280u;
        cfg.height = 720u;
        cfg.scene_path = scene_path;
        cfg.auto_save = false;
        cfg.poll_disk = false;
        auto init_st = app.init(cfg);
        STRATUM_EXPECT_TRUE(init_st.has_value());
        if (!init_st) return;
        app.select_entity("Pedestal");
        STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());

        const stratum::scene::EntityId orig_id = app.scene_doc().entities[0].id;

        // 1. Export selection to GLB via EditorApp
        const fs::path glb_path = tmp.path / "pedestal_edit.glb";
        auto exp = app.export_selection_to_glb(glb_path, true);
        STRATUM_EXPECT_TRUE(exp.has_value());
        STRATUM_EXPECT_TRUE(exp->is_selection_export);

        // Mutate GLB (clearcoat + sheen + add child "Crown")
        auto gdoc = stratum::assets::load_gltf_scene(glb_path);
        STRATUM_EXPECT_TRUE(gdoc.has_value());
        gdoc->materials[0].has_clearcoat = true;
        gdoc->materials[0].clearcoat_factor = 0.92f;
        gdoc->materials[0].has_sheen = true;
        gdoc->materials[0].sheen_color_factor = {0.8f, 0.4f, 0.2f};
        stratum::assets::GltfNode crown{};
        crown.name = "Crown";
        crown.mesh_index = 0;
        crown.parent_index = 0;
        crown.translation = {0.0f, 1.2f, 0.0f};
        const int32_t ci = static_cast<int32_t>(gdoc->nodes.size());
        gdoc->nodes.push_back(std::move(crown));
        gdoc->nodes[0].children.push_back(ci);
        STRATUM_EXPECT_TRUE(stratum::assets::save_gltf_to_glb(*gdoc, glb_path).has_value());

        // 2. Preview diff + render UI frame with diff summary overlay visible + dump PNG!
        stratum::scene::GltfImportOptions iopts{};
        iopts.preserve_authored_overrides = true;
        auto diff = app.preview_gltf_reimport_diff(glb_path, iopts);
        STRATUM_EXPECT_TRUE(diff.has_value());
        STRATUM_EXPECT_TRUE(app.is_reimport_diff_visible());
        STRATUM_EXPECT_EQ(diff->added_entities.size(), 1u);
        STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());
        const fs::path editor_png = tmp.path / "editor_diff_overlay.png";
        STRATUM_EXPECT_TRUE(app.dump_png(editor_png).has_value());
        STRATUM_EXPECT_TRUE(fs::exists(editor_png) && fs::file_size(editor_png) > 1000u);

        // 3. Apply undoable reimport via ReimportGltfCommand
        auto imp = app.reimport_gltf_asset(glb_path, iopts);
        STRATUM_EXPECT_TRUE(imp.has_value());
        STRATUM_EXPECT_EQ(app.scene_doc().entities.size(), 2u);
        STRATUM_EXPECT_EQ(app.entity_map().entities.size(), 2u);
        const auto* ped_after = find_ent(app.scene_doc(), "Pedestal");
        STRATUM_EXPECT_TRUE(ped_after != nullptr);
        STRATUM_EXPECT_EQ(ped_after->id, orig_id);
        STRATUM_EXPECT_TRUE(ped_after->audio.has_value());
        STRATUM_EXPECT_NEAR(ped_after->material->clearcoat, 0.92f, 1e-4f);
        STRATUM_EXPECT_EQ(app.selected_entity_name(), std::string("Pedestal"));
        STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());

        // 4. Undo -> FULL rollback of document + ECS + selection!
        STRATUM_EXPECT_TRUE(app.can_undo());
        STRATUM_EXPECT_TRUE(app.undo().has_value());
        STRATUM_EXPECT_EQ(app.scene_doc().entities.size(), 1u);
        STRATUM_EXPECT_EQ(app.entity_map().entities.size(), 1u);
        STRATUM_EXPECT_NEAR(app.scene_doc().entities[0].material->clearcoat, 0.0f, 1e-4f);
        STRATUM_EXPECT_EQ(app.selected_entity_name(), std::string("Pedestal"));

        // 5. Redo -> reapplies reimport cleanly!
        STRATUM_EXPECT_TRUE(app.can_redo());
        STRATUM_EXPECT_TRUE(app.redo().has_value());
        STRATUM_EXPECT_EQ(app.scene_doc().entities.size(), 2u);
        STRATUM_EXPECT_EQ(app.entity_map().entities.size(), 2u);
        STRATUM_EXPECT_TRUE(app.step_frame(1.0f / 60.0f).has_value());

        app.shutdown();
    }

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}
#endif

STRATUM_TEST(adversarial_roundtrip_transforms_colliders_glb_spec_and_mcp_cas_rollback) {
    NvmeTempDir tmp("adv_rt_fixes");

    // 1. Selection export -> reimport MUST NOT double-apply parent transform,
    //    AND full-scene export -> deliberate unparent MUST NOT forcibly re-attach parent!
    {
        const fs::path pdir = tmp.path / "sel_parent_xform";
        stratum::scene::SceneDocument doc{};
        doc.schema_version = stratum::scene::kCurrentSceneSchemaVersion;
        doc.name = "HierSel";

        stratum::scene::SceneEntity parent{};
        parent.id = stratum::scene::EntityId::from_path("HierSel", "ParentGroup");
        parent.name = "ParentGroup";
        parent.pos = {10.0f, 0.0f, 0.0f};
        parent.rot = {0.0f, 90.0f, 0.0f};
        parent.scale = {2.0f, 2.0f, 2.0f};
        parent.mesh = "proc://cube";
        doc.entities.push_back(parent);

        stratum::scene::SceneEntity child{};
        child.id = stratum::scene::EntityId::from_path("HierSel", "ParentGroup/ChildCrate");
        child.name = "ChildCrate";
        child.parent = "ParentGroup";
        child.pos = {1.0f, 0.0f, 0.0f};
        child.rot = {0.0f, 0.0f, 0.0f};
        child.scale = {1.0f, 1.0f, 1.0f};
        child.mesh = "proc://cube";
        doc.entities.push_back(child);

        const fs::path spath = pdir / "HierSel.stscene";
        STRATUM_EXPECT_TRUE(stratum::scene::save_stscene(spath, doc).has_value());

        // Selection export of ChildCrate only
        const fs::path sel_glb = tmp.path / "child_only.glb";
        stratum::assets::GltfExportOptions eopts{};
        eopts.base_dir = pdir;
        eopts.entity_filter = {"ChildCrate"};
        STRATUM_EXPECT_TRUE(stratum::assets::export_scene_to_glb(spath, sel_glb, eopts).has_value());

        stratum::scene::GltfImportOptions iopts{};
        iopts.out_dir = pdir;
        iopts.target = stratum::scene::GltfImportTarget::Scene;
        iopts.asset_name = "HierSel";
        iopts.preserve_authored_overrides = true;
        STRATUM_EXPECT_TRUE(stratum::scene::import_gltf_scene(sel_glb, iopts).has_value());

        auto after_sel = stratum::scene::load_stscene(spath);
        STRATUM_EXPECT_TRUE(after_sel.has_value());
        const auto* c_after = find_ent(*after_sel, "ChildCrate");
        STRATUM_EXPECT_TRUE(c_after != nullptr);
        if (c_after) {
            STRATUM_EXPECT_EQ(c_after->parent, std::string("ParentGroup"));
            STRATUM_EXPECT_NEAR(c_after->pos.x, 1.0f, 1e-3f);
            STRATUM_EXPECT_NEAR(c_after->pos.y, 0.0f, 1e-3f);
            STRATUM_EXPECT_NEAR(c_after->pos.z, 0.0f, 1e-3f);
            STRATUM_EXPECT_NEAR(c_after->rot.x, 0.0f, 1e-2f);
            STRATUM_EXPECT_NEAR(c_after->rot.y, 0.0f, 1e-2f);
            STRATUM_EXPECT_NEAR(c_after->rot.z, 0.0f, 1e-2f);
            STRATUM_EXPECT_NEAR(c_after->scale.x, 1.0f, 1e-3f);
            STRATUM_EXPECT_NEAR(c_after->scale.y, 1.0f, 1e-3f);
            STRATUM_EXPECT_NEAR(c_after->scale.z, 1.0f, 1e-3f);
        }

        // Full-scene export -> deliberately unparent ChildCrate to root -> reimport MUST keep it unparented!
        const fs::path full_glb = tmp.path / "hier_full.glb";
        stratum::assets::GltfExportOptions full_eopts{};
        full_eopts.base_dir = pdir;
        STRATUM_EXPECT_TRUE(stratum::assets::export_scene_to_glb(spath, full_glb, full_eopts).has_value());

        auto parsed = stratum::assets::load_gltf_scene(full_glb);
        STRATUM_EXPECT_TRUE(parsed.has_value());
        if (parsed) {
            int32_t parent_ni = -1, child_ni = -1;
            for (size_t ni = 0; ni < parsed->nodes.size(); ++ni) {
                if (parsed->nodes[ni].name == "ParentGroup") parent_ni = static_cast<int32_t>(ni);
                if (parsed->nodes[ni].name == "ChildCrate") child_ni = static_cast<int32_t>(ni);
            }
            STRATUM_EXPECT_TRUE(parent_ni >= 0 && child_ni >= 0);
            if (parent_ni >= 0 && child_ni >= 0) {
                auto& ch = parsed->nodes[static_cast<size_t>(parent_ni)].children;
                std::erase(ch, child_ni);
                parsed->nodes[static_cast<size_t>(child_ni)].parent_index = -1;
                parsed->root_nodes.push_back(child_ni);
                STRATUM_EXPECT_TRUE(stratum::assets::save_gltf_to_glb(*parsed, full_glb).has_value());
                STRATUM_EXPECT_TRUE(stratum::scene::import_gltf_scene(full_glb, iopts).has_value());
                auto after_unparent = stratum::scene::load_stscene(spath);
                STRATUM_EXPECT_TRUE(after_unparent.has_value());
                const auto* c_unp = find_ent(*after_unparent, "ChildCrate");
                STRATUM_EXPECT_TRUE(c_unp != nullptr && c_unp->parent.empty());
            }
        }
    }

    // 2. Rotated child under non-uniformly scaled parent MUST preserve exact collider half_extents!
    {
        const fs::path pdir = tmp.path / "rot_scale_col";
        stratum::scene::SceneDocument doc{};
        doc.schema_version = stratum::scene::kCurrentSceneSchemaVersion;
        doc.name = "RotColScene";

        stratum::scene::SceneEntity sp{};
        sp.id = stratum::scene::EntityId::from_path("RotColScene", "ScaledParent");
        sp.name = "ScaledParent";
        sp.scale = {3.0f, 1.0f, 1.0f};
        sp.mesh = "proc://cube";
        doc.entities.push_back(sp);

        stratum::scene::SceneEntity rc{};
        rc.id = stratum::scene::EntityId::from_path("RotColScene", "ScaledParent/RotChild");
        rc.name = "RotChild";
        rc.parent = "ScaledParent";
        rc.rot = {0.0f, 90.0f, 0.0f};
        rc.scale = {1.0f, 1.0f, 1.0f};
        rc.mesh = "proc://cube";
        rc.physics = stratum::scene::ScenePhysics{
            .body = stratum::ecs::BodyType::Static,
            .mass = 0.0f,
            .shape = stratum::ecs::ShapeType::Box,
            .half_extents = {1.0f, 2.0f, 1.0f}
        };
        doc.entities.push_back(rc);

        const fs::path spath = pdir / "RotColScene.stscene";
        STRATUM_EXPECT_TRUE(stratum::scene::save_stscene(spath, doc).has_value());

        const fs::path glb = tmp.path / "rot_col.glb";
        stratum::assets::GltfExportOptions eopts{};
        eopts.base_dir = pdir;
        eopts.include_colliders = true;
        STRATUM_EXPECT_TRUE(stratum::assets::export_scene_to_glb(spath, glb, eopts).has_value());

        const fs::path out_dir = tmp.path / "rot_col_reimp";
        stratum::scene::GltfImportOptions iopts{};
        iopts.out_dir = out_dir;
        iopts.target = stratum::scene::GltfImportTarget::Scene;
        iopts.asset_name = "RotColScene";
        auto imp = stratum::scene::import_gltf_scene(glb, iopts);
        STRATUM_EXPECT_TRUE(imp.has_value());
        auto loaded = stratum::scene::load_stscene(imp->output_path);
        STRATUM_EXPECT_TRUE(loaded.has_value());
        const auto* rc_after = find_ent(*loaded, "RotChild");
        STRATUM_EXPECT_TRUE(rc_after != nullptr && rc_after->physics.has_value());
        if (rc_after && rc_after->physics) {
            STRATUM_EXPECT_NEAR(rc_after->physics->half_extents.x, 1.0f, 1e-3f);
            STRATUM_EXPECT_NEAR(rc_after->physics->half_extents.y, 2.0f, 1e-3f);
            STRATUM_EXPECT_NEAR(rc_after->physics->half_extents.z, 1.0f, 1e-3f);
        }
    }

    // 3. Root sibling UBX_Pillar_01 MUST match numeric-suffixed entity Pillar_01 (AND UCX_Rock_01 -> Rock)!
    {
        stratum::assets::GltfSceneDocument gdoc{};
        gdoc.name = "NumericSibling";
        stratum::assets::GltfMesh cube_m{};
        cube_m.name = "CubeM";
        stratum::assets::GltfPrimitive p{};
        p.mesh = stratum::assets::make_cube_mesh();
        cube_m.primitives.push_back(std::move(p));
        gdoc.meshes.push_back(std::move(cube_m));

        auto add_root = [&](std::string name, stratum::Float3 sc = {1.0f, 1.0f, 1.0f}) {
            stratum::assets::GltfNode n{};
            n.name = std::move(name);
            n.mesh_index = 0;
            n.scale = sc;
            const int32_t idx = static_cast<int32_t>(gdoc.nodes.size());
            gdoc.nodes.push_back(std::move(n));
            gdoc.root_nodes.push_back(idx);
        };
        add_root("Pillar_01");
        add_root("UBX_Pillar_01", {1.2f, 3.0f, 1.2f});
        add_root("Rock");
        add_root("UCX_Rock_01", {2.0f, 1.0f, 2.0f});

        const fs::path glb = tmp.path / "num_sib.glb";
        STRATUM_EXPECT_TRUE(stratum::assets::save_gltf_to_glb(gdoc, glb).has_value());

        stratum::scene::GltfImportOptions iopts{};
        iopts.out_dir = tmp.path / "num_sib_out";
        iopts.target = stratum::scene::GltfImportTarget::Scene;
        auto imp = stratum::scene::import_gltf_scene(glb, iopts);
        STRATUM_EXPECT_TRUE(imp.has_value());
        STRATUM_EXPECT_EQ(imp->collider_count, 2u);
        auto loaded = stratum::scene::load_stscene(imp->output_path);
        STRATUM_EXPECT_TRUE(loaded.has_value());
        const auto* pil = find_ent(*loaded, "Pillar_01");
        const auto* rck = find_ent(*loaded, "Rock");
        STRATUM_EXPECT_TRUE(pil != nullptr && pil->physics.has_value());
        STRATUM_EXPECT_TRUE(rck != nullptr && rck->physics.has_value());
        if (pil && pil->physics) {
            STRATUM_EXPECT_NEAR(pil->physics->half_extents.x, 0.6f, 1e-3f);
            STRATUM_EXPECT_NEAR(pil->physics->half_extents.y, 1.5f, 1e-3f);
        }
        if (rck && rck->physics) {
            STRATUM_EXPECT_NEAR(rck->physics->half_extents.x, 1.0f, 1e-3f);
        }
    }

    // 4. GLB 2.0 spec & NaN/Inf sanitization + empty-mesh compaction + exact float32 accessor min/max
    {
        stratum::assets::GltfSceneDocument doc{};
        doc.name = "SpecEdgeCases";

        // Mesh 0: empty (0 primitives) -> MUST be skipped, NOT emitted with "primitives":[]
        stratum::assets::GltfMesh empty_m{};
        empty_m.name = "EmptyMesh";
        doc.meshes.push_back(std::move(empty_m));

        // Mesh 1: valid triangle with tricky float32 coords + trailing incomplete 4th index (trimmed to 3)
        stratum::assets::GltfMesh good_m{};
        good_m.name = "GoodMesh";
        stratum::assets::GltfPrimitive gp{};
        gp.mesh.vertices.push_back(stratum::assets::pack_vertex({-0.33333334f, 0.12345679f, 1.23456789e-5f}, {0, 1, 0}, {1, 0, 0}, {0, 0}));
        gp.mesh.vertices.push_back(stratum::assets::pack_vertex({0.98765432f, -0.77777779f, 0.66666669f}, {0, 1, 0}, {1, 0, 0}, {1, 0}));
        gp.mesh.vertices.push_back(stratum::assets::pack_vertex({0.14285715f, 0.85714287f, -0.42857143f}, {0, 1, 0}, {1, 0, 0}, {0, 1}));
        gp.mesh.indices = {0u, 1u, 2u, 0u}; // 4 indices -> trimmed cleanly to 3
        gp.material_index = 0;
        good_m.primitives.push_back(std::move(gp));
        doc.meshes.push_back(std::move(good_m));

        const float inf = std::numeric_limits<float>::infinity();
        const float nan = std::numeric_limits<float>::quiet_NaN();

        stratum::assets::GltfMaterial mat{};
        mat.name = "EdgeMat";
        mat.roughness_factor = nan;
        mat.normal_texture.scale = nan;
        mat.occlusion_texture.strength = inf;
        doc.materials.push_back(std::move(mat));

        stratum::assets::GltfCamera cam{};
        cam.name = "InfAspectCam";
        cam.aspect_ratio = inf;
        doc.cameras.push_back(std::move(cam));

        stratum::assets::GltfLight lt{};
        lt.name = "InfRangeLight";
        lt.type = stratum::assets::GltfLightType::Point;
        lt.color = {2.5f, -0.4f, nan};
        lt.intensity = inf;
        lt.range = inf;
        doc.lights.push_back(std::move(lt));

        stratum::assets::GltfNode n_inf{};
        n_inf.name = "InfRotNode";
        n_inf.mesh_index = 1; // MUST remap to 0 after EmptyMesh is compacted!
        n_inf.rotation = {inf, 0.0f, 0.0f, 1.0f};
        n_inf.camera_index = 0;
        n_inf.light_index = 0;
        doc.nodes.push_back(std::move(n_inf));

        stratum::assets::GltfNode n_huge{};
        n_huge.name = "HugeRotNode";
        n_huge.mesh_index = 0; // EmptyMesh -> mesh property MUST be omitted!
        n_huge.rotation = {1e20f, 0.0f, 0.0f, 1.0f};
        doc.nodes.push_back(std::move(n_huge));

        doc.root_nodes = {0, 1};

        auto glb_res = stratum::assets::serialize_gltf_to_glb(doc);
        STRATUM_EXPECT_TRUE(glb_res.has_value());
        auto chunks = stratum::assets::unpack_glb(*glb_res);
        STRATUM_EXPECT_TRUE(chunks.has_value());
        auto jroot = stratum::scene::parse_json(chunks->json);
        STRATUM_EXPECT_TRUE(jroot.has_value());
        if (jroot) {
            // Only 1 emitted mesh with 1 primitive; node 0 remapped to mesh 0; node 1 has no mesh
            const auto* meshes = jroot->find("meshes");
            STRATUM_EXPECT_TRUE(meshes != nullptr && meshes->array_val.size() == 1u);
            STRATUM_EXPECT_EQ(meshes->array_val[0].find("primitives")->array_val.size(), 1u);

            const auto* nodes = jroot->find("nodes");
            STRATUM_EXPECT_EQ(nodes->array_val[0].find("mesh")->number_val, 0.0);
            STRATUM_EXPECT_TRUE(nodes->array_val[0].find("rotation") == nullptr); // sanitized to identity!
            STRATUM_EXPECT_TRUE(nodes->array_val[1].find("mesh") == nullptr);
            const auto* huge_rot = nodes->array_val[1].find("rotation");
            STRATUM_EXPECT_TRUE(huge_rot != nullptr && huge_rot->array_val.size() == 4u);
            if (huge_rot) {
                const double rx = huge_rot->array_val[0].number_val;
                const double ry = huge_rot->array_val[1].number_val;
                const double rz = huge_rot->array_val[2].number_val;
                const double rw = huge_rot->array_val[3].number_val;
                STRATUM_EXPECT_NEAR(std::sqrt(rx * rx + ry * ry + rz * rz + rw * rw), 1.0, 1e-4);
            }

            // Camera aspectRatio=+Inf omitted; light range=+Inf omitted; light color clamped [0,1]
            const auto* persp = jroot->find("cameras")->array_val[0].find("perspective");
            STRATUM_EXPECT_TRUE(persp->find("aspectRatio") == nullptr);
            const auto* khr_l = jroot->find("extensions")->find("KHR_lights_punctual")->find("lights")->array_val.data();
            STRATUM_EXPECT_TRUE(khr_l->find("range") == nullptr);
            for (const auto& ch : khr_l->find("color")->array_val) {
                STRATUM_EXPECT_TRUE(ch.number_val >= 0.0 && ch.number_val <= 1.0);
            }

            // Exact IEEE-754 float32 accessor min/max bounds (0 ULP violation against BIN positions!)
            const auto* acc0 = &jroot->find("accessors")->array_val[0];
            const auto* min_a = acc0->find("min");
            const auto* max_a = acc0->find("max");
            STRATUM_EXPECT_TRUE(min_a != nullptr && max_a != nullptr);
            const auto* bv0 = &jroot->find("bufferViews")->array_val[static_cast<size_t>(acc0->find("bufferView")->number_val)];
            const size_t boff = static_cast<size_t>(bv0->find("byteOffset")->number_val);
            for (size_t vi = 0; vi < 3u; ++vi) {
                float p3[3]{};
                std::memcpy(p3, chunks->bin.data() + boff + vi * 12u, 12u);
                for (size_t k = 0; k < 3u; ++k) {
                    const float lo = static_cast<float>(min_a->array_val[k].number_val);
                    const float hi = static_cast<float>(max_a->array_val[k].number_val);
                    STRATUM_EXPECT_TRUE(p3[k] >= lo && p3[k] <= hi);
                }
            }
        }
    }

    // 5. MCP `asset.reimport_diff` apply=true enforces Rank 1/2 revision CAS & rolls back on save failure!
    {
        const fs::path proj = tmp.path / "mcp_cas";
        const fs::path spath = proj / "cas_room.stscene";
        write_text(spath, R"stscene(
scene "CasRoom" {
  version: 2
  settings { gravity: [0, -9.81, 0], ambient: [0.1, 0.12, 0.16] }
  camera "MainCam" { pos: [0, 3, 8], look_at: [0, 0, 0], fov: 55 }
  light "Sun" { type: directional, dir: [-0.4, -1, -0.3], color: [1, 1, 1], intensity: 3 }
  entity "Table" {
    pos: [0, 0.5, 0], scale: [1, 1, 1]
    mesh: "proc://cube"
    material: { albedo: [0.6, 0.6, 0.6, 1.0], roughness: 0.7 }
  }
}
)stscene");

        stratum::mcp::AuthoringSession sess;
        stratum::mcp::AuthoringSessionConfig cfg{};
        cfg.project_dir = proj;
        cfg.scene_path = spath;
        cfg.auto_save = true;
        STRATUM_EXPECT_TRUE(sess.init(cfg).has_value());

        const fs::path glb = tmp.path / "cas_edit.glb";
        auto exp_args = stratum::scene::JsonValue::make_object();
        exp_args.set("out_path", glb.string());
        STRATUM_EXPECT_TRUE(sess.call_tool("asset.export_gltf", exp_args).has_value());

        // Add a new entity in GLB
        auto gdoc = stratum::assets::load_gltf_scene(glb);
        STRATUM_EXPECT_TRUE(gdoc.has_value());
        stratum::assets::GltfNode extra{};
        extra.name = "Chair";
        extra.mesh_index = 0;
        gdoc->root_nodes.push_back(static_cast<int32_t>(gdoc->nodes.size()));
        gdoc->nodes.push_back(std::move(extra));
        STRATUM_EXPECT_TRUE(stratum::assets::save_gltf_to_glb(*gdoc, glb).has_value());

        // (a) Wrong expected_revision MUST be rejected with Conflict and ZERO mutation!
        auto bad_rev_args = stratum::scene::JsonValue::make_object();
        bad_rev_args.set("path", glb.string());
        bad_rev_args.set("apply", true);
        bad_rev_args.set("expected_revision", "rev:0000000000000000");
        auto bad_rev_res = sess.call_tool("asset.reimport_diff", bad_rev_args);
        STRATUM_EXPECT_FALSE(bad_rev_res.has_value());
        STRATUM_EXPECT_EQ(bad_rev_res.error().code, stratum::ErrorCode::Conflict);
        STRATUM_EXPECT_EQ(sess.scene_doc().entities.size(), 1u);
        STRATUM_EXPECT_FALSE(sess.undo_stack().can_undo());

        // (b) External disk mutation MUST trigger disk revision conflict (no silent clobber!)
        const auto disk_before = read_bytes(spath);
        auto disk_doc = stratum::scene::load_stscene(spath);
        STRATUM_EXPECT_TRUE(disk_doc.has_value());
        disk_doc->entities[0].pos.y = 2.5f;
        STRATUM_EXPECT_TRUE(stratum::scene::save_stscene(spath, *disk_doc).has_value());

        auto cas_args = stratum::scene::JsonValue::make_object();
        cas_args.set("path", glb.string());
        cas_args.set("apply", true);
        auto cas_res = sess.call_tool("asset.reimport_diff", cas_args);
        STRATUM_EXPECT_FALSE(cas_res.has_value());
        STRATUM_EXPECT_EQ(cas_res.error().code, stratum::ErrorCode::Conflict);
        STRATUM_EXPECT_EQ(sess.scene_doc().entities.size(), 1u);
        STRATUM_EXPECT_FALSE(sess.undo_stack().can_undo());

        // (c) Restore disk file & replace scene_path with a directory to force save failure -> ZERO mutation!
        std::ofstream(spath, std::ios::binary | std::ios::trunc)
            .write(reinterpret_cast<const char*>(disk_before.data()), static_cast<std::streamsize>(disk_before.size()));
        fs::remove(spath);
        fs::create_directories(spath);
        auto io_res = sess.call_tool("asset.reimport_diff", cas_args);
        STRATUM_EXPECT_FALSE(io_res.has_value());
        STRATUM_EXPECT_EQ(sess.scene_doc().entities.size(), 1u);
        STRATUM_EXPECT_FALSE(sess.undo_stack().can_undo());
        fs::remove_all(spath);
    }

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

int main() {
    const int rc = stratum::run_all_tests();
    if (stratum::MemoryTracker::total_live_bytes() != 0) {
        std::fprintf(stderr, "Memory leak detected at teardown: %llu bytes live\n",
                     static_cast<unsigned long long>(stratum::MemoryTracker::total_live_bytes()));
        return 1;
    }
    return rc;
}
