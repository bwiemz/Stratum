#include "stratum/assets/asset_cooker.hpp"
#include "stratum/assets/asset_database.hpp"
#include "stratum/assets/asset_meta.hpp"
#include "stratum/assets/asset_registry.hpp"
#include "stratum/cli/scene_cli.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/ecs/components.hpp"
#include "stratum/ecs/world.hpp"
#include "stratum/editor/editor_commands.hpp"
#include "stratum/scene/material_graph.hpp"
#include "stratum/scene/prefab.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/scene/scene_transaction.hpp"
#include "stratum/test/test_harness.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace stratum;
using namespace stratum::scene;

struct TempDirGuard {
    fs::path path;
    explicit TempDirGuard(std::string_view prefix) {
        static std::atomic<uint64_t> seq{0u};
        path = core::os_temp_dir() /
               std::format("{}_{}_{}", prefix, core::os_pid(), seq.fetch_add(1u, std::memory_order_relaxed));
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path, ec);
    }
    ~TempDirGuard() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

void write_tiny_ppm(const fs::path& p, uint8_t r, uint8_t g, uint8_t b) {
    std::error_code ec;
    fs::create_directories(p.parent_path(), ec);
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    ofs << "P6\n4 4\n255\n";
    for (int i = 0; i < 16; ++i) {
        const char px[3] = {static_cast<char>(r), static_cast<char>(g), static_cast<char>(b)};
        ofs.write(px, 3);
    }
}

MaterialGraph make_all_nodes_graph(std::string_view tex_uri) {
    MaterialGraph g{};
    g.version = kCurrentMaterialGraphVersion;
    g.name = "AllNodesArcane";
    g.alpha_mode = 0u;
    g.alpha_cutoff = 0.5f;

    MaterialNode n_time{};
    n_time.id = 1u; n_time.kind = MaterialNodeKind::Time; n_time.name = "Time"; n_time.pos = {20.0f, 40.0f};

    MaterialNode n_pan{};
    n_pan.id = 2u; n_pan.kind = MaterialNodeKind::UVPan; n_pan.name = "Pan"; n_pan.pos = {180.0f, 40.0f};
    n_pan.vec2_val = {0.4f, 0.25f}; n_pan.vec2_val2 = {2.0f, 2.0f};

    MaterialNode n_tex{};
    n_tex.id = 3u; n_tex.kind = MaterialNodeKind::TextureSample; n_tex.name = "AlbedoTex"; n_tex.pos = {340.0f, 40.0f};
    n_tex.texture_uri = std::string(tex_uri); n_tex.texture_srgb = true;

    MaterialNode n_col{};
    n_col.id = 4u; n_col.kind = MaterialNodeKind::ConstantColor; n_col.name = "RimCol"; n_col.pos = {180.0f, 180.0f};
    n_col.vec4_val = {0.15f, 0.90f, 1.0f, 1.0f};

    MaterialNode n_vec{};
    n_vec.id = 5u; n_vec.kind = MaterialNodeKind::ConstantVec3; n_vec.name = "FlatNrm"; n_vec.pos = {180.0f, 290.0f};
    n_vec.vec3_val = {0.5f, 0.5f, 1.0f};

    MaterialNode n_flt{};
    n_flt.id = 6u; n_flt.kind = MaterialNodeKind::ConstantFloat; n_flt.name = "RoughConst"; n_flt.pos = {180.0f, 380.0f};
    n_flt.float_val = 0.22f;

    MaterialNode n_fres{};
    n_fres.id = 7u; n_fres.kind = MaterialNodeKind::Fresnel; n_fres.name = "RimFresnel"; n_fres.pos = {180.0f, 470.0f};
    n_fres.float_val = 3.0f; n_fres.float_val2 = 0.05f;

    MaterialNode n_lerp{};
    n_lerp.id = 8u; n_lerp.kind = MaterialNodeKind::Lerp; n_lerp.name = "BaseLerp"; n_lerp.pos = {520.0f, 140.0f};

    MaterialNode n_nrm{};
    n_nrm.id = 9u; n_nrm.kind = MaterialNodeKind::NormalMap; n_nrm.name = "PerturbNrm"; n_nrm.pos = {520.0f, 290.0f};
    n_nrm.float_val = 0.85f;

    MaterialNode n_mul{};
    n_mul.id = 10u; n_mul.kind = MaterialNodeKind::Math; n_mul.name = "GlowMul"; n_mul.pos = {520.0f, 430.0f};
    n_mul.math_op = MaterialMathOp::Mul; n_mul.float_val2 = 1.8f;

    MaterialNode n_clamp{};
    n_clamp.id = 11u; n_clamp.kind = MaterialNodeKind::Math; n_clamp.name = "RoughClamp"; n_clamp.pos = {520.0f, 520.0f};
    n_clamp.math_op = MaterialMathOp::Clamp; n_clamp.float_val2 = 0.05f; n_clamp.float_val3 = 0.95f;

    MaterialNode n_master{};
    n_master.id = 12u; n_master.kind = MaterialNodeKind::MasterPBR; n_master.name = "Master"; n_master.pos = {760.0f, 240.0f};
    n_master.master_metallic = 0.15f;
    n_master.master_clearcoat = 0.9f;
    n_master.master_clearcoat_roughness = 0.06f;
    n_master.master_sheen = 0.2f;
    n_master.master_subsurface = 0.4f;

    g.nodes = {n_time, n_pan, n_tex, n_col, n_vec, n_flt, n_fres, n_lerp, n_nrm, n_mul, n_clamp, n_master};
    g.links = {
        {1u, "time",  2u, "time"},
        {2u, "uv",    3u, "uv"},
        {3u, "rgb",   8u, "a"},
        {4u, "rgb",   8u, "b"},
        {7u, "value", 8u, "t"},
        {8u, "out",   12u, "BaseColor"},
        {5u, "value", 9u, "color"},
        {9u, "normal", 12u, "Normal"},
        {4u, "rgb",   10u, "a"},
        {7u, "value", 10u, "b"},
        {10u, "out",  12u, "Emissive"},
        {6u, "value", 11u, "a"},
        {11u, "out",  12u, "Roughness"},
    };
    return g;
}

} // namespace

STRATUM_TEST(stmat_dsl_and_json_roundtrip_all_nodes) {
    TempDirGuard tmp("stmat_roundtrip");
    const MaterialGraph orig = make_all_nodes_graph("../assets/crystal.ppm");

    STRATUM_EXPECT_TRUE(validate_material_graph(orig).has_value());
    const uint64_t h0 = compute_material_graph_hash(orig);
    STRATUM_EXPECT_TRUE(h0 != 0ULL);

    // 1. Text DSL roundtrip (.stmat)
    const fs::path stmat_path = tmp.path / "all_nodes.stmat";
    STRATUM_EXPECT_TRUE(save_stmat(stmat_path, orig).has_value());
    auto loaded_dsl = load_stmat(stmat_path);
    STRATUM_EXPECT_TRUE(loaded_dsl.has_value());
    if (loaded_dsl) {
        STRATUM_EXPECT_EQ(*loaded_dsl, orig);
        STRATUM_EXPECT_EQ(compute_material_graph_hash(*loaded_dsl), h0);
    }

    // 2. Lossless JSON roundtrip (.stmat.json)
    const JsonValue j = material_graph_to_json(orig);
    auto from_j = material_graph_from_json(j);
    STRATUM_EXPECT_TRUE(from_j.has_value());
    if (from_j) {
        STRATUM_EXPECT_EQ(*from_j, orig);
        STRATUM_EXPECT_EQ(compute_material_graph_hash(*from_j), h0);
    }

    // Loading JSON-formatted .stmat file through load_stmat works seamlessly too
    const fs::path json_path = tmp.path / "all_nodes.stmat.json";
    {
        std::ofstream ofs(json_path, std::ios::binary | std::ios::trunc);
        ofs << dump_json(j, 2);
    }
    auto loaded_json_file = load_stmat(json_path);
    STRATUM_EXPECT_TRUE(loaded_json_file.has_value());
    if (loaded_json_file) {
        STRATUM_EXPECT_EQ(*loaded_json_file, orig);
    }

    // 3. Exercise every Math op (Add, Sub, Mul, Div, Pow, Sin, Clamp, Dot, Normalize)
    const MaterialMathOp ops[] = {
        MaterialMathOp::Add, MaterialMathOp::Sub, MaterialMathOp::Mul,
        MaterialMathOp::Div, MaterialMathOp::Pow, MaterialMathOp::Sin,
        MaterialMathOp::Clamp, MaterialMathOp::Dot, MaterialMathOp::Normalize
    };
    for (MaterialMathOp op : ops) {
        MaterialGraph mg = make_default_material_graph("MathOpTest");
        MaterialNode vec_a{};
        vec_a.id = 3u; vec_a.kind = MaterialNodeKind::ConstantVec3; vec_a.name = "VA"; vec_a.vec3_val = {0.3f, 0.6f, 0.8f};
        MaterialNode vec_b{};
        vec_b.id = 4u; vec_b.kind = MaterialNodeKind::ConstantVec3; vec_b.name = "VB"; vec_b.vec3_val = {0.2f, 0.4f, 0.5f};
        MaterialNode m{};
        m.id = 5u; m.kind = MaterialNodeKind::Math; m.name = "Op"; m.math_op = op;
        m.float_val = 0.5f; m.float_val2 = 0.25f; m.float_val3 = 0.9f;
        mg.nodes.push_back(vec_a);
        mg.nodes.push_back(vec_b);
        mg.nodes.push_back(m);

        if (op == MaterialMathOp::Dot) {
            mg.links.push_back({3u, "value", 5u, "a"});
            mg.links.push_back({4u, "value", 5u, "b"});
            mg.links.push_back({5u, "out", 2u, "Roughness"});
        } else if (op == MaterialMathOp::Normalize) {
            mg.links.push_back({3u, "value", 5u, "a"});
            mg.links.push_back({5u, "out", 2u, "Emissive"});
        } else if (op == MaterialMathOp::Sin) {
            mg.links.push_back({3u, "value", 5u, "a"});
            mg.links.push_back({5u, "out", 2u, "Emissive"});
        } else {
            mg.links.push_back({3u, "value", 5u, "a"});
            mg.links.push_back({4u, "value", 5u, "b"});
            mg.links.push_back({5u, "out", 2u, "Emissive"});
        }

        auto comp = compile_material_graph(mg);
        STRATUM_EXPECT_TRUE(comp.has_value());
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(material_graph_validation_cycles_types_and_hostile) {
    // 1. Self-loop rejected
    {
        MaterialGraph g = make_default_material_graph();
        MaterialNode m{};
        m.id = 3u; m.kind = MaterialNodeKind::Math; m.name = "M"; m.math_op = MaterialMathOp::Add;
        g.nodes.push_back(m);
        g.links.push_back({3u, "out", 3u, "a"});
        STRATUM_EXPECT_TRUE(would_create_material_cycle(g, 3u, 3u));
        STRATUM_EXPECT_FALSE(validate_material_graph(g).has_value());
    }

    // 2. Indirect 3-node cycle A -> B -> C -> A rejected
    {
        MaterialGraph g = make_default_material_graph();
        for (uint32_t id = 3u; id <= 5u; ++id) {
            MaterialNode m{};
            m.id = id; m.kind = MaterialNodeKind::Math; m.name = std::format("M{}", id);
            g.nodes.push_back(m);
        }
        g.links.push_back({3u, "out", 4u, "a"});
        g.links.push_back({4u, "out", 5u, "a"});
        STRATUM_EXPECT_TRUE(would_create_material_cycle(g, 5u, 3u));
        STRATUM_EXPECT_FALSE(would_create_material_cycle(g, 5u, 2u));
        g.links.push_back({5u, "out", 3u, "a"});
        STRATUM_EXPECT_FALSE(validate_material_graph(g).has_value());
        STRATUM_EXPECT_FALSE(topological_sort_material_graph(g).has_value());
    }

    // 3. Pin type mismatches rejected: Vec3 -> Float, Vec2 -> Vec3, Texture2D -> Float, Vec3 -> Lerp.t
    {
        MaterialGraph g = make_default_material_graph();
        MaterialNode v3{};
        v3.id = 3u; v3.kind = MaterialNodeKind::ConstantVec3; v3.name = "V3";
        g.nodes.push_back(v3);
        g.links.push_back({3u, "value", 2u, "Roughness"});
        STRATUM_EXPECT_FALSE(validate_material_graph(g).has_value());
    }
    {
        MaterialGraph g = make_default_material_graph();
        MaterialNode pan{};
        pan.id = 3u; pan.kind = MaterialNodeKind::UVPan; pan.name = "Pan";
        g.nodes.push_back(pan);
        g.links.clear();
        g.links.push_back({3u, "uv", 2u, "BaseColor"});
        STRATUM_EXPECT_FALSE(validate_material_graph(g).has_value());
    }
    {
        MaterialGraph g = make_default_material_graph();
        MaterialNode tex{};
        tex.id = 3u; tex.kind = MaterialNodeKind::TextureSample; tex.name = "Tex";
        g.nodes.push_back(tex);
        g.links.push_back({3u, "texture", 2u, "Metallic"});
        STRATUM_EXPECT_FALSE(validate_material_graph(g).has_value());
    }
    {
        MaterialGraph g = make_default_material_graph();
        MaterialNode v3{}; v3.id = 3u; v3.kind = MaterialNodeKind::ConstantVec3; v3.name = "V3";
        MaterialNode lr{}; lr.id = 4u; lr.kind = MaterialNodeKind::Lerp; lr.name = "L";
        g.nodes.push_back(v3); g.nodes.push_back(lr);
        g.links.push_back({3u, "value", 4u, "t"});
        STRATUM_EXPECT_FALSE(validate_material_graph(g).has_value());
    }

    // 4. Missing MasterPBR, duplicate MasterPBR, duplicate input links
    {
        MaterialGraph g = make_default_material_graph();
        g.nodes.pop_back(); // remove MasterPBR
        g.links.clear();
        STRATUM_EXPECT_FALSE(validate_material_graph(g).has_value());
    }
    {
        MaterialGraph g = make_default_material_graph();
        MaterialNode m2{}; m2.id = 99u; m2.kind = MaterialNodeKind::MasterPBR; m2.name = "Master2";
        g.nodes.push_back(m2);
        STRATUM_EXPECT_FALSE(validate_material_graph(g).has_value());
    }
    {
        MaterialGraph g = make_default_material_graph();
        MaterialNode c2{}; c2.id = 3u; c2.kind = MaterialNodeKind::ConstantColor; c2.name = "C2";
        g.nodes.push_back(c2);
        g.links.push_back({3u, "rgb", 2u, "BaseColor"}); // duplicate input pin
        STRATUM_EXPECT_FALSE(validate_material_graph(g).has_value());
    }

    // 5. Hostile NaN/Inf, future version, >4 unique textures, truncated DSL, trailing garbage
    {
        MaterialGraph g = make_default_material_graph();
        g.nodes[0].vec4_val.x = std::numeric_limits<float>::quiet_NaN();
        STRATUM_EXPECT_FALSE(validate_material_graph(g).has_value());
    }
    {
        STRATUM_EXPECT_FALSE(parse_stmat("material \"Trunc\" {\n  node 1 \"M\" { kind: MasterPBR }\n").has_value());
        STRATUM_EXPECT_FALSE(parse_stmat("material \"TruncNode\" {\n  node 1 \"M\" { kind: MasterPBR\n").has_value());
        STRATUM_EXPECT_FALSE(parse_stmat("material \"Extra\" {\n  node 1 \"M\" { kind: MasterPBR }\n} trailing_junk").has_value());
    }
    {
        MaterialGraph g = make_default_material_graph();
        g.version = kCurrentMaterialGraphVersion + 7u;
        auto res = validate_material_graph(g);
        STRATUM_EXPECT_FALSE(res.has_value());
        if (!res) {
            STRATUM_EXPECT_EQ(res.error().code, ErrorCode::Unsupported);
        }
    }
    {
        MaterialGraph g = make_default_material_graph();
        for (uint32_t i = 0; i < 5u; ++i) {
            MaterialNode t{};
            t.id = 10u + i; t.kind = MaterialNodeKind::TextureSample; t.name = std::format("T{}", i);
            t.texture_uri = std::format("tex_{}.png", i);
            g.nodes.push_back(t);
        }
        STRATUM_EXPECT_FALSE(compile_material_graph(g).has_value());
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(material_graph_glsl460_codegen_spirv_and_cpu_baking) {
    TempDirGuard tmp("stmat_codegen");
    const MaterialGraph g = make_all_nodes_graph("../assets/crystal.ppm");

    auto compiled = compile_material_graph(g);
    STRATUM_EXPECT_TRUE(compiled.has_value());
    if (compiled) {
        STRATUM_EXPECT_TRUE(compiled->graph_hash != 0ULL);
        STRATUM_EXPECT_TRUE(compiled->uses_time);
        STRATUM_EXPECT_TRUE(compiled->uses_fresnel);
        STRATUM_EXPECT_TRUE(compiled->uses_uv_pan);
        STRATUM_EXPECT_FALSE(compiled->alpha_blend);
        STRATUM_EXPECT_EQ(compiled->referenced_textures.size(), 1u);
        STRATUM_EXPECT_EQ(compiled->baked_material.albedo_tex, "../assets/crystal.ppm");
        STRATUM_EXPECT_NEAR(compiled->baked_material.roughness, 0.22f, 1e-4f);
        STRATUM_EXPECT_NEAR(compiled->baked_material.clearcoat, 0.9f, 1e-4f);
        STRATUM_EXPECT_TRUE(compiled->glsl_fragment_source.find("#version 460") != std::string::npos);
        STRATUM_EXPECT_TRUE(compiled->glsl_fragment_source.find("ubo.ambient_color.w") != std::string::npos);
        STRATUM_EXPECT_TRUE(compiled->glsl_fragment_source.find("out_velocity") != std::string::npos);
        STRATUM_EXPECT_TRUE(compiled->glsl_fragment_source.find("out_normal_roughness") != std::string::npos);

        // Non-bindless fallback transform
        const std::string fb = make_non_bindless_material_glsl(compiled->glsl_fragment_source);
        STRATUM_EXPECT_TRUE(fb.find("bindless_textures[64]") != std::string::npos);
        STRATUM_EXPECT_TRUE(fb.find("nonuniformEXT") == std::string::npos);

        // Alpha-blend single-output GLSL variant
        MaterialGraph g_blend = g;
        g_blend.alpha_mode = 2u;
        auto comp_blend = compile_material_graph(g_blend);
        STRATUM_EXPECT_TRUE(comp_blend.has_value());
        if (comp_blend) {
            STRATUM_EXPECT_TRUE(comp_blend->alpha_blend);
            STRATUM_EXPECT_TRUE(comp_blend->glsl_fragment_source.find("out_velocity") == std::string::npos);
        }

        // Wired Texture2D pin (TextureSample.texture -> TextureSample.tex) + signed Div + inverted Clamp
        MaterialGraph g_adv = make_default_material_graph("AdvOps");
        MaterialNode src_tex{};
        src_tex.id = 3u; src_tex.kind = MaterialNodeKind::TextureSample; src_tex.name = "SrcTex";
        src_tex.texture_uri = "../assets/crystal.ppm";
        MaterialNode dst_tex{};
        dst_tex.id = 4u; dst_tex.kind = MaterialNodeKind::TextureSample; dst_tex.name = "ReuseTex";
        MaterialNode div_neg{};
        div_neg.id = 5u; div_neg.kind = MaterialNodeKind::Math; div_neg.name = "DivNeg";
        div_neg.math_op = MaterialMathOp::Div; div_neg.float_val = -1.0f; div_neg.float_val2 = -2.0f;
        MaterialNode clamp_inv{};
        clamp_inv.id = 6u; clamp_inv.kind = MaterialNodeKind::Math; clamp_inv.name = "ClampInv";
        clamp_inv.math_op = MaterialMathOp::Clamp; clamp_inv.float_val = 0.35f; clamp_inv.float_val2 = 0.9f; clamp_inv.float_val3 = 0.2f;
        g_adv.nodes.push_back(src_tex);
        g_adv.nodes.push_back(dst_tex);
        g_adv.nodes.push_back(div_neg);
        g_adv.nodes.push_back(clamp_inv);
        g_adv.links.clear();
        g_adv.links.push_back({3u, "texture", 4u, "tex"});
        g_adv.links.push_back({4u, "rgb", 2u, "BaseColor"});
        g_adv.links.push_back({5u, "out", 2u, "Metallic"});
        g_adv.links.push_back({6u, "out", 2u, "Roughness"});
        auto comp_adv = compile_material_graph(g_adv);
        STRATUM_EXPECT_TRUE(comp_adv.has_value());
        if (comp_adv) {
            STRATUM_EXPECT_NEAR(comp_adv->baked_material.metallic, 0.5f, 1e-4f);
            STRATUM_EXPECT_NEAR(comp_adv->baked_material.roughness, 0.35f, 1e-4f);
            STRATUM_EXPECT_TRUE(comp_adv->glsl_fragment_source.find("n_4_tex = texture(") != std::string::npos);
            if (!find_glslc_executable().empty()) {
                auto adv_spv = compile_material_glsl_to_spv(comp_adv->glsl_fragment_source, "adv_ops.frag");
                STRATUM_EXPECT_TRUE(adv_spv.has_value());
            }
        }

        // If glslc is installed, verify real SPIR-V compilation & binary .spv roundtrip
        if (!find_glslc_executable().empty()) {
            auto spv = compile_material_glsl_to_spv(compiled->glsl_fragment_source, "all_nodes.frag");
            STRATUM_EXPECT_TRUE(spv.has_value());
            if (spv) {
                STRATUM_EXPECT_TRUE(spv->size() > 64u);
                STRATUM_EXPECT_EQ((*spv)[0], kSpirvMagicNumber);
                const fs::path spv_file = tmp.path / "all_nodes.stmat.spv";
                STRATUM_EXPECT_TRUE(save_spirv_words(spv_file, *spv).has_value());
                auto reloaded_spv = load_spirv_words(spv_file);
                STRATUM_EXPECT_TRUE(reloaded_spv.has_value());
                if (reloaded_spv) {
                    STRATUM_EXPECT_EQ(*reloaded_spv, *spv);
                }
            }

            auto fb_spv = compile_material_glsl_to_spv(fb, "all_nodes_fallback.frag");
            STRATUM_EXPECT_TRUE(fb_spv.has_value());

            if (comp_blend) {
                auto blend_spv = compile_material_glsl_to_spv(comp_blend->glsl_fragment_source, "blend.frag");
                STRATUM_EXPECT_TRUE(blend_spv.has_value());
            }
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(scene_prefab_assetdb_cooker_build_and_mcp_stmat_integration) {
    TempDirGuard tmp("stmat_pipeline");
    const fs::path proj = tmp.path / "project";
    const fs::path tex_path = proj / "assets" / "rune.ppm";
    const fs::path mat_path = proj / "materials" / "crystal.stmat";
    const fs::path scene_path = proj / "scenes" / "main.stscene";
    write_tiny_ppm(tex_path, 40u, 220u, 255u);

    const MaterialGraph graph = make_all_nodes_graph("../assets/rune.ppm");
    STRATUM_EXPECT_TRUE(save_stmat(mat_path, graph).has_value());

    SceneDocument doc{};
    doc.name = "MaterialScene";
    doc.cameras.push_back(SceneCamera{});
    doc.lights.push_back(SceneLight{});
    SceneEntity ent{};
    ent.name = "ArcaneOrb";
    ent.mesh = "proc://sphere";
    ent.material_graph_uri = "../materials/crystal.stmat";
    doc.entities.push_back(ent);
    STRATUM_EXPECT_TRUE(save_stscene(scene_path, doc).has_value());

    // 1. .stscene DSL & JSON roundtrip preserves material_graph_uri
    auto reloaded_scene = load_stscene(scene_path);
    STRATUM_EXPECT_TRUE(reloaded_scene.has_value());
    if (reloaded_scene) {
        STRATUM_EXPECT_EQ(reloaded_scene->entities.size(), 1u);
        STRATUM_EXPECT_EQ(reloaded_scene->entities[0].material_graph_uri, "../materials/crystal.stmat");
        auto from_j = scene_from_json(scene_to_json(*reloaded_scene));
        STRATUM_EXPECT_TRUE(from_j.has_value());
        if (from_j) {
            STRATUM_EXPECT_EQ(from_j->entities[0].material_graph_uri, "../materials/crystal.stmat");
        }
    }

    // 2. AssetDatabase classifies .stmat as AssetType::Material and tracks .stscene -> .stmat -> texture
    assets::AssetDatabase db;
    db.set_scene_dependency_extractor([](const fs::path& p) { return extract_scene_dependencies(p); });
    db.set_prefab_dependency_extractor([](const fs::path& p) { return extract_prefab_dependencies(p); });
    db.set_material_dependency_extractor([](const fs::path& p) { return extract_material_dependencies(p); });
    STRATUM_EXPECT_TRUE(db.scan(proj, true).has_value());

    const assets::AssetRecord* mat_rec = db.find_by_path(mat_path);
    const assets::AssetRecord* tex_rec = db.find_by_path(tex_path);
    const assets::AssetRecord* scn_rec = db.find_by_path(scene_path);
    STRATUM_EXPECT_TRUE(mat_rec != nullptr);
    STRATUM_EXPECT_TRUE(tex_rec != nullptr);
    STRATUM_EXPECT_TRUE(scn_rec != nullptr);
    if (mat_rec && tex_rec && scn_rec) {
        STRATUM_EXPECT_EQ(mat_rec->type, assets::AssetType::Material);
        const auto mat_deps = db.dependencies_of(mat_rec->uuid, false);
        STRATUM_EXPECT_EQ(mat_deps.size(), 1u);
        STRATUM_EXPECT_EQ(mat_deps[0], tex_rec->uuid);

        const auto scn_trans_deps = db.dependencies_of(scn_rec->uuid, true);
        bool saw_mat = false;
        bool saw_tex = false;
        for (const auto& u : scn_trans_deps) {
            if (u == mat_rec->uuid) saw_mat = true;
            if (u == tex_rec->uuid) saw_tex = true;
        }
        STRATUM_EXPECT_TRUE(saw_mat);
        STRATUM_EXPECT_TRUE(saw_tex);
    }

    // 3. StagedScene loads .stmat, resolves referenced textures, and rolls back atomically on broken .stmat
    {
        assets::AssetRegistry reg;
        reg.set_asset_database(&db);
        auto staged = StagedScene::stage_file(scene_path, reg, true);
        STRATUM_EXPECT_TRUE(staged.has_value());
        ecs::World w;
        auto emap = staged->commit_instantiate(w);
        STRATUM_EXPECT_TRUE(emap.has_value());
        if (emap) {
            const ecs::Entity e = emap->entities.at("ArcaneOrb");
            const auto* mc = w.get<ecs::MaterialComponent>(e);
            STRATUM_EXPECT_TRUE(mc != nullptr);
            if (mc) {
                STRATUM_EXPECT_EQ(mc->custom_material_id, compute_material_graph_hash(graph));
                STRATUM_EXPECT_TRUE(mc->albedo_tex_id != 0ULL);
                STRATUM_EXPECT_NEAR(mc->roughness, 0.22f, 1e-4f);
                STRATUM_EXPECT_NEAR(mc->clearcoat, 0.9f, 1e-4f);
            }
            STRATUM_EXPECT_EQ(emap->material_graph_bindings.size(), 1u);
        }

        // Broken scene referencing missing .stmat fails cleanly with zero leaked assets
        const size_t tex_before = reg.texture_count();
        SceneDocument bad_doc = doc;
        bad_doc.entities[0].material_graph_uri = "../materials/does_not_exist.stmat";
        auto bad_staged = StagedScene::stage_document(bad_doc, reg, scene_path.parent_path(), true);
        STRATUM_EXPECT_FALSE(bad_staged.has_value());
        STRATUM_EXPECT_EQ(reg.texture_count(), tex_before);
    }

    // 4. Relocatable `stratum build` packs .stmat, its referenced .sttex, and precompiled .stmat.spv!
    const fs::path dist_dir = tmp.path / "dist";
    const fs::path moved_dir = tmp.path / "relocated_bundle";
    cli::BuildOptions bopts{};
    bopts.out_dir = dist_dir;
    bopts.cache_dir = tmp.path / "build_cache";
    STRATUM_EXPECT_TRUE(cli::cmd_build(scene_path, bopts).has_value());

    // Delete original source project AND move dist -> relocated_bundle to prove 100% relocatability!
    std::error_code ec;
    fs::rename(dist_dir, moved_dir, ec);
    STRATUM_EXPECT_FALSE(ec);
    fs::remove_all(proj, ec);

    bool found_stmat = false;
    bool found_spv = false;
    bool found_sttex = false;
    for (const auto& entry : fs::directory_iterator(moved_dir / "assets")) {
        const std::string fn = entry.path().filename().string();
        if (fn.ends_with(".stmat")) found_stmat = true;
        if (fn.ends_with(".stmat.spv")) found_spv = true;
        if (fn.ends_with(".sttex")) found_sttex = true;
    }
    STRATUM_EXPECT_TRUE(found_stmat);
    STRATUM_EXPECT_TRUE(found_sttex);
    if (!find_glslc_executable().empty()) {
        STRATUM_EXPECT_TRUE(found_spv);
    }

    // Relocated bundle stages cleanly via StagedScene with zero dangling paths
    {
        assets::AssetRegistry reg2;
        auto staged2 = StagedScene::stage_file(moved_dir / "main.stscene", reg2, true);
        STRATUM_EXPECT_TRUE(staged2.has_value());
        ecs::World w2;
        auto emap2 = staged2->commit_instantiate(w2);
        STRATUM_EXPECT_TRUE(emap2.has_value());
        if (emap2) {
            const auto* mc = w2.get<ecs::MaterialComponent>(emap2->entities.at("ArcaneOrb"));
            STRATUM_EXPECT_TRUE(mc != nullptr && mc->custom_material_id != 0ULL && mc->albedo_tex_id != 0ULL);
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(modify_material_graph_command_undo_redo_and_merge) {
    MaterialGraph live_graph = make_default_material_graph("EditableMat");
    const MaterialGraph initial = live_graph;

    editor::UndoStack stack;
    editor::EditorCommandContext ctx{};

    int callback_count = 0;
    auto on_apply = [&](const MaterialGraph& g) -> Status {
        ++callback_count;
        return validate_material_graph(g);
    };

    // 1. Coalesced drag edits with same merge token collapse into 1 undo step
    const uint64_t tok = stack.begin_merge_group();
    MaterialGraph step1 = live_graph;
    step1.nodes[0].pos = {150.0f, 180.0f};
    STRATUM_EXPECT_TRUE(stack.execute_and_push(
        std::make_unique<editor::ModifyMaterialGraphCommand>(
            &live_graph, live_graph, step1, "Move Node", tok, on_apply), ctx).has_value());

    MaterialGraph step2 = live_graph;
    step2.nodes[0].pos = {240.0f, 220.0f};
    STRATUM_EXPECT_TRUE(stack.execute_and_push(
        std::make_unique<editor::ModifyMaterialGraphCommand>(
            &live_graph, live_graph, step2, "Move Node", tok, on_apply), ctx).has_value());
    stack.end_merge_group();

    STRATUM_EXPECT_EQ(stack.undo_count(), 1u);
    STRATUM_EXPECT_NEAR(live_graph.nodes[0].pos.x, 240.0f, 1e-4f);

    // 2. Rejecting cyclic graph leaves live_graph and undo stack untouched
    MaterialGraph cyclic = live_graph;
    MaterialNode m{}; m.id = 9u; m.kind = MaterialNodeKind::Math; m.name = "BadCycle";
    cyclic.nodes.push_back(m);
    cyclic.links.push_back({9u, "out", 9u, "a"});
    STRATUM_EXPECT_FALSE(stack.execute_and_push(
        std::make_unique<editor::ModifyMaterialGraphCommand>(
            &live_graph, live_graph, cyclic, "Bad Cycle", 0u, on_apply), ctx).has_value());
    STRATUM_EXPECT_EQ(stack.undo_count(), 1u);
    STRATUM_EXPECT_EQ(live_graph, step2);

    // 3. Undo & Redo exact restoration
    STRATUM_EXPECT_TRUE(stack.undo(ctx).has_value());
    STRATUM_EXPECT_EQ(live_graph, initial);
    STRATUM_EXPECT_TRUE(stack.redo(ctx).has_value());
    STRATUM_EXPECT_EQ(live_graph, step2);
    STRATUM_EXPECT_TRUE(callback_count >= 4);

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(material_graph_regressions_srgb_slots_normal_strength_zero_and_finite_baking) {
    TempDirGuard tmp("stmat_regressions");

    // 1. Regression #2: TextureSample sRGB flag preserved per assigned slot regardless of node order
    const fs::path nrm_tex = tmp.path / "assets" / "nrm.ppm";
    const fs::path alb_tex = tmp.path / "assets" / "alb.ppm";
    const fs::path mat_path = tmp.path / "materials" / "ordered_srgb.stmat";
    const fs::path scene_path = tmp.path / "scenes" / "ordered_srgb.stscene";
    write_tiny_ppm(nrm_tex, 128u, 128u, 255u);
    write_tiny_ppm(alb_tex, 200u, 80u, 40u);

    {
        MaterialGraph g{};
        g.name = "OrderedSrgb";
        MaterialNode n0{};
        n0.id = 1u; n0.kind = MaterialNodeKind::TextureSample; n0.name = "NormalTex";
        n0.texture_uri = "../assets/nrm.ppm"; n0.texture_srgb = false; // slot 0 MUST stay linear!
        MaterialNode n1{};
        n1.id = 2u; n1.kind = MaterialNodeKind::TextureSample; n1.name = "AlbedoTex";
        n1.texture_uri = "../assets/alb.ppm"; n1.texture_srgb = true;  // slot 1 MUST stay sRGB!
        MaterialNode nm{};
        nm.id = 3u; nm.kind = MaterialNodeKind::NormalMap; nm.name = "FlatNormal";
        nm.float_val = 0.0f; // Regression #4: explicit 0.0 MUST NOT be overridden to 1.0!
        MaterialNode mp{};
        mp.id = 4u; mp.kind = MaterialNodeKind::MasterPBR; mp.name = "Master";
        g.nodes = {n0, n1, nm, mp};
        g.links = {
            {1u, "rgb", 3u, "color"},
            {3u, "normal", 4u, "Normal"},
            {2u, "rgb", 4u, "BaseColor"},
        };
        STRATUM_EXPECT_TRUE(save_stmat(mat_path, g).has_value());

        auto comp = compile_material_graph(g);
        STRATUM_EXPECT_TRUE(comp.has_value());
        if (comp) {
            STRATUM_EXPECT_EQ(comp->texture_slot_uris[0], "../assets/nrm.ppm");
            STRATUM_EXPECT_FALSE(comp->texture_slot_srgb[0]);
            STRATUM_EXPECT_EQ(comp->texture_slot_uris[1], "../assets/alb.ppm");
            STRATUM_EXPECT_TRUE(comp->texture_slot_srgb[1]);
            STRATUM_EXPECT_TRUE(comp->glsl_fragment_source.find("n_3_nrm_raw.xy * (0.0)") != std::string::npos);
        }

        // Stage through StagedScene and verify AssetRegistry honored each slot's srgb flag!
        SceneDocument doc{};
        doc.name = "SrgbScene";
        doc.cameras.push_back(SceneCamera{});
        SceneEntity e{};
        e.name = "TestOrb";
        e.mesh = "proc://sphere";
        e.material_graph_uri = "../materials/ordered_srgb.stmat";
        doc.entities.push_back(e);
        STRATUM_EXPECT_TRUE(save_stscene(scene_path, doc).has_value());

        assets::AssetRegistry reg;
        auto staged = StagedScene::stage_file(scene_path, reg, true);
        STRATUM_EXPECT_TRUE(staged.has_value());
        ecs::World w;
        auto emap = staged->commit_instantiate(w);
        STRATUM_EXPECT_TRUE(emap.has_value());
        if (emap) {
            const auto* mc = w.get<ecs::MaterialComponent>(emap->entities.at("TestOrb"));
            STRATUM_EXPECT_TRUE(mc != nullptr);
            if (mc) {
                const auto* t0 = reg.get_texture(mc->albedo_tex_id);
                const auto* t1 = reg.get_texture(mc->normal_tex_id);
                STRATUM_EXPECT_TRUE(t0 != nullptr && !t0->srgb);
                STRATUM_EXPECT_TRUE(t1 != nullptr && t1->srgb);
            }
        }
    }

    // 2. Regression #4: NormalMap strength defaults to 1.0 when omitted in DSL, but preserves explicit 0.0
    {
        auto g_zero = parse_stmat(R"stmat(
material "ZeroNorm" {
  version: 1
  node 1 "NM" { kind: NormalMap, strength: 0.0 }
  node 2 "M" { kind: MasterPBR }
  link 1.normal -> 2.Normal
}
)stmat");
        STRATUM_EXPECT_TRUE(g_zero.has_value());
        if (g_zero) {
            STRATUM_EXPECT_NEAR(g_zero->nodes[0].float_val, 0.0f, 1e-6f);
            auto c = compile_material_graph(*g_zero);
            STRATUM_EXPECT_TRUE(c.has_value());
            if (c) {
                STRATUM_EXPECT_TRUE(c->glsl_fragment_source.find("n_1_nrm_raw.xy * (0.0)") != std::string::npos);
            }
        }

        auto g_def = parse_stmat(R"stmat(
material "DefNorm" {
  version: 1
  node 1 "NM" { kind: NormalMap }
  node 2 "M" { kind: MasterPBR }
  link 1.normal -> 2.Normal
}
)stmat");
        STRATUM_EXPECT_TRUE(g_def.has_value());
        if (g_def) {
            STRATUM_EXPECT_NEAR(g_def->nodes[0].float_val, 1.0f, 1e-6f);
            auto c = compile_material_graph(*g_def);
            STRATUM_EXPECT_TRUE(c.has_value());
            if (c) {
                STRATUM_EXPECT_TRUE(c->glsl_fragment_source.find("n_1_nrm_raw.xy * (1.0)") != std::string::npos);
            }
        }
    }

    // 3. Regression #5: Overflowing CPU-folded math (1e38 / 0.0) sanitizes to finite baked_material
    {
        MaterialGraph g{};
        g.name = "FiniteBake";
        MaterialNode big{};
        big.id = 1u; big.kind = MaterialNodeKind::ConstantFloat; big.name = "Huge"; big.float_val = 1.0e38f;
        MaterialNode div{};
        div.id = 2u; div.kind = MaterialNodeKind::Math; div.name = "DivZero";
        div.math_op = MaterialMathOp::Div; div.float_val2 = 0.0f;
        MaterialNode master{};
        master.id = 3u; master.kind = MaterialNodeKind::MasterPBR; master.name = "Master";
        g.nodes = {big, div, master};
        g.links = {
            {1u, "value", 2u, "a"},
            {2u, "out", 3u, "BaseColor"},
            {2u, "out", 3u, "Emissive"},
        };
        auto comp = compile_material_graph(g);
        STRATUM_EXPECT_TRUE(comp.has_value());
        if (comp) {
            const SceneMaterial& bm = comp->baked_material;
            STRATUM_EXPECT_TRUE(std::isfinite(bm.albedo.x) && std::isfinite(bm.albedo.y) &&
                                std::isfinite(bm.albedo.z) && std::isfinite(bm.albedo.w));
            STRATUM_EXPECT_TRUE(std::isfinite(bm.emissive));
            STRATUM_EXPECT_TRUE(std::isfinite(bm.metallic));
            STRATUM_EXPECT_TRUE(std::isfinite(bm.roughness));
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

int main() {
    const int rc = stratum::run_all_tests();
    if (stratum::MemoryTracker::total_live_bytes() != 0ULL) {
        std::fprintf(stderr, "Memory leak detected at teardown: %llu bytes live\n",
                     static_cast<unsigned long long>(stratum::MemoryTracker::total_live_bytes()));
        return 1;
    }
    return rc;
}
