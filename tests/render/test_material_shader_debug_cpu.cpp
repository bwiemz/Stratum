#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/mcp/authoring_api.hpp"
#include "stratum/rhi/debug_view.hpp"
#include "stratum/rhi/shader_cache.hpp"
#include "stratum/rhi/shader_inspector.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/scene/material_graph.hpp"
#include "stratum/test/test_harness.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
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

// Builds a rich .stmat v2 graph exercising EVERY new procedural, UV, geometry, math,
// runtime parameter, and extended MasterPBR output pin!
MaterialGraph make_full_v2_material_graph() {
    MaterialGraph g{};
    g.version = kCurrentMaterialGraphVersion;
    g.name = "Rank11FullV2Showcase";
    g.alpha_mode = 0u;
    g.alpha_cutoff = 0.5f;

    auto add_node = [&](MaterialNode n) { g.nodes.push_back(std::move(n)); };

    MaterialNode n1{}; n1.id = 1u; n1.kind = MaterialNodeKind::Time; n1.name = "Time";
    MaterialNode n2{}; n2.id = 2u; n2.kind = MaterialNodeKind::UvPanner; n2.name = "Panner";
    n2.vec2_val = {0.15f, -0.10f}; n2.vec2_val2 = {2.0f, 2.0f};
    MaterialNode n3{}; n3.id = 3u; n3.kind = MaterialNodeKind::UvRotator; n3.name = "Rotator";
    n3.float_val = 0.35f; n3.float_val2 = 0.20f; n3.vec2_val = {0.5f, 0.5f};

    MaterialNode n4{}; n4.id = 4u; n4.kind = MaterialNodeKind::ValueNoise; n4.name = "ValNoise";
    n4.float_val = 6.0f;
    MaterialNode n5{}; n5.id = 5u; n5.kind = MaterialNodeKind::FbmNoise; n5.name = "Fbm";
    n5.float_val = 4.0f; n5.float_val2 = 2.1f; n5.float_val3 = 0.55f; n5.noise_octaves = 5u;
    MaterialNode n6{}; n6.id = 6u; n6.kind = MaterialNodeKind::VoronoiNoise; n6.name = "Voronoi";
    n6.float_val = 5.0f; n6.float_val2 = 0.85f;

    MaterialNode n7{}; n7.id = 7u; n7.kind = MaterialNodeKind::TriplanarSample; n7.name = "Triplanar";
    n7.texture_uri = "tex://checker"; n7.texture_srgb = true; n7.float_val = 1.5f; n7.float_val2 = 4.0f;
    MaterialNode n8{}; n8.id = 8u; n8.kind = MaterialNodeKind::ParallaxBump; n8.name = "Parallax";
    n8.texture_uri = "tex://brick_normal"; n8.texture_srgb = false; n8.float_val = 0.03f; n8.float_val2 = 2.5f; n8.noise_octaves = 6u;

    MaterialNode n9{}; n9.id = 9u; n9.kind = MaterialNodeKind::VertexColor; n9.name = "VtxCol";
    MaterialNode n10{}; n10.id = 10u; n10.kind = MaterialNodeKind::WorldPos; n10.name = "WPos";
    MaterialNode n11{}; n11.id = 11u; n11.kind = MaterialNodeKind::WorldNormal; n11.name = "WNrm";
    MaterialNode n12{}; n12.id = 12u; n12.kind = MaterialNodeKind::ViewDir; n12.name = "VDir";
    MaterialNode n13{}; n13.id = 13u; n13.kind = MaterialNodeKind::DepthFade; n13.name = "DepthFade";
    n13.float_val = 4.0f; n13.float_val2 = 0.25f;

    MaterialNode n14{}; n14.id = 14u; n14.kind = MaterialNodeKind::Smoothstep; n14.name = "Smooth";
    n14.float_val = 0.15f; n14.float_val2 = 0.85f; n14.float_val3 = 0.5f;
    MaterialNode n15{}; n15.id = 15u; n15.kind = MaterialNodeKind::Remap; n15.name = "RemapRough";
    n15.float_val = 0.0f; n15.float_val2 = 1.0f; n15.vec2_val = {0.12f, 0.78f}; n15.float_val3 = 0.5f; n15.clamp_output = true;
    MaterialNode n16{}; n16.id = 16u; n16.kind = MaterialNodeKind::OneMinus; n16.name = "InvEdge";
    MaterialNode n17{}; n17.id = 17u; n17.kind = MaterialNodeKind::Saturate; n17.name = "SatCoat";

    MaterialNode n18{}; n18.id = 18u; n18.kind = MaterialNodeKind::ScalarParam; n18.name = "AnisoParam";
    n18.param_name = "AnisoStrength"; n18.float_val = 0.55f;
    MaterialNode n19{}; n19.id = 19u; n19.kind = MaterialNodeKind::Vec3Param; n19.name = "SheenColParam";
    n19.param_name = "SheenTint"; n19.vec3_val = {0.95f, 0.78f, 0.52f};
    MaterialNode n20{}; n20.id = 20u; n20.kind = MaterialNodeKind::ColorParam; n20.name = "BaseTintParam";
    n20.param_name = "BaseTint"; n20.vec4_val = {0.22f, 0.65f, 0.94f, 1.0f};
    MaterialNode n21{}; n21.id = 21u; n21.kind = MaterialNodeKind::Fresnel; n21.name = "RimFresnel";
    n21.float_val = 2.5f; n21.float_val2 = 0.08f;

    MaterialNode n22{}; n22.id = 22u; n22.kind = MaterialNodeKind::Lerp; n22.name = "AlbedoMix";
    MaterialNode n23{}; n23.id = 23u; n23.kind = MaterialNodeKind::Math; n23.name = "TintMul";
    n23.math_op = MaterialMathOp::Mul;
    MaterialNode n24{}; n24.id = 24u; n24.kind = MaterialNodeKind::Math; n24.name = "EmissiveScale";
    n24.math_op = MaterialMathOp::Mul; n24.float_val2 = 0.85f;

    MaterialNode n25{}; n25.id = 25u; n25.kind = MaterialNodeKind::MasterPBR; n25.name = "Master";
    n25.master_metallic = 0.25f;
    n25.master_roughness = 0.30f;
    n25.master_clearcoat = 0.85f;
    n25.master_clearcoat_roughness = 0.08f;
    n25.master_sheen = 0.45f;
    n25.master_sheen_roughness = 0.35f;
    n25.master_subsurface = 0.30f;
    n25.master_subsurface_color = {0.35f, 0.82f, 1.0f};
    n25.master_anisotropy = 0.40f;

    add_node(n1); add_node(n2); add_node(n3); add_node(n4); add_node(n5);
    add_node(n6); add_node(n7); add_node(n8); add_node(n9); add_node(n10);
    add_node(n11); add_node(n12); add_node(n13); add_node(n14); add_node(n15);
    add_node(n16); add_node(n17); add_node(n18); add_node(n19); add_node(n20);
    add_node(n21); add_node(n22); add_node(n23); add_node(n24); add_node(n25);

    g.links = {
        {1u,  "time",     2u,  "time"},
        {2u,  "uv",       3u,  "uv"},
        {3u,  "uv",       4u,  "uv"},
        {3u,  "uv",       5u,  "uv"},
        {3u,  "uv",       6u,  "uv"},
        {3u,  "uv",       8u,  "uv"},
        {10u, "xyz",      7u,  "world_pos"},
        {11u, "xyz",      7u,  "world_normal"},
        {5u,  "value",    14u, "x"},
        {14u, "out",      15u, "x"},
        {6u,  "edge",     16u, "x"},
        {4u,  "value",    17u, "x"},
        {7u,  "rgb",      22u, "a"},
        {20u, "rgb",      22u, "b"},
        {14u, "out",      22u, "t"},
        {22u, "out",      23u, "a"},
        {9u,  "rgb",      23u, "b"},
        {23u, "out",      25u, "BaseColor"},
        {15u, "out",      25u, "Roughness"},
        {8u,  "normal",   25u, "Normal"},
        {17u, "out",      25u, "Clearcoat"},
        {13u, "value",    25u, "ClearcoatRoughness"},
        {19u, "value",    25u, "SheenColor"},
        {12u, "ndotv",    25u, "SheenRoughness"},
        {16u, "out",      25u, "SubsurfaceWeight"},
        {20u, "rgb",      25u, "SubsurfaceColor"},
        {18u, "value",    25u, "Anisotropy"},
        {20u, "rgb",      24u, "a"},
        {21u, "value",    24u, "b"},
        {24u, "out",      25u, "Emissive"},
    };
    return g;
}

// Minimal valid synthetic SPIR-V binary builder for pure-CPU SPIR-V complexity & disassembler tests
std::vector<uint32_t> build_synthetic_fragment_spv(uint32_t extra_alu_ops,
                                                   uint32_t extra_tex_fetches,
                                                   uint32_t extra_branches) {
    std::vector<uint32_t> w;
    auto emit = [&](uint16_t op, std::initializer_list<uint32_t> ops) {
        w.push_back((static_cast<uint32_t>(ops.size() + 1u) << 16u) | op);
        for (uint32_t v : ops) w.push_back(v);
    };
    auto emit_str = [&](uint16_t op, std::initializer_list<uint32_t> prefix, std::string_view s) {
        const size_t str_words = (s.size() + 4u) / 4u;
        w.push_back((static_cast<uint32_t>(prefix.size() + str_words + 1u) << 16u) | op);
        for (uint32_t v : prefix) w.push_back(v);
        for (size_t i = 0u; i < str_words; ++i) {
            uint32_t packed = 0u;
            for (size_t b = 0u; b < 4u; ++b) {
                const size_t ci = i * 4u + b;
                if (ci < s.size()) {
                    packed |= static_cast<uint32_t>(static_cast<unsigned char>(s[ci])) << (b * 8u);
                }
            }
            w.push_back(packed);
        }
    };

    const uint32_t id_bound = 200u + extra_alu_ops + extra_tex_fetches + extra_branches * 2u;
    w.push_back(0x07230203u); // Magic
    w.push_back(0x00010500u); // SPIR-V 1.5
    w.push_back(0x000D000Bu); // Generator
    w.push_back(id_bound);
    w.push_back(0u);

    emit(17u, {1u}); // OpCapability Shader
    emit_str(11u, {1u}, "GLSL.std.450"); // OpExtInstImport %1 "GLSL.std.450"
    emit(14u, {0u, 1u}); // OpMemoryModel Logical GLSL450
    emit_str(15u, {4u, 4u}, "main"); // OpEntryPoint Fragment %4 "main"
    emit_str(5u, {4u}, "main");
    emit(19u, {2u}); // OpTypeVoid %2
    emit(33u, {3u, 2u}); // OpTypeFunction %3 %2
    emit(22u, {5u, 32u}); // OpTypeFloat %5 32
    emit(23u, {6u, 5u, 4u}); // OpTypeVector %6 %5 4
    emit(20u, {7u}); // OpTypeBool %7
    emit(43u, {5u, 8u, 0x3F800000u}); // OpConstant %5 %8 1.0
    emit(41u, {7u, 9u}); // OpConstantTrue %7 %9

    // Function main
    emit(54u, {2u, 4u, 0u, 3u}); // OpFunction
    emit(248u, {10u});           // OpLabel
    uint32_t next_id = 20u;
    for (uint32_t i = 0u; i < extra_alu_ops; ++i) {
        emit(129u, {5u, next_id++, 8u, 8u}); // OpFAdd
    }
    // 2 SFU ops (Sin=13, Pow=26) via GLSL.std.450
    emit(12u, {5u, next_id++, 1u, 13u, 8u});
    emit(12u, {5u, next_id++, 1u, 26u, 8u, 8u});
    for (uint32_t i = 0u; i < extra_tex_fetches; ++i) {
        emit(87u, {6u, next_id++, 8u, 8u}); // OpImageSampleImplicitLod
    }
    for (uint32_t i = 0u; i < extra_branches; ++i) {
        const uint32_t lbl = next_id++;
        emit(247u, {lbl, 0u});             // OpSelectionMerge
        emit(250u, {9u, lbl, lbl});        // OpBranchConditional
        emit(248u, {lbl});                 // OpLabel
    }
    emit(253u, {}); // OpReturn
    emit(56u, {});  // OpFunctionEnd
    return w;
}

} // namespace

STRATUM_TEST(stmat_v2_all_nodes_roundtrip_and_v1_backward_compat) {
    TempDirGuard tmp("mat_v2_rt");
    const MaterialGraph orig = make_full_v2_material_graph();

    STRATUM_EXPECT_TRUE(validate_material_graph(orig).has_value());
    const uint64_t h0 = compute_material_graph_hash(orig);
    STRATUM_EXPECT_TRUE(h0 != 0ULL);

    // 1. .stmat v2 DSL round-trip
    const fs::path stmat_p = tmp.path / "full_v2.stmat";
    STRATUM_EXPECT_TRUE(save_stmat(stmat_p, orig).has_value());
    auto from_dsl = load_stmat(stmat_p);
    STRATUM_EXPECT_TRUE(from_dsl.has_value());
    if (from_dsl) {
        STRATUM_EXPECT_EQ(*from_dsl, orig);
        STRATUM_EXPECT_EQ(compute_material_graph_hash(*from_dsl), h0);
    }

    // 2. JSON round-trip
    const JsonValue j = material_graph_to_json(orig);
    auto from_json = material_graph_from_json(j);
    STRATUM_EXPECT_TRUE(from_json.has_value());
    if (from_json) {
        STRATUM_EXPECT_EQ(*from_json, orig);
        STRATUM_EXPECT_EQ(compute_material_graph_hash(*from_json), h0);
    }

    // 3. Compilation flags & extended MasterPBR + parameter slots
    auto comp = compile_material_graph(orig);
    STRATUM_EXPECT_TRUE(comp.has_value());
    if (comp) {
        STRATUM_EXPECT_TRUE(comp->uses_time);
        STRATUM_EXPECT_TRUE(comp->uses_fresnel);
        STRATUM_EXPECT_TRUE(comp->uses_uv_pan);
        STRATUM_EXPECT_TRUE(comp->uses_parameters);
        STRATUM_EXPECT_TRUE(comp->uses_triplanar);
        STRATUM_EXPECT_TRUE(comp->uses_parallax);
        STRATUM_EXPECT_TRUE(comp->uses_procedural_noise);
        STRATUM_EXPECT_TRUE(comp->uses_anisotropy);
        STRATUM_EXPECT_EQ(comp->parameter_slots.size(), 3u);
        STRATUM_EXPECT_TRUE(comp->glsl_fragment_source.find("mg_value_noise") != std::string::npos);
        STRATUM_EXPECT_TRUE(comp->glsl_fragment_source.find("mg_fbm_noise") != std::string::npos);
        STRATUM_EXPECT_TRUE(comp->glsl_fragment_source.find("mg_voronoi_noise") != std::string::npos);
        STRATUM_EXPECT_TRUE(comp->glsl_fragment_source.find("distribution_ggx_aniso") != std::string::npos);
        STRATUM_EXPECT_TRUE(comp->glsl_fragment_source.find("mat_params[in_material_id * kMaterialParamStride") != std::string::npos);
        STRATUM_EXPECT_TRUE(comp->glsl_fragment_source.find("float mg_sheen_roughness") != std::string::npos);
        STRATUM_EXPECT_TRUE(comp->glsl_fragment_source.find("float mg_anisotropy") != std::string::npos);
    }

    // 4. 100% backward compatibility with existing v1 materials in repo + legacy Subsurface pin alias
    const fs::path src_dir(STRATUM_SOURCE_DIR);
    const fs::path builtin_v1_files[] = {
        src_dir / "tests/golden/materials/golden_crystal.stmat",
        src_dir / "samples/stratum_demo/materials/arcane_crystal.stmat",
    };
    for (const fs::path& p : builtin_v1_files) {
        if (!fs::exists(p)) continue;
        auto g1 = load_stmat(p);
        STRATUM_EXPECT_TRUE(g1.has_value());
        if (g1) {
            STRATUM_EXPECT_EQ(g1->version, 1u);
            auto c1 = compile_material_graph(*g1);
            STRATUM_EXPECT_TRUE(c1.has_value());
            if (c1) {
                STRATUM_EXPECT_FALSE(c1->uses_anisotropy);
                STRATUM_EXPECT_FALSE(c1->uses_parameters);
            }
            const std::string rt1 = format_stmat(*g1);
            auto g1_rt = parse_stmat(rt1);
            STRATUM_EXPECT_TRUE(g1_rt.has_value());
            if (g1_rt) {
                STRATUM_EXPECT_EQ(*g1_rt, *g1);
            }
        }
    }
    // Plugin-extended v1 materials (Aether Citadel + Solaris Vanguard) must parse and round-trip losslessly
    const fs::path plugin_v1_files[] = {
        src_dir / "samples/aether_citadel/materials/aether_relic.stmat",
        src_dir / "samples/solaris_vanguard/materials/solaris_shield.stmat",
    };
    for (const fs::path& p : plugin_v1_files) {
        if (!fs::exists(p)) continue;
        auto gp = load_stmat(p);
        STRATUM_EXPECT_TRUE(gp.has_value());
        if (gp) {
            STRATUM_EXPECT_EQ(gp->version, 1u);
            const std::string rtp = format_stmat(*gp);
            auto gp_rt = parse_stmat(rtp);
            STRATUM_EXPECT_TRUE(gp_rt.has_value());
            if (gp_rt) {
                STRATUM_EXPECT_EQ(*gp_rt, *gp);
            }
        }
    }

    // Legacy "Subsurface" pin alias continues working cleanly
    auto legacy_sub = parse_stmat(R"stmat(
material "LegacySubsurfacePin" {
  version: 1
  node 1 "SubVal" { kind: ConstantFloat, value: 0.6 }
  node 2 "Master" { kind: MasterPBR }
  link 1.value -> 2.Subsurface
}
)stmat");
    STRATUM_EXPECT_TRUE(legacy_sub.has_value());
    if (legacy_sub) {
        auto csub = compile_material_graph(*legacy_sub);
        STRATUM_EXPECT_TRUE(csub.has_value());
        if (csub) {
            STRATUM_EXPECT_NEAR(csub->baked_material.subsurface, 0.6f, 1e-4f);
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(material_line_map_provenance_and_error_attribution) {
    const MaterialGraph g = make_full_v2_material_graph();
    auto comp = compile_material_graph(g);
    STRATUM_EXPECT_TRUE(comp.has_value());
    if (!comp) return;

    STRATUM_EXPECT_TRUE(comp->line_map.size() >= g.nodes.size());

    // Every single authored node MUST have an exact GLSL line span matching its `// @node:<id>:<name>` comment
    std::vector<std::string_view> lines;
    {
        const std::string& src = comp->glsl_fragment_source;
        size_t p = 0u;
        while (p < src.size()) {
            size_t eol = src.find('\n', p);
            if (eol == std::string::npos) eol = src.size();
            lines.emplace_back(src.data() + p, eol - p);
            p = (eol < src.size()) ? (eol + 1u) : src.size();
        }
    }

    uint32_t voronoi_line = 0u;
    for (const MaterialNode& n : g.nodes) {
        bool found = false;
        for (const MaterialLineMapEntry& e : comp->line_map) {
            if (e.node_id == n.id) {
                found = true;
                STRATUM_EXPECT_EQ(e.node_name, n.name);
                STRATUM_EXPECT_TRUE(e.glsl_line_start >= 1u);
                STRATUM_EXPECT_TRUE(e.glsl_line_end >= e.glsl_line_start);
                STRATUM_EXPECT_TRUE(e.glsl_line_end <= lines.size());
                const std::string expected_tag = std::format("// @node:{}:{}", n.id, n.name);
                STRATUM_EXPECT_TRUE(lines[e.glsl_line_start - 1u].find(expected_tag) != std::string_view::npos);
                const auto* hit = find_material_node_for_glsl_line(*comp, e.glsl_line_start);
                STRATUM_EXPECT_TRUE(hit != nullptr && hit->node_id == n.id);
                if (n.id == 6u) {
                    voronoi_line = e.glsl_line_end;
                }
                break;
            }
        }
        STRATUM_EXPECT_TRUE(found);
    }
    STRATUM_EXPECT_TRUE(voronoi_line > 0u);

    // Structured error-to-node attribution on both glslc and glslang error formats
    const std::string fake_stderr = std::format(
        "/tmp/custom_mat.frag:{}: error: 'undeclared_sym' : undeclared identifier\n"
        "/tmp/custom_mat.frag:{}: warning: implicit narrowing conversion\n"
        "ERROR: 0:{}: syntax error near ';'\n",
        voronoi_line, voronoi_line, voronoi_line);
    const auto diags = parse_glslc_diagnostics(fake_stderr, comp->line_map);
    STRATUM_EXPECT_EQ(diags.size(), 3u);
    STRATUM_EXPECT_EQ(diags[0].node_id, 6u);
    STRATUM_EXPECT_EQ(diags[0].node_name, std::string("Voronoi"));
    STRATUM_EXPECT_EQ(diags[0].glsl_line, voronoi_line);
    STRATUM_EXPECT_EQ(diags[0].severity, MaterialDiagnosticSeverity::Error);
    STRATUM_EXPECT_EQ(diags[1].severity, MaterialDiagnosticSeverity::Warning);
    STRATUM_EXPECT_EQ(diags[2].node_id, 6u);

    // Real glslc failure attribution through a deliberately broken Custom node
    if (!find_glslc_executable().empty()) {
        CustomMaterialNodeRegistry local_reg;
        local_reg.register_node("BrokenGlslNode", [](const CustomMaterialNodeEvalInput&) -> Result<CustomMaterialNodeEvalOutput> {
            CustomMaterialNodeEvalOutput o{};
            o.glsl_expr = "this_identifier_does_not_exist_999 * vec3(1.0)";
            o.output_type = MaterialPinType::Vec3;
            return o;
        });

        MaterialGraph broken = make_default_material_graph("BrokenCustom");
        MaterialNode bn{};
        bn.id = 42u;
        bn.kind = MaterialNodeKind::Custom;
        bn.name = "FaultyNode42";
        bn.custom_type = "BrokenGlslNode";
        broken.nodes.push_back(bn);
        broken.links.clear();
        broken.links.push_back({42u, "out", 2u, "BaseColor"});

        MaterialCompileOptions copts{};
        copts.custom_nodes = &local_reg;
        auto bcomp = compile_material_graph(broken, copts);
        STRATUM_EXPECT_TRUE(bcomp.has_value());
        if (bcomp) {
            std::vector<MaterialCompileDiagnostic> real_diags;
            std::string raw_out;
            auto spv = compile_material_glsl_to_spv_with_diagnostics(
                bcomp->glsl_fragment_source, bcomp->line_map, real_diags, &raw_out, "broken.frag");
            STRATUM_EXPECT_FALSE(spv.has_value());
            STRATUM_EXPECT_FALSE(real_diags.empty());
            bool attributed_to_42 = false;
            for (const auto& d : real_diags) {
                if (d.node_id == 42u && d.node_name == "FaultyNode42" && d.glsl_line > 0u) {
                    attributed_to_42 = true;
                    break;
                }
            }
            STRATUM_EXPECT_TRUE(attributed_to_42);
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(material_solo_node_preview_and_parameter_override_binding) {
    const MaterialGraph g = make_full_v2_material_graph();
    const MaterialGraph snapshot = g;

    auto full_comp = compile_material_graph(g);
    STRATUM_EXPECT_TRUE(full_comp.has_value());

    // Solo-node preview of VoronoiNoise (scalar grayscale + false-color) & WorldNormal (Vec3) & UvRotator (Vec2)
    {
        MaterialCompileOptions opts{};
        opts.debug_preview_node_id = 6u; // Voronoi
        opts.debug_preview_pin = "edge";
        opts.debug_preview_false_color = true;
        auto solo = compile_material_graph(g, opts);
        STRATUM_EXPECT_TRUE(solo.has_value());
        STRATUM_EXPECT_EQ(g, snapshot); // Authored graph MUST be untouched!
        if (solo && full_comp) {
            STRATUM_EXPECT_EQ(solo->solo_preview_node_id, 6u);
            STRATUM_EXPECT_EQ(solo->solo_preview_pin, std::string("edge"));
            STRATUM_EXPECT_TRUE(solo->graph_hash != full_comp->graph_hash);
            STRATUM_EXPECT_TRUE(solo->glsl_fragment_source.find("mg_false_color(") != std::string::npos);
            STRATUM_EXPECT_TRUE(solo->glsl_fragment_source.find("eval_pbr_brdf") != std::string::npos); // helper present
            STRATUM_EXPECT_TRUE(solo->glsl_fragment_source.find("vec3 solo_rgb =") != std::string::npos);
            STRATUM_EXPECT_TRUE(solo->glsl_fragment_source.find("out_hdr_color = vec4(solo_rgb, 1.0);") != std::string::npos);
        }
    }

    // Invalid solo node id fails cleanly
    {
        MaterialCompileOptions opts{};
        opts.debug_preview_node_id = 9999u;
        STRATUM_EXPECT_FALSE(compile_material_graph(g, opts).has_value());
    }

    // Runtime parameter override packing (scalar, vec3, vec4)
    if (full_comp) {
        MaterialParameterOverrides ov{};
        ov.set_scalar("AnisoStrength", -0.80f);
        ov.set_vec3("SheenTint", Float3{0.10f, 0.90f, 0.30f});
        ov.set_vec4("BaseTint", Float4{0.99f, 0.12f, 0.25f, 0.85f});
        STRATUM_EXPECT_TRUE(ov.find("BaseTint").has_value());

        std::array<Float4, kMaxMaterialParamSlots> packed{};
        pack_material_parameter_slots(full_comp->parameter_slots, ov.values, packed);

        for (const MaterialParameterSlot& ps : full_comp->parameter_slots) {
            if (ps.name == "AnisoStrength") {
                STRATUM_EXPECT_NEAR(packed[ps.slot_index].x, -0.80f, 1e-5f);
            } else if (ps.name == "SheenTint") {
                STRATUM_EXPECT_NEAR(packed[ps.slot_index].x, 0.10f, 1e-5f);
                STRATUM_EXPECT_NEAR(packed[ps.slot_index].y, 0.90f, 1e-5f);
                STRATUM_EXPECT_NEAR(packed[ps.slot_index].z, 0.30f, 1e-5f);
            } else if (ps.name == "BaseTint") {
                STRATUM_EXPECT_NEAR(packed[ps.slot_index].x, 0.99f, 1e-5f);
                STRATUM_EXPECT_NEAR(packed[ps.slot_index].y, 0.12f, 1e-5f);
                STRATUM_EXPECT_NEAR(packed[ps.slot_index].z, 0.25f, 1e-5f);
                STRATUM_EXPECT_NEAR(packed[ps.slot_index].w, 0.85f, 1e-5f);
            }
        }
    }

    // Exceeding kMaxMaterialParamSlots (16) fails validation cleanly
    {
        MaterialGraph too_many = make_default_material_graph("TooManyParams");
        for (uint32_t i = 0u; i < kMaxMaterialParamSlots + 1u; ++i) {
            MaterialNode p{};
            p.id = 100u + i;
            p.kind = MaterialNodeKind::ScalarParam;
            p.name = std::format("P{}", i);
            too_many.nodes.push_back(p);
        }
        STRATUM_EXPECT_FALSE(compile_material_graph(too_many).has_value());
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(clean_room_spirv_complexity_disasm_and_multitarget) {
    // 1. Synthetic SPIR-V complexity ordering (light < heavy)
    const auto light_spv = build_synthetic_fragment_spv(4u, 0u, 0u);
    const auto heavy_spv = build_synthetic_fragment_spv(80u, 8u, 6u);

    auto lc = rhi::analyze_spirv_complexity(light_spv);
    auto hc = rhi::analyze_spirv_complexity(heavy_spv);
    STRATUM_EXPECT_TRUE(lc.has_value() && hc.has_value());
    if (lc && hc) {
        STRATUM_EXPECT_EQ(lc->alu_ops, 4u);
        STRATUM_EXPECT_EQ(lc->sfu_ops, 2u);
        STRATUM_EXPECT_EQ(lc->texture_fetches, 0u);
        STRATUM_EXPECT_EQ(lc->branch_ops, 0u);

        STRATUM_EXPECT_EQ(hc->alu_ops, 80u);
        STRATUM_EXPECT_EQ(hc->sfu_ops, 2u);
        STRATUM_EXPECT_EQ(hc->texture_fetches, 8u);
        STRATUM_EXPECT_EQ(hc->branch_ops, 12u); // OpSelectionMerge + OpBranchConditional per branch
        STRATUM_EXPECT_TRUE(hc->weighted_cost > lc->weighted_cost * 3.0f);
        STRATUM_EXPECT_TRUE(hc->normalized_heat > lc->normalized_heat);
        STRATUM_EXPECT_TRUE(hc->normalized_heat >= 0.0f && hc->normalized_heat <= 1.0f);
    }

    // 2. Built-in pure-CPU SPIR-V disassembler & heatmap ramp
    auto dis = rhi::disassemble_spirv(heavy_spv, false);
    STRATUM_EXPECT_TRUE(dis.has_value());
    if (dis) {
        STRATUM_EXPECT_TRUE(dis->find("OpEntryPoint") != std::string::npos);
        STRATUM_EXPECT_TRUE(dis->find("OpFAdd") != std::string::npos);
        STRATUM_EXPECT_TRUE(dis->find("OpImageSampleImplicitLod") != std::string::npos);
        STRATUM_EXPECT_TRUE(dis->find("Sin") != std::string::npos);
    }

    const Float3 cold = rhi::eval_shader_complexity_heatmap(0.0f);
    const Float3 hot = rhi::eval_shader_complexity_heatmap(1.0f);
    STRATUM_EXPECT_TRUE(cold.z > cold.x); // Blue when cold
    STRATUM_EXPECT_TRUE(hot.x > 0.9f && hot.y > 0.9f); // White-hot at max

    // 3. Hostile / corrupt SPIR-V rejection
    const uint32_t bad_magic[5] = {0xDEADBEEFu, 0u, 0u, 1u, 0u};
    STRATUM_EXPECT_FALSE(rhi::analyze_spirv_complexity(bad_magic).has_value());
    const uint32_t truncated_instr[6] = {0x07230203u, 0x00010500u, 0u, 10u, 0u, (99u << 16u) | 17u};
    STRATUM_EXPECT_FALSE(rhi::analyze_spirv_complexity(truncated_instr).has_value());
    STRATUM_EXPECT_FALSE(rhi::disassemble_spirv(truncated_instr, false).has_value());

    // 4. Real glslc SPIR-V complexity comparison + multi-target cross-compile preview
    if (!find_glslc_executable().empty()) {
        const MaterialGraph simple = make_default_material_graph("SimpleFlat");
        const MaterialGraph complex = make_full_v2_material_graph();
        auto cs = compile_material_graph(simple);
        auto cc = compile_material_graph(complex);
        STRATUM_EXPECT_TRUE(cs.has_value() && cc.has_value());
        if (cs && cc) {
            auto spv_s = compile_material_glsl_to_spv(cs->glsl_fragment_source, "simple.frag");
            auto spv_c = compile_material_glsl_to_spv(cc->glsl_fragment_source, "complex.frag");
            STRATUM_EXPECT_TRUE(spv_s.has_value() && spv_c.has_value());
            if (spv_s && spv_c) {
                auto ms = rhi::inspect_spirv_multi_target(*spv_s, true, true, false);
                auto mc = rhi::inspect_spirv_multi_target(*spv_c, true, true, false);
                STRATUM_EXPECT_TRUE(ms.has_value() && mc.has_value());
                if (ms && mc) {
                    STRATUM_EXPECT_TRUE(mc->complexity.weighted_cost > ms->complexity.weighted_cost);
                    STRATUM_EXPECT_TRUE(mc->complexity.texture_fetches > ms->complexity.texture_fetches);
                    STRATUM_EXPECT_TRUE(mc->complexity.alu_ops > ms->complexity.alu_ops);
                    STRATUM_EXPECT_FALSE(mc->hlsl_preview.empty());
                    STRATUM_EXPECT_FALSE(mc->msl_preview.empty());
                    STRATUM_EXPECT_FALSE(mc->wgsl_preview.empty());
                    STRATUM_EXPECT_FALSE(mc->disassembly.empty());
                }
            }
        }
    }

    // 5. Fallback error shader GLSL compiles cleanly (bindless + non-bindless + blend)
    const std::string fb_glsl = make_error_fallback_material_glsl(true, true, false);
    const std::string fb_blend = make_error_fallback_material_glsl(false, true, true);
    STRATUM_EXPECT_TRUE(fb_glsl.find("out_velocity") != std::string::npos);
    STRATUM_EXPECT_TRUE(fb_blend.find("out_velocity") == std::string::npos);
    if (!find_glslc_executable().empty()) {
        STRATUM_EXPECT_TRUE(compile_material_glsl_to_spv(fb_glsl, "fb.frag").has_value());
        STRATUM_EXPECT_TRUE(compile_material_glsl_to_spv(fb_blend, "fb_blend.frag").has_value());
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(mcp_material_inspect_and_debug_cpu) {
    TempDirGuard tmp("mat_mcp_cpu");
    const MaterialGraph g = make_full_v2_material_graph();
    const fs::path mat_p = tmp.path / "materials" / "showcase.stmat";
    STRATUM_EXPECT_TRUE(save_stmat(mat_p, g).has_value());

    mcp::AuthoringSession sess;
    mcp::AuthoringSessionConfig scfg{};
    scfg.project_dir = tmp.path;
    scfg.allow_missing_scene = true;
    STRATUM_EXPECT_TRUE(sess.init(scfg).has_value());

    // 1. material.inspect
    JsonValue iargs = JsonValue::make_object();
    iargs.set("path", mat_p.string());
    iargs.set("include_dsl", true);
    auto ires = sess.call_tool("material.inspect", iargs);
    STRATUM_EXPECT_TRUE(ires.has_value());
    if (ires) {
        STRATUM_EXPECT_TRUE(ires->find("valid")->bool_val);
        STRATUM_EXPECT_EQ(ires->find("name")->string_val, std::string("Rank11FullV2Showcase"));
        STRATUM_EXPECT_EQ(ires->find("version")->number_val, 2.0);
        STRATUM_EXPECT_EQ(ires->find("parameter_slots")->array_val.size(), 3u);
        STRATUM_EXPECT_TRUE(ires->find("uses_triplanar")->bool_val);
        STRATUM_EXPECT_TRUE(ires->find("uses_parallax")->bool_val);
        STRATUM_EXPECT_TRUE(ires->find("uses_anisotropy")->bool_val);
        STRATUM_EXPECT_FALSE(ires->find("dsl")->string_val.empty());
    }

    // 2. material.debug (solo-node + line_map + complexity + disasm + HLSL/MSL/WGSL)
    JsonValue dargs = JsonValue::make_object();
    dargs.set("path", mat_p.string());
    dargs.set("solo_node", "Voronoi");
    dargs.set("solo_pin", "edge");
    dargs.set("false_color", true);
    dargs.set("include_glsl", true);
    dargs.set("include_disasm", true);
    dargs.set("cross_target", "all");
    auto dres = sess.call_tool("material.debug", dargs);
    STRATUM_EXPECT_TRUE(dres.has_value());
    if (dres) {
        STRATUM_EXPECT_TRUE(dres->find("ok")->bool_val);
        STRATUM_EXPECT_TRUE(dres->find("valid")->bool_val);
        STRATUM_EXPECT_TRUE(dres->find("glslc_available") != nullptr);
        STRATUM_EXPECT_TRUE(dres->find("spirv_skipped_reason") != nullptr);
        STRATUM_EXPECT_EQ(dres->find("solo_node_id")->number_val, 6.0);
        STRATUM_EXPECT_EQ(dres->find("solo_node_name")->string_val, std::string("Voronoi"));
        STRATUM_EXPECT_TRUE(dres->find("line_map")->array_val.size() >= g.nodes.size());
        STRATUM_EXPECT_TRUE(dres->find("glsl_source")->string_val.find("mg_false_color") != std::string::npos);
        if (dres->find("spirv_compiled")->bool_val) {
            STRATUM_EXPECT_EQ(dres->find("spirv_skipped_reason")->string_val, std::string(""));
            const auto* cpx = dres->find("complexity");
            STRATUM_EXPECT_TRUE(cpx && cpx->find("alu_ops")->number_val > 0.0);
            STRATUM_EXPECT_TRUE(dres->find("cross_compiled")->find("hlsl_sm6") != nullptr);
            STRATUM_EXPECT_TRUE(dres->find("cross_compiled")->find("msl23") != nullptr);
            STRATUM_EXPECT_TRUE(dres->find("cross_compiled")->find("wgsl") != nullptr);
        } else {
            STRATUM_EXPECT_FALSE(dres->find("glslc_available")->bool_val);
            STRATUM_EXPECT_EQ(dres->find("spirv_skipped_reason")->string_val, std::string("glslc_unavailable"));
        }
    }

    sess.shutdown();
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(material_graph_security_nan_guards_and_defaults) {
    // 1. GLSL comment injection via newline & backslash line-splice via node.name MUST be sanitized
    {
        auto g_inj = parse_stmat(R"stmat(
material "InjectionTest" {
  version: 2
  node 1 "Evil\n    float injected_evil_var = 42.0; //" { kind: ConstantFloat, value: 0.5 }
  node 2 "TrailSlash\\" { kind: ConstantColor, color: [0.2, 0.4, 0.6, 1.0] }
  node 3 "Master" { kind: MasterPBR }
  link 1.value -> 3.Roughness
  link 2.rgb -> 3.BaseColor
}
)stmat");
        STRATUM_EXPECT_TRUE(g_inj.has_value());
        if (g_inj) {
            auto c = compile_material_graph(*g_inj);
            STRATUM_EXPECT_TRUE(c.has_value());
            if (c) {
                // Every `@node:` comment must stay strictly on a single line without trailing `\`
                size_t pos = 0u;
                while ((pos = c->glsl_fragment_source.find("// @node:", pos)) != std::string::npos) {
                    const size_t eol = c->glsl_fragment_source.find('\n', pos);
                    const std::string line = (eol == std::string::npos)
                        ? c->glsl_fragment_source.substr(pos)
                        : c->glsl_fragment_source.substr(pos, eol - pos);
                    STRATUM_EXPECT_TRUE(line.find('\\') == std::string::npos);
                    pos = (eol == std::string::npos) ? c->glsl_fragment_source.size() : (eol + 1u);
                }
                // `float injected_evil_var` must NOT appear at the start of any statement line
                STRATUM_EXPECT_TRUE(c->glsl_fragment_source.find("\n    float injected_evil_var") == std::string::npos);
                if (!find_glslc_executable().empty()) {
                    std::vector<MaterialCompileDiagnostic> diags;
                    auto spv = compile_material_glsl_to_spv_with_diagnostics(
                        c->glsl_fragment_source, c->line_map, diags, nullptr, "sanitized_names.frag");
                    STRATUM_EXPECT_TRUE(spv.has_value());
                }
            }
            // Solo preview comment must also sanitize trailing backslash/newline
            MaterialCompileOptions sopts{};
            sopts.debug_preview_node_id = 2u;
            auto cs = compile_material_graph(*g_inj, sopts);
            STRATUM_EXPECT_TRUE(cs.has_value());
            if (cs) {
                const size_t spos = cs->glsl_fragment_source.find("// @solo_preview:");
                STRATUM_EXPECT_TRUE(spos != std::string::npos);
                if (spos != std::string::npos) {
                    const size_t eol = cs->glsl_fragment_source.find('\n', spos);
                    const std::string sline = cs->glsl_fragment_source.substr(spos, eol - spos);
                    STRATUM_EXPECT_TRUE(sline.find('\\') == std::string::npos);
                }
                if (!find_glslc_executable().empty()) {
                    std::vector<MaterialCompileDiagnostic> diags;
                    auto spv = compile_material_glsl_to_spv_with_diagnostics(
                        cs->glsl_fragment_source, cs->line_map, diags, nullptr, "sanitized_solo.frag");
                    STRATUM_EXPECT_TRUE(spv.has_value());
                }
            }
        }
    }

    // 2. Duplicate param_name with conflicting types MUST be rejected
    {
        MaterialGraph conflict = make_default_material_graph("ParamConflict");
        MaterialNode p1{}; p1.id = 10u; p1.kind = MaterialNodeKind::ScalarParam; p1.name = "P1"; p1.param_name = "Tint"; p1.float_val = 0.5f;
        MaterialNode p2{}; p2.id = 11u; p2.kind = MaterialNodeKind::ColorParam; p2.name = "P2"; p2.param_name = "Tint"; p2.vec4_val = {1.0f, 0.2f, 0.1f, 1.0f};
        conflict.nodes.push_back(p1);
        conflict.nodes.push_back(p2);
        STRATUM_EXPECT_FALSE(validate_material_graph(conflict).has_value());
        STRATUM_EXPECT_FALSE(compile_material_graph(conflict).has_value());
    }

    // 3. Degenerate Remap (in_min==in_max, clamp:false), Smoothstep (edge0==edge1), Triplanar (zero/huge normal), Parallax (extreme scale)
    {
        auto g_deg = parse_stmat(R"stmat(
material "DegenerateMathGuards" {
  version: 2
  node 1 "DegRemap" { kind: Remap, in_min: 0.5, in_max: 0.5, out_min: 0.25, out_max: 0.75, x: 1000.0, clamp: false }
  node 2 "DegSmooth" { kind: Smoothstep, edge0: 0.4, edge1: 0.4, x: 0.6 }
  node 3 "ZeroNrm" { kind: ConstantVec3, vec3: [0.0, 0.0, 0.0] }
  node 4 "TriZero" { kind: TriplanarSample, texture: "tex://checker", scale: 1.0, sharpness: 999.0 }
  node 5 "ParExtreme" { kind: ParallaxBump, texture: "tex://brick_normal", height_scale: 500.0, bump_strength: 500.0, steps: 4 }
  node 6 "Master" { kind: MasterPBR }
  link 1.out -> 6.Roughness
  link 2.out -> 6.Metallic
  link 3.value -> 4.world_normal
  link 4.rgb -> 6.BaseColor
  link 5.normal -> 6.Normal
}
)stmat");
        STRATUM_EXPECT_TRUE(g_deg.has_value());
        if (g_deg) {
            auto c = compile_material_graph(*g_deg);
            STRATUM_EXPECT_TRUE(c.has_value());
            if (c) {
                STRATUM_EXPECT_NEAR(c->baked_material.roughness, 0.25f, 1e-4f);
                STRATUM_EXPECT_NEAR(c->baked_material.metallic, 1.0f, 1e-4f);
                STRATUM_EXPECT_TRUE(c->glsl_fragment_source.find("clamp((") != std::string::npos);
                if (!find_glslc_executable().empty()) {
                    std::vector<MaterialCompileDiagnostic> diags;
                    auto spv = compile_material_glsl_to_spv_with_diagnostics(
                        c->glsl_fragment_source, c->line_map, diags, nullptr, "degenerate_guards.frag");
                    STRATUM_EXPECT_TRUE(spv.has_value());
                }
            }
        }
    }

    // 4. VoronoiNoise explicit jitter: 0.0 preserved & omitted jitter defaults to 1.0; UvRotator omitted pivot defaults to (0.5, 0.5)
    {
        auto g_def = parse_stmat(R"stmat(
material "NodeDefaults" {
  version: 2
  node 1 "VoroZero" { kind: VoronoiNoise, scale: 4.0, jitter: 0.0 }
  node 2 "VoroDef" { kind: VoronoiNoise, scale: 4.0 }
  node 3 "RotDef" { kind: UvRotator, angle: 0.5 }
  node 4 "Master" { kind: MasterPBR }
  link 1.distance -> 4.Roughness
}
)stmat");
        STRATUM_EXPECT_TRUE(g_def.has_value());
        if (g_def) {
            STRATUM_EXPECT_NEAR(g_def->nodes[0].float_val2, 0.0f, 1e-5f);
            STRATUM_EXPECT_NEAR(g_def->nodes[1].float_val2, 1.0f, 1e-5f);
            STRATUM_EXPECT_NEAR(g_def->nodes[2].vec2_val.x, 0.5f, 1e-5f);
            STRATUM_EXPECT_NEAR(g_def->nodes[2].vec2_val.y, 0.5f, 1e-5f);
            auto c = compile_material_graph(*g_def);
            STRATUM_EXPECT_TRUE(c.has_value());
            if (c) {
                STRATUM_EXPECT_TRUE(c->glsl_fragment_source.find("mg_voronoi_noise((in_uv) * (4.0), 0.0)") != std::string::npos);
            }
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(material_debug_missing_glslc_and_compiler_failure_gates) {
    struct ScopedEnvVar {
        std::string key;
        bool had_prev = false;
        std::string prev_val;

        ScopedEnvVar(std::string k, const char* new_val) : key(std::move(k)) {
            if (const char* cur = std::getenv(key.c_str()); cur != nullptr) {
                had_prev = true;
                prev_val = cur;
            }
            apply(new_val);
        }
        ~ScopedEnvVar() noexcept {
            apply(had_prev ? prev_val.c_str() : nullptr);
        }
        void apply(const char* val) const noexcept {
#if defined(_WIN32)
            (void)::_putenv_s(key.c_str(), val ? val : "");
#else
            if (val != nullptr) {
                (void)::setenv(key.c_str(), val, 1);
            } else {
                (void)::unsetenv(key.c_str());
            }
#endif
        }
    };

    TempDirGuard tmp("mat_dbg_no_glslc");
    const fs::path cache_dir = tmp.path / "isolated_cache";
    const fs::path mat_missing_path = tmp.path / "materials" / "unique_missing_glslc.stmat";
    const fs::path mat_bad_graph_path = tmp.path / "materials" / "invalid_graph.stmat";

    // Unique material graph so it is guaranteed NOT to exist in any prior process/disk SPV cache
    MaterialGraph unique_g = make_full_v2_material_graph();
    unique_g.name = "UniqueMissingGlslcCheck_" + std::to_string(core::os_pid());
    unique_g.nodes[0].name = "UniqueTimeNode_" + std::to_string(core::os_pid());
    STRATUM_EXPECT_TRUE(save_stmat(mat_missing_path, unique_g).has_value());

    // Invalid material graph (missing MasterPBR node)
    {
        std::error_code ec;
        fs::create_directories(mat_bad_graph_path.parent_path(), ec);
        std::ofstream ofs(mat_bad_graph_path, std::ios::binary | std::ios::trunc);
        ofs << "material \"InvalidNoMaster\" {\n  version: 2\n  node 1 \"F\" { kind: ConstantFloat, value: 0.5 }\n}\n";
    }

    // 1. Missing glslc (`STRATUM_GLSLC=/nonexistent`): valid graph + valid GLSL passes cleanly,
    //    while explicit `require_spirv=true` / `--require-spirv` fails with valid=false!
    {
        ScopedEnvVar env_cache("STRATUM_CACHE_DIR", cache_dir.string().c_str());
        ScopedEnvVar env_glslc("STRATUM_GLSLC", "/nonexistent_stratum_glslc_for_ci_test");

        STRATUM_EXPECT_TRUE(find_glslc_executable().empty());

        mcp::AuthoringSession sess;
        mcp::AuthoringSessionConfig scfg{};
        scfg.project_dir = tmp.path;
        scfg.allow_missing_scene = true;
        STRATUM_EXPECT_TRUE(sess.init(scfg).has_value());

        // 1a. Default compile_spirv=true, require_spirv=false -> valid=true, ok=true, spirv_compiled=false, glslc_available=false
        JsonValue dargs = JsonValue::make_object();
        dargs.set("path", mat_missing_path.string());
        dargs.set("include_glsl", true);
        dargs.set("include_disasm", true);
        dargs.set("cross_target", "all");
        auto dres = sess.call_tool("material.debug", dargs);
        STRATUM_EXPECT_TRUE(dres.has_value());
        if (dres) {
            STRATUM_EXPECT_TRUE(dres->find("ok")->bool_val);
            STRATUM_EXPECT_TRUE(dres->find("valid")->bool_val);
            STRATUM_EXPECT_FALSE(dres->find("glslc_available")->bool_val);
            STRATUM_EXPECT_FALSE(dres->find("spirv_compiled")->bool_val);
            STRATUM_EXPECT_EQ(dres->find("spirv_skipped_reason")->string_val, std::string("glslc_unavailable"));
            STRATUM_EXPECT_TRUE(dres->find("diagnostics")->array_val.empty());
            STRATUM_EXPECT_TRUE(dres->find("line_map")->array_val.size() >= unique_g.nodes.size());
            STRATUM_EXPECT_FALSE(dres->find("glsl_source")->string_val.empty());
        }

        // 1b. Strict require_spirv=true without glslc -> valid=false, ok=false, non-empty error diagnostic
        JsonValue strict_args = JsonValue::make_object();
        strict_args.set("path", mat_missing_path.string());
        strict_args.set("require_spirv", true);
        auto strict_res = sess.call_tool("material.debug", strict_args);
        STRATUM_EXPECT_TRUE(strict_res.has_value());
        if (strict_res) {
            STRATUM_EXPECT_FALSE(strict_res->find("ok")->bool_val);
            STRATUM_EXPECT_FALSE(strict_res->find("valid")->bool_val);
            STRATUM_EXPECT_FALSE(strict_res->find("glslc_available")->bool_val);
            STRATUM_EXPECT_FALSE(strict_res->find("spirv_compiled")->bool_val);
            STRATUM_EXPECT_EQ(strict_res->find("spirv_skipped_reason")->string_val, std::string("glslc_unavailable"));
            STRATUM_EXPECT_FALSE(strict_res->find("diagnostics")->array_val.empty());
        }

        // 1c. compile_spirv=false -> explicit compile_spirv_disabled skip reason
        JsonValue nospv_args = JsonValue::make_object();
        nospv_args.set("path", mat_missing_path.string());
        nospv_args.set("compile_spirv", false);
        auto nospv_res = sess.call_tool("material.debug", nospv_args);
        STRATUM_EXPECT_TRUE(nospv_res.has_value());
        if (nospv_res) {
            STRATUM_EXPECT_TRUE(nospv_res->find("ok")->bool_val);
            STRATUM_EXPECT_TRUE(nospv_res->find("valid")->bool_val);
            STRATUM_EXPECT_FALSE(nospv_res->find("spirv_compiled")->bool_val);
            STRATUM_EXPECT_EQ(nospv_res->find("spirv_skipped_reason")->string_val, std::string("compile_spirv_disabled"));
        }

        // 1d. Invalid material graph MUST still fail even when glslc is unavailable
        JsonValue bad_args = JsonValue::make_object();
        bad_args.set("path", mat_bad_graph_path.string());
        STRATUM_EXPECT_FALSE(sess.call_tool("material.debug", bad_args).has_value());

        sess.shutdown();

        // 1e. Live CLI `stratum material-debug` without glslc: default passes (exit 0), --require-spirv fails (exit 1)
#if defined(STRATUM_CLI_PATH)
        {
            std::string cli_out;
            auto rc = core::os_run_process(STRATUM_CLI_PATH, {
                "material-debug", mat_missing_path.string(),
                "--complexity", "--disasm", "--target", "all", "--json"
            }, &cli_out);
            STRATUM_EXPECT_TRUE(rc.has_value() && *rc == 0);
            auto parsed = parse_json(cli_out);
            STRATUM_EXPECT_TRUE(parsed.has_value() && parsed->is_object());
            if (parsed) {
                STRATUM_EXPECT_TRUE(parsed->find("ok")->bool_val);
                STRATUM_EXPECT_TRUE(parsed->find("valid")->bool_val);
                STRATUM_EXPECT_FALSE(parsed->find("glslc_available")->bool_val);
                STRATUM_EXPECT_FALSE(parsed->find("spirv_compiled")->bool_val);
                STRATUM_EXPECT_EQ(parsed->find("spirv_skipped_reason")->string_val, std::string("glslc_unavailable"));
                STRATUM_EXPECT_TRUE(parsed->find("diagnostics")->array_val.empty());
            }

            std::string strict_cli_out;
            auto strict_rc = core::os_run_process(STRATUM_CLI_PATH, {
                "material-debug", mat_missing_path.string(), "--require-spirv", "--json"
            }, &strict_cli_out);
            STRATUM_EXPECT_TRUE(strict_rc.has_value() && *strict_rc != 0);
            auto strict_j = parse_json(strict_cli_out);
            STRATUM_EXPECT_TRUE(strict_j.has_value() && strict_j->is_object());
            if (strict_j) {
                STRATUM_EXPECT_FALSE(strict_j->find("ok")->bool_val);
                STRATUM_EXPECT_FALSE(strict_j->find("valid")->bool_val);
                STRATUM_EXPECT_FALSE(strict_j->find("glslc_available")->bool_val);
                STRATUM_EXPECT_FALSE(strict_j->find("spirv_compiled")->bool_val);
            }

            std::string bad_cli_out;
            auto bad_rc = core::os_run_process(STRATUM_CLI_PATH, {
                "material-debug", mat_bad_graph_path.string(), "--json"
            }, &bad_cli_out);
            STRATUM_EXPECT_TRUE(bad_rc.has_value() && *bad_rc != 0);
            auto bad_j = parse_json(bad_cli_out);
            STRATUM_EXPECT_TRUE(bad_j.has_value() && bad_j->is_object() && !bad_j->find("ok")->bool_val);
        }
#endif
    }

    // 2. Failing compiler (glslc present, exits non-zero with GLSL error) MUST return valid=false & ok=false!
#if !defined(_WIN32)
    {
        const fs::path fail_mat_path = tmp.path / "materials" / "fail_compiler_mat.stmat";
        MaterialGraph fail_g = make_default_material_graph("FailCompilerMat_" + std::to_string(core::os_pid()));
        fail_g.nodes[0].name = "UniqueFailCompilerNode_" + std::to_string(core::os_pid());
        STRATUM_EXPECT_TRUE(save_stmat(fail_mat_path, fail_g).has_value());

        const fs::path fake_glslc = tmp.path / "fake_fail_glslc.sh";
        {
            std::ofstream ofs(fake_glslc, std::ios::binary | std::ios::trunc);
            ofs << "#!/bin/sh\n";
            ofs << "echo \"broken.frag:1: error: 'mock_bad_symbol' : undeclared identifier\" >&2\n";
            ofs << "exit 1\n";
        }
        STRATUM_EXPECT_TRUE(core::os_set_executable_permission(fake_glslc).has_value());

        ScopedEnvVar env_cache("STRATUM_CACHE_DIR", cache_dir.string().c_str());
        ScopedEnvVar env_glslc("STRATUM_GLSLC", fake_glslc.string().c_str());
        STRATUM_EXPECT_FALSE(find_glslc_executable().empty());

        mcp::AuthoringSession sess;
        mcp::AuthoringSessionConfig scfg{};
        scfg.project_dir = tmp.path;
        scfg.allow_missing_scene = true;
        STRATUM_EXPECT_TRUE(sess.init(scfg).has_value());

        JsonValue dargs = JsonValue::make_object();
        dargs.set("path", fail_mat_path.string());
        auto dres = sess.call_tool("material.debug", dargs);
        STRATUM_EXPECT_TRUE(dres.has_value());
        if (dres) {
            STRATUM_EXPECT_FALSE(dres->find("ok")->bool_val);
            STRATUM_EXPECT_FALSE(dres->find("valid")->bool_val);
            STRATUM_EXPECT_TRUE(dres->find("glslc_available")->bool_val);
            STRATUM_EXPECT_FALSE(dres->find("spirv_compiled")->bool_val);
            STRATUM_EXPECT_EQ(dres->find("spirv_skipped_reason")->string_val, std::string(""));
            STRATUM_EXPECT_FALSE(dres->find("diagnostics")->array_val.empty());
        }
        sess.shutdown();

#if defined(STRATUM_CLI_PATH)
        std::string fail_cli_out;
        auto fail_rc = core::os_run_process(STRATUM_CLI_PATH, {
            "material-debug", fail_mat_path.string(), "--complexity", "--json"
        }, &fail_cli_out);
        STRATUM_EXPECT_TRUE(fail_rc.has_value() && *fail_rc != 0);
        auto fail_j = parse_json(fail_cli_out);
        STRATUM_EXPECT_TRUE(fail_j.has_value() && fail_j->is_object());
        if (fail_j) {
            STRATUM_EXPECT_FALSE(fail_j->find("ok")->bool_val);
            STRATUM_EXPECT_FALSE(fail_j->find("valid")->bool_val);
            STRATUM_EXPECT_TRUE(fail_j->find("glslc_available")->bool_val);
            STRATUM_EXPECT_FALSE(fail_j->find("spirv_compiled")->bool_val);
            STRATUM_EXPECT_FALSE(fail_j->find("diagnostics")->array_val.empty());
        }
#endif
    }
#endif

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
