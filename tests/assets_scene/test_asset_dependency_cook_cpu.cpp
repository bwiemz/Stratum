#include "stratum/assets/asset_cooker.hpp"
#include "stratum/assets/asset_meta.hpp"
#include "stratum/assets/asset_registry.hpp"
#include "stratum/assets/dependency_graph.hpp"
#include "stratum/cli/scene_cli.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/mcp/authoring_api.hpp"
#include "stratum/runtime/simulation_session.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/scene/material_graph.hpp"
#include "stratum/scene/prefab.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/test/test_harness.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace fs = std::filesystem;

std::atomic<uint64_t> g_scratch_seq{0ULL};

// Stages temporary test data on NVMe under STRATUM_TEST_BINARY_DIR (NEVER in /tmp tmpfs!).
struct NvmeScratchDir {
    fs::path path;

    explicit NvmeScratchDir(std::string_view tag) {
        const uint64_t seq = g_scratch_seq.fetch_add(1ULL, std::memory_order_relaxed);
        const fs::path base = fs::path(STRATUM_TEST_BINARY_DIR) / "_scratch_dep_cook";
        std::error_code ec;
        fs::create_directories(base, ec);
        path = base / std::format("{}_{}_{}", tag, stratum::core::os_pid(), seq);
        fs::remove_all(path, ec);
        fs::create_directories(path, ec);
    }

    ~NvmeScratchDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

void write_text(const fs::path& p, std::string_view text) {
    std::error_code ec;
    if (p.has_parent_path()) {
        fs::create_directories(p.parent_path(), ec);
    }
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
    ofs.flush();
}

void write_bytes(const fs::path& p, const std::vector<uint8_t>& bytes) {
    std::error_code ec;
    if (p.has_parent_path()) {
        fs::create_directories(p.parent_path(), ec);
    }
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    ofs.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    ofs.flush();
}

std::string read_text(const fs::path& p) {
    std::ifstream ifs(p, std::ios::binary);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

std::vector<uint8_t> make_ppm_8x8(uint8_t r, uint8_t g, uint8_t b) {
    const std::string hdr = "P6\n8 8\n255\n";
    std::vector<uint8_t> out(hdr.begin(), hdr.end());
    out.reserve(hdr.size() + 64u * 3u);
    for (uint32_t i = 0u; i < 64u; ++i) {
        out.push_back(r);
        out.push_back(g);
        out.push_back(b);
    }
    return out;
}

std::vector<uint8_t> make_tiny_wav() {
    // Valid 16-bit mono PCM WAV with 16 silent samples (44 + 32 = 76 bytes)
    std::vector<uint8_t> wav(76u, 0u);
    auto put_u32 = [&](size_t off, uint32_t v) {
        wav[off + 0u] = static_cast<uint8_t>(v & 0xFFu);
        wav[off + 1u] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
        wav[off + 2u] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
        wav[off + 3u] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
    };
    auto put_u16 = [&](size_t off, uint16_t v) {
        wav[off + 0u] = static_cast<uint8_t>(v & 0xFFu);
        wav[off + 1u] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    };
    wav[0] = 'R'; wav[1] = 'I'; wav[2] = 'F'; wav[3] = 'F';
    put_u32(4u, 68u);
    wav[8] = 'W'; wav[9] = 'A'; wav[10] = 'V'; wav[11] = 'E';
    wav[12] = 'f'; wav[13] = 'm'; wav[14] = 't'; wav[15] = ' ';
    put_u32(16u, 16u);
    put_u16(20u, 1u);
    put_u16(22u, 1u);
    put_u32(24u, 22050u);
    put_u32(28u, 44100u);
    put_u16(32u, 2u);
    put_u16(34u, 16u);
    wav[36] = 'd'; wav[37] = 'a'; wav[38] = 't'; wav[39] = 'a';
    put_u32(40u, 32u);
    return wav;
}

bool vec_contains(const std::vector<std::string>& v, std::string_view needle) {
    return std::find(v.begin(), v.end(), needle) != v.end();
}

void copy_dir_filtered(const fs::path& src, const fs::path& dst) {
    std::error_code ec;
    fs::create_directories(dst, ec);
    for (const auto& entry : fs::recursive_directory_iterator(src, ec)) {
        if (ec) break;
        const fs::path rel = fs::relative(entry.path(), src, ec);
        if (ec || rel.empty()) continue;
        const std::string first = rel.begin()->string();
        if (first == "build" || first == ".stratum_cache" || first == ".git" || first == "cmake") {
            continue;
        }
        const fs::path target = dst / rel;
        if (entry.is_directory(ec) && !ec) {
            fs::create_directories(target, ec);
        } else if (entry.is_regular_file(ec) && !ec) {
            fs::create_directories(target.parent_path(), ec);
            fs::copy_file(entry.path(), target, fs::copy_options::overwrite_existing, ec);
        }
    }
}

} // namespace

// ============================================================================
// 1. NIST FIPS 180-4 SHA-256 Vector Verification
// ============================================================================

STRATUM_TEST(sha256_nist_fips_180_4_vectors) {
    using namespace stratum::assets;

    // Empty message
    STRATUM_EXPECT_EQ(
        sha256_hex(""),
        std::string("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"));

    // "abc"
    STRATUM_EXPECT_EQ(
        sha256_hex("abc"),
        std::string("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"));

    // 448-bit (56-byte) exact 2-block padding boundary
    STRATUM_EXPECT_EQ(
        sha256_hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
        std::string("248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"));

    // 896-bit (112-byte) multi-block vector
    STRATUM_EXPECT_EQ(
        sha256_hex("abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmno"
                   "ijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu"),
        std::string("cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1"));

    // 1,000,000 repetitions of 'a' (NIST long message test)
    {
        Sha256Hasher h;
        const std::string chunk(1000u, 'a');
        for (uint32_t i = 0u; i < 1000u; ++i) {
            h.update(chunk);
        }
        STRATUM_EXPECT_EQ(
            h.finalize_hex(),
            std::string("cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"));
        // Idempotent second finalize()
        STRATUM_EXPECT_EQ(
            h.finalize_hex(),
            std::string("cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"));
    }

    // Streaming chunk-size invariance across block boundaries (1, 7, 63, 64, 65 bytes)
    {
        const std::string payload =
            "Stratum Engine FIPS 180-4 streaming chunk invariance test payload across 64-byte blocks! "
            "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
        const std::string expected = sha256_hex(payload);
        for (size_t step : {size_t{1u}, size_t{7u}, size_t{63u}, size_t{64u}, size_t{65u}}) {
            Sha256Hasher sh;
            for (size_t off = 0u; off < payload.size(); off += step) {
                const size_t len = std::min(step, payload.size() - off);
                sh.update(payload.data() + off, len);
            }
            STRATUM_EXPECT_EQ(sh.finalize_hex(), expected);
        }

        // File hashing matches in-memory hashing
        NvmeScratchDir tmp("sha256_file");
        const fs::path fpath = tmp.path / "vector.bin";
        write_text(fpath, payload);
        auto fsha = sha256_file_hex(fpath);
        STRATUM_EXPECT_TRUE(fsha.has_value());
        if (fsha) {
            STRATUM_EXPECT_EQ(*fsha, expected);
        }
    }

    STRATUM_EXPECT_TRUE(is_valid_sha256_hex("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"));
    STRATUM_EXPECT_FALSE(is_valid_sha256_hex("ba7816bf"));
    STRATUM_EXPECT_FALSE(is_valid_sha256_hex("zz7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"));
    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

// ============================================================================
// 2. Multi-Level Transitive Graph, Impact Analysis, Settings Hash & JSON Roundtrip
// ============================================================================

STRATUM_TEST(dependency_graph_transitive_hashing_and_reverse_impact) {
    using namespace stratum::assets;
    NvmeScratchDir tmp("dep_graph_multi");

    {
        const fs::path proj = tmp.path / "proj";

        // Shaders (.glsl -> #include common.glsl)
        write_text(proj / "shaders" / "common.glsl",
                   "vec3 eval_rune_tint(vec3 c) { return c * 1.1; }\n");
        write_text(proj / "shaders" / "rune_v2.glsl",
                   "#version 460\n#include \"common.glsl\"\nvoid main() {}\n");

        // Textures & Meshes & Audio
        write_bytes(proj / "assets" / "rune.ppm", make_ppm_8x8(30u, 180u, 255u));
        write_bytes(proj / "assets" / "stone.ppm", make_ppm_8x8(140u, 140u, 145u));
        write_text(proj / "assets" / "pedestal.obj",
                   "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n");
        write_bytes(proj / "audio" / "chime.wav", make_tiny_wav());

        // Material v2 JSON referencing both texture and GLSL shader
        write_text(proj / "materials" / "rune_mat.stmat", R"json({
  "version": 2,
  "name": "RuneV2",
  "shader": "../shaders/rune_v2.glsl",
  "nodes": [
    { "id": 1, "kind": "TextureSample", "texture": "../assets/rune.ppm" }
  ]
})json");

        // Nested prefabs: outer -> inner -> material & mesh
        write_text(proj / "prefabs" / "inner.stprefab", R"st(
prefab "InnerRelic" {
  version: 2
  entity "Core" {
    pos: [0, 1, 0]
    mesh: "../assets/pedestal.obj"
    material_graph: "../materials/rune_mat.stmat"
  }
}
)st");
        write_text(proj / "prefabs" / "outer.stprefab", R"st(
prefab "OuterShrine" {
  version: 2
  entity "Base" {
    pos: [0, 0, 0]
    mesh: "proc://cube"
    material: { albedo: [1, 1, 1, 1], albedo_tex: "../assets/stone.ppm" }
  }
  prefab_instance "NestedRelic" {
    prefab: "inner.stprefab"
    pos: [0, 1, 0]
  }
}
)st");

        // AnimGraph, BehaviorTree, Sequence (referencing external .wav)
        write_text(proj / "animations" / "hero.stanim", R"st(
anim_graph "Hero" {
  version: 1
  node 1 "IdleClip" { kind: ClipSample clip: "Idle" }
}
)st");
        write_text(proj / "ai" / "guard.stbt", R"st(
behavior_tree "Guard" {
  version: 1
  root: 1
  node 1 "Wait" { kind: Wait duration: 0.5 }
}
)st");
        write_text(proj / "sequences" / "intro.stseq", R"st(
sequence "Intro" {
  version: 1
  duration: 1.0
  audio_cues {
    cue { time: 0.1, clip: "../audio/chime.wav", volume: 0.8 }
    cue { time: 0.2, clip: "proc://bell", volume: 0.5 }
  }
}
)st");

        // Scene referencing prefabs, sequence, anim_graph, behavior_tree
        write_text(proj / "scenes" / "cell_0_0.stscene", R"st(
scene "Cell00" {
  version: 2
  settings {
    intro_sequence: "../sequences/intro.stseq"
  }
  camera "Cam" { pos: [0, 3, 8], look_at: [0, 0, 0], primary: true }
  entity "Hero" {
    pos: [0, 0, 0]
    mesh: "proc://capsule"
    skeleton: { uri: "../assets/pedestal.obj", anim_graph: "../animations/hero.stanim" }
    ai_agent: { behavior_tree: "../ai/guard.stbt" }
  }
  prefab_instance "Shrine" {
    prefab: "../prefabs/outer.stprefab"
    pos: [0, 0, 0]
  }
}
)st");

        // World partition manifest (.stworld) referencing cell_0_0.stscene
        write_text(proj / "world.stworld", R"json({
  "schema_version": 1,
  "name": "TestWorld",
  "cells": [
    {
      "coord": [0, 0],
      "scene_path": "scenes/cell_0_0.stscene",
      "hlod": { "enabled": true, "mesh_uri": "proc://cube" }
    }
  ]
})json");

        DependencyGraphBuildOptions opts{};
        opts.project_root = proj;
        opts.root_assets = {proj / "world.stworld"};
        opts.scan_project_for_orphans = true;

        auto g1_res = AssetDependencyGraph::build(opts);
        STRATUM_EXPECT_TRUE(g1_res.has_value());
        if (!g1_res) return;
        const AssetDependencyGraph& g1 = *g1_res;

        STRATUM_EXPECT_TRUE(g1.diagnostics().is_clean());
        STRATUM_EXPECT_FALSE(g1.diagnostics().has_orphans());
        STRATUM_EXPECT_EQ(g1.node_count(), 14u);

        // Verify topological order puts every dependency strictly before its parent
        const auto& topo = g1.topological_order();
        STRATUM_EXPECT_EQ(topo.size(), 14u);
        std::unordered_map<std::string, size_t> topo_pos;
        for (size_t i = 0u; i < topo.size(); ++i) {
            topo_pos[topo[i]] = i;
        }
        for (const AssetDependencyNode& nd : g1.nodes()) {
            for (const std::string& dep : nd.dependencies) {
                STRATUM_EXPECT_TRUE(topo_pos.at(dep) < topo_pos.at(nd.uri));
            }
        }

        // Reverse impact analysis on leaf `shaders/common.glsl`:
        // direct: shaders/rune_v2.glsl
        // transitive: shaders/rune_v2.glsl, materials/rune_mat.stmat, prefabs/inner.stprefab,
        //             prefabs/outer.stprefab, scenes/cell_0_0.stscene, world.stworld
        const auto direct_rev = g1.reverse_dependents("shaders/common.glsl");
        STRATUM_EXPECT_EQ(direct_rev.size(), 1u);
        STRATUM_EXPECT_TRUE(vec_contains(direct_rev, "shaders/rune_v2.glsl"));

        const auto trans_rev = g1.transitive_dependents("shaders/common.glsl");
        STRATUM_EXPECT_EQ(trans_rev.size(), 6u);
        STRATUM_EXPECT_TRUE(vec_contains(trans_rev, "shaders/rune_v2.glsl"));
        STRATUM_EXPECT_TRUE(vec_contains(trans_rev, "materials/rune_mat.stmat"));
        STRATUM_EXPECT_TRUE(vec_contains(trans_rev, "prefabs/inner.stprefab"));
        STRATUM_EXPECT_TRUE(vec_contains(trans_rev, "prefabs/outer.stprefab"));
        STRATUM_EXPECT_TRUE(vec_contains(trans_rev, "scenes/cell_0_0.stscene"));
        STRATUM_EXPECT_TRUE(vec_contains(trans_rev, "world.stworld"));
        STRATUM_EXPECT_FALSE(vec_contains(trans_rev, "assets/stone.ppm"));
        STRATUM_EXPECT_FALSE(vec_contains(trans_rev, "audio/chime.wav"));

        // Strict JSON round-trip determinism
        const std::string json1 = serialize_dependency_graph_json(g1, 2);
        auto parsed_res = parse_dependency_graph_json(json1);
        STRATUM_EXPECT_TRUE(parsed_res.has_value());
        if (parsed_res) {
            STRATUM_EXPECT_EQ(serialize_dependency_graph_json(*parsed_res, 2), json1);
            STRATUM_EXPECT_EQ(parsed_res->node_count(), g1.node_count());
            STRATUM_EXPECT_EQ(parsed_res->transitive_dependents("shaders/common.glsl"), trans_rev);
        }

        // Strict parser rejects malformed / wrong-version / bad-hash JSON
        STRATUM_EXPECT_FALSE(parse_dependency_graph_json("{not valid").has_value());
        STRATUM_EXPECT_FALSE(parse_dependency_graph_json(R"({"schema_version":99})").has_value());
        STRATUM_EXPECT_FALSE(parse_dependency_graph_json(json1 + " trailing").has_value());

        // Edit leaf `shaders/common.glsl`: ONLY common.glsl and its 6 transitive dependents change transitive_sha256!
        write_text(proj / "shaders" / "common.glsl",
                   "vec3 eval_rune_tint(vec3 c) { return c * 2.5; }\n");
        auto g2_res = AssetDependencyGraph::build(opts);
        STRATUM_EXPECT_TRUE(g2_res.has_value());
        if (g2_res) {
            for (const AssetDependencyNode& old_n : g1.nodes()) {
                const AssetDependencyNode* new_n = g2_res->find_node(old_n.uri);
                STRATUM_EXPECT_TRUE(new_n != nullptr);
                if (!new_n) continue;
                const bool should_change = (old_n.uri == "shaders/common.glsl") ||
                                           vec_contains(trans_rev, old_n.uri);
                if (should_change) {
                    STRATUM_EXPECT_NE(new_n->transitive_sha256, old_n.transitive_sha256);
                } else {
                    STRATUM_EXPECT_EQ(new_n->transitive_sha256, old_n.transitive_sha256);
                }
            }
        }

        // Changing texture import settings via .stmeta changes import_settings_sha256 + transitive_sha256
        // while keeping content_sha256 identical!
        AssetMeta stone_meta{};
        stone_meta.uuid = AssetUuid::from_seed(11ULL, 22ULL);
        stone_meta.asset_type = AssetType::Texture;
        stone_meta.source_path = "assets/stone.ppm";
        stone_meta.texture.compression = TextureCompression::BC3;
        stone_meta.settings_hash = stone_meta.compute_settings_hash();
        STRATUM_EXPECT_TRUE(save_asset_meta(meta_path_for(proj / "assets" / "stone.ppm"), stone_meta).has_value());

        auto g3_res = AssetDependencyGraph::build(opts);
        STRATUM_EXPECT_TRUE(g3_res.has_value());
        if (g3_res && g2_res) {
            const auto* before_s = g2_res->find_node("assets/stone.ppm");
            const auto* after_s = g3_res->find_node("assets/stone.ppm");
            STRATUM_EXPECT_TRUE(before_s && after_s);
            if (before_s && after_s) {
                STRATUM_EXPECT_EQ(after_s->content_sha256, before_s->content_sha256);
                STRATUM_EXPECT_NE(after_s->import_settings_sha256, before_s->import_settings_sha256);
                STRATUM_EXPECT_NE(after_s->transitive_sha256, before_s->transitive_sha256);
                STRATUM_EXPECT_EQ(after_s->asset_id, stone_meta.uuid.to_string());
            }
            // Unrelated `assets/rune.ppm` stays completely untouched
            STRATUM_EXPECT_EQ(g3_res->find_node("assets/rune.ppm")->transitive_sha256,
                              g2_res->find_node("assets/rune.ppm")->transitive_sha256);
        }
    }

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

// ============================================================================
// 3. Cycle Detection (2-node, 3-node, Self-loop), Missing Refs, Orphans & Diamonds
// ============================================================================

STRATUM_TEST(graph_diagnostics_cycles_missing_refs_and_orphans) {
    using namespace stratum::assets;
    NvmeScratchDir tmp("dep_graph_diag");

    // 3a. 2-node cycle: a.stprefab -> b.stprefab -> a.stprefab
    {
        const fs::path proj = tmp.path / "cycle2";
        write_text(proj / "prefabs" / "a.stprefab", R"st(
prefab "A" {
  version: 2
  prefab_instance "BInst" { prefab: "b.stprefab" }
}
)st");
        write_text(proj / "prefabs" / "b.stprefab", R"st(
prefab "B" {
  version: 2
  prefab_instance "AInst" { prefab: "a.stprefab" }
}
)st");
        write_text(proj / "scenes" / "main.stscene", R"st(
scene "Cycle2Scene" {
  version: 2
  prefab_instance "Root" { prefab: "../prefabs/a.stprefab" }
}
)st");

        DependencyGraphBuildOptions opts{};
        opts.project_root = proj;
        opts.root_assets = {proj / "scenes" / "main.stscene"};
        auto gres = AssetDependencyGraph::build(opts);
        STRATUM_EXPECT_TRUE(gres.has_value());
        if (gres) {
            STRATUM_EXPECT_TRUE(gres->diagnostics().has_cycles());
            STRATUM_EXPECT_EQ(gres->diagnostics().cycles.size(), 1u);
            const auto& cp = gres->diagnostics().cycles[0].path;
            STRATUM_EXPECT_EQ(cp.size(), 3u);
            STRATUM_EXPECT_EQ(cp[0], std::string("prefabs/a.stprefab"));
            STRATUM_EXPECT_EQ(cp[1], std::string("prefabs/b.stprefab"));
            STRATUM_EXPECT_EQ(cp[2], std::string("prefabs/a.stprefab"));
        }

        // Incremental cooker MUST reject cycle without hanging or writing outputs
        IncrementalCookConfig ccfg{};
        ccfg.project_root = proj;
        ccfg.root_scenes = {proj / "scenes" / "main.stscene"};
        ccfg.out_dir = tmp.path / "cycle2_out";
        auto cres = cook_incremental(ccfg);
        STRATUM_EXPECT_TRUE(cres.has_value());
        if (cres) {
            STRATUM_EXPECT_FALSE(cres->ok);
            STRATUM_EXPECT_EQ(cres->error_code, stratum::ErrorCode::ValidationError);
            STRATUM_EXPECT_TRUE(cres->graph.diagnostics().has_cycles());
        }
    }

    // 3b. 3-node cycle + self-loop: x -> y -> z -> x, and s -> s
    {
        const fs::path proj = tmp.path / "cycle3";
        write_text(proj / "prefabs" / "x.stprefab", R"st(
prefab "X" { version: 2 base: "y.stprefab" }
)st");
        write_text(proj / "prefabs" / "y.stprefab", R"st(
prefab "Y" { version: 2 base: "z.stprefab" }
)st");
        write_text(proj / "prefabs" / "z.stprefab", R"st(
prefab "Z" { version: 2 base: "x.stprefab" }
)st");
        write_text(proj / "prefabs" / "self.stprefab", R"st(
prefab "Self" { version: 2 base: "self.stprefab" }
)st");
        write_text(proj / "scenes" / "main.stscene", R"st(
scene "Cycle3Scene" {
  version: 2
  prefab_instance "P1" { prefab: "../prefabs/x.stprefab" }
  prefab_instance "P2" { prefab: "../prefabs/self.stprefab" }
}
)st");

        DependencyGraphBuildOptions opts{};
        opts.project_root = proj;
        opts.root_assets = {proj / "scenes" / "main.stscene"};
        auto gres = AssetDependencyGraph::build(opts);
        STRATUM_EXPECT_TRUE(gres.has_value());
        if (gres) {
            STRATUM_EXPECT_TRUE(gres->diagnostics().has_cycles());
            STRATUM_EXPECT_EQ(gres->diagnostics().cycles.size(), 2u);
            bool found_3cycle = false;
            bool found_self = false;
            for (const auto& c : gres->diagnostics().cycles) {
                if (c.path.size() == 4u &&
                    c.path[0] == "prefabs/x.stprefab" &&
                    c.path[1] == "prefabs/y.stprefab" &&
                    c.path[2] == "prefabs/z.stprefab" &&
                    c.path[3] == "prefabs/x.stprefab") {
                    found_3cycle = true;
                }
                if (c.path.size() == 2u &&
                    c.path[0] == "prefabs/self.stprefab" &&
                    c.path[1] == "prefabs/self.stprefab") {
                    found_self = true;
                }
            }
            STRATUM_EXPECT_TRUE(found_3cycle);
            STRATUM_EXPECT_TRUE(found_self);
        }
    }

    // 3c. Diamond DAG (NOT a cycle!) + Missing Dependencies + Orphans
    {
        const fs::path proj = tmp.path / "diag_mix";
        write_bytes(proj / "assets" / "shared.ppm", make_ppm_8x8(100u, 200u, 50u));
        write_bytes(proj / "assets" / "orphan_tex.ppm", make_ppm_8x8(20u, 20u, 20u));
        write_text(proj / "prefabs" / "orphan_prefab.stprefab",
                   "prefab \"Orphan\" { version: 2 entity \"E\" { mesh: \"proc://cube\" } }\n");
        write_text(proj / "prefabs" / "left.stprefab", R"st(
prefab "Left" {
  version: 2
  entity "L" {
    mesh: "proc://cube"
    material: { albedo: [1, 1, 1, 1], albedo_tex: "../assets/shared.ppm" }
  }
}
)st");
        write_text(proj / "prefabs" / "right.stprefab", R"st(
prefab "Right" {
  version: 2
  entity "R" {
    mesh: "proc://cube"
    material: { albedo: [1, 1, 1, 1], albedo_tex: "../assets/shared.ppm", normal_tex: "../assets/missing_normal.png" }
  }
}
)st");
        write_text(proj / "scenes" / "main.stscene", R"st(
scene "DiamondAndMissing" {
  version: 2
  entity "BrokenUuid" {
    mesh: "proc://sphere"
    material: { albedo: [1, 1, 1, 1], albedo_tex: "asset://11111111-2222-4333-8444-555555555555" }
  }
  prefab_instance "PL" { prefab: "../prefabs/left.stprefab" }
  prefab_instance "PR" { prefab: "../prefabs/right.stprefab" }
}
)st");

        DependencyGraphBuildOptions opts{};
        opts.project_root = proj;
        opts.root_assets = {proj / "scenes" / "main.stscene"};
        opts.scan_project_for_orphans = true;

        auto gres = AssetDependencyGraph::build(opts);
        STRATUM_EXPECT_TRUE(gres.has_value());
        if (gres) {
            STRATUM_EXPECT_FALSE(gres->diagnostics().has_cycles());
            STRATUM_EXPECT_TRUE(gres->diagnostics().has_missing_dependencies());
            STRATUM_EXPECT_EQ(gres->diagnostics().missing_dependencies.size(), 2u);

            bool found_missing_normal = false;
            bool found_missing_uuid = false;
            for (const auto& m : gres->diagnostics().missing_dependencies) {
                if (m.referencing_uri == "prefabs/right.stprefab" &&
                    m.field == "material.normal_tex" &&
                    m.missing_uri == "../assets/missing_normal.png") {
                    found_missing_normal = true;
                }
                if (m.referencing_uri == "scenes/main.stscene" &&
                    m.field == "material.albedo_tex" &&
                    m.missing_uri == "asset://11111111-2222-4333-8444-555555555555") {
                    found_missing_uuid = true;
                }
            }
            STRATUM_EXPECT_TRUE(found_missing_normal);
            STRATUM_EXPECT_TRUE(found_missing_uuid);

            STRATUM_EXPECT_TRUE(gres->diagnostics().has_orphans());
            STRATUM_EXPECT_EQ(gres->diagnostics().orphan_assets.size(), 2u);
            STRATUM_EXPECT_TRUE(vec_contains(gres->diagnostics().orphan_assets, "assets/orphan_tex.ppm"));
            STRATUM_EXPECT_TRUE(vec_contains(gres->diagnostics().orphan_assets, "prefabs/orphan_prefab.stprefab"));
        }

        // Strict cook MUST fail on missing deps; non-strict still cooks available assets
        IncrementalCookConfig strict_cfg{};
        strict_cfg.project_root = proj;
        strict_cfg.root_scenes = {proj / "scenes" / "main.stscene"};
        strict_cfg.out_dir = tmp.path / "diag_strict_out";
        strict_cfg.strict = true;
        auto sc = cook_incremental(strict_cfg);
        STRATUM_EXPECT_TRUE(sc.has_value());
        if (sc) {
            STRATUM_EXPECT_FALSE(sc->ok);
            STRATUM_EXPECT_EQ(sc->error_code, stratum::ErrorCode::NotFound);
        }
    }

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

// ============================================================================
// 4. 4-Pass Incremental Cook Proof + Blob/Manifest Corruption Recovery + ABI Bump
// ============================================================================

STRATUM_TEST(incremental_cook_four_pass_and_corruption_recovery) {
    using namespace stratum::assets;
    NvmeScratchDir tmp("inc_cook_4pass");

    {
        const fs::path proj = tmp.path / "proj";
        const fs::path out_dir = tmp.path / "cooked_out";

        // Branch A (will be edited): leaf_a.ppm -> mat_a.stmat -> nested_a.stprefab -> main.stscene
        // Branch B (unrelated):      leaf_b.ppm, mesh_b.obj -> prefab_b.stprefab -> main.stscene
        write_bytes(proj / "assets" / "leaf_a.ppm", make_ppm_8x8(240u, 80u, 40u));
        write_bytes(proj / "assets" / "leaf_b.ppm", make_ppm_8x8(40u, 180u, 220u));
        write_text(proj / "assets" / "mesh_b.obj",
                   "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n");
        write_text(proj / "materials" / "mat_a.stmat", R"st(
material "MatA" {
  version: 1
  node 1 "Tex" { kind: TextureSample texture: "../assets/leaf_a.ppm" srgb: true }
  node 2 "Master" { kind: MasterPBR }
  link 1.rgb -> 2.BaseColor
}
)st");
        write_text(proj / "prefabs" / "nested_a.stprefab", R"st(
prefab "NestedA" {
  version: 2
  entity "Orb" {
    pos: [0, 1, 0]
    mesh: "proc://sphere"
    material_graph: "../materials/mat_a.stmat"
  }
}
)st");
        write_text(proj / "prefabs" / "prefab_b.stprefab", R"st(
prefab "PrefabB" {
  version: 2
  entity "Block" {
    pos: [2, 0, 0]
    mesh: "../assets/mesh_b.obj"
    material: { albedo: [1, 1, 1, 1], albedo_tex: "../assets/leaf_b.ppm" }
  }
}
)st");
        write_text(proj / "scenes" / "main.stscene", R"st(
scene "FourPassScene" {
  version: 2
  camera "Cam" { pos: [0, 3, 8], look_at: [0, 0, 0], primary: true }
  prefab_instance "A" { prefab: "../prefabs/nested_a.stprefab" }
  prefab_instance "B" { prefab: "../prefabs/prefab_b.stprefab" }
}
)st");

        IncrementalCookConfig cfg{};
        cfg.project_root = proj;
        cfg.root_scenes = {proj / "scenes" / "main.stscene"};
        cfg.out_dir = out_dir;
        cfg.incremental = true;
        cfg.strict = true;

        // Pass 1: Cold cook (7 total assets, 0 cache hits, 7 cooked)
        auto p1 = cook_incremental(cfg);
        STRATUM_EXPECT_TRUE(p1.has_value());
        if (!p1) return;
        STRATUM_EXPECT_TRUE(p1->ok);
        STRATUM_EXPECT_EQ(p1->stats.total_assets, 7u);
        STRATUM_EXPECT_EQ(p1->stats.cooked_count, 7u);
        STRATUM_EXPECT_EQ(p1->stats.cache_hits, 0u);
        STRATUM_EXPECT_FALSE(p1->manifest_quarantined);
        STRATUM_EXPECT_TRUE(fs::is_regular_file(out_dir / "cook_manifest.json"));

        // Verify strict manifest round-trip
        auto man_loaded = load_cook_manifest(out_dir / "cook_manifest.json");
        STRATUM_EXPECT_TRUE(man_loaded.has_value());
        if (man_loaded) {
            STRATUM_EXPECT_EQ(man_loaded->entries.size(), 7u);
            STRATUM_EXPECT_EQ(
                serialize_cook_manifest_json(*man_loaded, 2),
                serialize_cook_manifest_json(p1->manifest, 2));
        }

        // Pass 2: Warm unchanged (100% cache hits, 0 recooks!)
        auto p2 = cook_incremental(cfg);
        STRATUM_EXPECT_TRUE(p2.has_value());
        if (!p2) return;
        STRATUM_EXPECT_TRUE(p2->ok);
        STRATUM_EXPECT_EQ(p2->stats.total_assets, 7u);
        STRATUM_EXPECT_EQ(p2->stats.cooked_count, 0u);
        STRATUM_EXPECT_EQ(p2->stats.cache_hits, 7u);
        STRATUM_EXPECT_NEAR(p2->stats.cache_hit_rate, 1.0, 1e-9);
        for (const auto& item : p2->items) {
            STRATUM_EXPECT_TRUE(item.cache_hit);
            STRATUM_EXPECT_EQ(item.reason, IncrementalCookReason::CacheHit);
        }

        // Pass 3: Edit leaf_a.ppm -> ONLY leaf_a.ppm, mat_a.stmat, nested_a.stprefab, main.stscene recook (4);
        //         leaf_b.ppm, mesh_b.obj, prefab_b.stprefab remain 100% cache hits (3)!
        write_bytes(proj / "assets" / "leaf_a.ppm", make_ppm_8x8(10u, 250u, 120u));
        auto p3 = cook_incremental(cfg);
        STRATUM_EXPECT_TRUE(p3.has_value());
        if (!p3) return;
        STRATUM_EXPECT_TRUE(p3->ok);
        STRATUM_EXPECT_EQ(p3->stats.total_assets, 7u);
        STRATUM_EXPECT_EQ(p3->stats.cooked_count, 4u);
        STRATUM_EXPECT_EQ(p3->stats.cache_hits, 3u);

        auto reason_of = [](const IncrementalCookReport& rep, const std::string& uri) {
            return rep.items.at(rep.by_uri.at(uri)).reason;
        };
        STRATUM_EXPECT_EQ(reason_of(*p3, "assets/leaf_a.ppm"), IncrementalCookReason::ContentChanged);
        STRATUM_EXPECT_EQ(reason_of(*p3, "materials/mat_a.stmat"), IncrementalCookReason::TransitiveDepChanged);
        STRATUM_EXPECT_EQ(reason_of(*p3, "prefabs/nested_a.stprefab"), IncrementalCookReason::TransitiveDepChanged);
        STRATUM_EXPECT_EQ(reason_of(*p3, "scenes/main.stscene"), IncrementalCookReason::TransitiveDepChanged);
        STRATUM_EXPECT_EQ(reason_of(*p3, "assets/leaf_b.ppm"), IncrementalCookReason::CacheHit);
        STRATUM_EXPECT_EQ(reason_of(*p3, "assets/mesh_b.obj"), IncrementalCookReason::CacheHit);
        STRATUM_EXPECT_EQ(reason_of(*p3, "prefabs/prefab_b.stprefab"), IncrementalCookReason::CacheHit);

        // Pass 4a: Delete cooked leaf_b.sttex -> targeted single-asset recook (1 cooked, 6 hits)
        std::error_code rm_ec;
        STRATUM_EXPECT_TRUE(fs::remove(out_dir / "assets" / "leaf_b.sttex", rm_ec));
        auto p4a = cook_incremental(cfg);
        STRATUM_EXPECT_TRUE(p4a.has_value());
        if (!p4a) return;
        STRATUM_EXPECT_TRUE(p4a->ok);
        STRATUM_EXPECT_EQ(p4a->stats.cooked_count, 1u);
        STRATUM_EXPECT_EQ(p4a->stats.cache_hits, 6u);
        STRATUM_EXPECT_EQ(reason_of(*p4a, "assets/leaf_b.ppm"), IncrementalCookReason::CookedFileMissing);
        STRATUM_EXPECT_TRUE(fs::is_regular_file(out_dir / "assets" / "leaf_b.sttex"));

        // Pass 4b: Corrupt 1 byte inside cooked mesh_b.stmesh -> detected via cooked_sha256 & targeted recook!
        {
            const fs::path mesh_cooked = out_dir / "assets" / "mesh_b.stmesh";
            std::string raw = read_text(mesh_cooked);
            STRATUM_EXPECT_TRUE(!raw.empty());
            raw.back() = static_cast<char>(raw.back() ^ 0xFF);
            write_text(mesh_cooked, raw);
        }
        auto p4b = cook_incremental(cfg);
        STRATUM_EXPECT_TRUE(p4b.has_value());
        if (!p4b) return;
        STRATUM_EXPECT_TRUE(p4b->ok);
        STRATUM_EXPECT_EQ(p4b->stats.cooked_count, 1u);
        STRATUM_EXPECT_EQ(p4b->stats.cache_hits, 6u);
        STRATUM_EXPECT_EQ(reason_of(*p4b, "assets/mesh_b.obj"), IncrementalCookReason::CookedFileCorrupt);

        // Pass 4c: Dry-run with bumped cooker ABI reports 7 planned recooks without mutating disk manifest
        {
            const std::string man_before = read_text(out_dir / "cook_manifest.json");
            IncrementalCookConfig dry_cfg = cfg;
            dry_cfg.dry_run = true;
            dry_cfg.cooker_abi_version_override = kCookerAbiVersion + 1u;
            auto pdry = cook_incremental(dry_cfg);
            STRATUM_EXPECT_TRUE(pdry.has_value());
            if (pdry) {
                STRATUM_EXPECT_TRUE(pdry->ok);
                STRATUM_EXPECT_TRUE(pdry->dry_run);
                STRATUM_EXPECT_EQ(pdry->stats.cooked_count, 7u);
                STRATUM_EXPECT_EQ(pdry->stats.cache_hits, 0u);
                STRATUM_EXPECT_EQ(reason_of(*pdry, "assets/leaf_b.ppm"), IncrementalCookReason::CookerAbiChanged);
            }
            STRATUM_EXPECT_EQ(read_text(out_dir / "cook_manifest.json"), man_before);
        }

        // Pass 4d: Corrupt cook_manifest.json (and path-traversal tampered manifest) -> quarantined & rebuilt cleanly!
        write_text(out_dir / "cook_manifest.json", "{ \"schema_version\": 1, \"entries\": [ truncated");
        auto p4d = cook_incremental(cfg);
        STRATUM_EXPECT_TRUE(p4d.has_value());
        if (!p4d) return;
        STRATUM_EXPECT_TRUE(p4d->ok);
        STRATUM_EXPECT_TRUE(p4d->manifest_quarantined);
        STRATUM_EXPECT_TRUE(!p4d->quarantined_manifest_path.empty());
        STRATUM_EXPECT_TRUE(fs::is_regular_file(p4d->quarantined_manifest_path));
        STRATUM_EXPECT_EQ(p4d->stats.cooked_count, 7u);

        // Immediate follow-up warm pass after quarantine recovery hits 100%!
        auto p4e = cook_incremental(cfg);
        STRATUM_EXPECT_TRUE(p4e.has_value());
        if (p4e) {
            STRATUM_EXPECT_TRUE(p4e->ok);
            STRATUM_EXPECT_FALSE(p4e->manifest_quarantined);
            STRATUM_EXPECT_EQ(p4e->stats.cache_hits, 7u);
            STRATUM_EXPECT_EQ(p4e->stats.cooked_count, 0u);
        }

        // Strict parser rejects path-traversal cooked_rel_path
        const std::string bad_traversal = R"json({
  "schema_version": 1,
  "cooker_abi_version": 1,
  "project_root": "/proj",
  "root_uris": ["scenes/main.stscene"],
  "entries": [{
    "asset_id": "11111111-2222-4333-8444-555555555555",
    "uri": "assets/x.ppm",
    "type": "texture",
    "content_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "import_settings_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "transitive_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "cooker_abi_version": 1,
    "cooked_rel_path": "../../etc/passwd",
    "cooked_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "cooked_bytes": 10
  }]
})json";
        STRATUM_EXPECT_FALSE(parse_cook_manifest_json(bad_traversal).has_value());
    }

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

// ============================================================================
// 5. Dual-Game Relocated Cooked Bundle Proof (Aether Citadel + Solaris Vanguard)
//    + MCP project.package & CLI run_cook_cli Verification
// ============================================================================

STRATUM_TEST(dual_game_relocated_cooked_bundles_aether_and_solaris) {
    using namespace stratum::assets;
    NvmeScratchDir tmp("dual_game_cook");

    // Register Aether Citadel & Solaris Vanguard custom plugin material nodes via RAII guard
    // so both games' relocated cooked .stmat shaders compile cleanly across all CPU-only/cross-OS CI jobs.
    struct ScopedCustomMaterialNodes {
        ScopedCustomMaterialNodes() {
            auto make_mix_node = [](const stratum::scene::CustomMaterialNodeEvalInput& in)
                -> stratum::Result<stratum::scene::CustomMaterialNodeEvalOutput> {
                stratum::scene::CustomMaterialNodeEvalOutput out{};
                out.output_type = stratum::scene::MaterialPinType::Vec3;
                out.glsl_expr = std::format("mix({}, {}, clamp({}, 0.0, 1.0))",
                                            in.input_a_glsl, in.input_b_glsl, in.input_t_glsl);
                const float t = std::clamp(in.cpu_t, 0.0f, 1.0f);
                out.cpu_rgb = stratum::Float3{
                    in.cpu_a.x * (1.0f - t) + in.cpu_b.x * t,
                    in.cpu_a.y * (1.0f - t) + in.cpu_b.y * t,
                    in.cpu_a.z * (1.0f - t) + in.cpu_b.z * t
                };
                return out;
            };
            (void)stratum::scene::global_custom_material_node_registry().register_node(
                "AetherRelicGlow", make_mix_node);
            (void)stratum::scene::global_custom_material_node_registry().register_node(
                "SolarisShieldPulse", make_mix_node);
        }
        ~ScopedCustomMaterialNodes() {
            (void)stratum::scene::global_custom_material_node_registry().unregister_node("AetherRelicGlow");
            (void)stratum::scene::global_custom_material_node_registry().unregister_node("SolarisShieldPulse");
        }
    } custom_nodes_guard;

    const fs::path repo_root(STRATUM_TEST_SOURCE_DIR);

    // ---- Game 1: Aether Citadel (level1_courtyard.stscene) ----
    {
        const fs::path src_copy = tmp.path / "aether_src";
        const fs::path cooked_dir = tmp.path / "aether_cooked";
        const fs::path relocated_dir = tmp.path / "aether_relocated";
        copy_dir_filtered(repo_root / "samples" / "aether_citadel", src_copy);

        IncrementalCookConfig cfg{};
        cfg.project_root = src_copy;
        cfg.root_scenes = {src_copy / "scenes" / "level1_courtyard.stscene"};
        cfg.out_dir = cooked_dir;
        cfg.incremental = true;
        cfg.strict = true;

        // Cold pass
        auto c1 = cook_incremental(cfg);
        STRATUM_EXPECT_TRUE(c1.has_value());
        if (!c1) return;
        STRATUM_EXPECT_TRUE(c1->ok);
        STRATUM_EXPECT_TRUE(c1->graph.diagnostics().is_clean());
        STRATUM_EXPECT_TRUE(c1->stats.total_assets >= 15u);
        STRATUM_EXPECT_EQ(c1->stats.cooked_count, c1->stats.total_assets);
        STRATUM_EXPECT_EQ(c1->stats.cache_hits, 0u);

        // Verify transitive reverse impact from leaf texture `assets/arcane_runes.png`
        // (level1_courtyard -> aether_relic_variant -> aether_relic.stmat -> arcane_runes.png)
        const auto rev_runes = c1->graph.transitive_dependents("assets/arcane_runes.png");
        STRATUM_EXPECT_TRUE(vec_contains(rev_runes, "materials/aether_relic.stmat"));
        STRATUM_EXPECT_TRUE(vec_contains(rev_runes, "prefabs/aether_relic_variant.stprefab"));
        STRATUM_EXPECT_TRUE(vec_contains(rev_runes, "scenes/level1_courtyard.stscene"));

        // Verify orphans discovered (e.g., level2_sanctum.stscene / citadel_cinematic_v2.stseq)
        STRATUM_EXPECT_TRUE(c1->graph.diagnostics().has_orphans());
        STRATUM_EXPECT_TRUE(vec_contains(c1->graph.diagnostics().orphan_assets,
                                         "scenes/level2_sanctum.stscene"));

        // Warm pass (100% cache hits) + verify zero host absolute path leak in cook_manifest.json
        {
            const std::string cman_txt = read_text(cooked_dir / "cook_manifest.json");
            STRATUM_EXPECT_TRUE(cman_txt.find("\"project_root\": \".\"") != std::string::npos);
            STRATUM_EXPECT_EQ(cman_txt.find(src_copy.generic_string()), std::string::npos);
            STRATUM_EXPECT_EQ(cman_txt.find(repo_root.generic_string()), std::string::npos);
        }
        auto c2 = cook_incremental(cfg);
        STRATUM_EXPECT_TRUE(c2.has_value());
        if (c2) {
            STRATUM_EXPECT_TRUE(c2->ok);
            STRATUM_EXPECT_EQ(c2->stats.cooked_count, 0u);
            STRATUM_EXPECT_EQ(c2->stats.cache_hits, c2->stats.total_assets);
        }

        // Relocate cooked bundle AND DELETE source project + original cooked dir!
        copy_dir_filtered(cooked_dir, relocated_dir);
        std::error_code ec;
        fs::remove_all(src_copy, ec);
        fs::remove_all(cooked_dir, ec);
        STRATUM_EXPECT_FALSE(fs::exists(src_copy, ec));

        // Load relocated cooked scene through a fresh standalone AssetRegistry (ZERO AssetDatabase!)
        // AND execute real SimulationSession ticks!
        const fs::path reloc_scene = relocated_dir / "scenes" / "level1_courtyard.stscene";
        STRATUM_EXPECT_TRUE(fs::is_regular_file(reloc_scene));
        {
            auto doc_res = stratum::scene::load_stscene(reloc_scene);
            STRATUM_EXPECT_TRUE(doc_res.has_value());
            if (doc_res) {
                auto exp_res = stratum::scene::resolve_scene_prefabs(
                    *doc_res, reloc_scene.parent_path(), nullptr);
                STRATUM_EXPECT_TRUE(exp_res.has_value());
                if (exp_res) {
                    AssetRegistry fresh_reg; // NO AssetDatabase!
                    uint32_t loaded_meshes = 0u;
                    uint32_t loaded_textures = 0u;
                    for (const auto& ent : exp_res->expanded_doc.entities) {
                        if (!ent.mesh.empty()) {
                            auto mid = fresh_reg.load_mesh(ent.mesh, reloc_scene.parent_path());
                            STRATUM_EXPECT_TRUE(mid.has_value());
                            if (mid) ++loaded_meshes;
                        }
                        if (ent.material) {
                            auto load_tex_if_set = [&](const std::string& uri, bool srgb) {
                                if (uri.empty()) return;
                                auto tid = fresh_reg.load_texture(uri, reloc_scene.parent_path(), srgb);
                                STRATUM_EXPECT_TRUE(tid.has_value());
                                if (tid) ++loaded_textures;
                            };
                            load_tex_if_set(ent.material->albedo_tex, true);
                            load_tex_if_set(ent.material->normal_tex, false);
                            load_tex_if_set(ent.material->orm_tex, false);
                            load_tex_if_set(ent.material->emissive_tex, true);
                        }
                    }
                    STRATUM_EXPECT_TRUE(loaded_meshes >= 10u);
                    STRATUM_EXPECT_TRUE(loaded_textures >= 5u);
                    fresh_reg.clear();
                }
            }

            stratum::runtime::SimulationSession sim;
            stratum::runtime::SimulationSessionConfig scfg{};
            scfg.enable_audio = false;
            scfg.enable_animation = true;
            scfg.enable_scripts = true;
            scfg.scene_path = reloc_scene;
            auto ist = sim.init(scfg);
            if (!ist) {
                std::fprintf(stderr, "[Aether SimulationSession::init error] %s\n", ist.error().message.c_str());
            }
            STRATUM_EXPECT_TRUE(ist.has_value());
            if (ist) {
                STRATUM_EXPECT_TRUE(sim.entity_map().entities.size() >= 25u);
                for (uint32_t tick = 0u; tick < 15u; ++tick) {
                    auto step_res = sim.step_frame_simulation(1.0f / 60.0f);
                    STRATUM_EXPECT_TRUE(step_res.has_value());
                    if (!step_res) break;
                }
                sim.shutdown();
            }
        }
    }

    // ---- Game 2: Solaris Vanguard (orbital_bastion.stscene + orbital_spire.stscene) ----
    {
        const fs::path src_copy = tmp.path / "solaris_src";
        const fs::path cooked_dir = tmp.path / "solaris_cooked";
        const fs::path relocated_dir = tmp.path / "solaris_relocated";
        copy_dir_filtered(repo_root / "samples" / "solaris_vanguard", src_copy);

        IncrementalCookConfig cfg{};
        cfg.project_root = src_copy;
        cfg.root_scenes = {
            src_copy / "scenes" / "orbital_bastion.stscene",
            src_copy / "scenes" / "orbital_spire.stscene"
        };
        cfg.out_dir = cooked_dir;
        cfg.incremental = true;
        cfg.strict = true;

        auto c1 = cook_incremental(cfg);
        STRATUM_EXPECT_TRUE(c1.has_value());
        if (!c1) return;
        STRATUM_EXPECT_TRUE(c1->ok);
        STRATUM_EXPECT_TRUE(c1->graph.diagnostics().is_clean());
        STRATUM_EXPECT_TRUE(c1->stats.total_assets >= 6u);
        STRATUM_EXPECT_EQ(c1->stats.cooked_count, c1->stats.total_assets);
        STRATUM_EXPECT_EQ(c1->stats.cache_hits, 0u);

        // Shared material reverse impact covers BOTH Solaris Vanguard scenes!
        const auto rev_shield = c1->graph.reverse_dependents("materials/solaris_shield.stmat");
        STRATUM_EXPECT_TRUE(vec_contains(rev_shield, "scenes/orbital_bastion.stscene"));
        STRATUM_EXPECT_TRUE(vec_contains(rev_shield, "scenes/orbital_spire.stscene"));

        // Warm pass (100% cache hits) + verify zero host absolute path leak in cook_manifest.json
        {
            const std::string cman_txt = read_text(cooked_dir / "cook_manifest.json");
            STRATUM_EXPECT_TRUE(cman_txt.find("\"project_root\": \".\"") != std::string::npos);
            STRATUM_EXPECT_EQ(cman_txt.find(src_copy.generic_string()), std::string::npos);
            STRATUM_EXPECT_EQ(cman_txt.find(repo_root.generic_string()), std::string::npos);
        }
        auto c2 = cook_incremental(cfg);
        STRATUM_EXPECT_TRUE(c2.has_value());
        if (c2) {
            STRATUM_EXPECT_TRUE(c2->ok);
            STRATUM_EXPECT_EQ(c2->stats.cooked_count, 0u);
            STRATUM_EXPECT_EQ(c2->stats.cache_hits, c2->stats.total_assets);
        }

        // Relocate cooked bundle AND DELETE source project + original cooked dir!
        copy_dir_filtered(cooked_dir, relocated_dir);
        std::error_code ec;
        fs::remove_all(src_copy, ec);
        fs::remove_all(cooked_dir, ec);
        STRATUM_EXPECT_FALSE(fs::exists(src_copy, ec));

        for (const char* scene_name : {"orbital_bastion.stscene", "orbital_spire.stscene"}) {
            const fs::path reloc_scene = relocated_dir / "scenes" / scene_name;
            STRATUM_EXPECT_TRUE(fs::is_regular_file(reloc_scene));

            stratum::runtime::SimulationSession sim;
            stratum::runtime::SimulationSessionConfig scfg{};
            scfg.enable_audio = false;
            scfg.enable_animation = true;
            scfg.enable_scripts = true;
            scfg.scene_path = reloc_scene;
            auto ist = sim.init(scfg);
            if (!ist) {
                std::fprintf(stderr, "[Solaris %s SimulationSession::init error] %s\n",
                             scene_name, ist.error().message.c_str());
            }
            STRATUM_EXPECT_TRUE(ist.has_value());
            if (ist) {
                STRATUM_EXPECT_TRUE(sim.entity_map().entities.size() >= 3u);
                for (uint32_t tick = 0u; tick < 15u; ++tick) {
                    auto step_res = sim.step_frame_simulation(1.0f / 60.0f);
                    STRATUM_EXPECT_TRUE(step_res.has_value());
                    if (!step_res) break;
                }
                sim.shutdown();
            }
        }
    }

    // ---- MCP project.package enrichment & tool count invariant (30 built-in tools) ----
    {
        STRATUM_EXPECT_EQ(stratum::mcp::AuthoringSession::tool_definitions().size(), 34u);

        const fs::path mcp_proj = tmp.path / "mcp_proj";
        write_bytes(mcp_proj / "assets" / "used.ppm", make_ppm_8x8(180u, 90u, 45u));
        write_bytes(mcp_proj / "assets" / "unused.ppm", make_ppm_8x8(10u, 20u, 30u));
        const fs::path mcp_scene = mcp_proj / "scenes" / "pkg.stscene";
        write_text(mcp_scene, R"st(
scene "McpPkgTest" {
  version: 2
  camera "Cam" { pos: [0, 3, 8], look_at: [0, 0, 0], primary: true }
  entity "Box" {
    pos: [0, 0, 0]
    mesh: "proc://cube"
    material: { albedo: [1, 1, 1, 1], albedo_tex: "../assets/used.ppm" }
  }
}
)st");

        stratum::mcp::AuthoringSession session;
        stratum::mcp::AuthoringSessionConfig acfg{};
        acfg.project_dir = mcp_proj;
        acfg.scene_path = mcp_scene;
        acfg.auto_save = false;
        STRATUM_EXPECT_TRUE(session.init(acfg).has_value());

        const fs::path pkg_out = tmp.path / "mcp_pkg_out";
        const fs::path pkg_cache = tmp.path / "mcp_pkg_cache";
        stratum::scene::JsonValue args = stratum::scene::JsonValue::make_object();
        args.set("out_dir", pkg_out.string());
        args.set("cache_dir", pkg_cache.string());
        args.set("incremental", true);
        args.set("check_deps", true);
        args.set("strict_deps", true);
        args.set("find_orphans", true);
        args.set("deploy", false);

        auto res = session.call_tool("project.package", args);
        STRATUM_EXPECT_TRUE(res.has_value());
        if (res) {
            const auto* dg = res->find("dependency_graph");
            const auto* ic = res->find("incremental_cook");
            STRATUM_EXPECT_TRUE(dg != nullptr && dg->is_object());
            STRATUM_EXPECT_TRUE(ic != nullptr && ic->is_object());
            if (dg) {
                STRATUM_EXPECT_EQ(static_cast<uint64_t>(dg->find("cycle_count")->number_val), 0ULL);
                STRATUM_EXPECT_EQ(static_cast<uint64_t>(dg->find("missing_dependency_count")->number_val), 0ULL);
                STRATUM_EXPECT_EQ(static_cast<uint64_t>(dg->find("orphan_count")->number_val), 1ULL);
                const auto* orphs = dg->find("orphans");
                STRATUM_EXPECT_TRUE(orphs && orphs->is_array() && orphs->array_val.size() == 1u);
                STRATUM_EXPECT_TRUE(dg->find("root_transitive_sha256") != nullptr &&
                                    is_valid_sha256_hex(dg->find("root_transitive_sha256")->string_val));
            }
        }
        session.shutdown();
    }

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

// ============================================================================
// 6. Adversarial Regression Coverage (Audit #1177 Defects 1-6)
// ============================================================================

STRATUM_TEST(adversarial_regressions_audit_1177) {
    using namespace stratum::assets;
    NvmeScratchDir tmp("adv_audit_1177");

    // Defect 1: Stem collision changes child cooked_rel_path -> parent prefab MUST invalidate (no false cache hit!)
    {
        const fs::path proj = tmp.path / "stem_proj";
        const fs::path out_dir = tmp.path / "stem_out";
        write_bytes(proj / "assets" / "tex.ppm", make_ppm_8x8(220u, 30u, 30u));
        write_text(proj / "prefabs" / "p1.stprefab", R"st(
prefab "P1" {
  version: 2
  entity "E1" {
    mesh: "proc://cube"
    material: { albedo: [1, 1, 1, 1], albedo_tex: "../assets/tex.ppm" }
  }
}
)st");
        write_text(proj / "scenes" / "main.stscene", R"st(
scene "StemScene" {
  version: 2
  prefab_instance "I1" { prefab: "../prefabs/p1.stprefab" }
}
)st");

        IncrementalCookConfig cfg{};
        cfg.project_root = proj;
        cfg.root_scenes = {proj / "scenes" / "main.stscene"};
        cfg.out_dir = out_dir;
        cfg.incremental = true;
        cfg.strict = true;

        auto p1 = cook_incremental(cfg);
        STRATUM_EXPECT_TRUE(p1.has_value() && p1->ok);
        if (!p1) return;
        STRATUM_EXPECT_EQ(p1->items.at(p1->by_uri.at("assets/tex.ppm")).entry.cooked_rel_path,
                          std::string("assets/tex.sttex"));

        // Add sibling `assets/tex.png` (< `assets/tex.ppm` lexicographically -> steals `assets/tex.sttex`!)
        const fs::path sample_png = fs::path(STRATUM_TEST_SOURCE_DIR) /
            "samples" / "aether_citadel" / "assets" / "north" / "stone.png";
        std::error_code cpec;
        fs::copy_file(sample_png, proj / "assets" / "tex.png", fs::copy_options::overwrite_existing, cpec);
        STRATUM_EXPECT_FALSE(static_cast<bool>(cpec));

        write_text(proj / "prefabs" / "p2.stprefab", R"st(
prefab "P2" {
  version: 2
  entity "E2" {
    mesh: "proc://cube"
    material: { albedo: [1, 1, 1, 1], albedo_tex: "../assets/tex.png" }
  }
}
)st");
        write_text(proj / "scenes" / "main.stscene", R"st(
scene "StemScene" {
  version: 2
  prefab_instance "I1" { prefab: "../prefabs/p1.stprefab" }
  prefab_instance "I2" { prefab: "../prefabs/p2.stprefab" }
}
)st");

        auto p2 = cook_incremental(cfg);
        STRATUM_EXPECT_TRUE(p2.has_value() && p2->ok);
        if (!p2) return;

        const auto& ppm_item = p2->items.at(p2->by_uri.at("assets/tex.ppm"));
        const auto& png_item = p2->items.at(p2->by_uri.at("assets/tex.png"));
        const auto& p1_item = p2->items.at(p2->by_uri.at("prefabs/p1.stprefab"));
        STRATUM_EXPECT_EQ(png_item.entry.cooked_rel_path, std::string("assets/tex.sttex"));
        STRATUM_EXPECT_NE(ppm_item.entry.cooked_rel_path, std::string("assets/tex.sttex"));
        STRATUM_EXPECT_EQ(ppm_item.reason, IncrementalCookReason::OutputPathChanged);
        STRATUM_EXPECT_FALSE(p1_item.cache_hit);
        STRATUM_EXPECT_EQ(p1_item.reason, IncrementalCookReason::TransitiveDepChanged);

        // Verify cooked p1.stprefab points to disambiguated .ppm .sttex, NOT assets/tex.sttex!
        const std::string cooked_p1_text = read_text(out_dir / "prefabs" / "p1.stprefab");
        const std::string expected_p1_ref = "../" + ppm_item.entry.cooked_rel_path;
        STRATUM_EXPECT_TRUE(cooked_p1_text.find(expected_p1_ref) != std::string::npos);

        // Verify warm Pass 3 achieves 100% cache hits
        auto p3 = cook_incremental(cfg);
        STRATUM_EXPECT_TRUE(p3.has_value() && p3->ok);
        if (p3) {
            STRATUM_EXPECT_EQ(p3->stats.cooked_count, 0u);
            STRATUM_EXPECT_EQ(p3->stats.cache_hits, p3->stats.total_assets);
        }
    }

    // Defect 2: External asset outside project_root remaps safely under `_external/` (no escape write, no self-quarantine!)
    {
        const fs::path ext_dir = tmp.path / "ext_shared";
        const fs::path proj = tmp.path / "ext_proj";
        const fs::path out_dir = tmp.path / "ext_out";
        write_bytes(ext_dir / "shared_ext.ppm", make_ppm_8x8(80u, 220u, 90u));
        write_text(proj / "scenes" / "main.stscene", R"st(
scene "ExtRefScene" {
  version: 2
  entity "ExtBox" {
    mesh: "proc://cube"
    material: { albedo: [1, 1, 1, 1], albedo_tex: "../../ext_shared/shared_ext.ppm" }
  }
}
)st");

        IncrementalCookConfig cfg{};
        cfg.project_root = proj;
        cfg.root_scenes = {proj / "scenes" / "main.stscene"};
        cfg.out_dir = out_dir;
        cfg.incremental = true;
        cfg.strict = true;

        auto e1 = cook_incremental(cfg);
        STRATUM_EXPECT_TRUE(e1.has_value() && e1->ok);
        if (e1) {
            STRATUM_EXPECT_FALSE(e1->manifest_quarantined);
            std::error_code ec;
            STRATUM_EXPECT_FALSE(fs::exists(ext_dir / "shared_ext.sttex", ec));
            bool found_external_remapped = false;
            for (const auto& item : e1->items) {
                if (item.entry.type == AssetType::Texture) {
                    STRATUM_EXPECT_TRUE(item.entry.cooked_rel_path.starts_with("_external/"));
                    STRATUM_EXPECT_TRUE(fs::is_regular_file(out_dir / item.entry.cooked_rel_path, ec));
                    found_external_remapped = true;
                }
            }
            STRATUM_EXPECT_TRUE(found_external_remapped);
        }

        // Pass 2 must NOT self-quarantine and must achieve 100% cache hits!
        auto e2 = cook_incremental(cfg);
        STRATUM_EXPECT_TRUE(e2.has_value() && e2->ok);
        if (e2) {
            STRATUM_EXPECT_FALSE(e2->manifest_quarantined);
            STRATUM_EXPECT_EQ(e2->stats.cooked_count, 0u);
            STRATUM_EXPECT_EQ(e2->stats.cache_hits, e2->stats.total_assets);
        }
    }

    // Defect 3: Backslash traversal rejection + Symlink escape refusal (both cook and --clean)
    {
        auto make_manifest_with_rel = [](std::string_view rel_escaped) {
            return std::string(R"json({
  "schema_version": 1,
  "cooker_abi_version": 1,
  "project_root": ".",
  "root_uris": ["scenes/main.stscene"],
  "entries": [{
    "asset_id": "11111111-2222-4333-8444-555555555555",
    "uri": "assets/x.ppm",
    "type": "texture",
    "content_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "import_settings_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "transitive_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "cooker_abi_version": 1,
    "cooked_rel_path": ")json") + std::string(rel_escaped) + R"json(",
    "cooked_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "cooked_bytes": 10
  }]
})json";
        };

        STRATUM_EXPECT_FALSE(parse_cook_manifest_json(make_manifest_with_rel("..\\\\..\\\\outside.txt")).has_value());
        STRATUM_EXPECT_FALSE(parse_cook_manifest_json(make_manifest_with_rel("assets\\\\..\\\\..\\\\outside.txt")).has_value());
        STRATUM_EXPECT_FALSE(parse_cook_manifest_json(make_manifest_with_rel("assets/trailing/")).has_value());
        STRATUM_EXPECT_FALSE(parse_cook_manifest_json(make_manifest_with_rel("./assets/dot.sttex")).has_value());
        STRATUM_EXPECT_FALSE(parse_cook_manifest_json(make_manifest_with_rel("assets//double.sttex")).has_value());
        STRATUM_EXPECT_FALSE(parse_cook_manifest_json(make_manifest_with_rel("/etc/passwd")).has_value());
        STRATUM_EXPECT_FALSE(parse_cook_manifest_json(make_manifest_with_rel("C:/Windows/win.ini")).has_value());

#if !defined(_WIN32)
        const fs::path sym_proj = tmp.path / "sym_proj";
        const fs::path sym_out = tmp.path / "sym_out";
        const fs::path outside_dir = tmp.path / "outside_victim";
        write_bytes(sym_proj / "assets" / "a.ppm", make_ppm_8x8(10u, 20u, 30u));
        write_text(sym_proj / "scenes" / "main.stscene", R"st(
scene "SymScene" {
  version: 2
  entity "E" { mesh: "proc://cube" material: { albedo_tex: "../assets/a.ppm" } }
}
)st");
        write_text(outside_dir / "a.sttex", "DO_NOT_DELETE_OR_OVERWRITE");

        std::error_code sec;
        fs::create_directories(sym_out, sec);
        fs::create_directory_symlink(outside_dir, sym_out / "assets", sec);
        STRATUM_EXPECT_FALSE(static_cast<bool>(sec));

        IncrementalCookConfig scfg{};
        scfg.project_root = sym_proj;
        scfg.root_scenes = {sym_proj / "scenes" / "main.stscene"};
        scfg.out_dir = sym_out;
        scfg.clean = true;
        auto sres = cook_incremental(scfg);
        STRATUM_EXPECT_TRUE(sres.has_value());
        if (sres) {
            STRATUM_EXPECT_FALSE(sres->ok);
            STRATUM_EXPECT_EQ(sres->error_code, stratum::ErrorCode::ValidationError);
        }
        STRATUM_EXPECT_EQ(read_text(outside_dir / "a.sttex"), std::string("DO_NOT_DELETE_OR_OVERWRITE"));
#endif
    }

    // Defect 5: Windows `\` path separators in scene URIs and find_node / reverse_dependents on POSIX
    {
        const fs::path proj = tmp.path / "winsep_proj";
        write_bytes(proj / "assets" / "sub" / "leaf.ppm", make_ppm_8x8(15u, 150u, 220u));
        write_text(proj / "scenes" / "main.stscene", R"st(
scene "WinSepScene" {
  version: 2
  entity "W" {
    mesh: "proc://cube"
    material: { albedo: [1, 1, 1, 1], albedo_tex: "..\\assets\\sub\\leaf.ppm" }
  }
}
)st");

        DependencyGraphBuildOptions gopts{};
        gopts.project_root = proj;
        gopts.root_assets = {proj / "scenes" / "main.stscene"};
        auto gres = AssetDependencyGraph::build(gopts);
        STRATUM_EXPECT_TRUE(gres.has_value());
        if (gres) {
            STRATUM_EXPECT_TRUE(gres->diagnostics().is_clean());
            STRATUM_EXPECT_TRUE(gres->find_node("assets\\sub\\leaf.ppm") != nullptr);
            const auto rev = gres->reverse_dependents("assets\\sub\\leaf.ppm");
            STRATUM_EXPECT_TRUE(vec_contains(rev, "scenes/main.stscene"));
        }
    }

    // Defect 6: Strict JSON parser rejects unknown keys, duplicate keys, malformed numbers; UTF-8 \uXXXX
    {
        const std::string valid_base = R"json({
  "schema_version": 1,
  "cooker_abi_version": 1,
  "project_root": "caf\u00e9",
  "root_uris": [],
  "entries": []
})json";
        auto ok_man = parse_cook_manifest_json(valid_base);
        STRATUM_EXPECT_TRUE(ok_man.has_value());
        if (ok_man) {
            STRATUM_EXPECT_EQ(ok_man->project_root, std::string("caf\xC3\xA9"));
        }

        STRATUM_EXPECT_FALSE(parse_cook_manifest_json(R"json({
  "schema_version": 1,
  "cooker_abi_version": 1,
  "project_root": ".",
  "root_uris": [],
  "entries": [],
  "rogue_unknown_key": 42
})json").has_value());

        STRATUM_EXPECT_FALSE(parse_cook_manifest_json(R"json({
  "schema_version": 1,
  "cooker_abi_version": 1,
  "project_root": ".",
  "root_uris": [],
  "entries": [{
    "asset_id": "11111111-2222-4333-8444-555555555555",
    "uri": "assets/x.ppm",
    "type": "texture",
    "content_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "import_settings_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "transitive_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "cooker_abi_version": 1,
    "cooked_rel_path": "assets/x.sttex",
    "cooked_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "cooked_bytes": 10,
    "rogue_entry_key": true
  }]
})json").has_value());

        STRATUM_EXPECT_FALSE(parse_cook_manifest_json(R"json({
  "schema_version": 1,
  "schema_version": 1,
  "cooker_abi_version": 1,
  "project_root": ".",
  "root_uris": [],
  "entries": []
})json").has_value());

        STRATUM_EXPECT_FALSE(parse_cook_manifest_json(R"json({
  "schema_version": 01,
  "cooker_abi_version": 1,
  "project_root": ".",
  "root_uris": [],
  "entries": []
})json").has_value());
        STRATUM_EXPECT_FALSE(parse_cook_manifest_json(R"json({
  "schema_version": 1.,
  "cooker_abi_version": 1,
  "project_root": ".",
  "root_uris": [],
  "entries": []
})json").has_value());
        STRATUM_EXPECT_FALSE(parse_cook_manifest_json(R"json({
  "schema_version": 1e,
  "cooker_abi_version": 1,
  "project_root": ".",
  "root_uris": [],
  "entries": []
})json").has_value());

        STRATUM_EXPECT_FALSE(parse_dependency_graph_json(R"json({
  "schema_version": 1,
  "project_root": ".",
  "root_uris": [],
  "topological_order": [],
  "nodes": [],
  "diagnostics": { "cycles": [], "missing_dependencies": [], "orphan_assets": [], "warnings": [] },
  "rogue_key": 1
})json").has_value());
        STRATUM_EXPECT_FALSE(parse_dependency_graph_json(R"json({
  "schema_version": 1,
  "project_root": ".",
  "project_root": ".",
  "root_uris": [],
  "topological_order": [],
  "nodes": [],
  "diagnostics": { "cycles": [], "missing_dependencies": [], "orphan_assets": [], "warnings": [] }
})json").has_value());
    }

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

int main() {
    return stratum::run_all_tests();
}
