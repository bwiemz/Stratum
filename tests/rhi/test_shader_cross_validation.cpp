#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/rhi/backend_plan.hpp"
#include "stratum/rhi/shader_cache.hpp"
#include "stratum/rhi/shader_cross.hpp"
#if !defined(STRATUM_NO_VULKAN) && defined(STRATUM_ENABLE_OPENGL)
#include "stratum/rhi/gl_rhi_backend.hpp"
#endif
#include "stratum/test/test_harness.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <filesystem>
#include <format>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

using namespace stratum;
using namespace stratum::rhi;

namespace {

struct ScopedScratchDir {
    std::filesystem::path dir;
    explicit ScopedScratchDir(std::string_view tag) {
        std::error_code ec;
#if defined(STRATUM_BINARY_DIR)
        dir = std::filesystem::path(STRATUM_BINARY_DIR) / std::format("_scratch_{}_{}", tag, core::os_pid());
#else
        dir = std::filesystem::current_path(ec) / std::format("_scratch_{}_{}", tag, core::os_pid());
#endif
        std::filesystem::remove_all(dir, ec);
        std::filesystem::create_directories(dir, ec);
    }
    ~ScopedScratchDir() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

[[maybe_unused]] std::string glslang_stage_flag(ShaderStage stage) {
    switch (stage) {
        case ShaderStage::Vertex:   return "vert";
        case ShaderStage::Fragment: return "frag";
        case ShaderStage::Compute:  return "comp";
        default:                    return "frag";
    }
}

bool write_text_file(const std::filesystem::path& path, std::string_view text) {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) return false;
    ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
    return ofs.good();
}

struct SpvBuilder {
    std::vector<uint32_t> words;

    void emit(uint16_t op, std::initializer_list<uint32_t> ops) {
        words.push_back((static_cast<uint32_t>(ops.size() + 1u) << 16u) | static_cast<uint32_t>(op));
        words.insert(words.end(), ops);
    }

    void emit_str(uint16_t op, std::initializer_list<uint32_t> prefix, std::string_view s,
                  std::initializer_list<uint32_t> suffix = {}) {
        const size_t str_words = (s.size() / 4u) + 1u;
        const size_t total = 1u + prefix.size() + str_words + suffix.size();
        words.push_back((static_cast<uint32_t>(total) << 16u) | static_cast<uint32_t>(op));
        words.insert(words.end(), prefix);
        for (size_t i = 0u; i < str_words; ++i) {
            uint32_t word = 0u;
            for (size_t c = 0u; c < 4u; ++c) {
                const size_t idx = i * 4u + c;
                if (idx < s.size()) word |= (static_cast<uint32_t>(static_cast<uint8_t>(s[idx])) << (c * 8u));
            }
            words.push_back(word);
        }
        words.insert(words.end(), suffix);
    }
};

// Builds a valid minimal SPIR-V 1.3 fragment shader binary WITH a real OpFunction body
// (arithmetic, OpFMul/OpFAdd, OpSelectionMerge/OpBranchConditional/OpPhi, OpStore)
// for pure-CPU / sanitizer verification when compiled .spv files are absent.
std::vector<uint32_t> build_synthetic_decompile_fragment_spv() {
    SpvBuilder b;
    // Header: Magic, SPIR-V 1.3, Generator 0, Bound 40, Schema 0
    b.words.push_back(ShaderCrossCompiler::kSpirvMagic);
    b.words.push_back(0x00010300u);
    b.words.push_back(0u);
    b.words.push_back(40u);
    b.words.push_back(0u);

    b.emit(17u, {1u});                         // OpCapability Shader
    b.emit(14u, {0u, 1u});                     // OpMemoryModel Logical GLSL450
    b.emit_str(15u, {4u, 4u}, "main", {10u, 12u}); // OpEntryPoint Fragment %4 "main" %10 %12
    b.emit(16u, {4u, 7u});                     // OpExecutionMode %4 OriginUpperLeft

    b.emit_str(5u, {10u}, "in_color");
    b.emit_str(5u, {12u}, "out_color");
    b.emit_str(5u, {15u}, "Params");
    b.emit_str(6u, {14u, 0u}, "tint");
    b.emit_str(6u, {14u, 1u}, "gain");

    b.emit(71u, {10u, 30u, 0u});               // Location 0
    b.emit(71u, {12u, 30u, 0u});               // Location 0
    b.emit(71u, {14u, 2u});                    // Block
    b.emit(72u, {14u, 0u, 35u, 0u});           // Offset 0
    b.emit(72u, {14u, 1u, 35u, 16u});          // Offset 16
    b.emit(71u, {15u, 34u, 0u});               // DescriptorSet 0
    b.emit(71u, {15u, 33u, 0u});               // Binding 0

    // Types
    b.emit(19u, {2u});                         // %2 = OpTypeVoid
    b.emit(33u, {3u, 2u});                     // %3 = OpTypeFunction %2
    b.emit(22u, {5u, 32u});                    // %5 = float
    b.emit(23u, {6u, 5u, 4u});                 // %6 = vec4
    b.emit(20u, {7u});                         // %7 = bool
    b.emit(21u, {8u, 32u, 1u});                // %8 = int
    b.emit(32u, {9u, 1u, 6u});                 // %9 = ptr Input vec4
    b.emit(59u, {9u, 10u, 1u});                // %10 = var Input in_color
    b.emit(32u, {11u, 3u, 6u});                // %11 = ptr Output vec4
    b.emit(59u, {11u, 12u, 3u});               // %12 = var Output out_color
    b.emit(30u, {14u, 6u, 5u});                // %14 = struct { vec4 tint; float gain; }
    b.emit(32u, {13u, 2u, 14u});               // %13 = ptr Uniform %14
    b.emit(59u, {13u, 15u, 2u});               // %15 = var Uniform Params
    b.emit(32u, {16u, 2u, 6u});                // %16 = ptr Uniform vec4
    b.emit(32u, {17u, 2u, 5u});                // %17 = ptr Uniform float

    // Constants
    b.emit(43u, {8u, 18u, 0u});                // %18 = int 0
    b.emit(43u, {8u, 19u, 1u});                // %19 = int 1
    b.emit(43u, {5u, 20u, 0x3F000000u});       // %20 = float 0.5
    b.emit(43u, {5u, 21u, 0x40000000u});       // %21 = float 2.0

    // Function %4:
    //   c = in_color * Params.tint;
    //   g = Params.gain;
    //   scale = (g > 0.5) ? (g * 2.0) : 0.5;
    //   out_color = c * scale;
    b.emit(54u, {2u, 4u, 0u, 3u});             // OpFunction
    b.emit(248u, {22u});                       // Label %22
    b.emit(61u, {6u, 23u, 10u});               // %23 = Load in_color
    b.emit(65u, {16u, 24u, 15u, 18u});         // %24 = AccessChain &Params.tint
    b.emit(61u, {6u, 25u, 24u});               // %25 = Load tint
    b.emit(133u, {6u, 26u, 23u, 25u});         // %26 = FMul in_color * tint
    b.emit(65u, {17u, 27u, 15u, 19u});         // %27 = AccessChain &Params.gain
    b.emit(61u, {5u, 28u, 27u});               // %28 = Load gain
    b.emit(186u, {7u, 29u, 28u, 20u});         // %29 = FOrdGreaterThan gain > 0.5
    b.emit(247u, {32u, 0u});                   // OpSelectionMerge %32 None
    b.emit(250u, {29u, 30u, 31u});             // OpBranchConditional %29 %30 %31

    b.emit(248u, {30u});                       // Label %30 (then)
    b.emit(133u, {5u, 33u, 28u, 21u});         // %33 = gain * 2.0
    b.emit(249u, {32u});                       // OpBranch %32

    b.emit(248u, {31u});                       // Label %31 (else)
    b.emit(249u, {32u});                       // OpBranch %32

    b.emit(248u, {32u});                       // Label %32 (merge)
    b.emit(245u, {5u, 34u, 33u, 30u, 20u, 31u}); // %34 = OpPhi %33 %30 %20 %31
    b.emit(142u, {6u, 35u, 26u, 34u});         // %35 = VectorTimesScalar %26 * %34
    b.emit(62u, {12u, 35u});                   // OpStore out_color %35
    b.emit(253u, {});                          // OpReturn
    b.emit(56u, {});                           // OpFunctionEnd
    return std::move(b.words);
}

#if !defined(STRATUM_NO_VULKAN) && defined(STRATUM_COMPILED_SHADERS_DIR)
// Fragment shader that copies a uniform-block struct into the same struct without layout decorations through
// OpCopyLogical, as older glslc releases do. %33 is used in a later block, %34 only in its own block.
std::vector<uint32_t> build_copy_logical_fragment_spv() {
    SpvBuilder b;
    b.words = {ShaderCrossCompiler::kSpirvMagic, 0x00010400u, 0u, 50u, 0u};

    b.emit(17u, {1u});                               // OpCapability Shader
    b.emit(14u, {0u, 1u});                           // OpMemoryModel Logical GLSL450
    b.emit_str(15u, {4u, 4u}, "main", {16u, 20u});   // OpEntryPoint Fragment %4 "main" %16 %20
    b.emit(16u, {4u, 7u});                           // OpExecutionMode %4 OriginUpperLeft

    b.emit_str(5u, {12u}, "PackedItem");
    b.emit_str(6u, {12u, 0u}, "tint");
    b.emit_str(6u, {12u, 1u}, "weights");
    b.emit_str(5u, {13u}, "LocalItem");
    b.emit_str(6u, {13u, 0u}, "tint");
    b.emit_str(6u, {13u, 1u}, "weights");
    b.emit_str(5u, {14u}, "ItemBlock");
    b.emit_str(6u, {14u, 0u}, "item");
    b.emit_str(5u, {16u}, "Items");
    b.emit_str(5u, {20u}, "out_color");

    b.emit(71u, {10u, 6u, 16u});                     // ArrayStride 16
    b.emit(72u, {12u, 0u, 35u, 0u});                 // Offset 0
    b.emit(72u, {12u, 1u, 35u, 16u});                // Offset 16
    b.emit(71u, {14u, 2u});                          // Block
    b.emit(72u, {14u, 0u, 35u, 0u});                 // Offset 0
    b.emit(71u, {16u, 34u, 0u});                     // DescriptorSet 0
    b.emit(71u, {16u, 33u, 0u});                     // Binding 0
    b.emit(71u, {20u, 30u, 0u});                     // Location 0

    b.emit(19u, {2u});                               // %2 = void
    b.emit(33u, {3u, 2u});                           // %3 = function type
    b.emit(22u, {5u, 32u});                          // %5 = float
    b.emit(23u, {6u, 5u, 4u});                       // %6 = vec4
    b.emit(20u, {7u});                               // %7 = bool
    b.emit(21u, {8u, 32u, 0u});                      // %8 = uint
    b.emit(43u, {8u, 9u, 2u});                       // %9 = uint 2
    b.emit(28u, {10u, 5u, 9u});                      // %10 = float[2], stride 16
    b.emit(28u, {11u, 5u, 9u});                      // %11 = float[2]
    b.emit(30u, {12u, 6u, 10u});                     // %12 = PackedItem
    b.emit(30u, {13u, 6u, 11u});                     // %13 = LocalItem
    b.emit(30u, {14u, 12u});                         // %14 = ItemBlock
    b.emit(32u, {15u, 2u, 14u});                     // %15 = ptr Uniform ItemBlock
    b.emit(59u, {15u, 16u, 2u});                     // %16 = var Items
    b.emit(32u, {17u, 2u, 12u});                     // %17 = ptr Uniform PackedItem
    b.emit(43u, {8u, 18u, 0u});                      // %18 = uint 0
    b.emit(32u, {19u, 3u, 6u});                      // %19 = ptr Output vec4
    b.emit(59u, {19u, 20u, 3u});                     // %20 = var out_color
    b.emit(43u, {5u, 21u, 0x3F000000u});             // %21 = 0.5

    b.emit(54u, {2u, 4u, 0u, 3u});                   // OpFunction
    b.emit(248u, {30u});                             // Label %30
    b.emit(65u, {17u, 31u, 16u, 18u});               // %31 = &Items.item
    b.emit(61u, {12u, 32u, 31u});                    // %32 = Load
    b.emit(400u, {13u, 33u, 32u});                   // %33 = CopyLogical
    b.emit(400u, {13u, 34u, 32u});                   // %34 = CopyLogical
    b.emit(81u, {5u, 35u, 34u, 1u, 0u});             // %35 = %34.weights[0]
    b.emit(80u, {6u, 36u, 35u, 35u, 35u, 35u});      // %36 = vec4(%35)
    b.emit(62u, {20u, 36u});                         // out_color = %36
    b.emit(186u, {7u, 37u, 35u, 21u});               // %37 = %35 > 0.5
    b.emit(247u, {42u, 0u});                         // SelectionMerge %42
    b.emit(250u, {37u, 38u, 42u});                   // BranchConditional %37 %38 %42
    b.emit(248u, {38u});                             // Label %38
    b.emit(81u, {6u, 39u, 33u, 0u});                 // %39 = %33.tint
    b.emit(81u, {5u, 40u, 33u, 1u, 1u});             // %40 = %33.weights[1]
    b.emit(142u, {6u, 41u, 39u, 40u});               // %41 = %39 * %40
    b.emit(62u, {20u, 41u});                         // out_color = %41
    b.emit(249u, {42u});                             // Branch %42
    b.emit(248u, {42u});                             // Label %42
    b.emit(253u, {});                                // OpReturn
    b.emit(56u, {});                                 // OpFunctionEnd
    return std::move(b.words);
}
#endif

} // namespace

STRATUM_TEST(SyntheticSpirv_RealBodyDecompile_AllFourTargets_AndCompilers) {
    const std::vector<uint32_t> spv = build_synthetic_decompile_fragment_spv();
    ScopedScratchDir scratch("shader_cross_synth");

    // Verify synthetic SPIR-V itself passes spirv-val if installed on host
    const std::filesystem::path spirv_val = core::os_find_executable("spirv-val");
    if (!spirv_val.empty()) {
        const std::filesystem::path spv_path = scratch.dir / "synth.frag.spv";
        {
            std::ofstream ofs(spv_path, std::ios::binary | std::ios::trunc);
            ofs.write(reinterpret_cast<const char*>(spv.data()),
                      static_cast<std::streamsize>(spv.size() * sizeof(uint32_t)));
        }
        std::string out_log;
        auto r = core::os_run_process(spirv_val, {"--target-env", "vulkan1.3", spv_path.string()}, &out_log);
        STRATUM_EXPECT_TRUE(r.has_value());
        if (r) {
            if (*r != 0) {
                std::fprintf(stderr, "spirv-val synthetic error:\n%s\n", out_log.c_str());
            }
            STRATUM_EXPECT_EQ(*r, 0);
        }
    }

    const std::filesystem::path glslang = core::os_find_executable("glslangValidator");
    ShaderCache local_cache;
    local_cache.configure(ShaderCacheConfig{
        .cache_dir = scratch.dir / "cache",
        .max_memory_entries = 64u,
        .enable_disk_persistence = true
    });

    static constexpr std::array<ShaderTargetLanguage, 4> kTargets = {
        ShaderTargetLanguage::Glsl460,
        ShaderTargetLanguage::HlslSm6,
        ShaderTargetLanguage::Msl23,
        ShaderTargetLanguage::Wgsl
    };

    for (ShaderTargetLanguage target : kTargets) {
        ShaderCrossOptions opts{};
        opts.target = target;
        bool cache_hit = true;
        auto res = ShaderCrossCompiler::cross_compile(spv, opts, local_cache, &cache_hit);
        STRATUM_EXPECT_TRUE(res.has_value());
        if (!res) continue;

        STRATUM_EXPECT_FALSE(cache_hit);
        STRATUM_EXPECT_TRUE(res->decompiled_body);
        STRATUM_EXPECT_TRUE(res->translated_instruction_count >= 8u);
        STRATUM_EXPECT_EQ(res->remapped_bindings.size(), res->reflection.bindings.size());
        STRATUM_EXPECT_TRUE(res->source.find("if (") != std::string::npos);
        STRATUM_EXPECT_TRUE(res->source.find("phi_") != std::string::npos);

        // Verify ShaderCache STSC v2 round-trip preserves decompiled_body & instruction count
        bool hit2 = false;
        auto res2 = ShaderCrossCompiler::cross_compile(spv, opts, local_cache, &hit2);
        STRATUM_EXPECT_TRUE(res2.has_value());
        STRATUM_EXPECT_TRUE(hit2);
        if (res2) {
            STRATUM_EXPECT_EQ(res2->decompiled_body, true);
            STRATUM_EXPECT_EQ(res2->translated_instruction_count, res->translated_instruction_count);
            STRATUM_EXPECT_EQ(res2->source, res->source);
        }

        if (target == ShaderTargetLanguage::Glsl460 && !glslang.empty()) {
            const std::filesystem::path p = scratch.dir / "synth.frag";
            const std::filesystem::path spv_out = scratch.dir / "synth_glsl.spv";
            STRATUM_EXPECT_TRUE(write_text_file(p, res->source));
            std::string log;
            auto cr = core::os_run_process(glslang, {"-G", "-S", "frag", "-o", spv_out.string(), p.string()}, &log);
            STRATUM_EXPECT_TRUE(cr.has_value());
            if (cr && *cr != 0) {
                std::fprintf(stderr, "glslangValidator -G failed on synthetic GLSL:\n%s\nSRC:\n%s\n",
                             log.c_str(), res->source.c_str());
            }
            if (cr) STRATUM_EXPECT_EQ(*cr, 0);
        } else if (target == ShaderTargetLanguage::HlslSm6 && !glslang.empty()) {
            const std::filesystem::path p = scratch.dir / "synth.hlsl";
            const std::filesystem::path spv_out = scratch.dir / "synth_hlsl.spv";
            STRATUM_EXPECT_TRUE(write_text_file(p, res->source));
            std::string log;
            auto cr = core::os_run_process(glslang, {"-D", "-V", "-e", "main", "-S", "frag", "-o", spv_out.string(), p.string()}, &log);
            STRATUM_EXPECT_TRUE(cr.has_value());
            if (cr && *cr != 0) {
                std::fprintf(stderr, "glslangValidator -D failed on synthetic HLSL:\n%s\nSRC:\n%s\n",
                             log.c_str(), res->source.c_str());
            }
            if (cr) STRATUM_EXPECT_EQ(*cr, 0);
        } else if (target == ShaderTargetLanguage::Msl23) {
            const Status sv = validate_shader_source_structure(ShaderTargetLanguage::Msl23, res->source, "synth.metal");
            STRATUM_EXPECT_TRUE(sv.has_value());
        } else if (target == ShaderTargetLanguage::Wgsl) {
            const Status sv = validate_shader_source_structure(ShaderTargetLanguage::Wgsl, res->source, "synth.wgsl");
            STRATUM_EXPECT_TRUE(sv.has_value());
        }
    }

    local_cache.clear(true);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

#if !defined(STRATUM_NO_VULKAN) && defined(STRATUM_COMPILED_SHADERS_DIR)
STRATUM_TEST(OpCopyLogical_CopiesEveryMember_AllFourTargets) {
    const std::vector<uint32_t> spv = build_copy_logical_fragment_spv();
    ScopedScratchDir scratch("shader_cross_copy_logical");

    const std::filesystem::path spirv_val = core::os_find_executable("spirv-val");
    if (!spirv_val.empty()) {
        const std::filesystem::path spv_path = scratch.dir / "copy_logical.frag.spv";
        {
            std::ofstream ofs(spv_path, std::ios::binary | std::ios::trunc);
            ofs.write(reinterpret_cast<const char*>(spv.data()),
                      static_cast<std::streamsize>(spv.size() * sizeof(uint32_t)));
        }
        std::string log;
        auto r = core::os_run_process(spirv_val, {"--target-env", "vulkan1.3", spv_path.string()}, &log);
        STRATUM_EXPECT_TRUE(r.has_value() && *r == 0);
        if (r && *r != 0) std::fprintf(stderr, "spirv-val: %s\n", log.c_str());
    }

    const std::filesystem::path glslang = core::os_find_executable("glslangValidator");
    ShaderCache local_cache;
    local_cache.configure(ShaderCacheConfig{
        .cache_dir = scratch.dir / "cache",
        .max_memory_entries = 64u,
        .enable_disk_persistence = false
    });

    for (ShaderTargetLanguage target : {ShaderTargetLanguage::Glsl460, ShaderTargetLanguage::HlslSm6,
                                        ShaderTargetLanguage::Msl23, ShaderTargetLanguage::Wgsl}) {
        ShaderCrossOptions opts{};
        opts.target = target;
        auto res = ShaderCrossCompiler::cross_compile(spv, opts, local_cache, nullptr);
        STRATUM_EXPECT_TRUE(res.has_value());
        if (!res) continue;

        STRATUM_EXPECT_TRUE(res->decompiled_body);
        for (const char* copied : {"v_33.tint = ", "v_33.weights[", "v_34.tint = ", "v_34.weights["}) {
            const bool found = res->source.find(copied) != std::string::npos;
            STRATUM_EXPECT_TRUE(found);
            if (!found) std::fprintf(stderr, "missing '%s' in:\n%s\n", copied, res->source.c_str());
        }
        STRATUM_EXPECT_TRUE(validate_shader_source_structure(target, res->source, "copy_logical").has_value());

        std::vector<std::string> args;
        if (target == ShaderTargetLanguage::Glsl460) {
            args = {"-G", "-S", "frag"};
        } else if (target == ShaderTargetLanguage::HlslSm6) {
            args = {"-D", "-V", "-e", "main", "-S", "frag"};
        }
        if (args.empty() || glslang.empty()) continue;
        const std::filesystem::path src_path = scratch.dir / "copy_logical.txt";
        STRATUM_EXPECT_TRUE(write_text_file(src_path, res->source));
        args.insert(args.end(), {"-o", (scratch.dir / "copy_logical.out.spv").string(), src_path.string()});
        std::string log;
        auto cr = core::os_run_process(glslang, args, &log);
        STRATUM_EXPECT_TRUE(cr.has_value() && *cr == 0);
        if (cr && *cr != 0) std::fprintf(stderr, "glslang: %s\nSRC:\n%s\n", log.c_str(), res->source.c_str());
    }

    local_cache.clear(true);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(SpirvVal_AllCompiledShadersPassVulkan13) {
    const std::filesystem::path shader_dir(STRATUM_COMPILED_SHADERS_DIR);
    STRATUM_EXPECT_TRUE(std::filesystem::is_directory(shader_dir));

    std::vector<std::filesystem::path> spv_files;
    for (const auto& entry : std::filesystem::directory_iterator(shader_dir)) {
        if (entry.is_regular_file() && entry.path().extension() == ".spv") {
            spv_files.push_back(entry.path());
        }
    }
    std::sort(spv_files.begin(), spv_files.end());
    STRATUM_EXPECT_TRUE(spv_files.size() >= 15u);

    const std::filesystem::path spirv_val = core::os_find_executable("spirv-val");
    STRATUM_EXPECT_TRUE(!spirv_val.empty());
    if (spirv_val.empty()) return;

    uint32_t validated = 0u;
    for (const auto& spv : spv_files) {
        std::string log;
        auto r = core::os_run_process(spirv_val, {"--target-env", "vulkan1.3", spv.string()}, &log);
        STRATUM_EXPECT_TRUE(r.has_value());
        if (r && *r != 0) {
            std::fprintf(stderr, "spirv-val FAILED on %s:\n%s\n",
                         spv.filename().string().c_str(), log.c_str());
        }
        if (r) STRATUM_EXPECT_EQ(*r, 0);
        ++validated;
    }
    std::fprintf(stdout, "[ShaderCrossVal] spirv-val --target-env vulkan1.3: %u/%u .spv modules PASS\n",
                 validated, static_cast<uint32_t>(spv_files.size()));
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(CrossCompile_CoreStratumShaders_AllFourTargets_GlslangAndLiveGL) {
    const std::filesystem::path shader_dir(STRATUM_COMPILED_SHADERS_DIR);
    ScopedScratchDir scratch("shader_cross_core");

    const std::filesystem::path glslang = core::os_find_executable("glslangValidator");
    STRATUM_EXPECT_TRUE(!glslang.empty());

#if defined(STRATUM_ENABLE_OPENGL)
    GlRhiBackend gl_dev;
    bool gl_ready = false;
    {
        RhiDeviceConfig gcfg{};
        gcfg.preferred_backend = RhiBackendKind::OpenGL;
        gcfg.headless = true;
        gcfg.width = 64u;
        gcfg.height = 64u;
        if (auto st = gl_dev.init(gcfg); st) {
            // These shaders use storage buffers and compute, which the OpenGL 4.1 of macOS does not have.
            gl_ready = gl_dev.capabilities().supports_compute;
            if (!gl_ready) {
                std::printf("[ShaderCrossVal] Live GL compile skipped: '%s' has no storage buffers or compute\n",
                            gl_dev.capabilities().api_version.c_str());
                gl_dev.shutdown();
            }
        }
    }
#endif

    ShaderCache local_cache;
    local_cache.configure(ShaderCacheConfig{
        .cache_dir = scratch.dir / "stsc_cache",
        .max_memory_entries = 128u,
        .enable_disk_persistence = true
    });

    static constexpr std::array<const char*, 17> kCoreShaders = {
        "pbr.vert.spv",
        "pbr.frag.spv",
        "shadow.vert.spv",
        "shadow_matrix.vert.spv",
        "debug_line.vert.spv",
        "debug_line.frag.spv",
        "tonemap.comp.spv",
        "cull.comp.spv",
        "bloom_downsample.comp.spv",
        "bloom_upsample.comp.spv",
        "skinning.comp.spv",
        "runtime_ui.vert.spv",
        "runtime_ui.frag.spv",
        "terrain.vert.spv",
        "terrain_base_fallback.frag.spv",
        "particle_billboard.vert.spv",
        "particle_billboard_fallback.frag.spv"
    };

    uint32_t glsl_ok = 0u;
    uint32_t gl_live_ok = 0u;
    uint32_t hlsl_ok = 0u;
    uint32_t msl_ok = 0u;
    uint32_t wgsl_ok = 0u;

    for (const char* fname : kCoreShaders) {
        const std::filesystem::path spv_path = shader_dir / fname;
        STRATUM_EXPECT_TRUE(std::filesystem::is_regular_file(spv_path));
        if (!std::filesystem::is_regular_file(spv_path)) continue;

        auto spv = ShaderCrossCompiler::load_spirv_file(spv_path);
        STRATUM_EXPECT_TRUE(spv.has_value());
        if (!spv) continue;

        // 1. GLSL 460
        {
            ShaderCrossOptions opts{};
            opts.target = ShaderTargetLanguage::Glsl460;
            auto res = ShaderCrossCompiler::cross_compile(*spv, opts, local_cache);
            STRATUM_EXPECT_TRUE(res.has_value());
            if (res) {
                STRATUM_EXPECT_TRUE(res->decompiled_body);
                STRATUM_EXPECT_TRUE(res->translated_instruction_count > 0u);
                STRATUM_EXPECT_EQ(res->remapped_bindings.size(), res->reflection.bindings.size());
                for (const SpirvStructDef& sd : res->reflection.struct_defs) {
                    STRATUM_EXPECT_TRUE(res->source.find("struct " + sd.name) != std::string::npos);
                }
                const std::string stg = glslang_stage_flag(res->reflection.stage);
                const std::filesystem::path out_p = scratch.dir / (std::string(fname) + "." + stg);
                STRATUM_EXPECT_TRUE(write_text_file(out_p, res->source));
                if (!glslang.empty()) {
                    const std::filesystem::path spv_out = scratch.dir / (std::string(fname) + "_gl.spv");
                    std::string log;
                    auto cr = core::os_run_process(glslang, {"-G", "-S", stg, "-o", spv_out.string(), out_p.string()}, &log);
                    STRATUM_EXPECT_TRUE(cr.has_value());
                    if (cr && *cr != 0) {
                        std::fprintf(stderr, "glslangValidator -G FAILED for %s:\n%s\n",
                                     fname, log.c_str());
                    }
                    if (cr) {
                        STRATUM_EXPECT_EQ(*cr, 0);
                        if (*cr == 0) ++glsl_ok;
                    }
                }
#if defined(STRATUM_ENABLE_OPENGL)
                if (gl_ready) {
                    auto gl_st = gl_dev.verify_compile_glsl(res->reflection.stage, res->source);
                    if (!gl_st) {
                        std::fprintf(stderr, "Live GL compile FAILED for %s: %s\n",
                                     fname, gl_st.error().message.c_str());
                    }
                    STRATUM_EXPECT_TRUE(gl_st.has_value());
                    if (gl_st) ++gl_live_ok;
                }
#endif
            }
        }

        // 2. HLSL SM 6.0
        {
            ShaderCrossOptions opts{};
            opts.target = ShaderTargetLanguage::HlslSm6;
            auto res = ShaderCrossCompiler::cross_compile(*spv, opts, local_cache);
            STRATUM_EXPECT_TRUE(res.has_value());
            if (res) {
                STRATUM_EXPECT_TRUE(res->decompiled_body);
                STRATUM_EXPECT_TRUE(res->translated_instruction_count > 0u);
                STRATUM_EXPECT_EQ(res->remapped_bindings.size(), res->reflection.bindings.size());
                for (const SpirvStructDef& sd : res->reflection.struct_defs) {
                    STRATUM_EXPECT_TRUE(res->source.find("struct " + sd.name) != std::string::npos);
                }
                const std::string stg = glslang_stage_flag(res->reflection.stage);
                const std::filesystem::path out_p = scratch.dir / (std::string(fname) + ".hlsl");
                STRATUM_EXPECT_TRUE(write_text_file(out_p, res->source));
                if (!glslang.empty()) {
                    const std::filesystem::path spv_out = scratch.dir / (std::string(fname) + "_hlsl.spv");
                    std::string log;
                    auto cr = core::os_run_process(glslang, {"-D", "-V", "-e", "main", "-S", stg, "-o", spv_out.string(), out_p.string()}, &log);
                    STRATUM_EXPECT_TRUE(cr.has_value());
                    if (cr && *cr != 0) {
                        std::fprintf(stderr, "glslangValidator -D FAILED for %s:\n%s\n",
                                     fname, log.c_str());
                        std::istringstream iss(res->source);
                        std::string line;
                        int ln = 0;
                        while (std::getline(iss, line)) {
                            ++ln;
                            if (log.find(std::format(":{}:", ln)) != std::string::npos ||
                                log.find(std::format("({}):", ln)) != std::string::npos) {
                                std::fprintf(stderr, "  LINE %d: %s\n", ln, line.c_str());
                            }
                        }
                    }
                    if (cr) {
                        STRATUM_EXPECT_EQ(*cr, 0);
                        if (*cr == 0) ++hlsl_ok;
                    }
                }
            }
        }

        // 3. MSL 2.3
        {
            ShaderCrossOptions opts{};
            opts.target = ShaderTargetLanguage::Msl23;
            auto res = ShaderCrossCompiler::cross_compile(*spv, opts, local_cache);
            STRATUM_EXPECT_TRUE(res.has_value());
            if (res) {
                STRATUM_EXPECT_TRUE(res->decompiled_body);
                STRATUM_EXPECT_TRUE(res->translated_instruction_count > 0u);
                STRATUM_EXPECT_EQ(res->remapped_bindings.size(), res->reflection.bindings.size());
                if (std::string_view(fname) == "terrain_base_fallback.frag.spv") {
                    // The virtual texture feedback image holds uint texels; Metal rejects uint4 writes to texture2d<float>
                    STRATUM_EXPECT_TRUE(res->source.find("texture2d<uint, access::read_write>") != std::string::npos);
                    STRATUM_EXPECT_TRUE(res->source.find(".write(uint4(") != std::string::npos);
                }
                const Status sv = validate_shader_source_structure(ShaderTargetLanguage::Msl23, res->source, fname);
                if (!sv) {
                    std::fprintf(stderr, "MSL structural validation FAILED for %s: %s\n", fname, sv.error().message.c_str());
                }
                STRATUM_EXPECT_TRUE(sv.has_value());
                if (sv) ++msl_ok;
            }
        }

        // 4. WGSL
        {
            ShaderCrossOptions opts{};
            opts.target = ShaderTargetLanguage::Wgsl;
            auto res = ShaderCrossCompiler::cross_compile(*spv, opts, local_cache);
            STRATUM_EXPECT_TRUE(res.has_value());
            if (res) {
                STRATUM_EXPECT_TRUE(res->decompiled_body);
                STRATUM_EXPECT_TRUE(res->translated_instruction_count > 0u);
                STRATUM_EXPECT_EQ(res->remapped_bindings.size(), res->reflection.bindings.size());
                const Status sv = validate_shader_source_structure(ShaderTargetLanguage::Wgsl, res->source, fname);
                if (!sv) {
                    std::fprintf(stderr, "WGSL structural validation FAILED for %s: %s\n", fname, sv.error().message.c_str());
                }
                STRATUM_EXPECT_TRUE(sv.has_value());
                if (sv) ++wgsl_ok;
                if (std::string_view(fname) == "cull.comp.spv") {
                    STRATUM_EXPECT_TRUE(res->source.find("atomic<u32>") != std::string::npos);
                }
            }
        }
    }

#if defined(STRATUM_ENABLE_OPENGL)
    if (gl_ready) gl_dev.shutdown();
#endif
    local_cache.clear(true);

    std::fprintf(stdout,
                 "[ShaderCrossVal] Core shaders (17): GLSL460=%u/17, LiveGL=%u/17, HLSL_SM6=%u/17, MSL23=%u/17, WGSL=%u/17\n",
                 glsl_ok, gl_live_ok, hlsl_ok, msl_ok, wgsl_ok);
    STRATUM_EXPECT_EQ(glsl_ok, 17u);
    STRATUM_EXPECT_EQ(hlsl_ok, 17u);
    STRATUM_EXPECT_EQ(msl_ok, 17u);
    STRATUM_EXPECT_EQ(wgsl_ok, 17u);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}
#endif

STRATUM_TEST(NegativeSpirvFuzz_MalformedCyclicTruncatedRejectedCleanly) {
    auto make_base_header = []() {
        return std::vector<uint32_t>{
            ShaderCrossCompiler::kSpirvMagic,
            0x00010300u,
            0u,
            64u,
            0u,
        };
    };
    auto push_insn = [](std::vector<uint32_t>& w, uint16_t op, std::initializer_list<uint32_t> ops) {
        w.push_back((static_cast<uint32_t>(ops.size() + 1u) << 16u) | static_cast<uint32_t>(op));
        for (uint32_t v : ops) w.push_back(v);
    };
    auto push_entry_str = [](std::vector<uint32_t>& w, uint32_t model, uint32_t fn_id, std::string_view name) {
        const size_t nwords = (name.size() / 4u) + 1u;
        w.push_back((static_cast<uint32_t>(3u + nwords) << 16u) | 15u);
        w.push_back(model);
        w.push_back(fn_id);
        for (size_t i = 0u; i < nwords; ++i) {
            uint32_t wd = 0u;
            for (size_t b = 0u; b < 4u; ++b) {
                const size_t idx = i * 4u + b;
                if (idx < name.size()) wd |= static_cast<uint32_t>(static_cast<uint8_t>(name[idx])) << (b * 8u);
            }
            w.push_back(wd);
        }
    };

    auto expect_rejected_all_targets = [](const std::vector<uint32_t>& bad_spv) {
        ShaderCache local_cache;
        for (ShaderTargetLanguage lang : {ShaderTargetLanguage::Glsl460, ShaderTargetLanguage::HlslSm6,
                                          ShaderTargetLanguage::Msl23, ShaderTargetLanguage::Wgsl}) {
            ShaderCrossOptions opts{};
            opts.target = lang;
            auto res = ShaderCrossCompiler::cross_compile(bad_spv, opts, local_cache);
            STRATUM_EXPECT_FALSE(res.has_value());
            if (!res) {
                STRATUM_EXPECT_EQ(res.error().code, ErrorCode::ValidationError);
            }
        }
        local_cache.clear(true);
    };

    // 1. 0-word-count instruction
    {
        auto w = make_base_header();
        w.push_back(0x00000000u);
        expect_rejected_all_targets(w);
    }

    // 2. Truncated instruction (word count exceeds remaining words)
    {
        auto w = make_base_header();
        w.push_back((10u << 16u) | 17u);
        w.push_back(1u);
        expect_rejected_all_targets(w);
    }

    // 3. Short-operand OOB instruction (3-word OpFAdd missing RHS operand)
    {
        auto w = make_base_header();
        push_insn(w, 17u, {1u});             // OpCapability Shader
        push_entry_str(w, 4u, 4u, "main");   // Fragment %4 "main"
        push_insn(w, 19u, {2u});             // %2 = OpTypeVoid
        push_insn(w, 33u, {3u, 2u});         // %3 = OpTypeFunction %2
        push_insn(w, 22u, {5u, 32u});        // %5 = OpTypeFloat 32
        push_insn(w, 43u, {5u, 6u, 0x3F800000u}); // %6 = 1.0f
        push_insn(w, 54u, {2u, 4u, 0u, 3u}); // OpFunction %2 %4 None %3
        push_insn(w, 248u, {10u});           // OpLabel %10
        push_insn(w, 129u, {5u, 11u, 6u});   // Malformed 4-word (3-op) OpFAdd missing operand 2!
        push_insn(w, 253u, {});              // OpReturn
        push_insn(w, 56u, {});               // OpFunctionEnd
        expect_rejected_all_targets(w);
    }

    // 4. Cyclic OpTypePointer (%5 = OpTypePointer Function %5)
    {
        auto w = make_base_header();
        push_insn(w, 17u, {1u});
        push_entry_str(w, 4u, 4u, "main");
        push_insn(w, 19u, {2u});
        push_insn(w, 33u, {3u, 2u});
        push_insn(w, 32u, {5u, 7u, 5u});     // Cyclic OpTypePointer!
        push_insn(w, 54u, {2u, 4u, 0u, 3u});
        push_insn(w, 248u, {10u});
        push_insn(w, 253u, {});
        push_insn(w, 56u, {});
        expect_rejected_all_targets(w);
    }

    // 5. Cyclic OpTypeArray (%5 = OpTypeArray %5 %6)
    {
        auto w = make_base_header();
        push_insn(w, 17u, {1u});
        push_entry_str(w, 4u, 4u, "main");
        push_insn(w, 19u, {2u});
        push_insn(w, 33u, {3u, 2u});
        push_insn(w, 21u, {7u, 32u, 0u});
        push_insn(w, 43u, {7u, 6u, 4u});
        push_insn(w, 28u, {5u, 5u, 6u});     // Cyclic OpTypeArray!
        push_insn(w, 54u, {2u, 4u, 0u, 3u});
        push_insn(w, 248u, {10u});
        push_insn(w, 253u, {});
        push_insn(w, 56u, {});
        expect_rejected_all_targets(w);
    }

    // 6. Cyclic OpConstantComposite (%10 = OpConstantComposite %vec4 %10 %10 %10 %10)
    {
        auto w = make_base_header();
        push_insn(w, 17u, {1u});
        push_entry_str(w, 4u, 4u, "main");
        push_insn(w, 19u, {2u});
        push_insn(w, 33u, {3u, 2u});
        push_insn(w, 22u, {5u, 32u});
        push_insn(w, 23u, {6u, 5u, 4u});
        push_insn(w, 44u, {6u, 10u, 10u, 10u, 10u, 10u}); // Cyclic OpConstantComposite!
        push_insn(w, 54u, {2u, 4u, 0u, 3u});
        push_insn(w, 248u, {11u});
        push_insn(w, 253u, {});
        push_insn(w, 56u, {});
        expect_rejected_all_targets(w);
    }

    // 7. Cyclic unstructured CFG (Label %10; OpBranchConditional %true %10 %10 without OpLoopMerge)
    {
        auto w = make_base_header();
        push_insn(w, 17u, {1u});
        push_entry_str(w, 4u, 4u, "main");
        push_insn(w, 19u, {2u});
        push_insn(w, 33u, {3u, 2u});
        push_insn(w, 20u, {5u});             // OpTypeBool
        push_insn(w, 41u, {5u, 6u});         // OpConstantTrue
        push_insn(w, 54u, {2u, 4u, 0u, 3u});
        push_insn(w, 248u, {10u});
        push_insn(w, 250u, {6u, 10u, 10u});  // Self-cyclic BranchConditional!
        push_insn(w, 56u, {});
        expect_rejected_all_targets(w);
    }

    // 8. Invalid self-referencing OpLoopMerge (l_merge == bb_id)
    {
        auto w = make_base_header();
        push_insn(w, 17u, {1u});
        push_entry_str(w, 4u, 4u, "main");
        push_insn(w, 19u, {2u});
        push_insn(w, 33u, {3u, 2u});
        push_insn(w, 20u, {5u});
        push_insn(w, 41u, {5u, 6u});
        push_insn(w, 54u, {2u, 4u, 0u, 3u});
        push_insn(w, 248u, {10u});
        push_insn(w, 246u, {10u, 10u, 0u});  // OpLoopMerge %10 %10 (invalid l_merge == bb_id!)
        push_insn(w, 250u, {6u, 10u, 10u});
        push_insn(w, 56u, {});
        expect_rejected_all_targets(w);
    }

    // 9. Unclosed OpFunction (missing OpFunctionEnd at EOF)
    {
        auto w = make_base_header();
        push_insn(w, 17u, {1u});
        push_entry_str(w, 4u, 4u, "main");
        push_insn(w, 19u, {2u});
        push_insn(w, 33u, {3u, 2u});
        push_insn(w, 54u, {2u, 4u, 0u, 3u});
        push_insn(w, 248u, {10u});
        push_insn(w, 253u, {});
        expect_rejected_all_targets(w);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

int main() {
    const int rc = stratum::run_all_tests();
    if (stratum::MemoryTracker::total_live_bytes() != 0ULL) {
        std::fprintf(stderr, "Memory leak detected in test_shader_cross_validation: %llu bytes live\n",
                     static_cast<unsigned long long>(stratum::MemoryTracker::total_live_bytes()));
        return 1;
    }
    return rc;
}
