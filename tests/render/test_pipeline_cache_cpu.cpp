#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/rhi/pipeline_cache.hpp"
#include "stratum/rhi/shader_cache.hpp"
#include "stratum/rhi/shader_cross.hpp"
#include "stratum/test/test_harness.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#include <unistd.h>
#endif

using namespace stratum;
using namespace stratum::rhi;

namespace {

struct ScopedTempDir {
    std::filesystem::path path;

    explicit ScopedTempDir(std::string_view prefix) {
        static std::atomic<uint64_t> s_seq{0u};
        const uint64_t seq = s_seq.fetch_add(1u, std::memory_order_relaxed);
        path = core::os_temp_dir() /
               (std::string(prefix) + "_" + std::to_string(core::os_pid()) + "_" + std::to_string(seq));
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
        std::filesystem::create_directories(path, ec);
    }

    ~ScopedTempDir() noexcept {
        std::error_code ec;
        std::filesystem::permissions(
            path,
            std::filesystem::perms::owner_all,
            std::filesystem::perm_options::add,
            ec);
        std::filesystem::remove_all(path, ec);
    }
};

struct ScopedEnvVar {
    std::string name;
    bool had_prev = false;
    std::string prev_val;

    ScopedEnvVar(std::string env_name, const char* new_val) : name(std::move(env_name)) {
        if (const char* cur = std::getenv(name.c_str()); cur != nullptr) {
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
        if (val != nullptr) {
            (void)::_putenv_s(name.c_str(), val);
        } else {
            (void)::_putenv_s(name.c_str(), "");
        }
#else
        if (val != nullptr) {
            (void)::setenv(name.c_str(), val, 1);
        } else {
            (void)::unsetenv(name.c_str());
        }
#endif
    }
};

class MiniSpvBuilder {
public:
    MiniSpvBuilder() {
        words_.push_back(ShaderCrossCompiler::kSpirvMagic);
        words_.push_back(0x00010300u); // SPIR-V 1.3
        words_.push_back(0x000D000Bu);
        words_.push_back(64u);
        words_.push_back(0u);
    }

    void op(uint16_t opcode, std::initializer_list<uint32_t> operands) {
        const uint16_t wc = static_cast<uint16_t>(1u + operands.size());
        words_.push_back((static_cast<uint32_t>(wc) << 16u) | opcode);
        for (uint32_t w : operands) {
            words_.push_back(w);
        }
    }

    void op_str(uint16_t opcode,
                std::initializer_list<uint32_t> prefix,
                std::string_view text,
                std::initializer_list<uint32_t> suffix = {}) {
        const size_t str_words = (text.size() / 4u) + 1u;
        const uint16_t wc = static_cast<uint16_t>(1u + prefix.size() + str_words + suffix.size());
        words_.push_back((static_cast<uint32_t>(wc) << 16u) | opcode);
        for (uint32_t w : prefix) words_.push_back(w);
        for (size_t wi = 0u; wi < str_words; ++wi) {
            uint32_t packed = 0u;
            for (size_t b = 0u; b < 4u; ++b) {
                const size_t idx = wi * 4u + b;
                const uint8_t ch = (idx < text.size()) ? static_cast<uint8_t>(text[idx]) : 0u;
                packed |= static_cast<uint32_t>(ch) << (b * 8u);
            }
            words_.push_back(packed);
        }
        for (uint32_t w : suffix) words_.push_back(w);
    }

    [[nodiscard]] const std::vector<uint32_t>& words() const noexcept { return words_; }

private:
    std::vector<uint32_t> words_;
};

std::vector<uint32_t> build_synthetic_fragment_spv(uint32_t variant_tag) {
    MiniSpvBuilder b;
    b.op(17u, {1u}); // OpCapability Shader
    b.op(14u, {0u, 1u}); // OpMemoryModel Logical GLSL450
    b.op_str(15u, {4u, 1u}, "main", {20u, 21u}); // OpEntryPoint Fragment %1 "main" %20 %21
    b.op(16u, {1u, 7u}); // OpExecutionMode OriginUpperLeft
    b.op_str(5u, {10u}, "SceneUbo");
    b.op_str(5u, {20u}, "v_uv");
    b.op_str(5u, {21u}, "out_color");
    b.op_str(5u, {22u}, "u_scene");
    b.op_str(5u, {23u}, "u_albedo");
    b.op_str(5u, {24u}, "u_pc");
    b.op_str(6u, {10u, 0u}, "exposure");
    b.op_str(6u, {15u, 0u}, "time_sec");

    b.op(71u, {10u, 2u}); // Block
    b.op(72u, {10u, 0u, 35u, 0u}); // MemberDecorate Offset 0
    b.op(71u, {15u, 2u}); // Block (push constant)
    b.op(72u, {15u, 0u, 35u, 0u});
    b.op(71u, {20u, 30u, 0u}); // Location 0
    b.op(71u, {21u, 30u, 0u}); // Location 0
    b.op(71u, {22u, 34u, 0u}); // DescriptorSet 0
    b.op(71u, {22u, 33u, 0u}); // Binding 0
    b.op(71u, {23u, 34u, 0u}); // DescriptorSet 0
    b.op(71u, {23u, 33u, 1u}); // Binding 1

    b.op(19u, {2u});               // OpTypeVoid
    b.op(22u, {3u, 32u});          // OpTypeFloat 32
    b.op(23u, {4u, 3u, 2u});       // vec2
    b.op(23u, {5u, 3u, 4u});       // vec4
    b.op(30u, {10u, 5u});          // struct SceneUbo { vec4 exposure; }
    b.op(30u, {15u, 3u});          // struct Pc { float time_sec; }
    b.op(25u, {11u, 3u, 1u, 0u, 0u, 0u, 1u, 0u}); // OpTypeImage 2D float
    b.op(27u, {12u, 11u});         // OpTypeSampledImage
    b.op(32u, {13u, 1u, 4u});      // ptr Input vec2
    b.op(32u, {14u, 3u, 5u});      // ptr Output vec4
    b.op(32u, {16u, 2u, 10u});     // ptr Uniform SceneUbo
    b.op(32u, {17u, 0u, 12u});     // ptr UniformConstant SampledImage
    b.op(32u, {18u, 9u, 15u});     // ptr PushConstant Pc

    b.op(43u, {3u, 30u, variant_tag}); // OpConstant float variant_tag (changes content hash!)
    b.op(59u, {13u, 20u, 1u});     // Input v_uv
    b.op(59u, {14u, 21u, 3u});     // Output out_color
    b.op(59u, {16u, 22u, 2u});     // Uniform u_scene
    b.op(59u, {17u, 23u, 0u});     // UniformConstant u_albedo
    b.op(59u, {18u, 24u, 9u});     // PushConstant u_pc

    b.op(33u, {40u, 2u});          // OpTypeFunction void()
    b.op(54u, {2u, 1u, 0u, 40u});  // OpFunction
    b.op(248u, {41u});             // OpLabel
    b.op(253u, {});                // OpReturn
    b.op(56u, {});                 // OpFunctionEnd
    return b.words();
}

void write_u32_le_buf(uint8_t* dst, uint32_t v) noexcept {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    dst[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    dst[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}

PipelineCacheDeviceKey make_sample_device_key() noexcept {
    PipelineCacheDeviceKey key{};
    key.vendor_id = 0x10DEu;
    key.device_id = 0x2684u;
    key.driver_version = 0x89A1B2C3u;
    key.engine_abi_version = kPipelineCacheEngineAbiVersion;
    for (size_t i = 0u; i < kPipelineCacheUuidSize; ++i) {
        key.pipeline_cache_uuid[i] = static_cast<uint8_t>(0xA0u + i);
    }
    return key;
}

} // namespace

STRATUM_TEST(PipelineCache_StpcHeaderValidationAndRejectionCases) {
    const PipelineCacheDeviceKey key = make_sample_device_key();
    std::vector<uint8_t> payload(4096u);
    for (size_t i = 0u; i < payload.size(); ++i) {
        payload[i] = static_cast<uint8_t>((i * 37u + 13u) & 0xFFu);
    }

    auto blob_res = serialize_pipeline_cache_blob(key, payload);
    STRATUM_EXPECT_TRUE(blob_res.has_value());
    STRATUM_EXPECT_EQ(blob_res->size(), kPipelineCacheHeaderSize + payload.size());

    // 1. Valid roundtrip
    {
        auto vr = validate_pipeline_cache_blob(*blob_res, key);
        STRATUM_EXPECT_TRUE(vr.ok());
        STRATUM_EXPECT_EQ(static_cast<uint32_t>(vr.status),
                          static_cast<uint32_t>(PipelineCacheValidationStatus::Valid));
        STRATUM_EXPECT_EQ(vr.header.magic, kPipelineCacheMagic);
        STRATUM_EXPECT_EQ(vr.header.format_version, kPipelineCacheFormatVersion);
        STRATUM_EXPECT_EQ(vr.header.device_key.vendor_id, key.vendor_id);
        STRATUM_EXPECT_EQ(vr.header.device_key.device_id, key.device_id);
        STRATUM_EXPECT_EQ(vr.header.device_key.driver_version, key.driver_version);
        STRATUM_EXPECT_EQ(vr.header.payload_size, payload.size());
        STRATUM_EXPECT_EQ(vr.payload.size(), payload.size());
        STRATUM_EXPECT_EQ(std::memcmp(vr.payload.data(), payload.data(), payload.size()), 0);
    }

    // 2. Empty & truncated header rejected
    {
        std::vector<uint8_t> empty_blob;
        auto vr = validate_pipeline_cache_blob(empty_blob, key);
        STRATUM_EXPECT_FALSE(vr.ok());
        STRATUM_EXPECT_EQ(static_cast<uint32_t>(vr.status),
                          static_cast<uint32_t>(PipelineCacheValidationStatus::EmptyOrTruncated));

        std::vector<uint8_t> short_hdr(blob_res->begin(), blob_res->begin() + 32);
        auto vr2 = validate_pipeline_cache_blob(short_hdr, key);
        STRATUM_EXPECT_FALSE(vr2.ok());
        STRATUM_EXPECT_EQ(static_cast<uint32_t>(vr2.status),
                          static_cast<uint32_t>(PipelineCacheValidationStatus::EmptyOrTruncated));
    }

    // 3. Bad magic rejected
    {
        std::vector<uint8_t> bad = *blob_res;
        bad[0] = 'X';
        auto vr = validate_pipeline_cache_blob(bad, key);
        STRATUM_EXPECT_FALSE(vr.ok());
        STRATUM_EXPECT_EQ(static_cast<uint32_t>(vr.status),
                          static_cast<uint32_t>(PipelineCacheValidationStatus::BadMagic));
    }

    // 4. Unsupported version rejected
    {
        std::vector<uint8_t> bad = *blob_res;
        write_u32_le_buf(bad.data() + 4u, 99u);
        auto vr = validate_pipeline_cache_blob(bad, key);
        STRATUM_EXPECT_FALSE(vr.ok());
        STRATUM_EXPECT_EQ(static_cast<uint32_t>(vr.status),
                          static_cast<uint32_t>(PipelineCacheValidationStatus::UnsupportedVersion));
    }

    // 5. Header bit-flip caught by header CRC32
    {
        std::vector<uint8_t> bad = *blob_res;
        bad[12] ^= 0x01u;
        auto vr = validate_pipeline_cache_blob(bad, key);
        STRATUM_EXPECT_FALSE(vr.ok());
        STRATUM_EXPECT_EQ(static_cast<uint32_t>(vr.status),
                          static_cast<uint32_t>(PipelineCacheValidationStatus::HeaderChecksumMismatch));
    }

    // 6. Device / driver / ABI mismatch caught cleanly even with valid header CRC
    {
        PipelineCacheDeviceKey other_vendor = key;
        other_vendor.vendor_id ^= 1u;
        auto vr1 = validate_pipeline_cache_blob(*blob_res, other_vendor);
        STRATUM_EXPECT_FALSE(vr1.ok());
        STRATUM_EXPECT_EQ(static_cast<uint32_t>(vr1.status),
                          static_cast<uint32_t>(PipelineCacheValidationStatus::DeviceMismatch));

        PipelineCacheDeviceKey other_driver = key;
        other_driver.driver_version += 1u;
        auto vr2 = validate_pipeline_cache_blob(*blob_res, other_driver);
        STRATUM_EXPECT_FALSE(vr2.ok());
        STRATUM_EXPECT_EQ(static_cast<uint32_t>(vr2.status),
                          static_cast<uint32_t>(PipelineCacheValidationStatus::DeviceMismatch));

        PipelineCacheDeviceKey other_abi = key;
        other_abi.engine_abi_version += 1u;
        auto vr3 = validate_pipeline_cache_blob(*blob_res, other_abi);
        STRATUM_EXPECT_FALSE(vr3.ok());
        STRATUM_EXPECT_EQ(static_cast<uint32_t>(vr3.status),
                          static_cast<uint32_t>(PipelineCacheValidationStatus::DeviceMismatch));
    }

    // 7. Mismatched pipelineCacheUUID caught cleanly even with valid header CRC
    {
        PipelineCacheDeviceKey other_uuid = key;
        other_uuid.pipeline_cache_uuid[7] ^= 0xFFu;
        auto vr = validate_pipeline_cache_blob(*blob_res, other_uuid);
        STRATUM_EXPECT_FALSE(vr.ok());
        STRATUM_EXPECT_EQ(static_cast<uint32_t>(vr.status),
                          static_cast<uint32_t>(PipelineCacheValidationStatus::UuidMismatch));
    }

    // 8. Truncated & trailing payload rejected
    {
        std::vector<uint8_t> trunc(blob_res->begin(), blob_res->end() - 17);
        auto vr = validate_pipeline_cache_blob(trunc, key);
        STRATUM_EXPECT_FALSE(vr.ok());
        STRATUM_EXPECT_EQ(static_cast<uint32_t>(vr.status),
                          static_cast<uint32_t>(PipelineCacheValidationStatus::EmptyOrTruncated));

        std::vector<uint8_t> extra = *blob_res;
        extra.push_back(0x42u);
        auto vr2 = validate_pipeline_cache_blob(extra, key);
        STRATUM_EXPECT_FALSE(vr2.ok());
        STRATUM_EXPECT_EQ(static_cast<uint32_t>(vr2.status),
                          static_cast<uint32_t>(PipelineCacheValidationStatus::PayloadSizeMismatch));
    }

    // 9. Single-bit payload corruption caught by payload checksum
    {
        std::vector<uint8_t> bad = *blob_res;
        bad[kPipelineCacheHeaderSize + 1234u] ^= 0x80u;
        auto vr = validate_pipeline_cache_blob(bad, key);
        STRATUM_EXPECT_FALSE(vr.ok());
        STRATUM_EXPECT_EQ(static_cast<uint32_t>(vr.status),
                          static_cast<uint32_t>(PipelineCacheValidationStatus::PayloadChecksumMismatch));
    }

    // 10. Empty payload rejected on serialization
    {
        std::vector<uint8_t> empty_payload;
        STRATUM_EXPECT_FALSE(serialize_pipeline_cache_blob(key, empty_payload).has_value());
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(PipelineCache_AtomicDiskPersistenceAndCacheDirResolution) {
    ScopedTempDir tmp("stratum_stpc_disk");
    const PipelineCacheDeviceKey key = make_sample_device_key();
    const std::filesystem::path p = pipeline_cache_file_path(tmp.path, key);

    // Missing file returns Missing
    {
        auto missing = load_pipeline_cache_file(p, key);
        STRATUM_EXPECT_FALSE(missing.ok());
        STRATUM_EXPECT_EQ(static_cast<uint32_t>(missing.status),
                          static_cast<uint32_t>(PipelineCacheValidationStatus::Missing));
    }

    // Atomic save -> reload exact payload -> no leftover .tmp files
    std::vector<uint8_t> payload(2048u, 0x5Au);
    payload[0] = 0x20u;
    payload[2047] = 0xE7u;
    STRATUM_EXPECT_TRUE(save_pipeline_cache_file(p, key, payload).has_value());

    std::error_code ec;
    size_t stpc_files = 0u;
    size_t tmp_files = 0u;
    for (const auto& de : std::filesystem::directory_iterator(tmp.path, ec)) {
        const std::string fname = de.path().filename().string();
        if (de.path().extension() == ".stpc") ++stpc_files;
        if (fname.find(".tmp.") != std::string::npos) ++tmp_files;
    }
    STRATUM_EXPECT_EQ(stpc_files, 1u);
    STRATUM_EXPECT_EQ(tmp_files, 0u);

    auto loaded = load_pipeline_cache_file(p, key);
    STRATUM_EXPECT_TRUE(loaded.ok());
    STRATUM_EXPECT_EQ(loaded.payload.size(), payload.size());
    STRATUM_EXPECT_EQ(std::memcmp(loaded.payload.data(), payload.data(), payload.size()), 0);

    // inspect_cache_directory reports warm STPC file accurately
    const CacheDirectorySummary summary = inspect_cache_directory(tmp.path);
    STRATUM_EXPECT_TRUE(summary.pipeline_cache_warm);
    STRATUM_EXPECT_EQ(summary.pipeline_cache_files, 1u);
    STRATUM_EXPECT_EQ(summary.pipeline_cache_bytes, kPipelineCacheHeaderSize + payload.size());

    // Cache dir resolution via STRATUM_CACHE_DIR + disable sentinels
    {
        ScopedEnvVar guard("STRATUM_CACHE_DIR", tmp.path.string().c_str());
        STRATUM_EXPECT_EQ(resolve_default_cache_dir(), tmp.path);
    }
    {
        ScopedEnvVar guard("STRATUM_CACHE_DIR", "none");
        STRATUM_EXPECT_TRUE(resolve_default_cache_dir().empty());
    }
    {
        ScopedEnvVar guard("STRATUM_CACHE_DIR", nullptr);
        STRATUM_EXPECT_FALSE(resolve_default_cache_dir().empty());
    }

    // Unwritable parent path (regular file blocking directory creation) returns clean IoError on ALL OSes & UIDs
    {
        const std::filesystem::path blocker_file = tmp.path / "not_a_directory";
        {
            std::ofstream ofs(blocker_file, std::ios::binary | std::ios::trunc);
            ofs << "blocker";
        }
        const std::filesystem::path blocked_cache = pipeline_cache_file_path(blocker_file, key);
        auto st = save_pipeline_cache_file(blocked_cache, key, payload);
        STRATUM_EXPECT_FALSE(st.has_value());
    }

#if !defined(_WIN32)
    // Additional POSIX permission check when running as non-root (root bypasses chmod 0555)
    if (::geteuid() != 0) {
        const std::filesystem::path ro_dir = tmp.path / "readonly_cache";
        std::filesystem::create_directories(ro_dir, ec);
        std::filesystem::permissions(
            ro_dir,
            std::filesystem::perms::owner_read | std::filesystem::perms::owner_exec,
            std::filesystem::perm_options::replace,
            ec);
        const std::filesystem::path ro_file = pipeline_cache_file_path(ro_dir, key);
        auto st = save_pipeline_cache_file(ro_file, key, payload);
        STRATUM_EXPECT_FALSE(st.has_value());
        std::filesystem::permissions(
            ro_dir,
            std::filesystem::perms::owner_all,
            std::filesystem::perm_options::replace,
            ec);
    }
#endif

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(ShaderCache_CrossCompilePersistWarmHitCorruptSelfHealAndEviction) {
    ScopedTempDir tmp("stratum_stsc_cross");
    const std::vector<uint32_t> spv_a = build_synthetic_fragment_spv(1u);
    const std::vector<uint32_t> spv_b = build_synthetic_fragment_spv(2u);

    ShaderCacheConfig cfg{};
    cfg.cache_dir = tmp.path / "shaders";
    cfg.max_memory_entries = 16u;
    cfg.max_memory_bytes = 4ULL * 1024ULL * 1024ULL;
    cfg.enable_disk_persistence = true;

    ShaderCrossResult cold_glsl{};
    {
        ShaderCache cache(cfg);
        for (ShaderTargetLanguage target : {
                 ShaderTargetLanguage::Glsl460,
                 ShaderTargetLanguage::HlslSm6,
                 ShaderTargetLanguage::Msl23,
                 ShaderTargetLanguage::Wgsl}) {
            ShaderCrossOptions opts{};
            opts.target = target;
            bool hit = true;
            auto r1 = ShaderCrossCompiler::cross_compile(spv_a, opts, cache, &hit);
            STRATUM_EXPECT_TRUE(r1.has_value());
            STRATUM_EXPECT_FALSE(hit);

            // Second call hits in-memory cache immediately
            auto r2 = ShaderCrossCompiler::cross_compile(spv_a, opts, cache, &hit);
            STRATUM_EXPECT_TRUE(r2.has_value());
            STRATUM_EXPECT_TRUE(hit);
            STRATUM_EXPECT_EQ(r1->source, r2->source);
            STRATUM_EXPECT_EQ(r1->reflection.bindings.size(), r2->reflection.bindings.size());
            STRATUM_EXPECT_EQ(r1->remapped_bindings.size(), r2->remapped_bindings.size());
            if (target == ShaderTargetLanguage::Glsl460) {
                cold_glsl = *r1;
            }
        }
        const ShaderCacheStats st = cache.stats();
        STRATUM_EXPECT_EQ(st.misses, 4u);
        STRATUM_EXPECT_EQ(st.hits, 4u);
        STRATUM_EXPECT_EQ(st.disk_writes, 4u);
        STRATUM_EXPECT_EQ(st.corrupt_discards, 0u);
        STRATUM_EXPECT_TRUE(st.cached_bytes > 0u);
    }

    // Fresh ShaderCache pointing at same disk dir -> warm disk hit (zero recompile!)
    {
        ShaderCache warm_cache(cfg);
        ShaderCrossOptions opts{};
        opts.target = ShaderTargetLanguage::Glsl460;
        bool hit = false;
        auto r_warm = ShaderCrossCompiler::cross_compile(spv_a, opts, warm_cache, &hit);
        STRATUM_EXPECT_TRUE(r_warm.has_value());
        STRATUM_EXPECT_TRUE(hit);
        STRATUM_EXPECT_EQ(r_warm->source, cold_glsl.source);
        STRATUM_EXPECT_EQ(r_warm->reflection.stage, cold_glsl.reflection.stage);
        STRATUM_EXPECT_EQ(r_warm->reflection.bindings.size(), cold_glsl.reflection.bindings.size());
        STRATUM_EXPECT_EQ(r_warm->reflection.inputs.size(), cold_glsl.reflection.inputs.size());
        STRATUM_EXPECT_EQ(r_warm->reflection.outputs.size(), cold_glsl.reflection.outputs.size());
        STRATUM_EXPECT_EQ(r_warm->reflection.push_constants.has_value(),
                          cold_glsl.reflection.push_constants.has_value());
        STRATUM_EXPECT_EQ(r_warm->remapped_bindings.size(), cold_glsl.remapped_bindings.size());

        const ShaderCacheStats st = warm_cache.stats();
        STRATUM_EXPECT_EQ(st.hits, 1u);
        STRATUM_EXPECT_EQ(st.disk_loads, 1u);
        STRATUM_EXPECT_EQ(st.misses, 0u);
    }

    // Corrupt disk .stsc entry -> fresh cache discards corrupt file, rebuilds & heals cleanly
    {
        ShaderCrossOptions opts{};
        opts.target = ShaderTargetLanguage::Glsl460;
        const ShaderCacheKey key = make_shader_cross_cache_key(spv_a, ShaderStage::Fragment, opts);
        ShaderCache healer(cfg);
        const std::filesystem::path stsc_path = healer.entry_file_path(key);
        STRATUM_EXPECT_TRUE(std::filesystem::is_regular_file(stsc_path));

        // Flip a byte inside the STSC payload on disk
        {
            std::fstream fs(stsc_path, std::ios::binary | std::ios::in | std::ios::out);
            STRATUM_EXPECT_TRUE(fs.is_open());
            fs.seekg(static_cast<std::streamoff>(kShaderCacheHeaderSize + 4u));
            char ch = 0;
            fs.read(&ch, 1);
            ch = static_cast<char>(ch ^ 0x55);
            fs.seekp(static_cast<std::streamoff>(kShaderCacheHeaderSize + 4u));
            fs.write(&ch, 1);
            fs.flush();
        }

        bool hit = true;
        auto rebuilt = ShaderCrossCompiler::cross_compile(spv_a, opts, healer, &hit);
        STRATUM_EXPECT_TRUE(rebuilt.has_value());
        STRATUM_EXPECT_FALSE(hit);
        STRATUM_EXPECT_EQ(rebuilt->source, cold_glsl.source);

        const ShaderCacheStats st1 = healer.stats();
        STRATUM_EXPECT_EQ(st1.corrupt_discards, 1u);
        STRATUM_EXPECT_EQ(st1.misses, 1u);
        STRATUM_EXPECT_EQ(st1.disk_writes, 1u);

        // Next fresh instance loads the healed valid .stsc cleanly
        ShaderCache after_heal(cfg);
        auto warm2 = ShaderCrossCompiler::cross_compile(spv_a, opts, after_heal, &hit);
        STRATUM_EXPECT_TRUE(warm2.has_value());
        STRATUM_EXPECT_TRUE(hit);
        STRATUM_EXPECT_EQ(after_heal.stats().disk_loads, 1u);
        STRATUM_EXPECT_EQ(after_heal.stats().corrupt_discards, 0u);
    }

    // Material SPV binary cache roundtrip + corrupt discard
    {
        ShaderCache mat_cache(cfg);
        const ShaderCacheKey mk = make_material_spv_cache_key("void main() { /* v1 */ }");
        STRATUM_EXPECT_FALSE(mat_cache.lookup_material_spv(mk).has_value());
        mat_cache.store_material_spv(mk, spv_b);
        auto mem_hit = mat_cache.lookup_material_spv(mk);
        STRATUM_EXPECT_TRUE(mem_hit.has_value());
        STRATUM_EXPECT_EQ(*mem_hit, spv_b);

        ShaderCache mat_warm(cfg);
        auto disk_hit = mat_warm.lookup_material_spv(mk);
        STRATUM_EXPECT_TRUE(disk_hit.has_value());
        STRATUM_EXPECT_EQ(*disk_hit, spv_b);
        STRATUM_EXPECT_EQ(mat_warm.stats().disk_loads, 1u);
    }

    // Bounded LRU eviction
    {
        ShaderCacheConfig tiny{};
        tiny.cache_dir.clear();
        tiny.enable_disk_persistence = false;
        tiny.max_memory_entries = 3u;
        tiny.max_memory_bytes = 1024ULL * 1024ULL;
        ShaderCache lru_cache(tiny);
        for (uint32_t i = 0u; i < 8u; ++i) {
            const auto spv = build_synthetic_fragment_spv(100u + i);
            const ShaderCacheKey k = make_material_spv_cache_key("mat_" + std::to_string(i));
            lru_cache.store_material_spv(k, spv);
        }
        const ShaderCacheStats st = lru_cache.stats();
        STRATUM_EXPECT_EQ(st.cached_entries, 3u);
        STRATUM_EXPECT_TRUE(st.evictions >= 5u);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(ShaderCache_MultiThreadedTsanConcurrentLookupStoreStress) {
    ScopedTempDir tmp("stratum_stsc_tsan");

    constexpr uint32_t kNumShaders = 12u;
    std::vector<std::vector<uint32_t>> shaders;
    shaders.reserve(kNumShaders);
    for (uint32_t i = 0u; i < kNumShaders; ++i) {
        shaders.push_back(build_synthetic_fragment_spv(500u + i));
    }

    ShaderCacheConfig cfg{};
    cfg.cache_dir = tmp.path / "shaders";
    cfg.max_memory_entries = 8u; // Intentionally smaller than working set to stress concurrent LRU eviction
    cfg.max_memory_bytes = 2ULL * 1024ULL * 1024ULL;
    cfg.max_disk_bytes = 16ULL * 1024ULL * 1024ULL;
    cfg.enable_disk_persistence = true;

    ShaderCache shared_cache(cfg);
    std::atomic<uint32_t> failures{0u};

    constexpr uint32_t kThreads = 6u;
    constexpr uint32_t kItersPerThread = 24u;
    std::vector<std::thread> workers;
    workers.reserve(kThreads);

    for (uint32_t t = 0u; t < kThreads; ++t) {
        workers.emplace_back([&, t]() {
            const ShaderTargetLanguage targets[4] = {
                ShaderTargetLanguage::Glsl460,
                ShaderTargetLanguage::HlslSm6,
                ShaderTargetLanguage::Msl23,
                ShaderTargetLanguage::Wgsl,
            };
            for (uint32_t iter = 0u; iter < kItersPerThread; ++iter) {
                const uint32_t sidx = (t * 7u + iter * 3u) % kNumShaders;
                ShaderCrossOptions opts{};
                opts.target = targets[(t + iter) & 3u];
                bool hit = false;
                auto res = ShaderCrossCompiler::cross_compile(shaders[sidx], opts, shared_cache, &hit);
                if (!res || res->source.empty() || res->reflection.stage != ShaderStage::Fragment) {
                    failures.fetch_add(1u, std::memory_order_relaxed);
                }

                // Also interleave MaterialSpv concurrent lookup/store
                const ShaderCacheKey mk = make_material_spv_cache_key("concurrent_mat_" + std::to_string(sidx));
                auto mres = shared_cache.lookup_material_spv(mk);
                if (!mres) {
                    shared_cache.store_material_spv(mk, shaders[sidx]);
                } else if (*mres != shaders[sidx]) {
                    failures.fetch_add(1u, std::memory_order_relaxed);
                }
            }
        });
    }

    for (std::thread& th : workers) {
        th.join();
    }

    STRATUM_EXPECT_EQ(failures.load(std::memory_order_acquire), 0u);
    const ShaderCacheStats st = shared_cache.stats();
    STRATUM_EXPECT_TRUE(st.hits > 0u);
    STRATUM_EXPECT_TRUE(st.disk_writes > 0u);
    STRATUM_EXPECT_TRUE(st.cached_entries <= cfg.max_memory_entries);
    STRATUM_EXPECT_EQ(st.corrupt_discards, 0u);
    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(ShaderCross_PeekStageMatchesReflectSpirvAcrossRtAndMeshModels) {
    auto build_stage_spv = [](uint32_t exec_model) {
        MiniSpvBuilder b;
        b.op(17u, {1u}); // OpCapability Shader
        b.op(14u, {0u, 1u}); // OpMemoryModel Logical GLSL450
        b.op_str(15u, {exec_model, 1u}, "main");
        b.op(19u, {2u}); // OpTypeVoid
        b.op(33u, {3u, 2u}); // OpTypeFunction void()
        b.op(54u, {2u, 1u, 0u, 3u}); // OpFunction
        b.op(248u, {4u}); // OpLabel
        b.op(253u, {}); // OpReturn
        b.op(56u, {}); // OpFunctionEnd
        return b.words();
    };

    struct StageCase {
        uint32_t exec_model;
        ShaderStage expected;
    };
    const StageCase cases[] = {
        {0u,    ShaderStage::Vertex},
        {4u,    ShaderStage::Fragment},
        {5u,    ShaderStage::Compute},
        {5313u, ShaderStage::RayGen},
        {5316u, ShaderStage::ClosestHit},
        {5317u, ShaderStage::Miss},
        {5364u, ShaderStage::Task},
        {5365u, ShaderStage::Mesh},
    };
    for (const StageCase& sc : cases) {
        const auto spv = build_stage_spv(sc.exec_model);
        const ShaderStage peeked = ShaderCrossCompiler::peek_spirv_stage(spv);
        auto refl = ShaderCrossCompiler::reflect_spirv(spv);
        STRATUM_EXPECT_TRUE(refl.has_value());
        STRATUM_EXPECT_EQ(static_cast<uint32_t>(peeked), static_cast<uint32_t>(sc.expected));
        if (refl) {
            STRATUM_EXPECT_EQ(static_cast<uint32_t>(refl->stage), static_cast<uint32_t>(sc.expected));
            STRATUM_EXPECT_EQ(static_cast<uint32_t>(peeked), static_cast<uint32_t>(refl->stage));
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

int main() {
    return stratum::run_all_tests();
}
