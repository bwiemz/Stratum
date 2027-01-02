#include "stratum/cli/scene_cli.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/plugin/plugin_abi.hpp"
#include "stratum/scene/deploy_verifier.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/test/test_harness.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace fs = std::filesystem;
using namespace stratum;

namespace {

std::atomic<uint64_t> g_tmp_seq{0ULL};

struct TempDirGuard {
    fs::path path;
    explicit TempDirGuard(std::string_view tag) {
        const uint64_t id = g_tmp_seq.fetch_add(1ULL, std::memory_order_relaxed);
        path = core::os_temp_dir() /
            ("stratum_deploy_test_" + std::string(tag) + "_" +
             std::to_string(core::os_pid()) + "_" + std::to_string(id));
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path, ec);
    }
    ~TempDirGuard() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

std::string read_text(const fs::path& p) {
    std::ifstream ifs(p, std::ios::binary);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

void write_bytes(const fs::path& p, const void* data, size_t size) {
    std::error_code ec;
    if (p.has_parent_path()) {
        fs::create_directories(p.parent_path(), ec);
    }
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    if (size > 0u) {
        ofs.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
    }
}

void write_text(const fs::path& p, std::string_view sv) {
    write_bytes(p, sv.data(), sv.size());
}

void copy_bundle_dir(const fs::path& src, const fs::path& dst) {
    std::error_code ec;
    fs::remove_all(dst, ec);
    fs::create_directories(dst, ec);
    for (const auto& entry : fs::recursive_directory_iterator(src, ec)) {
        if (ec) break;
        const fs::path rel = fs::relative(entry.path(), src, ec);
        const fs::path target = dst / rel;
        if (entry.is_directory(ec)) {
            fs::create_directories(target, ec);
        } else if (entry.is_regular_file(ec)) {
            if (target.has_parent_path()) {
                fs::create_directories(target.parent_path(), ec);
            }
            fs::copy_file(entry.path(), target, fs::copy_options::overwrite_existing, ec);
#if !defined(_WIN32)
            const fs::perms p = fs::status(entry.path(), ec).permissions();
            if (!ec) {
                fs::permissions(target, p, fs::perm_options::replace, ec);
            }
#endif
        }
    }
}

bool has_issue_category(const scene::DeployVerifyReport& rep, std::string_view category) {
    for (const scene::DeployVerifyIssue& iss : rep.issues) {
        if (iss.severity == scene::DeployIssueSeverity::Error && iss.category == category) {
            return true;
        }
    }
    return false;
}

bool has_issue_substring(const scene::DeployVerifyReport& rep, std::string_view needle) {
    for (const scene::DeployVerifyIssue& iss : rep.issues) {
        if (iss.message.find(needle) != std::string::npos || iss.path.find(needle) != std::string::npos) {
            return true;
        }
    }
    return false;
}

scene::DeployVerifyOptions make_target_opts(std::string_view target) {
    scene::DeployVerifyOptions opts{};
    opts.target_platform = std::string(target);
    return opts;
}

// Constructs a minimal valid 64-bit little-endian ELF image with a SHT_DYNAMIC + SHT_STRTAB
// section containing a single DT_RUNPATH entry for deterministic cross-platform ELF RPATH tests.
std::vector<uint8_t> make_synthetic_elf64_with_runpath(std::string_view runpath_value) {
    auto put_u16 = [](std::vector<uint8_t>& buf, size_t off, uint16_t v) {
        buf[off + 0u] = static_cast<uint8_t>(v & 0xFFu);
        buf[off + 1u] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    };
    auto put_u32 = [](std::vector<uint8_t>& buf, size_t off, uint32_t v) {
        buf[off + 0u] = static_cast<uint8_t>(v & 0xFFu);
        buf[off + 1u] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
        buf[off + 2u] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
        buf[off + 3u] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
    };
    auto put_u64 = [&](std::vector<uint8_t>& buf, size_t off, uint64_t v) {
        put_u32(buf, off, static_cast<uint32_t>(v & 0xFFFFFFFFULL));
        put_u32(buf, off + 4u, static_cast<uint32_t>(v >> 32u));
    };

    // Layout:
    //   [0..64)        ELF64 header
    //   [64..96)       .dynamic (2 entries: DT_RUNPATH=29 -> str_off 1, DT_NULL=0)
    //   [96..96+slen)  .dynstr ('\0' + runpath_value + '\0')
    //   [shoff..)      3 section headers (NULL, .dynamic [link=2], .dynstr)
    const size_t dyn_off = 64u;
    const size_t dyn_size = 32u;
    const size_t str_off = dyn_off + dyn_size;
    const size_t str_size = 1u + runpath_value.size() + 1u;
    const size_t shoff = ((str_off + str_size + 7u) / 8u) * 8u;
    const size_t total_size = shoff + 3u * 64u;

    std::vector<uint8_t> elf(total_size, 0u);
    elf[0] = 0x7Fu;
    elf[1] = 'E';
    elf[2] = 'L';
    elf[3] = 'F';
    elf[4] = 2u;  // ELFCLASS64
    elf[5] = 1u;  // ELFDATA2LSB
    elf[6] = 1u;  // EV_CURRENT
    put_u16(elf, 16u, 3u);     // ET_DYN
    put_u16(elf, 18u, 62u);    // EM_X86_64
    put_u32(elf, 20u, 1u);     // EV_CURRENT
    put_u64(elf, 40u, shoff);  // e_shoff
    put_u16(elf, 52u, 64u);    // e_ehsize
    put_u16(elf, 58u, 64u);    // e_shentsize
    put_u16(elf, 60u, 3u);     // e_shnum

    // .dynamic: entry 0 = DT_RUNPATH (29), d_val = 1; entry 1 = DT_NULL (0)
    put_u64(elf, dyn_off + 0u, 29ULL);
    put_u64(elf, dyn_off + 8u, 1ULL);
    put_u64(elf, dyn_off + 16u, 0ULL);
    put_u64(elf, dyn_off + 24u, 0ULL);

    // .dynstr: "\0<runpath_value>\0"
    elf[str_off] = 0u;
    if (!runpath_value.empty()) {
        std::memcpy(elf.data() + str_off + 1u, runpath_value.data(), runpath_value.size());
    }
    elf[str_off + 1u + runpath_value.size()] = 0u;

    // Section header 1: SHT_DYNAMIC (6), sh_offset=dyn_off, sh_size=dyn_size, sh_link=2
    const size_t sh1 = shoff + 64u;
    put_u32(elf, sh1 + 4u, 6u);
    put_u64(elf, sh1 + 24u, dyn_off);
    put_u64(elf, sh1 + 32u, dyn_size);
    put_u32(elf, sh1 + 40u, 2u);

    // Section header 2: SHT_STRTAB (3), sh_offset=str_off, sh_size=str_size
    const size_t sh2 = shoff + 128u;
    put_u32(elf, sh2 + 4u, 3u);
    put_u64(elf, sh2 + 24u, str_off);
    put_u64(elf, sh2 + 32u, str_size);

    return elf;
}

// Constructs a minimal valid Windows PE32+ (64-bit) image with a real .idata section
// containing IMAGE_IMPORT_DESCRIPTOR entries for each DLL in `imported_dlls`.
std::vector<uint8_t> make_synthetic_pe64_with_imports(
    const std::vector<std::string_view>& imported_dlls,
    bool corrupt_import_rva = false) {
    auto put_u16 = [](std::vector<uint8_t>& buf, size_t off, uint16_t v) {
        buf[off + 0u] = static_cast<uint8_t>(v & 0xFFu);
        buf[off + 1u] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    };
    auto put_u32 = [](std::vector<uint8_t>& buf, size_t off, uint32_t v) {
        buf[off + 0u] = static_cast<uint8_t>(v & 0xFFu);
        buf[off + 1u] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
        buf[off + 2u] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
        buf[off + 3u] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
    };

    // Layout:
    //   [0x000..0x040)   DOS header (MZ + e_lfanew=0x40)
    //   [0x040..0x044)   "PE\0\0"
    //   [0x044..0x058)   COFF header (20 bytes: NumberOfSections=1, SizeOfOptionalHeader=240)
    //   [0x058..0x148)   PE32+ Optional header (240 bytes: magic=0x020B, 16 data directories)
    //   [0x148..0x170)   Section header 0: ".idata" (VA=0x2000, RawOff=0x200)
    //   [0x200..)        .idata payload: (N+1) * 20-byte import descriptors + NUL-terminated DLL names
    constexpr uint32_t kPeOff = 0x40u;
    constexpr uint32_t kCoffOff = kPeOff + 4u;
    constexpr uint32_t kOptOff = kCoffOff + 20u;
    constexpr uint16_t kOptSize = 240u;
    constexpr uint32_t kSecOff = kOptOff + kOptSize;
    constexpr uint32_t kSecVa = 0x2000u;
    constexpr uint32_t kSecRawOff = 0x200u;

    const size_t desc_table_bytes = (imported_dlls.size() + 1u) * 20u;
    size_t names_bytes = 0u;
    for (std::string_view dll : imported_dlls) {
        names_bytes += dll.size() + 1u;
    }
    const size_t raw_section_size = ((desc_table_bytes + names_bytes + 15u) / 16u) * 16u;
    const size_t total_size = static_cast<size_t>(kSecRawOff) + std::max<size_t>(raw_section_size, 64u);

    std::vector<uint8_t> pe(total_size, 0u);
    pe[0] = 'M';
    pe[1] = 'Z';
    put_u32(pe, 60u, kPeOff);

    pe[kPeOff + 0u] = 'P';
    pe[kPeOff + 1u] = 'E';
    pe[kPeOff + 2u] = 0u;
    pe[kPeOff + 3u] = 0u;

    // COFF header
    put_u16(pe, kCoffOff + 0u, 0x8664u);   // IMAGE_FILE_MACHINE_AMD64
    put_u16(pe, kCoffOff + 2u, 1u);        // NumberOfSections = 1
    put_u16(pe, kCoffOff + 16u, kOptSize); // SizeOfOptionalHeader = 240
    put_u16(pe, kCoffOff + 18u, 0x0022u);  // EXECUTABLE_IMAGE | LARGE_ADDRESS_AWARE

    // PE32+ Optional Header
    put_u16(pe, kOptOff + 0u, 0x020Bu);    // PE32+ magic
    put_u32(pe, kOptOff + 108u, 16u);      // NumberOfRvaAndSizes = 16
    // DataDirectory[1] (Import Table) at kOptOff + 112 + 8
    const uint32_t imp_rva = corrupt_import_rva
        ? 0x99990000u
        : (imported_dlls.empty() ? 0u : kSecVa);
    put_u32(pe, kOptOff + 112u + 8u, imp_rva);
    put_u32(pe, kOptOff + 112u + 12u, static_cast<uint32_t>(desc_table_bytes));

    // Section 0: ".idata"
    std::memcpy(pe.data() + kSecOff, ".idata\0\0", 8u);
    put_u32(pe, kSecOff + 8u, static_cast<uint32_t>(raw_section_size));  // VirtualSize
    put_u32(pe, kSecOff + 12u, kSecVa);                                   // VirtualAddress
    put_u32(pe, kSecOff + 16u, static_cast<uint32_t>(raw_section_size)); // SizeOfRawData
    put_u32(pe, kSecOff + 20u, kSecRawOff);                               // PointerToRawData

    size_t name_cursor = desc_table_bytes;
    for (size_t i = 0u; i < imported_dlls.size(); ++i) {
        const size_t d = static_cast<size_t>(kSecRawOff) + i * 20u;
        const uint32_t name_rva = kSecVa + static_cast<uint32_t>(name_cursor);
        put_u32(pe, d + 12u, name_rva);
        put_u32(pe, d + 16u, kSecVa); // non-zero FirstThunk
        const std::string_view dll = imported_dlls[i];
        std::memcpy(pe.data() + static_cast<size_t>(kSecRawOff) + name_cursor, dll.data(), dll.size());
        pe[static_cast<size_t>(kSecRawOff) + name_cursor + dll.size()] = 0u;
        name_cursor += dll.size() + 1u;
    }

    return pe;
}

// Constructs a minimal valid 64-bit little-endian Mach-O binary with optional LC_ID_DYLIB,
// LC_LOAD_DYLIB, and LC_RPATH load commands.
std::vector<uint8_t> make_synthetic_macho64(
    const std::vector<std::string_view>& dylibs,
    const std::vector<std::string_view>& rpaths,
    std::string_view install_id = {}) {
    auto put_u32 = [](std::vector<uint8_t>& buf, size_t off, uint32_t v) {
        buf[off + 0u] = static_cast<uint8_t>(v & 0xFFu);
        buf[off + 1u] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
        buf[off + 2u] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
        buf[off + 3u] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
    };

    std::vector<uint8_t> cmds;
    uint32_t ncmds = 0u;
    if (!install_id.empty()) {
        const uint32_t cmdsize = static_cast<uint32_t>(((24u + install_id.size() + 1u + 7u) / 8u) * 8u);
        const size_t base = cmds.size();
        cmds.resize(base + cmdsize, 0u);
        put_u32(cmds, base + 0u, 0x0Du); // LC_ID_DYLIB
        put_u32(cmds, base + 4u, cmdsize);
        put_u32(cmds, base + 8u, 24u);   // name.offset
        std::memcpy(cmds.data() + base + 24u, install_id.data(), install_id.size());
        ++ncmds;
    }
    for (std::string_view dep : dylibs) {
        const uint32_t cmdsize = static_cast<uint32_t>(((24u + dep.size() + 1u + 7u) / 8u) * 8u);
        const size_t base = cmds.size();
        cmds.resize(base + cmdsize, 0u);
        put_u32(cmds, base + 0u, 0x0Cu); // LC_LOAD_DYLIB
        put_u32(cmds, base + 4u, cmdsize);
        put_u32(cmds, base + 8u, 24u);   // name.offset
        std::memcpy(cmds.data() + base + 24u, dep.data(), dep.size());
        ++ncmds;
    }
    for (std::string_view rp : rpaths) {
        const uint32_t cmdsize = static_cast<uint32_t>(((12u + rp.size() + 1u + 7u) / 8u) * 8u);
        const size_t base = cmds.size();
        cmds.resize(base + cmdsize, 0u);
        put_u32(cmds, base + 0u, 0x8000001Cu); // LC_RPATH
        put_u32(cmds, base + 4u, cmdsize);
        put_u32(cmds, base + 8u, 12u);         // path.offset
        std::memcpy(cmds.data() + base + 12u, rp.data(), rp.size());
        ++ncmds;
    }

    std::vector<uint8_t> macho(32u + cmds.size(), 0u);
    put_u32(macho, 0u, 0xFEEDFACFu);                      // MH_MAGIC_64
    put_u32(macho, 4u, 0x0100000Cu);                      // CPU_TYPE_ARM64
    put_u32(macho, 12u, install_id.empty() ? 2u : 6u);    // MH_EXECUTE (2) or MH_DYLIB (6)
    put_u32(macho, 16u, ncmds);                           // ncmds
    put_u32(macho, 20u, static_cast<uint32_t>(cmds.size())); // sizeofcmds
    if (!cmds.empty()) {
        std::memcpy(macho.data() + 32u, cmds.data(), cmds.size());
    }
    return macho;
}

fs::path create_valid_deploy_bundle(const fs::path& work_root) {
    const fs::path proj_dir = work_root / "sample_proj";
    STRATUM_EXPECT_TRUE(cli::cmd_init(proj_dir, "DeployVerifyDemo").has_value());

    const fs::path scene_path = proj_dir / "scenes" / "main.stscene";
    cli::AddEntityOptions ent{};
    ent.name = "HeroBeacon";
    ent.mesh = "proc://sphere";
    ent.pos = Float3{0.0f, 1.5f, 0.0f};
    ent.scale = Float3{1.4f, 1.4f, 1.4f};
    ent.has_material = true;
    ent.material.albedo = Float4{0.92f, 0.35f, 0.18f, 1.0f};
    ent.material.metallic = 0.25f;
    ent.material.roughness = 0.35f;
    STRATUM_EXPECT_TRUE(cli::cmd_add(scene_path, ent).has_value());

    // Create a synthetic shader dir with valid SPIR-V so shader verification is exercised on CPU-only builds too!
    const fs::path fake_shaders = work_root / "synthetic_shaders";
    const uint32_t spv_words[6] = {
        0x07230203u, 0x00010300u, 0x000D000Bu, 16u, 0u, 0x12345678u
    };
    write_bytes(fake_shaders / "pbr.vert.spv", spv_words, sizeof(spv_words));
    write_bytes(fake_shaders / "pbr.frag.spv", spv_words, sizeof(spv_words));

    const fs::path bundle_dir = work_root / "dist_bundle";
    cli::BuildOptions bopts{};
    bopts.out_dir = bundle_dir;
    bopts.cache_dir = work_root / "cook_cache";
    bopts.deploy = true;
    bopts.target_platform = "all";
    bopts.runtime_binary = fs::path(STRATUM_CLI_BIN);
    bopts.shader_dir = fake_shaders;
    STRATUM_EXPECT_TRUE(cli::cmd_build(scene_path, bopts).has_value());
    return bundle_dir;
}

} // namespace

STRATUM_TEST(sha256_nist_vectors_and_safe_path_validation) {
    // NIST FIPS 180-4 SHA-256 test vectors
    STRATUM_EXPECT_EQ(
        scene::compute_sha256_hex("", 0u),
        std::string("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"));

    constexpr std::string_view kAbc = "abc";
    STRATUM_EXPECT_EQ(
        scene::compute_sha256_hex(kAbc.data(), kAbc.size()),
        std::string("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"));

    constexpr std::string_view kMultiBlock =
        "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    STRATUM_EXPECT_EQ(
        scene::compute_sha256_hex(kMultiBlock.data(), kMultiBlock.size()),
        std::string("248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"));

    // Strict relative POSIX path validation
    STRATUM_EXPECT_TRUE(scene::is_safe_bundle_relative_path("main.stscene"));
    STRATUM_EXPECT_TRUE(scene::is_safe_bundle_relative_path("assets/cube_0123.stmesh"));
    STRATUM_EXPECT_TRUE(scene::is_safe_bundle_relative_path("shaders/pbr.vert.spv"));
    STRATUM_EXPECT_TRUE(scene::is_safe_bundle_relative_path("bin/stratum"));

    STRATUM_EXPECT_FALSE(scene::is_safe_bundle_relative_path(""));
    STRATUM_EXPECT_FALSE(scene::is_safe_bundle_relative_path("/tmp/evil.stmesh"));
    STRATUM_EXPECT_FALSE(scene::is_safe_bundle_relative_path("../evil.stmesh"));
    STRATUM_EXPECT_FALSE(scene::is_safe_bundle_relative_path("assets/../../evil.stmesh"));
    STRATUM_EXPECT_FALSE(scene::is_safe_bundle_relative_path("./main.stscene"));
    STRATUM_EXPECT_FALSE(scene::is_safe_bundle_relative_path("assets\\cube.stmesh"));
    STRATUM_EXPECT_FALSE(scene::is_safe_bundle_relative_path("C:/build/stratum.exe"));
    STRATUM_EXPECT_FALSE(scene::is_safe_bundle_relative_path("C:\\build\\stratum.exe"));

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(deploy_verify_positive_relocated_software_smoke_and_cli_json) {
    TempDirGuard tmp("positive");
    const fs::path bundle_dir = create_valid_deploy_bundle(tmp.path);

    // 1. Direct C++ API verification with relocation + software smoke launch
    {
        scene::DeployVerifyOptions opts{};
        opts.bundle_dir = bundle_dir;
        opts.target_platform = "all";
        opts.check_checksums = true;
        opts.check_launchers = true;
        opts.check_dynamic_deps = true;
        opts.smoke_launch = true;
        opts.relocate_before_smoke = true;
        opts.smoke_frames = 8u;
        opts.smoke_backend = "software";
        opts.forbidden_path_substrings = {STRATUM_TEST_SOURCE_DIR, STRATUM_TEST_BINARY_DIR};

        const scene::DeployVerifyReport rep = scene::verify_deployment_bundle(opts);
        if (!rep.passed) {
            std::fprintf(stderr, "Unexpected deploy verify failure:\n%s\n",
                         scene::format_deploy_verify_report_json(rep, 2).c_str());
        }
        STRATUM_EXPECT_TRUE(rep.passed);
        STRATUM_EXPECT_TRUE(rep.checks_total > 0u);
        STRATUM_EXPECT_EQ(rep.checks_passed, rep.checks_total);
        STRATUM_EXPECT_EQ(rep.target_platform, std::string("all"));
        STRATUM_EXPECT_TRUE(rep.assets_verified >= 1u);
        STRATUM_EXPECT_EQ(rep.shaders_verified, 2u);
        STRATUM_EXPECT_EQ(rep.launchers_verified, 3u);
        STRATUM_EXPECT_EQ(rep.binaries_verified, 1u);
        STRATUM_EXPECT_TRUE(rep.smoke_executed);
        STRATUM_EXPECT_EQ(rep.smoke_exit_code, 0);
        STRATUM_EXPECT_EQ(rep.smoke_live_bytes, 0ULL);
        STRATUM_EXPECT_TRUE(rep.smoke_ppm_verified);
        STRATUM_EXPECT_FALSE(rep.relocated_dir.empty());
        // Temp relocated bundle MUST be cleaned up automatically after smoke launch!
        STRATUM_EXPECT_FALSE(fs::exists(fs::path(rep.relocated_dir)));
        STRATUM_EXPECT_TRUE(rep.issues.empty());

        // RFC-8259 JSON formatter round-trip
        const std::string json_str = scene::format_deploy_verify_report_json(rep, 2);
        auto parsed = scene::parse_json(json_str);
        STRATUM_EXPECT_TRUE(parsed.has_value() && parsed->is_object());
        STRATUM_EXPECT_TRUE(parsed->find("passed")->bool_val);
        STRATUM_EXPECT_EQ(parsed->find("smoke_exit_code")->number_val, 0.0);
        STRATUM_EXPECT_EQ(parsed->find("smoke_live_bytes")->number_val, 0.0);
    }

    // 2. CLI `stratum deploy verify <bundle> --target all --relocate --smoke-frames 6 --backend software --json`
    //    executed from an unrelated working directory!
    {
        std::string cli_out;
        auto rc = core::os_run_process(
            fs::path(STRATUM_CLI_BIN),
            {
                "deploy", "verify", bundle_dir.string(),
                "--target", "all",
                "--relocate",
                "--smoke-frames", "6",
                "--backend", "software",
                "--json"
            },
            &cli_out,
            core::os_temp_dir());
        STRATUM_EXPECT_TRUE(rc.has_value() && *rc == 0);
        // Must be pure RFC-8259 JSON on stdout starting directly with '{'
        auto parsed = scene::parse_json(cli_out);
        if (!parsed.has_value()) {
            std::fprintf(stderr, "CLI --json output was not pure RFC-8259 JSON:\n%s\n", cli_out.c_str());
        }
        STRATUM_EXPECT_TRUE(parsed.has_value() && parsed->is_object());
        if (parsed && parsed->is_object()) {
            STRATUM_EXPECT_TRUE(parsed->find("passed")->bool_val);
            STRATUM_EXPECT_EQ(parsed->find("smoke_exit_code")->number_val, 0.0);
            STRATUM_EXPECT_EQ(parsed->find("smoke_live_bytes")->number_val, 0.0);
            STRATUM_EXPECT_EQ(parsed->find("live_bytes")->number_val, 0.0);
        }
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(deploy_verify_aether_citadel_cpu_bundle_with_plugin_abi_and_smoke) {
    const fs::path aether_root = fs::path(STRATUM_TEST_SOURCE_DIR) / "samples" / "aether_citadel";
    const fs::path aether_scene_src = aether_root / "scenes" / "level1_courtyard.stscene";
    STRATUM_EXPECT_TRUE(fs::exists(aether_scene_src));
    if (!fs::exists(aether_scene_src)) {
        return;
    }

    TempDirGuard tmp("aether_cpu");
    const fs::path src_copy = tmp.path / "src_copy" / "aether_citadel";
    std::error_code copy_ec;
    fs::create_directories(src_copy.parent_path(), copy_ec);
    fs::copy(aether_root, src_copy, fs::copy_options::recursive, copy_ec);
    STRATUM_EXPECT_FALSE(copy_ec.operator bool());

    const fs::path aether_scene = src_copy / "scenes" / "level1_courtyard.stscene";
    const fs::path bundle_dir = tmp.path / "aether_bundle";

    std::string build_out;
    auto build_rc = core::os_run_process(
        fs::path(STRATUM_CLI_BIN),
        {
            "build", aether_scene.string(),
            "--out", bundle_dir.string(),
            "--cache", (tmp.path / "aether_cache").string(),
            "--deploy",
            "--target", "all"
        },
        &build_out,
        core::os_temp_dir());
    if (!build_rc.has_value() || *build_rc != 0) {
        std::fprintf(stderr, "Aether Citadel deploy build failed (rc=%d):\n%s\n",
                     build_rc.has_value() ? *build_rc : -1, build_out.c_str());
    }
    STRATUM_EXPECT_TRUE(build_rc.has_value() && *build_rc == 0);

    // Delete the source copy before verification to prove 100% standalone relocatability
    fs::remove_all(tmp.path / "src_copy", copy_ec);
    STRATUM_EXPECT_FALSE(fs::exists(src_copy));

    // Run full relocated verification including real aether_game_plugin ABI load & software smoke launch
    scene::DeployVerifyOptions opts{};
    opts.bundle_dir = bundle_dir;
    opts.target_platform = "all";
    opts.check_checksums = true;
    opts.check_launchers = true;
    opts.check_dynamic_deps = true;
    opts.smoke_launch = true;
    opts.relocate_before_smoke = true;
    opts.smoke_frames = 10u;
    opts.smoke_backend = "software";

    const scene::DeployVerifyReport rep = scene::verify_deployment_bundle(opts);
    if (!rep.passed) {
        std::fprintf(stderr, "Aether Citadel CPU deploy verify FAILED:\n%s\n",
                     scene::format_deploy_verify_report_json(rep, 2).c_str());
    }
    STRATUM_EXPECT_TRUE(rep.passed);
    STRATUM_EXPECT_TRUE(rep.assets_verified >= 5u);
    STRATUM_EXPECT_TRUE(rep.plugins_verified >= 1u);
    STRATUM_EXPECT_EQ(rep.binaries_verified, 1u);
    STRATUM_EXPECT_EQ(rep.launchers_verified, 3u);
    STRATUM_EXPECT_EQ(rep.smoke_exit_code, 0);
    STRATUM_EXPECT_EQ(rep.smoke_live_bytes, 0ULL);
    STRATUM_EXPECT_TRUE(rep.smoke_ppm_verified);

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(deploy_verify_negative_tamper_matrix) {
    TempDirGuard tmp("negative_matrix");
    const fs::path golden_bundle = create_valid_deploy_bundle(tmp.path);

    auto make_clone = [&](std::string_view name) -> fs::path {
        const fs::path dst = tmp.path / ("tamper_" + std::string(name));
        copy_bundle_dir(golden_bundle, dst);
        return dst;
    };

    // 1. Tampered asset byte (flip 1 byte in a bundled asset -> checksum mismatch!)
    {
        const fs::path b = make_clone("asset_byte");
        auto mf = scene::parse_json(read_text(b / "manifest.json"));
        STRATUM_EXPECT_TRUE(mf.has_value());
        const std::string asset_rel = mf->find("assets")->array_val[0].find("packed_path")->string_val;
        const fs::path asset_path = b / asset_rel;
        std::string raw = read_text(asset_path);
        STRATUM_EXPECT_FALSE(raw.empty());
        raw[0] = static_cast<char>(raw[0] ^ 0xFF);
        write_bytes(asset_path, raw.data(), raw.size());

        const auto rep = scene::verify_deployment_bundle(b, make_target_opts("all"));
        STRATUM_EXPECT_FALSE(rep.passed);
        STRATUM_EXPECT_TRUE(has_issue_category(rep, "checksum"));
        STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
    }

    // 1b. Regression (#652 #3): Empty or non-string sha256/fnv1a64 MUST FAIL even when the other hash is valid!
    {
        const fs::path b = make_clone("empty_sha256");
        auto mf = scene::parse_json(read_text(b / "manifest.json"));
        STRATUM_EXPECT_TRUE(mf.has_value());
        mf->find("assets")->array_val[0].set("sha256", "");
        write_text(b / "manifest.json", scene::dump_json(*mf, 2));

        const auto rep = scene::verify_deployment_bundle(b, make_target_opts("all"));
        STRATUM_EXPECT_FALSE(rep.passed);
        STRATUM_EXPECT_TRUE(has_issue_category(rep, "checksum"));

        // Non-string (null / number) sha256 or empty fnv1a64 MUST also fail!
        mf->find("assets")->array_val[0].set("sha256", scene::JsonValue(123));
        write_text(b / "manifest.json", scene::dump_json(*mf, 2));
        const auto rep_num = scene::verify_deployment_bundle(b, make_target_opts("all"));
        STRATUM_EXPECT_FALSE(rep_num.passed);
        STRATUM_EXPECT_TRUE(has_issue_category(rep_num, "checksum"));

        auto mf2 = scene::parse_json(read_text(golden_bundle / "manifest.json"));
        mf2->find("assets")->array_val[0].set("fnv1a64", "");
        write_text(b / "manifest.json", scene::dump_json(*mf2, 2));
        const auto rep_fnv = scene::verify_deployment_bundle(b, make_target_opts("all"));
        STRATUM_EXPECT_FALSE(rep_fnv.passed);
        STRATUM_EXPECT_TRUE(has_issue_category(rep_fnv, "checksum"));
        STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
    }

    // 2a. Missing asset file
    {
        const fs::path b = make_clone("missing_asset");
        auto mf = scene::parse_json(read_text(b / "manifest.json"));
        const std::string asset_rel = mf->find("assets")->array_val[0].find("packed_path")->string_val;
        std::error_code ec;
        fs::remove(b / asset_rel, ec);

        const auto rep = scene::verify_deployment_bundle(b, make_target_opts("all"));
        STRATUM_EXPECT_FALSE(rep.passed);
        STRATUM_EXPECT_TRUE(has_issue_category(rep, "manifest"));
        STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
    }

    // 2b. Missing shader file
    {
        const fs::path b = make_clone("missing_shader");
        std::error_code ec;
        fs::remove(b / "shaders" / "pbr.frag.spv", ec);

        const auto rep = scene::verify_deployment_bundle(b, make_target_opts("all"));
        STRATUM_EXPECT_FALSE(rep.passed);
        STRATUM_EXPECT_TRUE(has_issue_category(rep, "shader"));
        STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
    }

    // 2c. Regression (#652 #5): Undeclared/rogue .spv dropped into shaders/ OR stripped from manifest.json MUST FAIL!
    {
        const fs::path b = make_clone("undeclared_shader");
        const uint32_t rogue_spv[6] = {
            0x07230203u, 0x00010300u, 0x000D000Bu, 16u, 0u, 0xDEADC0DEu
        };
        write_bytes(b / "shaders" / "rogue_untracked.spv", rogue_spv, sizeof(rogue_spv));

        const auto rep = scene::verify_deployment_bundle(b, make_target_opts("all"));
        STRATUM_EXPECT_FALSE(rep.passed);
        STRATUM_EXPECT_TRUE(has_issue_category(rep, "shader"));
        STRATUM_EXPECT_TRUE(has_issue_substring(rep, "rogue_untracked.spv"));
        STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
    }

    // 2d. Regression (#652 #5): Escaped URIs inside material.virtual_tex, particle_emitter.texture_uri,
    //     and prefab_instances[].overrides in main.stscene MUST be caught (while vt:// & data: remain valid)!
    {
        auto update_main_scene_manifest_hashes = [](const fs::path& bundle) {
            auto mf = scene::parse_json(read_text(bundle / "manifest.json"));
            STRATUM_EXPECT_TRUE(mf.has_value());
            std::error_code ec;
            const fs::path ms = bundle / "main.stscene";
            const uint64_t sz = fs::file_size(ms, ec);
            auto sha = scene::compute_file_sha256_hex(ms);
            auto fnv = scene::compute_file_fnv1a64(ms);
            STRATUM_EXPECT_TRUE(!ec && sha.has_value() && fnv.has_value());
            mf->set("main_scene_size", sz);
            mf->set("main_scene_sha256", *sha);
            mf->set("main_scene_fnv1a64", std::format("{:016x}", *fnv));
            write_text(bundle / "manifest.json", scene::dump_json(*mf, 2));
        };

        // 2d-i: Escaped material.virtual_tex + particle_emitter.texture_uri + prefab override
        const fs::path b = make_clone("escaped_scene_uris");
        auto doc_res = scene::load_stscene(b / "main.stscene");
        STRATUM_EXPECT_TRUE(doc_res.has_value());
        scene::SceneDocument doc = std::move(*doc_res);
        STRATUM_EXPECT_FALSE(doc.entities.empty());
        if (!doc.entities[0].material) {
            doc.entities[0].material = scene::SceneMaterial{};
        }
        doc.entities[0].material->virtual_tex = "../leaked_vt.stvt";
        scene::SceneParticleEmitter pe{};
        pe.texture_uri = "/tmp/leaked_particle.png";
        doc.entities[0].particle_emitter = pe;
        scene::ScenePrefabInstance pi{};
        pi.name = "LeakedPrefabInst";
        pi.prefab_uri = "assets/ok.stprefab";
        scene::PrefabOverride ov{};
        ov.target_path = "Root";
        ov.field_path = "material.virtual_tex";
        ov.value = scene::JsonValue("../leaked_override_vt.stvt");
        pi.overrides.push_back(std::move(ov));
        doc.prefab_instances.push_back(std::move(pi));
        STRATUM_EXPECT_TRUE(scene::save_stscene(b / "main.stscene", doc).has_value());
        update_main_scene_manifest_hashes(b);

        const auto rep = scene::verify_deployment_bundle(b, make_target_opts("all"));
        STRATUM_EXPECT_FALSE(rep.passed);
        STRATUM_EXPECT_TRUE(has_issue_category(rep, "path"));
        STRATUM_EXPECT_TRUE(has_issue_substring(rep, "../leaked_vt.stvt"));
        STRATUM_EXPECT_TRUE(has_issue_substring(rep, "/tmp/leaked_particle.png"));
        STRATUM_EXPECT_TRUE(has_issue_substring(rep, "../leaked_override_vt.stvt"));

        // 2d-ii: Virtual schemes vt:// and data: MUST be accepted as portable!
        const fs::path b_ok = make_clone("virtual_schemes_ok");
        auto doc_ok_res = scene::load_stscene(b_ok / "main.stscene");
        STRATUM_EXPECT_TRUE(doc_ok_res.has_value());
        scene::SceneDocument doc_ok = std::move(*doc_ok_res);
        if (!doc_ok.entities[0].material) {
            doc_ok.entities[0].material = scene::SceneMaterial{};
        }
        doc_ok.entities[0].material->virtual_tex = "vt://citadel_megatexture";
        scene::SceneParticleEmitter pe_ok{};
        pe_ok.texture_uri = "data:image/png;base64,AAAA";
        doc_ok.entities[0].particle_emitter = pe_ok;
        STRATUM_EXPECT_TRUE(scene::save_stscene(b_ok / "main.stscene", doc_ok).has_value());
        update_main_scene_manifest_hashes(b_ok);

        const auto rep_ok = scene::verify_deployment_bundle(b_ok, make_target_opts("all"));
        STRATUM_EXPECT_TRUE(rep_ok.passed);
        STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
    }

    // 3a. Escaped `../evil` path in manifest.json
    {
        const fs::path b = make_clone("escaped_dotdot");
        auto mf = scene::parse_json(read_text(b / "manifest.json"));
        mf->find("assets")->array_val[0].set("packed_path", "../evil.stmesh");
        write_text(b / "manifest.json", scene::dump_json(*mf, 2));

        const auto rep = scene::verify_deployment_bundle(b, make_target_opts("all"));
        STRATUM_EXPECT_FALSE(rep.passed);
        STRATUM_EXPECT_TRUE(has_issue_category(rep, "path"));
        STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
    }

    // 3b. Absolute `/tmp/...` path in manifest.json
    {
        const fs::path b = make_clone("abs_path");
        auto mf = scene::parse_json(read_text(b / "manifest.json"));
        mf->find("assets")->array_val[0].set("packed_path", "/tmp/absolute_escape.stmesh");
        write_text(b / "manifest.json", scene::dump_json(*mf, 2));

        const auto rep = scene::verify_deployment_bundle(b, make_target_opts("all"));
        STRATUM_EXPECT_FALSE(rep.passed);
        STRATUM_EXPECT_TRUE(has_issue_category(rep, "path"));
        STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
    }

    // 4a. CRLF (`\r\n`) in run.sh
    {
        const fs::path b = make_clone("runsh_crlf");
        std::string sh = read_text(b / "run.sh");
        std::string crlf;
        for (char c : sh) {
            if (c == '\n') crlf.push_back('\r');
            crlf.push_back(c);
        }
        write_text(b / "run.sh", crlf);
        (void)core::os_set_executable_permission(b / "run.sh");

        scene::DeployVerifyOptions opts{};
        opts.bundle_dir = b;
        opts.target_platform = "all";
        opts.check_checksums = false; // Isolate Stage 2 launcher CRLF detection!
        const auto rep = scene::verify_deployment_bundle(opts);
        STRATUM_EXPECT_FALSE(rep.passed);
        STRATUM_EXPECT_TRUE(has_issue_category(rep, "launcher"));
        STRATUM_EXPECT_TRUE(has_issue_substring(rep, "CRLF"));
        STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
    }

    // 4b. Hardcoded build-tree absolute path in run.sh (both literal AND with shell `$VAR` expansion!)
    {
        const fs::path b = make_clone("runsh_hardcoded_path");
        std::string sh = read_text(b / "run.sh");
        sh += "\n# leaked: /home/dev/Stratum/build/src/cli/stratum\n";
        write_text(b / "run.sh", sh);
        (void)core::os_set_executable_permission(b / "run.sh");

        scene::DeployVerifyOptions opts{};
        opts.bundle_dir = b;
        opts.target_platform = "linux";
        opts.check_checksums = false;
        const auto rep = scene::verify_deployment_bundle(opts);
        STRATUM_EXPECT_FALSE(rep.passed);
        STRATUM_EXPECT_TRUE(has_issue_category(rep, "launcher"));
        STRATUM_EXPECT_TRUE(has_issue_substring(rep, "/home/dev/Stratum/build/src/cli/stratum"));
        STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
    }

    // 4b2. Regression (#652 #2): Hardcoded absolute path containing `$VAR` expansion in run.sh MUST NOT bypass audit!
    {
        const fs::path b = make_clone("runsh_hardcoded_var_path");
        std::string sh = read_text(b / "run.sh");
        sh += "\n# /home/dev/Stratum/build/$STRATUM_BIN\n";
        write_text(b / "run.sh", sh);
        (void)core::os_set_executable_permission(b / "run.sh");

        scene::DeployVerifyOptions opts{};
        opts.bundle_dir = b;
        opts.target_platform = "linux";
        opts.check_checksums = false;
        const auto rep = scene::verify_deployment_bundle(opts);
        STRATUM_EXPECT_FALSE(rep.passed);
        STRATUM_EXPECT_TRUE(has_issue_category(rep, "launcher"));
        STRATUM_EXPECT_TRUE(has_issue_substring(rep, "/home/dev/Stratum/build/$STRATUM_BIN"));
        STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
    }

#if !defined(_WIN32)
    // 4c. Missing executable bit on run.sh (POSIX)
    {
        const fs::path b = make_clone("runsh_noexec");
        std::error_code ec;
        fs::permissions(b / "run.sh",
                        fs::perms::owner_exec | fs::perms::group_exec | fs::perms::others_exec,
                        fs::perm_options::remove, ec);

        scene::DeployVerifyOptions opts{};
        opts.bundle_dir = b;
        opts.target_platform = "linux";
        const auto rep = scene::verify_deployment_bundle(opts);
        STRATUM_EXPECT_FALSE(rep.passed);
        STRATUM_EXPECT_TRUE(has_issue_category(rep, "launcher"));
        STRATUM_EXPECT_TRUE(has_issue_substring(rep, "executable"));
        STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
    }
#endif

    // 5a. Broken run.bat (hardcoded Windows drive path + missing %~dp0)
    {
        const fs::path b = make_clone("runbat_broken");
        write_text(b / "run.bat",
                   "@echo off\r\nC:\\Users\\dev\\Stratum\\build\\stratum.exe run main.stscene\r\n");

        scene::DeployVerifyOptions opts{};
        opts.bundle_dir = b;
        opts.target_platform = "windows";
        opts.check_checksums = false;
        const auto rep = scene::verify_deployment_bundle(opts);
        STRATUM_EXPECT_FALSE(rep.passed);
        STRATUM_EXPECT_TRUE(has_issue_category(rep, "launcher"));
        STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
    }

    // 5b. Missing run.bat
    {
        const fs::path b = make_clone("runbat_missing");
        std::error_code ec;
        fs::remove(b / "run.bat", ec);

        const auto rep = scene::verify_deployment_bundle(b, make_target_opts("all"));
        STRATUM_EXPECT_FALSE(rep.passed);
        STRATUM_EXPECT_TRUE(has_issue_category(rep, "launcher"));
        STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
    }

    // 6. Missing macOS run.command when target=macos
    {
        const fs::path b = make_clone("macos_missing");
        std::error_code ec;
        fs::remove(b / "run.command", ec);

        const auto rep = scene::verify_deployment_bundle(b, make_target_opts("macos"));
        STRATUM_EXPECT_FALSE(rep.passed);
        STRATUM_EXPECT_TRUE(has_issue_category(rep, "launcher"));
        STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
    }

    // 7a. Missing runtime executable
    {
        const fs::path b = make_clone("missing_binary");
        auto mf = scene::parse_json(read_text(b / "manifest.json"));
        const std::string bin_rel = mf->find("binaries")->array_val[0].find("path")->string_val;
        std::error_code ec;
        fs::remove(b / bin_rel, ec);

        const auto rep = scene::verify_deployment_bundle(b, make_target_opts("all"));
        STRATUM_EXPECT_FALSE(rep.passed);
        STRATUM_EXPECT_TRUE(has_issue_category(rep, "binary"));
        STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
    }

    // 7b. Tampered runtime binary (corrupt payload) + CLI exit non-zero check!
    {
        const fs::path b = make_clone("tampered_binary");
        auto mf = scene::parse_json(read_text(b / "manifest.json"));
        const std::string bin_rel = mf->find("binaries")->array_val[0].find("path")->string_val;
        write_text(b / bin_rel, "NOT_A_VALID_EXECUTABLE_BINARY_PAYLOAD");

        const auto rep = scene::verify_deployment_bundle(b, make_target_opts("all"));
        STRATUM_EXPECT_FALSE(rep.passed);
        STRATUM_EXPECT_TRUE(has_issue_category(rep, "checksum") || has_issue_category(rep, "binary"));

        // Verify CLI `stratum deploy verify --json` exits non-zero with valid JSON & live_bytes=0
        std::string cli_out;
        auto rc = core::os_run_process(
            fs::path(STRATUM_CLI_BIN),
            {"deploy", "verify", b.string(), "--target", "all", "--json"},
            &cli_out,
            core::os_temp_dir());
        STRATUM_EXPECT_TRUE(rc.has_value() && *rc != 0);
        auto parsed = scene::parse_json(cli_out);
        STRATUM_EXPECT_TRUE(parsed.has_value() && parsed->is_object());
        if (parsed && parsed->is_object()) {
            STRATUM_EXPECT_FALSE(parsed->find("passed")->bool_val);
            STRATUM_EXPECT_EQ(parsed->find("live_bytes")->number_val, 0.0);
        }
        STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
    }

    // 7c. Poisoned ELF64 DT_RUNPATH containing build-tree absolute path (tested portably on all OSes!)
    {
        const fs::path b = make_clone("poisoned_rpath");
        const std::vector<uint8_t> bad_elf = make_synthetic_elf64_with_runpath("/home/dev/Stratum/build/lib");
        const fs::path elf_path = b / "bin" / "poisoned_helper";
        write_bytes(elf_path, bad_elf.data(), bad_elf.size());
        (void)core::os_set_executable_permission(elf_path);

        scene::DeployVerifyOptions opts{};
        opts.bundle_dir = b;
        opts.target_platform = "all";
        opts.check_dynamic_deps = true;
        const auto rep = scene::verify_deployment_bundle(opts);
        STRATUM_EXPECT_FALSE(rep.passed);
        STRATUM_EXPECT_TRUE(has_issue_category(rep, "dynamic_deps"));
        STRATUM_EXPECT_TRUE(has_issue_substring(rep, "/home/dev/Stratum/build/lib"));
        STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
    }

    // 7d. Poisoned ELF64 DT_RUNPATH with CMake placeholder colons (`::::`)
    {
        const fs::path b = make_clone("colon_rpath");
        const std::vector<uint8_t> colon_elf = make_synthetic_elf64_with_runpath("::::");
        const fs::path elf_path = b / "bin" / "colon_helper";
        write_bytes(elf_path, colon_elf.data(), colon_elf.size());
        (void)core::os_set_executable_permission(elf_path);

        scene::DeployVerifyOptions opts{};
        opts.bundle_dir = b;
        opts.target_platform = "all";
        opts.check_dynamic_deps = true;
        const auto rep = scene::verify_deployment_bundle(opts);
        STRATUM_EXPECT_FALSE(rep.passed);
        STRATUM_EXPECT_TRUE(has_issue_category(rep, "dynamic_deps"));
        STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
    }

    // 8. Tampered plugin ABI version in manifest
    {
        const fs::path b = make_clone("bad_plugin_abi");
        const std::string fake_ext = (core::os_platform_name() == "windows") ? ".so" : ".dll";
        const std::string rel_plug = "plugins/fake_plugin" + fake_ext;
        const std::vector<uint8_t> fake_pe = {'M', 'Z', 0, 0};
        write_bytes(b / rel_plug, fake_pe.data(), fake_pe.size());
        auto sha = scene::compute_file_sha256_hex(b / rel_plug);
        auto fnv = scene::compute_file_fnv1a64(b / rel_plug);
        STRATUM_EXPECT_TRUE(sha.has_value() && fnv.has_value());

        auto mf = scene::parse_json(read_text(b / "manifest.json"));
        scene::JsonValue plug_entry = scene::JsonValue::make_object();
        plug_entry.set("path", rel_plug);
        plug_entry.set("name", "FakePlugin");
        plug_entry.set("version", "9.9.9");
        plug_entry.set("api_version", static_cast<uint64_t>(STRATUM_PLUGIN_API_VERSION + 99u));
        plug_entry.set("byte_size", static_cast<uint64_t>(fake_pe.size()));
        plug_entry.set("sha256", *sha);
        plug_entry.set("fnv1a64", std::format("{:016x}", *fnv));
        scene::JsonValue plugs = scene::JsonValue::make_array();
        plugs.push_back(std::move(plug_entry));
        mf->set("plugins", std::move(plugs));
        write_text(b / "manifest.json", scene::dump_json(*mf, 2));

        const auto rep = scene::verify_deployment_bundle(b, make_target_opts("all"));
        STRATUM_EXPECT_FALSE(rep.passed);
        STRATUM_EXPECT_TRUE(has_issue_category(rep, "plugin_abi"));
        STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(deploy_verify_windows_pe64_import_table_and_macos_macho_rpath_audit) {
    TempDirGuard tmp("pe64_macho_audit");
    const fs::path golden_bundle = create_valid_deploy_bundle(tmp.path);

    auto make_clone = [&](std::string_view name) -> fs::path {
        const fs::path dst = tmp.path / ("bin_audit_" + std::string(name));
        copy_bundle_dir(golden_bundle, dst);
        return dst;
    };

    // 1. Valid PE32+ importing KERNEL32.dll + a bundled local helper DLL -> PASSES live on Linux/macOS/Windows!
    {
        const fs::path b = make_clone("pe64_valid");
        const std::vector<uint8_t> helper_dll = make_synthetic_pe64_with_imports({"KERNEL32.dll"});
        const std::vector<uint8_t> app_exe = make_synthetic_pe64_with_imports(
            {"KERNEL32.dll", "VCRUNTIME140.dll", "api-ms-win-crt-runtime-l1-1-0.dll", "stratum_local_helper.dll",
             // Parts of the C++ runtime that <atomic> and <filesystem> need, in release and debug builds
             "MSVCP140_ATOMIC_WAIT.dll", "MSVCP140D_ATOMIC_WAIT.dll", "MSVCP140_CODECVT_IDS.dll",
             "MSVCP140D_CODECVT_IDS.dll"});
        write_bytes(b / "bin" / "stratum_local_helper.dll", helper_dll.data(), helper_dll.size());
        write_bytes(b / "bin" / "win_helper.exe", app_exe.data(), app_exe.size());

        scene::DeployVerifyOptions opts{};
        opts.bundle_dir = b;
        opts.target_platform = "all";
        opts.check_dynamic_deps = true;
        const auto rep = scene::verify_deployment_bundle(opts);
        if (!rep.passed) {
            std::fprintf(stderr, "Unexpected PE32+ valid audit failure:\n%s\n",
                         scene::format_deploy_verify_report_json(rep, 2).c_str());
        }
        STRATUM_EXPECT_TRUE(rep.passed);
    }

    // 2. PE32+ importing a missing non-system DLL -> FAILS dynamic_deps!
    {
        const fs::path b = make_clone("pe64_missing_dll");
        const std::vector<uint8_t> app_exe = make_synthetic_pe64_with_imports(
            {"KERNEL32.dll", "missing_runtime_dep.dll"});
        write_bytes(b / "bin" / "win_missing_dep.exe", app_exe.data(), app_exe.size());

        scene::DeployVerifyOptions opts{};
        opts.bundle_dir = b;
        opts.target_platform = "all";
        opts.check_dynamic_deps = true;
        const auto rep = scene::verify_deployment_bundle(opts);
        STRATUM_EXPECT_FALSE(rep.passed);
        STRATUM_EXPECT_TRUE(has_issue_category(rep, "dynamic_deps"));
        STRATUM_EXPECT_TRUE(has_issue_substring(rep, "missing_runtime_dep.dll"));
    }

    // 3. PE32+ importing a hardcoded absolute Windows path -> FAILS dynamic_deps!
    {
        const fs::path b = make_clone("pe64_abs_path_dll");
        const std::vector<uint8_t> app_exe = make_synthetic_pe64_with_imports(
            {"KERNEL32.dll", "C:\\Users\\dev\\Stratum\\build\\leaked_abs.dll"});
        write_bytes(b / "bin" / "win_abs_dep.exe", app_exe.data(), app_exe.size());

        scene::DeployVerifyOptions opts{};
        opts.bundle_dir = b;
        opts.target_platform = "all";
        opts.check_dynamic_deps = true;
        const auto rep = scene::verify_deployment_bundle(opts);
        STRATUM_EXPECT_FALSE(rep.passed);
        STRATUM_EXPECT_TRUE(has_issue_category(rep, "dynamic_deps"));
        STRATUM_EXPECT_TRUE(has_issue_substring(rep, "leaked_abs.dll"));
    }

    // 4. Corrupt PE32+ import directory RVA -> FAILS dynamic_deps!
    {
        const fs::path b = make_clone("pe64_corrupt_rva");
        const std::vector<uint8_t> bad_exe = make_synthetic_pe64_with_imports({"KERNEL32.dll"}, true);
        write_bytes(b / "bin" / "win_corrupt.exe", bad_exe.data(), bad_exe.size());

        scene::DeployVerifyOptions opts{};
        opts.bundle_dir = b;
        opts.target_platform = "all";
        opts.check_dynamic_deps = true;
        const auto rep = scene::verify_deployment_bundle(opts);
        STRATUM_EXPECT_FALSE(rep.passed);
        STRATUM_EXPECT_TRUE(has_issue_category(rep, "dynamic_deps"));
    }

    // 5. Valid Mach-O 64-bit using /usr/lib + @loader_path bundled dylib + @executable_path LC_RPATH -> PASSES!
    {
        const fs::path b = make_clone("macho_valid");
        const std::vector<uint8_t> dep_dylib = make_synthetic_macho64({"/usr/lib/libSystem.B.dylib"}, {});
        const std::vector<uint8_t> app_macho = make_synthetic_macho64(
            {"/usr/lib/libSystem.B.dylib", "@loader_path/libhelper_mac.dylib"},
            {"@executable_path/../lib"});
        write_bytes(b / "bin" / "libhelper_mac.dylib", dep_dylib.data(), dep_dylib.size());
        write_bytes(b / "bin" / "mac_helper", app_macho.data(), app_macho.size());
        (void)core::os_set_executable_permission(b / "bin" / "libhelper_mac.dylib");
        (void)core::os_set_executable_permission(b / "bin" / "mac_helper");

        scene::DeployVerifyOptions opts{};
        opts.bundle_dir = b;
        opts.target_platform = "all";
        opts.check_dynamic_deps = true;
        const auto rep = scene::verify_deployment_bundle(opts);
        if (!rep.passed) {
            std::fprintf(stderr, "Unexpected Mach-O valid audit failure:\n%s\n",
                         scene::format_deploy_verify_report_json(rep, 2).c_str());
        }
        STRATUM_EXPECT_TRUE(rep.passed);
    }

    // 6. Mach-O 64-bit with poisoned absolute dylib path & non-relocatable LC_RPATH -> FAILS dynamic_deps!
    {
        const fs::path b = make_clone("macho_poisoned");
        const std::vector<uint8_t> bad_macho = make_synthetic_macho64(
            {"/usr/lib/libSystem.B.dylib", "/Users/dev/Stratum/build/libpoison.dylib"},
            {"/Users/dev/Stratum/build/lib"});
        write_bytes(b / "bin" / "mac_poisoned", bad_macho.data(), bad_macho.size());
        (void)core::os_set_executable_permission(b / "bin" / "mac_poisoned");

        scene::DeployVerifyOptions opts{};
        opts.bundle_dir = b;
        opts.target_platform = "all";
        opts.check_dynamic_deps = true;
        const auto rep = scene::verify_deployment_bundle(opts);
        STRATUM_EXPECT_FALSE(rep.passed);
        STRATUM_EXPECT_TRUE(has_issue_category(rep, "dynamic_deps"));
        STRATUM_EXPECT_TRUE(has_issue_substring(rep, "/Users/dev/Stratum/build/libpoison.dylib"));
    }

    // 7. Adversarial PE32+ bypass: import_rva != 0 with import_size < 20 (12 bytes) -> MUST FAIL dynamic_deps!
    {
        const fs::path b = make_clone("pe64_tiny_import_size");
        std::vector<uint8_t> bad_pe = make_synthetic_pe64_with_imports({"missing_secret.dll"});
        // Overwrite DataDirectory[1].Size at kOptOff(0x58) + 112 + 12 = 0xD4 with 12 (< 20 bytes)
        bad_pe[0xD4u] = 12u;
        bad_pe[0xD5u] = 0u;
        bad_pe[0xD6u] = 0u;
        bad_pe[0xD7u] = 0u;
        write_bytes(b / "bin" / "win_tiny_imp.exe", bad_pe.data(), bad_pe.size());

        scene::DeployVerifyOptions opts{};
        opts.bundle_dir = b;
        opts.target_platform = "all";
        opts.check_dynamic_deps = true;
        const auto rep = scene::verify_deployment_bundle(opts);
        STRATUM_EXPECT_FALSE(rep.passed);
        STRATUM_EXPECT_TRUE(has_issue_category(rep, "dynamic_deps"));
    }

    // 8. Adversarial PE32+ bypass: num_rva_and_sizes > 1 but opt_size truncated before import directory -> MUST FAIL!
    {
        const fs::path b = make_clone("pe64_trunc_opt");
        std::vector<uint8_t> bad_pe = make_synthetic_pe64_with_imports({"KERNEL32.dll"});
        // COFF SizeOfOptionalHeader at kCoffOff(0x44) + 16 = 0x54: set to 120 (< 112 + 16 = 128)
        bad_pe[0x54u] = 120u;
        bad_pe[0x55u] = 0u;
        write_bytes(b / "bin" / "win_trunc_opt.exe", bad_pe.data(), bad_pe.size());

        scene::DeployVerifyOptions opts{};
        opts.bundle_dir = b;
        opts.target_platform = "all";
        opts.check_dynamic_deps = true;
        const auto rep = scene::verify_deployment_bundle(opts);
        STRATUM_EXPECT_FALSE(rep.passed);
        STRATUM_EXPECT_TRUE(has_issue_category(rep, "dynamic_deps"));
    }

    // 9. Adversarial PE32+ bypass: truncated import table (missing all-zero terminator descriptor) -> MUST FAIL!
    {
        const fs::path b = make_clone("pe64_no_terminator");
        std::vector<uint8_t> bad_pe = make_synthetic_pe64_with_imports({"KERNEL32.dll"});
        // Set DataDirectory[1].Size to exactly 20 bytes (covers descriptor 0, truncates terminator descriptor 1)
        bad_pe[0xD4u] = 20u;
        bad_pe[0xD5u] = 0u;
        bad_pe[0xD6u] = 0u;
        bad_pe[0xD7u] = 0u;
        write_bytes(b / "bin" / "win_no_term.exe", bad_pe.data(), bad_pe.size());

        scene::DeployVerifyOptions opts{};
        opts.bundle_dir = b;
        opts.target_platform = "all";
        opts.check_dynamic_deps = true;
        const auto rep = scene::verify_deployment_bundle(opts);
        STRATUM_EXPECT_FALSE(rep.passed);
        STRATUM_EXPECT_TRUE(has_issue_category(rep, "dynamic_deps"));
    }

    // 10. Adversarial Mach-O 64-bit: LC_LOAD_DYLIB name_off < 24 (header alias) -> MUST FAIL dynamic_deps!
    {
        const fs::path b = make_clone("macho_bad_str_off");
        std::vector<uint8_t> bad_macho = make_synthetic_macho64({"/usr/lib/libSystem.B.dylib"}, {});
        // First load command starts at byte 32; name_off is at 32 + 8 = 40. Set to 12 (< 24).
        bad_macho[40u] = 12u;
        bad_macho[41u] = 0u;
        bad_macho[42u] = 0u;
        bad_macho[43u] = 0u;
        write_bytes(b / "bin" / "mac_bad_off", bad_macho.data(), bad_macho.size());
        (void)core::os_set_executable_permission(b / "bin" / "mac_bad_off");

        scene::DeployVerifyOptions opts{};
        opts.bundle_dir = b;
        opts.target_platform = "all";
        opts.check_dynamic_deps = true;
        const auto rep = scene::verify_deployment_bundle(opts);
        STRATUM_EXPECT_FALSE(rep.passed);
        STRATUM_EXPECT_TRUE(has_issue_category(rep, "dynamic_deps"));
    }

    // 11. Adversarial Mach-O 64-bit: non-NUL-terminated LC_RPATH string -> MUST FAIL dynamic_deps!
    {
        const fs::path b = make_clone("macho_unterminated_rpath");
        std::vector<uint8_t> bad_macho = make_synthetic_macho64({}, {"@loader_path"});
        // Fill trailing padding bytes of LC_RPATH command (bytes 44..end) with 'A' so no NUL exists!
        for (size_t i = 44u; i < bad_macho.size(); ++i) {
            if (bad_macho[i] == 0u) {
                bad_macho[i] = static_cast<uint8_t>('A');
            }
        }
        write_bytes(b / "bin" / "mac_unterm_rpath", bad_macho.data(), bad_macho.size());
        (void)core::os_set_executable_permission(b / "bin" / "mac_unterm_rpath");

        scene::DeployVerifyOptions opts{};
        opts.bundle_dir = b;
        opts.target_platform = "all";
        opts.check_dynamic_deps = true;
        const auto rep = scene::verify_deployment_bundle(opts);
        STRATUM_EXPECT_FALSE(rep.passed);
        STRATUM_EXPECT_TRUE(has_issue_category(rep, "dynamic_deps"));
    }

    // 12. macOS Homebrew SDL3 dylib + LC_ID_DYLIB + @executable_path from lib/ -> bundle/bin/ -> MUST PASS!
    //     Placed under lib/ and registered in manifest.json binaries[] (never plugins/) so macOS
    //     audit_plugin_abi does not dlopen() the synthetic Mach-O while audit_binary_dynamic_deps
    //     fully exercises LC_ID_DYLIB, Homebrew prefix allowlist, and @executable_path -> bin/ resolution.
    {
        const fs::path b = make_clone("macho_homebrew_and_exec_path");
        const std::vector<uint8_t> dep_dylib = make_synthetic_macho64(
            {"/usr/lib/libSystem.B.dylib"}, {}, "@rpath/libhelper_mac.dylib");
        const std::vector<uint8_t> helper_dylib = make_synthetic_macho64(
            {"/usr/lib/libSystem.B.dylib",
             "/opt/homebrew/opt/sdl3/lib/libSDL3.0.dylib",
             "@executable_path/libhelper_mac.dylib"},
            {"@loader_path", "@executable_path"},
            "@rpath/mac_helper.dylib");
        const fs::path lib_dylib_path = b / "lib" / "mac_helper.dylib";
        write_bytes(b / "bin" / "libhelper_mac.dylib", dep_dylib.data(), dep_dylib.size());
        write_bytes(lib_dylib_path, helper_dylib.data(), helper_dylib.size());
        (void)core::os_set_executable_permission(b / "bin" / "libhelper_mac.dylib");
        (void)core::os_set_executable_permission(lib_dylib_path);

        auto register_binary_in_manifest = [&](const fs::path& bundle_root,
                                               std::string_view rel_bin,
                                               const fs::path& abs_bin) {
            auto sha = scene::compute_file_sha256_hex(abs_bin);
            auto fnv = scene::compute_file_fnv1a64(abs_bin);
            STRATUM_EXPECT_TRUE(sha.has_value() && fnv.has_value());
            auto mf = scene::parse_json(read_text(bundle_root / "manifest.json"));
            STRATUM_EXPECT_TRUE(mf.has_value() && mf->is_object());
            scene::JsonValue* bins = mf->find("binaries");
            STRATUM_EXPECT_TRUE(bins != nullptr && bins->is_array());
            if (!bins || !bins->is_array()) return;
            scene::JsonValue* target_entry = nullptr;
            for (auto& item : bins->array_val) {
                if (item.is_object() && item.find("path") && item.find("path")->string_val == rel_bin) {
                    target_entry = &item;
                    break;
                }
            }
            scene::JsonValue entry = scene::JsonValue::make_object();
            entry.set("path", std::string(rel_bin));
            entry.set("byte_size", static_cast<uint64_t>(fs::file_size(abs_bin)));
            entry.set("sha256", *sha);
            entry.set("fnv1a64", std::format("{:016x}", *fnv));
            if (target_entry != nullptr) {
                *target_entry = std::move(entry);
            } else {
                bins->push_back(std::move(entry));
            }
            write_text(bundle_root / "manifest.json", scene::dump_json(*mf, 2));
        };
        register_binary_in_manifest(b, "lib/mac_helper.dylib", lib_dylib_path);

        scene::DeployVerifyOptions opts{};
        opts.bundle_dir = b;
        opts.target_platform = "all";
        opts.check_dynamic_deps = true;
        const auto rep = scene::verify_deployment_bundle(opts);
        if (!rep.passed) {
            std::fprintf(stderr, "Unexpected Mach-O Homebrew/@executable_path failure:\n%s\n",
                         scene::format_deploy_verify_report_json(rep, 2).c_str());
        }
        STRATUM_EXPECT_TRUE(rep.passed);

        // 12b. Negative: lib/mac_helper.dylib referencing missing @executable_path dylib MUST FAIL dynamic_deps!
        const std::vector<uint8_t> missing_exec_macho = make_synthetic_macho64(
            {"/usr/lib/libSystem.B.dylib", "@executable_path/missing_mac_dep.dylib"},
            {"@executable_path"},
            "@rpath/mac_helper.dylib");
        write_bytes(lib_dylib_path, missing_exec_macho.data(), missing_exec_macho.size());
        register_binary_in_manifest(b, "lib/mac_helper.dylib", lib_dylib_path);
        const auto rep_missing = scene::verify_deployment_bundle(opts);
        STRATUM_EXPECT_FALSE(rep_missing.passed);
        STRATUM_EXPECT_TRUE(has_issue_category(rep_missing, "dynamic_deps"));
        STRATUM_EXPECT_TRUE(has_issue_substring(rep_missing, "missing_mac_dep.dylib"));
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

int main() {
    const int rc = stratum::test::run_all_tests();
    if (stratum::MemoryTracker::total_live_bytes() != 0ULL) {
        std::fprintf(stderr, "Memory leak detected at teardown: %llu bytes live\n",
                     static_cast<unsigned long long>(stratum::MemoryTracker::total_live_bytes()));
        return 1;
    }
    return rc;
}
