#include "stratum/scene/deploy_verifier.hpp"

#include "stratum/core/hash.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/plugin/plugin_abi.hpp"
#include "stratum/scene/scene.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_set>
#include <utility>
#include <vector>

namespace stratum::scene {

namespace {

namespace fs = std::filesystem;

constexpr uint32_t kSpirvMagicWord = 0x07230203u;
std::atomic<uint64_t> g_reloc_seq{0ULL};

std::string to_lower_ascii(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (char ch : sv) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    }
    return out;
}

bool is_valid_hex_string(std::string_view sv, size_t expected_len) noexcept {
    if (sv.size() != expected_len) {
        return false;
    }
    for (char ch : sv) {
        const bool ok = (ch >= '0' && ch <= '9') ||
                        (ch >= 'a' && ch <= 'f') ||
                        (ch >= 'A' && ch <= 'F');
        if (!ok) {
            return false;
        }
    }
    return true;
}

// ============================================================================
// Pure-CPU RFC 6234 SHA-256 Implementation (zero external dependencies)
// ============================================================================

struct Sha256Context {
    uint32_t state[8]{
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint64_t total_bits = 0ULL;
    uint8_t buffer[64]{};
    size_t buffer_len = 0u;

    static constexpr uint32_t rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void transform(const uint8_t block[64]) noexcept {
        static constexpr uint32_t kRoundConst[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
            0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
            0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
            0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
            0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
            0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
            0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
            0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
        };

        uint32_t w[64]{};
        for (size_t i = 0u; i < 16u; ++i) {
            const size_t j = i * 4u;
            w[i] = (static_cast<uint32_t>(block[j + 0u]) << 24u) |
                   (static_cast<uint32_t>(block[j + 1u]) << 16u) |
                   (static_cast<uint32_t>(block[j + 2u]) << 8u) |
                   static_cast<uint32_t>(block[j + 3u]);
        }
        for (size_t i = 16u; i < 64u; ++i) {
            const uint32_t s0 = rotr(w[i - 15u], 7u) ^ rotr(w[i - 15u], 18u) ^ (w[i - 15u] >> 3u);
            const uint32_t s1 = rotr(w[i - 2u], 17u) ^ rotr(w[i - 2u], 19u) ^ (w[i - 2u] >> 10u);
            w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
        }

        uint32_t a = state[0];
        uint32_t b = state[1];
        uint32_t c = state[2];
        uint32_t d = state[3];
        uint32_t e = state[4];
        uint32_t f = state[5];
        uint32_t g = state[6];
        uint32_t h = state[7];

        for (size_t i = 0u; i < 64u; ++i) {
            const uint32_t s1 = rotr(e, 6u) ^ rotr(e, 11u) ^ rotr(e, 25u);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = h + s1 + ch + kRoundConst[i] + w[i];
            const uint32_t s0 = rotr(a, 2u) ^ rotr(a, 13u) ^ rotr(a, 22u);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = s0 + maj;

            h = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }

        state[0] += a;
        state[1] += b;
        state[2] += c;
        state[3] += d;
        state[4] += e;
        state[5] += f;
        state[6] += g;
        state[7] += h;
    }

    void update(const uint8_t* data, size_t len) noexcept {
        if (!data || len == 0u) {
            return;
        }
        total_bits += static_cast<uint64_t>(len) * 8ULL;
        size_t offset = 0u;
        if (buffer_len > 0u) {
            const size_t take = std::min(64u - buffer_len, len);
            std::memcpy(buffer + buffer_len, data, take);
            buffer_len += take;
            offset += take;
            if (buffer_len == 64u) {
                transform(buffer);
                buffer_len = 0u;
            }
        }
        while (offset + 64u <= len) {
            transform(data + offset);
            offset += 64u;
        }
        if (offset < len) {
            const size_t rem = len - offset;
            std::memcpy(buffer, data + offset, rem);
            buffer_len = rem;
        }
    }

    std::string finalize_hex() {
        const uint64_t bit_len = total_bits;
        buffer[buffer_len++] = 0x80u;
        if (buffer_len > 56u) {
            std::memset(buffer + buffer_len, 0, 64u - buffer_len);
            transform(buffer);
            buffer_len = 0u;
        }
        std::memset(buffer + buffer_len, 0, 56u - buffer_len);
        for (size_t i = 0u; i < 8u; ++i) {
            buffer[56u + i] = static_cast<uint8_t>((bit_len >> (56u - i * 8u)) & 0xFFULL);
        }
        transform(buffer);

        static constexpr char kHex[] = "0123456789abcdef";
        std::string out(64u, '0');
        for (size_t i = 0u; i < 8u; ++i) {
            const uint32_t v = state[i];
            for (size_t n = 0u; n < 8u; ++n) {
                out[i * 8u + n] = kHex[(v >> (28u - n * 4u)) & 0xFu];
            }
        }
        return out;
    }
};

Result<std::vector<uint8_t>> read_binary_file(const fs::path& file_path) {
    std::ifstream ifs(file_path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        return std::unexpected(make_error(
            ErrorCode::NotFound, "Failed to open file: " + file_path.string()));
    }
    const std::streamoff sz = ifs.tellg();
    if (sz < 0) {
        return std::unexpected(make_error(
            ErrorCode::IoError, "Failed to determine file size: " + file_path.string()));
    }
    std::vector<uint8_t> bytes(static_cast<size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    if (sz > 0) {
        ifs.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(sz));
        if (!ifs.good()) {
            return std::unexpected(make_error(
                ErrorCode::IoError, "Failed reading file: " + file_path.string()));
        }
    }
    return bytes;
}

Result<std::string> read_text_file(const fs::path& file_path) {
    auto bytes = read_binary_file(file_path);
    if (!bytes) {
        return std::unexpected(bytes.error());
    }
    return std::string(reinterpret_cast<const char*>(bytes->data()), bytes->size());
}

Result<std::pair<std::string, uint64_t>> compute_file_sha256_and_fnv1a64(
    const fs::path& path,
    bool want_sha256,
    bool want_fnv1a64) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        return std::unexpected(make_error(
            ErrorCode::NotFound, "Failed to open file for hashing: " + path.string()));
    }
    Sha256Context sha;
    uint64_t fnv = kFnv1a64OffsetBasis;
    std::vector<uint8_t> chunk(65536u);
    while (ifs) {
        ifs.read(reinterpret_cast<char*>(chunk.data()), static_cast<std::streamsize>(chunk.size()));
        const std::streamsize got = ifs.gcount();
        if (got > 0) {
            const size_t n = static_cast<size_t>(got);
            if (want_sha256) {
                sha.update(chunk.data(), n);
            }
            if (want_fnv1a64) {
                fnv = hash_bytes(chunk.data(), n, fnv);
            }
        }
    }
    if (!ifs.eof() && ifs.fail()) {
        return std::unexpected(make_error(
            ErrorCode::IoError, "I/O error reading file for hashing: " + path.string()));
    }
    return std::pair<std::string, uint64_t>{want_sha256 ? sha.finalize_hex() : std::string{}, fnv};
}

// ============================================================================
// Verification Recording Helpers
// ============================================================================

struct VerifyContext {
    DeployVerifyReport& report;
    const DeployVerifyOptions& opts;
    fs::path canonical_bundle_root;

    void record_pass() noexcept {
        ++report.checks_total;
        ++report.checks_passed;
    }

    void record_fail(std::string_view category,
                     std::string_view rel_path,
                     std::string message,
                     DeployIssueSeverity severity = DeployIssueSeverity::Error) {
        ++report.checks_total;
        if (severity != DeployIssueSeverity::Error) {
            ++report.checks_passed;
        }
        DeployVerifyIssue issue{};
        issue.severity = severity;
        issue.category = std::string(category);
        issue.path = std::string(rel_path);
        issue.message = std::move(message);
        report.issues.push_back(std::move(issue));
    }

    bool check_forbidden_substrings(std::string_view text,
                                    std::string_view category,
                                    std::string_view rel_path,
                                    std::string_view context_label) {
        for (const std::string& bad : opts.forbidden_path_substrings) {
            if (!bad.empty() && text.find(bad) != std::string_view::npos) {
                record_fail(category, rel_path,
                            std::string(context_label) + " contains forbidden path substring: '" + bad + "'");
                return false;
            }
        }
        return true;
    }

    bool resolve_inside_bundle(std::string_view rel_path,
                               std::string_view category,
                               fs::path& out_abs_path) {
        if (!is_safe_bundle_relative_path(rel_path)) {
            record_fail("path", rel_path,
                        "Path is not a safe relative POSIX bundle path (rejects absolute paths, Windows drives, backslashes, and '..' traversal)");
            return false;
        }
        if (!check_forbidden_substrings(rel_path, "path", rel_path, "Manifest path")) {
            return false;
        }

        const fs::path candidate = opts.bundle_dir / fs::path(std::string(rel_path));
        std::error_code ec;
        if (!fs::exists(candidate, ec) || ec) {
            record_fail(category, rel_path, "Referenced file is missing from deployment bundle");
            return false;
        }
        if (!fs::is_regular_file(candidate, ec) || ec) {
            record_fail(category, rel_path, "Referenced bundle path is not a regular file");
            return false;
        }

        const fs::path canon_file = fs::weakly_canonical(candidate, ec);
        if (!ec && !canonical_bundle_root.empty()) {
            const std::string root_s = canonical_bundle_root.generic_string();
            const std::string file_s = canon_file.generic_string();
            const bool inside = (file_s == root_s) ||
                                (file_s.size() > root_s.size() &&
                                 file_s.compare(0u, root_s.size(), root_s) == 0 &&
                                 file_s[root_s.size()] == '/');
            if (!inside) {
                record_fail("path", rel_path,
                            "Resolved file escapes deployment bundle root (possible symlink traversal)");
                return false;
            }
        }

        out_abs_path = candidate;
        return true;
    }

    bool verify_file_integrity(const fs::path& abs_path,
                               std::string_view rel_path,
                               const JsonValue* size_val,
                               const JsonValue* sha256_val,
                               const JsonValue* fnv_val,
                               bool require_checksum) {
        bool ok = true;
        std::error_code ec;
        const uint64_t actual_size = fs::file_size(abs_path, ec);
        if (ec) {
            record_fail("checksum", rel_path, "Failed to query file size: " + ec.message());
            return false;
        }

        if (size_val != nullptr) {
            if (!size_val->is_number() || size_val->number_val < 0.0) {
                record_fail("manifest", rel_path, "Invalid byte_size field in manifest.json");
                ok = false;
            } else {
                const uint64_t expected_size = static_cast<uint64_t>(size_val->number_val);
                if (actual_size != expected_size) {
                    record_fail("checksum", rel_path,
                                "Byte size mismatch: expected " + std::to_string(expected_size) +
                                ", actual " + std::to_string(actual_size));
                    ok = false;
                } else {
                    record_pass();
                }
            }
        } else if (opts.check_checksums && require_checksum) {
            record_fail("manifest", rel_path, "Missing required byte_size field in manifest.json");
            ok = false;
        }

        if (!opts.check_checksums) {
            return ok;
        }

        bool checked_any_hash = false;
        bool need_sha = false;
        bool need_fnv = false;
        if (sha256_val != nullptr) {
            checked_any_hash = true;
            if (!sha256_val->is_string() || sha256_val->string_val.empty()) {
                record_fail("checksum", rel_path, "Invalid or empty sha256 field in manifest.json");
                ok = false;
            } else if (!is_valid_hex_string(sha256_val->string_val, 64u)) {
                record_fail("checksum", rel_path, "Malformed sha256 hex digest in manifest.json");
                ok = false;
            } else {
                need_sha = true;
            }
        }

        if (fnv_val != nullptr) {
            checked_any_hash = true;
            if (!fnv_val->is_string() || fnv_val->string_val.empty()) {
                record_fail("checksum", rel_path, "Invalid or empty fnv1a64 field in manifest.json");
                ok = false;
            } else if (!is_valid_hex_string(fnv_val->string_val, 16u)) {
                record_fail("checksum", rel_path, "Malformed fnv1a64 hex digest in manifest.json");
                ok = false;
            } else {
                need_fnv = true;
            }
        }

        if (need_sha || need_fnv) {
            auto hashes = compute_file_sha256_and_fnv1a64(abs_path, need_sha, need_fnv);
            if (!hashes) {
                record_fail("checksum", rel_path, "Failed computing file checksums: " + hashes.error().message);
                ok = false;
            } else {
                if (need_sha) {
                    if (to_lower_ascii(hashes->first) != to_lower_ascii(sha256_val->string_val)) {
                        record_fail("checksum", rel_path,
                                    "SHA-256 mismatch: expected " + to_lower_ascii(sha256_val->string_val) +
                                    ", actual " + hashes->first);
                        ok = false;
                    } else {
                        record_pass();
                    }
                }
                if (need_fnv) {
                    const std::string actual_hex = std::format("{:016x}", hashes->second);
                    if (actual_hex != to_lower_ascii(fnv_val->string_val)) {
                        record_fail("checksum", rel_path,
                                    "FNV-1a64 mismatch: expected " + to_lower_ascii(fnv_val->string_val) +
                                    ", actual " + actual_hex);
                        ok = false;
                    } else {
                        record_pass();
                    }
                }
            }
        }

        if (require_checksum && !checked_any_hash) {
            record_fail("checksum", rel_path,
                        "Manifest entry is missing required sha256/fnv1a64 checksum");
            ok = false;
        }

        return ok;
    }
};

bool verify_spirv_header(const fs::path& abs_path, std::string& out_error) {
    auto bytes_res = read_binary_file(abs_path);
    if (!bytes_res) {
        out_error = bytes_res.error().message;
        return false;
    }
    const std::vector<uint8_t>& bytes = *bytes_res;
    if (bytes.size() < 20u || (bytes.size() % 4u) != 0u) {
        out_error = "Invalid SPIR-V byte size (" + std::to_string(bytes.size()) + " bytes)";
        return false;
    }
    uint32_t magic = 0u;
    std::memcpy(&magic, bytes.data(), sizeof(magic));
    if (magic != kSpirvMagicWord) {
        out_error = std::format("Invalid SPIR-V magic word 0x{:08x} (expected 0x{:08x})", magic, kSpirvMagicWord);
        return false;
    }
    return true;
}

bool is_scene_uri_portable(std::string_view uri) noexcept {
    if (uri.empty()) {
        return true;
    }
    if (uri.starts_with("proc://") || uri.starts_with("tex://") ||
        uri.starts_with("vt://") || uri.starts_with("audio://") ||
        uri.starts_with("asset://") || uri.starts_with("data:")) {
        return true;
    }
    if (uri.starts_with("file://")) {
        return false;
    }
    return is_safe_bundle_relative_path(uri);
}

void audit_scene_uri_portability(VerifyContext& ctx,
                                 std::string_view main_scene_rel,
                                 const SceneDocument& doc) {
    std::unordered_set<std::string> reported_bad;
    auto check_uri = [&](std::string_view field_name, std::string_view uri) {
        if (!is_scene_uri_portable(uri)) {
            const std::string key = std::string(field_name) + "|" + std::string(uri);
            if (reported_bad.insert(key).second) {
                ctx.record_fail("path", main_scene_rel,
                                "Scene URI in '" + std::string(field_name) + "' is non-portable/escaped: '" +
                                std::string(uri) + "'");
            }
        }
    };

    check_uri("settings.sky_hdr", doc.settings.sky_hdr);
    check_uri("settings.intro_sequence", doc.settings.intro_sequence);

    for (const SceneEntity& e : doc.entities) {
        check_uri(e.name + ".mesh", e.mesh);
        check_uri(e.name + ".material_graph", e.material_graph_uri);
        if (e.material) {
            check_uri(e.name + ".material.albedo_tex", e.material->albedo_tex);
            check_uri(e.name + ".material.normal_tex", e.material->normal_tex);
            check_uri(e.name + ".material.orm_tex", e.material->orm_tex);
            check_uri(e.name + ".material.emissive_tex", e.material->emissive_tex);
            check_uri(e.name + ".material.virtual_tex", e.material->virtual_tex);
        }
        if (e.skeleton) {
            check_uri(e.name + ".skeleton.uri", e.skeleton->uri);
            check_uri(e.name + ".skeleton.anim_graph", e.skeleton->anim_graph_uri);
        }
        if (e.audio) {
            check_uri(e.name + ".audio.uri", e.audio->uri);
        }
        if (e.script) {
            check_uri(e.name + ".script.uri", e.script->uri);
        }
        if (e.particle_emitter) {
            check_uri(e.name + ".particle_emitter.texture_uri", e.particle_emitter->texture_uri);
            check_uri(e.name + ".particle_emitter.vfx_uri", e.particle_emitter->vfx_uri);
        }
        if (e.ai_agent) {
            check_uri(e.name + ".ai_agent.behavior_tree", e.ai_agent->behavior_tree_uri);
        }
        if (e.terrain) {
            check_uri(e.name + ".terrain.heightmap", e.terrain->heightmap_uri);
            for (const std::string& luri : e.terrain->layer_albedo_uri) {
                check_uri(e.name + ".terrain.layer_albedo", luri);
            }
        }
        if (e.foliage) {
            check_uri(e.name + ".foliage.foliage_uri", e.foliage->foliage_uri);
            for (const SceneFoliageLayer& fl : e.foliage->layers) {
                check_uri(e.name + ".foliage.mesh", fl.mesh);
                check_uri(e.name + ".foliage.albedo_tex", fl.albedo_tex);
            }
        }
    }
    for (const ScenePrefabInstance& pi : doc.prefab_instances) {
        check_uri("prefab_instance.prefab_uri", pi.prefab_uri);
        for (const PrefabOverride& ov : pi.overrides) {
            if (ov.remove_component) continue;
            if (ov.value.is_string() &&
                (ov.field_path == "mesh" ||
                 ov.field_path == "material_graph" ||
                 ov.field_path == "material.albedo_tex" ||
                 ov.field_path == "material.normal_tex" ||
                 ov.field_path == "material.orm_tex" ||
                 ov.field_path == "material.emissive_tex" ||
                 ov.field_path == "material.virtual_tex" ||
                 ov.field_path == "audio.uri" ||
                 ov.field_path == "script.uri" ||
                 ov.field_path == "skeleton.uri" ||
                 ov.field_path == "skeleton.anim_graph" ||
                 ov.field_path == "ai_agent.behavior_tree" ||
                 ov.field_path == "particle_emitter.texture_uri" ||
                 ov.field_path == "particle_emitter.vfx_uri" ||
                 ov.field_path == "terrain.heightmap_uri" ||
                 ov.field_path == "terrain.heightmap" ||
                 ov.field_path == "foliage.foliage_uri" ||
                 ov.field_path == "foliage.uri" ||
                 (ov.field_path.starts_with("foliage.layer.") &&
                  (ov.field_path.ends_with(".mesh") || ov.field_path.ends_with(".albedo_tex"))))) {
                check_uri("prefab_override." + ov.field_path, ov.value.string_val);
            } else if (ov.value.is_object()) {
                for (std::string_view k : {"uri", "anim_graph", "behavior_tree",
                                           "albedo_tex", "normal_tex", "orm_tex",
                                           "emissive_tex", "virtual_tex", "texture_uri", "vfx_uri",
                                           "heightmap_uri", "foliage_uri"}) {
                    if (const auto* u = ov.value.find(k); u && u->is_string()) {
                        check_uri("prefab_override." + ov.field_path + "." + std::string(k), u->string_val);
                    }
                }
            }
        }
    }

    // Cross-check against canonical extract_scene_dependencies() so no future scene URI field can be missed
    for (const std::string& dep_uri : extract_scene_dependencies(doc)) {
        if (!is_scene_uri_portable(dep_uri)) {
            bool already_reported = false;
            for (const std::string& k : reported_bad) {
                if (k.ends_with("|" + dep_uri)) {
                    already_reported = true;
                    break;
                }
            }
            if (!already_reported) {
                ctx.record_fail("path", main_scene_rel,
                                "Extracted scene dependency URI is non-portable/escaped: '" + dep_uri + "'");
            }
        }
    }
}

// ============================================================================
// Stage 2: Cross-Platform Launcher Audit Helpers
// ============================================================================

bool is_allowed_posix_system_path(std::string_view token) noexcept {
    static constexpr std::string_view kAllowed[] = {
        "/bin/sh",
        "/bin/bash",
        "/usr/bin/env",
        "/dev/null",
        "/bin",
        "/usr/bin"
    };
    for (std::string_view a : kAllowed) {
        if (token == a) {
            return true;
        }
    }
    return false;
}

// Scans script text for disallowed absolute POSIX paths (e.g. /home/..., /tmp/..., /opt/...)
// or hardcoded Windows drive paths (e.g. C:\..., D:/...).
std::string find_hardcoded_absolute_path_in_script(std::string_view content, bool is_windows_batch) {
    // 1. Check Windows drive-letter paths (e.g. C:\ or C:/)
    for (size_t i = 0u; i + 2u < content.size(); ++i) {
        const unsigned char c0 = static_cast<unsigned char>(content[i]);
        const char c1 = content[i + 1u];
        const char c2 = content[i + 2u];
        if (std::isalpha(c0) && c1 == ':' && (c2 == '\\' || c2 == '/')) {
            // Ensure preceding char isn't alphanumeric or '%' (avoid matching env/token substrings)
            if (i == 0u || (!std::isalnum(static_cast<unsigned char>(content[i - 1u])) && content[i - 1u] != '%')) {
                size_t end = i + 3u;
                while (end < content.size() && !std::isspace(static_cast<unsigned char>(content[end])) &&
                       content[end] != '"' && content[end] != '\'' && content[end] != ';') {
                    ++end;
                }
                return std::string(content.substr(i, end - i));
            }
        }
    }

    // 2. Check UNC paths in Windows batch (\\server\share)
    if (is_windows_batch) {
        for (size_t i = 0u; i + 3u < content.size(); ++i) {
            if (content[i] == '\\' && content[i + 1u] == '\\' &&
                std::isalnum(static_cast<unsigned char>(content[i + 2u]))) {
                size_t end = i + 2u;
                while (end < content.size() && !std::isspace(static_cast<unsigned char>(content[end])) &&
                       content[end] != '"') {
                    ++end;
                }
                return std::string(content.substr(i, end - i));
            }
        }
    }

    // 3. Scan token-by-token for absolute POSIX paths `/foo/...` outside the tiny allowlist
    for (size_t i = 0u; i < content.size(); ++i) {
        if (content[i] != '/') {
            continue;
        }
        // Must be at start of a token (beginning of file/line, whitespace, quote, '=', ':', '!', '>')
        const bool token_start = (i == 0u) ||
            std::isspace(static_cast<unsigned char>(content[i - 1u])) ||
            content[i - 1u] == '"' || content[i - 1u] == '\'' ||
            content[i - 1u] == '=' || content[i - 1u] == ':' ||
            content[i - 1u] == '!' || content[i - 1u] == '>';
        if (!token_start) {
            continue;
        }
        // Ignore Windows batch flags like `/b`, `/c`, `/d`, `/i` (single segment with no second slash)
        size_t end = i + 1u;
        while (end < content.size()) {
            const char ch = content[end];
            if (std::isspace(static_cast<unsigned char>(ch)) ||
                ch == '"' || ch == '\'' || ch == ';' || ch == ')' || ch == '`' || ch == '&' || ch == '|') {
                break;
            }
            ++end;
        }
        const std::string_view token = content.substr(i, end - i);
        // Only treat paths with at least two segments `/a/b` (or known root dirs like `/home` / `/tmp`)
        const size_t second_slash = token.find('/', 1u);
        if (second_slash == std::string_view::npos) {
            continue;
        }
        // Skip URL protocol double-slashes (`//...`); NEVER skip absolute `/...` tokens containing `$` or `%`!
        if (token.starts_with("//")) {
            continue;
        }
        if (is_allowed_posix_system_path(token)) {
            continue;
        }
        return std::string(token);
    }
    return {};
}

bool audit_posix_launcher(VerifyContext& ctx,
                          std::string_view rel_name,
                          bool require_macos_dirname) {
    bool ok = true;
    const fs::path launcher_path = ctx.opts.bundle_dir / std::string(rel_name);
    std::error_code ec;
    if (!fs::is_regular_file(launcher_path, ec) || ec) {
        ctx.record_fail("launcher", rel_name, "Required POSIX launcher is missing: " + std::string(rel_name));
        return false;
    }

    auto text_res = read_text_file(launcher_path);
    if (!text_res || text_res->empty()) {
        ctx.record_fail("launcher", rel_name, "Launcher file is empty or unreadable");
        return false;
    }
    const std::string& content = *text_res;

    // 1. Strictly LF line endings (zero '\r' bytes)
    if (content.find('\r') != std::string::npos) {
        ctx.record_fail("launcher", rel_name, "POSIX launcher contains CRLF ('\\r') line endings; strictly LF required");
        ok = false;
    } else {
        ctx.record_pass();
    }

    // 2. Valid POSIX shebang
    const bool valid_shebang = content.starts_with("#!/usr/bin/env sh\n") ||
                               content.starts_with("#!/bin/sh\n") ||
                               content.starts_with("#!/usr/bin/env bash\n") ||
                               content.starts_with("#!/bin/bash\n");
    if (!valid_shebang) {
        ctx.record_fail("launcher", rel_name,
                        "POSIX launcher must start with a valid shell shebang (#!/usr/bin/env sh or #!/bin/sh)");
        ok = false;
    } else {
        ctx.record_pass();
    }

    // 3. Executable permission bit on POSIX hosts
#if !defined(_WIN32)
    const fs::perms p = fs::status(launcher_path, ec).permissions();
    if (ec || (p & fs::perms::owner_exec) == fs::perms::none) {
        ctx.record_fail("launcher", rel_name, "POSIX launcher is missing executable permission bit (chmod +x)");
        ok = false;
    } else {
        ctx.record_pass();
    }
#endif

    // 4. Relative script directory & relative invocation
    const bool has_dirname = (content.find("dirname") != std::string::npos) &&
                             (content.find("\"$0\"") != std::string::npos);
    const bool has_rel_exec = (content.find("$SCRIPT_DIR/") != std::string::npos) ||
                              (content.find("${SCRIPT_DIR}/") != std::string::npos) ||
                              (content.find("\"$RUNNER\"") != std::string::npos);
    if (!has_dirname || !has_rel_exec) {
        ctx.record_fail("launcher", rel_name,
                        require_macos_dirname
                            ? "macOS launcher must resolve bundle root via relative \"$(dirname ... \"$0\")\" and invoke bundled binary relatively"
                            : "POSIX launcher must resolve SCRIPT_DIR via dirname \"$0\" and invoke bundled binary with relative paths");
        ok = false;
    } else {
        ctx.record_pass();
    }

    // 5. No hardcoded absolute build/source paths
    const std::string bad_path = find_hardcoded_absolute_path_in_script(content, false);
    if (!bad_path.empty()) {
        ctx.record_fail("launcher", rel_name,
                        "POSIX launcher contains hardcoded absolute path: '" + bad_path + "'");
        ok = false;
    } else {
        ctx.record_pass();
    }

    if (!ctx.check_forbidden_substrings(content, "launcher", rel_name, "POSIX launcher")) {
        ok = false;
    }

    if (ok) {
        ++ctx.report.launchers_verified;
    }
    return ok;
}

bool audit_windows_launcher(VerifyContext& ctx, std::string_view rel_name) {
    bool ok = true;
    const fs::path launcher_path = ctx.opts.bundle_dir / std::string(rel_name);
    std::error_code ec;
    if (!fs::is_regular_file(launcher_path, ec) || ec) {
        ctx.record_fail("launcher", rel_name, "Required Windows launcher is missing: " + std::string(rel_name));
        return false;
    }

    auto text_res = read_text_file(launcher_path);
    if (!text_res || text_res->empty()) {
        ctx.record_fail("launcher", rel_name, "Windows launcher file is empty or unreadable");
        return false;
    }
    const std::string& content = *text_res;
    const std::string lower = to_lower_ascii(content);

    // 1. Valid batch header (`@echo off`) and no POSIX shebang
    if (content.starts_with("#!") || lower.find("@echo off") == std::string::npos) {
        ctx.record_fail("launcher", rel_name, "Windows launcher must be a valid .bat script containing '@echo off'");
        ok = false;
    } else {
        ctx.record_pass();
    }

    // 2. Relative `%~dp0` directory lookup and relative invocation
    const bool has_dp0 = (lower.find("%~dp0") != std::string::npos);
    const bool has_rel_runner = (lower.find("%script_dir%") != std::string::npos) ||
                                (lower.find("%~dp0") != std::string::npos &&
                                 (lower.find(".exe") != std::string::npos || lower.find("%runner%") != std::string::npos));
    if (!has_dp0 || !has_rel_runner) {
        ctx.record_fail("launcher", rel_name, "Windows launcher must use '%~dp0' relative path resolution to invoke the bundled executable");
        ok = false;
    } else {
        ctx.record_pass();
    }

    // 3. No hardcoded Windows drive paths, UNC paths, or POSIX build/source paths
    const std::string bad_path = find_hardcoded_absolute_path_in_script(content, true);
    if (!bad_path.empty()) {
        ctx.record_fail("launcher", rel_name,
                        "Windows launcher contains hardcoded path: '" + bad_path + "'");
        ok = false;
    } else {
        ctx.record_pass();
    }

    if (!ctx.check_forbidden_substrings(content, "launcher", rel_name, "Windows launcher")) {
        ok = false;
    }

    if (ok) {
        ++ctx.report.launchers_verified;
    }
    return ok;
}

bool audit_macos_launcher(VerifyContext& ctx) {
    // Support either a macOS .app bundle layout OR `run.command`
    std::error_code ec;
    fs::path app_bundle_dir;
    for (const auto& entry : fs::directory_iterator(ctx.opts.bundle_dir, ec)) {
        if (!ec && entry.is_directory(ec) && entry.path().extension() == ".app") {
            app_bundle_dir = entry.path();
            break;
        }
    }

    if (!app_bundle_dir.empty()) {
        const std::string app_rel = app_bundle_dir.filename().string();
        const fs::path plist = app_bundle_dir / "Contents" / "Info.plist";
        const fs::path macos_dir = app_bundle_dir / "Contents" / "MacOS";
        bool ok = true;
        if (!fs::is_regular_file(plist, ec) || ec) {
            ctx.record_fail("launcher", app_rel + "/Contents/Info.plist",
                            "macOS .app bundle missing Contents/Info.plist");
            ok = false;
        } else {
            ctx.record_pass();
        }
        bool has_exec = false;
        if (fs::is_directory(macos_dir, ec) && !ec) {
            for (const auto& e : fs::directory_iterator(macos_dir, ec)) {
                if (!ec && e.is_regular_file(ec)) {
                    has_exec = true;
                    break;
                }
            }
        }
        if (!has_exec) {
            ctx.record_fail("launcher", app_rel + "/Contents/MacOS",
                            "macOS .app bundle missing executable under Contents/MacOS");
            ok = false;
        } else {
            ctx.record_pass();
        }
        if (ok) {
            ++ctx.report.launchers_verified;
        }
        return ok;
    }

    return audit_posix_launcher(ctx, "run.command", true);
}

// ============================================================================
// Stage 3: Native ELF64 Dynamic Section Parser + PE Check + ldd/otool + Plugin ABI
// ============================================================================

struct ElfDynamicInfo {
    bool is_elf = false;
    bool is_64bit_le = false;
    bool parse_ok = false;
    std::string parse_error;
    std::vector<std::string> needed;
    std::vector<std::string> rpaths;
    std::vector<std::string> runpaths;
};

uint16_t read_u16_le(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8u));
}

uint32_t read_u32_le(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) |
           (static_cast<uint32_t>(p[3]) << 24u);
}

uint64_t read_u64_le(const uint8_t* p) noexcept {
    return static_cast<uint64_t>(read_u32_le(p)) |
           (static_cast<uint64_t>(read_u32_le(p + 4u)) << 32u);
}

ElfDynamicInfo inspect_elf_dynamic_section(const std::vector<uint8_t>& bytes) {
    ElfDynamicInfo info{};
    if (bytes.size() < 4u || bytes[0] != 0x7Fu || bytes[1] != 'E' || bytes[2] != 'L' || bytes[3] != 'F') {
        return info;
    }
    info.is_elf = true;
    if (bytes.size() < 64u) {
        info.parse_error = "Truncated ELF header";
        return info;
    }
    const uint8_t elf_class = bytes[4];
    const uint8_t elf_data = bytes[5];
    if (elf_class != 2u || elf_data != 1u) {
        // Non-64bit-LE ELF (e.g. 32-bit or big-endian); leave parse_ok=true so ldd/readelf can still inspect
        info.is_64bit_le = false;
        info.parse_ok = true;
        return info;
    }
    info.is_64bit_le = true;

    const uint64_t shoff = read_u64_le(bytes.data() + 40u);
    const uint16_t shentsize = read_u16_le(bytes.data() + 58u);
    const uint16_t shnum = read_u16_le(bytes.data() + 60u);

    if (shoff == 0ULL || shnum == 0u || shentsize < 64u) {
        // Stripped section headers or static binary without section headers
        info.parse_ok = true;
        return info;
    }

    uint64_t sh_table_bytes = 0ULL;
    uint64_t sh_table_end = 0ULL;
    if (!core::checked_mul<uint64_t>(static_cast<uint64_t>(shentsize), static_cast<uint64_t>(shnum), sh_table_bytes) ||
        !core::checked_add<uint64_t>(shoff, sh_table_bytes, sh_table_end) ||
        sh_table_end > static_cast<uint64_t>(bytes.size())) {
        info.parse_error = "ELF section header table out of bounds";
        return info;
    }

    constexpr uint32_t kShtDynamic = 6u;
    constexpr uint64_t kDtNull = 0ULL;
    constexpr uint64_t kDtNeeded = 1ULL;
    constexpr uint64_t kDtRpath = 15ULL;
    constexpr uint64_t kDtRunpath = 29ULL;

    for (uint16_t i = 0u; i < shnum; ++i) {
        const size_t sh_pos = static_cast<size_t>(shoff + static_cast<uint64_t>(i) * static_cast<uint64_t>(shentsize));
        const uint32_t sh_type = read_u32_le(bytes.data() + sh_pos + 4u);
        if (sh_type != kShtDynamic) {
            continue;
        }
        const uint64_t dyn_off = read_u64_le(bytes.data() + sh_pos + 24u);
        const uint64_t dyn_size = read_u64_le(bytes.data() + sh_pos + 32u);
        const uint32_t sh_link = read_u32_le(bytes.data() + sh_pos + 40u);

        uint64_t dyn_end = 0ULL;
        if (!core::checked_add<uint64_t>(dyn_off, dyn_size, dyn_end) ||
            dyn_end > static_cast<uint64_t>(bytes.size()) ||
            sh_link >= shnum) {
            info.parse_error = "ELF SHT_DYNAMIC section out of bounds";
            return info;
        }

        const size_t str_sh_pos = static_cast<size_t>(shoff + static_cast<uint64_t>(sh_link) * static_cast<uint64_t>(shentsize));
        const uint64_t str_off = read_u64_le(bytes.data() + str_sh_pos + 24u);
        const uint64_t str_size = read_u64_le(bytes.data() + str_sh_pos + 32u);
        uint64_t str_end = 0ULL;
        if (!core::checked_add<uint64_t>(str_off, str_size, str_end) ||
            str_end > static_cast<uint64_t>(bytes.size())) {
            info.parse_error = "ELF linked dynstr section out of bounds";
            return info;
        }

        auto read_dynstr = [&](uint64_t str_idx, std::string& out_str) -> bool {
            if (str_idx >= str_size) {
                return false;
            }
            const size_t start = static_cast<size_t>(str_off + str_idx);
            const size_t limit = static_cast<size_t>(str_end);
            size_t cur = start;
            while (cur < limit && bytes[cur] != 0u) {
                ++cur;
            }
            out_str.assign(reinterpret_cast<const char*>(bytes.data() + start), cur - start);
            return true;
        };

        for (uint64_t pos = dyn_off; pos + 16ULL <= dyn_end; pos += 16ULL) {
            const uint64_t d_tag = read_u64_le(bytes.data() + static_cast<size_t>(pos));
            const uint64_t d_val = read_u64_le(bytes.data() + static_cast<size_t>(pos) + 8u);
            if (d_tag == kDtNull) {
                break;
            }
            std::string val_str;
            if (d_tag == kDtNeeded && read_dynstr(d_val, val_str)) {
                info.needed.push_back(std::move(val_str));
            } else if (d_tag == kDtRpath && read_dynstr(d_val, val_str)) {
                info.rpaths.push_back(std::move(val_str));
            } else if (d_tag == kDtRunpath && read_dynstr(d_val, val_str)) {
                info.runpaths.push_back(std::move(val_str));
            }
        }
    }

    info.parse_ok = true;
    return info;
}

struct PeImportInfo {
    bool is_pe = false;
    bool is_pe64 = false;
    bool parse_ok = false;
    std::string parse_error;
    std::vector<std::string> imported_dlls;
};

PeImportInfo inspect_pe_imports(const std::vector<uint8_t>& bytes) {
    PeImportInfo info{};
    if (bytes.size() < 64u || bytes[0] != 'M' || bytes[1] != 'Z') {
        return info;
    }
    const uint32_t pe_off = read_u32_le(bytes.data() + 60u);
    uint64_t coff_off = 0ULL;
    uint64_t opt_off = 0ULL;
    if (!core::checked_add<uint64_t>(static_cast<uint64_t>(pe_off), 4ULL, coff_off) ||
        !core::checked_add<uint64_t>(coff_off, 20ULL, opt_off) ||
        opt_off > static_cast<uint64_t>(bytes.size())) {
        return info;
    }
    if (bytes[pe_off] != 'P' || bytes[pe_off + 1u] != 'E' ||
        bytes[pe_off + 2u] != 0u || bytes[pe_off + 3u] != 0u) {
        return info;
    }
    info.is_pe = true;

    const uint16_t num_sections = read_u16_le(bytes.data() + static_cast<size_t>(coff_off) + 2u);
    const uint16_t opt_size = read_u16_le(bytes.data() + static_cast<size_t>(coff_off) + 16u);
    uint64_t sec_off = 0ULL;
    if (opt_size < 2u ||
        !core::checked_add<uint64_t>(opt_off, static_cast<uint64_t>(opt_size), sec_off) ||
        sec_off > static_cast<uint64_t>(bytes.size())) {
        info.parse_error = "PE optional header out of bounds";
        return info;
    }

    const uint16_t opt_magic = read_u16_le(bytes.data() + static_cast<size_t>(opt_off));
    uint32_t num_rva_rel = 0u;
    uint32_t dd_rel = 0u;
    if (opt_magic == 0x010Bu) {
        info.is_pe64 = false;
        num_rva_rel = 92u;
        dd_rel = 96u;
    } else if (opt_magic == 0x020Bu) {
        info.is_pe64 = true;
        num_rva_rel = 108u;
        dd_rel = 112u;
    } else {
        info.parse_error = "Unsupported PE optional header magic";
        return info;
    }

    if (static_cast<uint32_t>(opt_size) < dd_rel) {
        info.parse_error = "Truncated PE optional header";
        return info;
    }

    uint64_t sec_table_bytes = 0ULL;
    uint64_t sec_table_end = 0ULL;
    if (!core::checked_mul<uint64_t>(static_cast<uint64_t>(num_sections), 40ULL, sec_table_bytes) ||
        !core::checked_add<uint64_t>(sec_off, sec_table_bytes, sec_table_end) ||
        sec_table_end > static_cast<uint64_t>(bytes.size())) {
        info.parse_error = "PE section header table out of bounds";
        return info;
    }

    const uint32_t num_rva_and_sizes = read_u32_le(bytes.data() + static_cast<size_t>(opt_off) + num_rva_rel);
    if (num_rva_and_sizes <= 1u) {
        // No import directory declared (valid for static/resource-only PE)
        info.parse_ok = true;
        return info;
    }
    if (static_cast<uint32_t>(opt_size) < dd_rel + 16u) {
        info.parse_error = "PE optional header truncated before import data directory";
        return info;
    }

    const uint32_t import_rva = read_u32_le(bytes.data() + static_cast<size_t>(opt_off) + dd_rel + 8u);
    const uint32_t import_size = read_u32_le(bytes.data() + static_cast<size_t>(opt_off) + dd_rel + 12u);
    if (import_rva == 0u) {
        info.parse_ok = true;
        return info;
    }

    struct PeSection {
        uint32_t virtual_size = 0u;
        uint32_t virtual_address = 0u;
        uint32_t size_of_raw_data = 0u;
        uint32_t pointer_to_raw_data = 0u;
    };
    std::vector<PeSection> sections;
    sections.reserve(num_sections);
    for (uint16_t i = 0u; i < num_sections; ++i) {
        const size_t s = static_cast<size_t>(sec_off + static_cast<uint64_t>(i) * 40ULL);
        PeSection ps{};
        ps.virtual_size = read_u32_le(bytes.data() + s + 8u);
        ps.virtual_address = read_u32_le(bytes.data() + s + 12u);
        ps.size_of_raw_data = read_u32_le(bytes.data() + s + 16u);
        ps.pointer_to_raw_data = read_u32_le(bytes.data() + s + 20u);
        sections.push_back(ps);
    }

    auto rva_to_file_offset = [&](uint32_t rva, uint64_t& out_off) -> bool {
        for (const PeSection& sec : sections) {
            if (rva < sec.virtual_address) {
                continue;
            }
            const uint32_t delta = rva - sec.virtual_address;
            if (delta < sec.size_of_raw_data) {
                uint64_t cand = 0ULL;
                if (core::checked_add<uint64_t>(static_cast<uint64_t>(sec.pointer_to_raw_data),
                                                static_cast<uint64_t>(delta), cand) &&
                    cand < static_cast<uint64_t>(bytes.size())) {
                    out_off = cand;
                    return true;
                }
            }
        }
        return false;
    };

    uint64_t imp_file_off = 0ULL;
    if (!rva_to_file_offset(import_rva, imp_file_off)) {
        info.parse_error = "PE import directory RVA does not map into any raw section";
        return info;
    }

    constexpr size_t kMaxPeImportDescriptors = 4096u;
    constexpr size_t kMaxPeDllNameLen = 512u;
    if (import_size > 0u && import_size < 20u) {
        info.parse_error = "PE import directory size smaller than one descriptor (< 20 bytes)";
        return info;
    }
    uint64_t imp_limit = static_cast<uint64_t>(bytes.size());
    if (import_size > 0u) {
        uint64_t declared_end = 0ULL;
        if (core::checked_add<uint64_t>(imp_file_off, static_cast<uint64_t>(import_size), declared_end) &&
            declared_end < imp_limit) {
            imp_limit = declared_end;
        }
    }

    bool saw_terminator = false;
    for (size_t idx = 0u; idx < kMaxPeImportDescriptors; ++idx) {
        uint64_t desc_pos = 0ULL;
        uint64_t desc_end = 0ULL;
        if (!core::checked_add<uint64_t>(imp_file_off, static_cast<uint64_t>(idx) * 20ULL, desc_pos) ||
            !core::checked_add<uint64_t>(desc_pos, 20ULL, desc_end) ||
            desc_end > imp_limit) {
            info.parse_error = "Truncated PE import descriptor table (missing null terminator)";
            return info;
        }
        const uint8_t* dp = bytes.data() + static_cast<size_t>(desc_pos);
        const uint32_t orig_first_thunk = read_u32_le(dp + 0u);
        const uint32_t timestamp = read_u32_le(dp + 4u);
        const uint32_t forwarder = read_u32_le(dp + 8u);
        const uint32_t name_rva = read_u32_le(dp + 12u);
        const uint32_t first_thunk = read_u32_le(dp + 16u);
        if (orig_first_thunk == 0u && timestamp == 0u && forwarder == 0u &&
            name_rva == 0u && first_thunk == 0u) {
            saw_terminator = true;
            break;
        }
        if (name_rva == 0u) {
            info.parse_error = "PE import descriptor has zero Name RVA";
            return info;
        }
        uint64_t name_off = 0ULL;
        if (!rva_to_file_offset(name_rva, name_off)) {
            info.parse_error = "PE import descriptor Name RVA out of bounds";
            return info;
        }
        size_t cur = static_cast<size_t>(name_off);
        const size_t max_end = std::min(bytes.size(), cur + kMaxPeDllNameLen);
        while (cur < max_end && bytes[cur] != 0u) {
            ++cur;
        }
        if (cur >= bytes.size() || bytes[cur] != 0u) {
            info.parse_error = "Unterminated DLL name in PE import table";
            return info;
        }
        info.imported_dlls.emplace_back(
            reinterpret_cast<const char*>(bytes.data() + static_cast<size_t>(name_off)),
            cur - static_cast<size_t>(name_off));
    }
    if (!saw_terminator) {
        info.parse_error = "PE import descriptor table exceeded limit without null terminator";
        return info;
    }

    info.parse_ok = true;
    return info;
}

bool is_standard_windows_system_dll(std::string_view dll_name) {
    const std::string lower = to_lower_ascii(dll_name);
    if (lower.starts_with("api-ms-win-") || lower.starts_with("ext-ms-win-") ||
        lower.starts_with("clang_rt.asan")) {
        return true;
    }
    static const std::unordered_set<std::string_view> kSystemDlls = {
        "kernel32.dll", "kernelbase.dll", "ntdll.dll", "user32.dll", "gdi32.dll",
        "advapi32.dll", "shell32.dll", "ole32.dll", "oleaut32.dll", "comdlg32.dll",
        "comctl32.dll", "shlwapi.dll", "ws2_32.dll", "wsock32.dll", "winmm.dll",
        "psapi.dll", "dbghelp.dll", "bcrypt.dll", "crypt32.dll", "secur32.dll",
        "rpcrt4.dll", "version.dll", "imm32.dll", "setupapi.dll", "cfgmgr32.dll",
        "winhttp.dll", "wininet.dll", "iphlpapi.dll", "userenv.dll", "powrprof.dll",
        "dwmapi.dll", "uxtheme.dll", "dxgi.dll", "d3d11.dll", "d3d12.dll",
        "d3dcompiler_47.dll", "opengl32.dll", "vulkan-1.dll", "xinput1_4.dll",
        "xinput1_3.dll", "xinput9_1_0.dll", "xaudio2_9.dll", "avrt.dll",
        "mmdevapi.dll", "mfplat.dll", "hid.dll", "dinput8.dll",
        "msvcrt.dll", "ucrtbase.dll", "ucrtbased.dll",
        "vcruntime140.dll", "vcruntime140_1.dll", "vcruntime140d.dll", "vcruntime140_1d.dll",
        "msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll",
        "msvcp140d.dll", "msvcp140_1d.dll", "msvcp140_2d.dll",
        "msvcp140_atomic_wait.dll", "msvcp140d_atomic_wait.dll",
        "msvcp140_codecvt_ids.dll", "msvcp140d_codecvt_ids.dll",
        "concrt140.dll", "concrt140d.dll", "vcomp140.dll", "vcomp140d.dll"
    };
    return kSystemDlls.contains(lower);
}

bool bundle_contains_dll_icase(const fs::path& binary_dir,
                               const fs::path& bundle_root,
                               std::string_view dll_name) {
    const std::string target_lower = to_lower_ascii(dll_name);
    const std::array<fs::path, 4> search_dirs = {
        binary_dir,
        bundle_root / "bin",
        bundle_root,
        bundle_root / "plugins"
    };
    for (const fs::path& dir : search_dirs) {
        std::error_code ec;
        if (dir.empty() || !fs::is_directory(dir, ec) || ec) {
            continue;
        }
        for (const auto& entry : fs::directory_iterator(dir, ec)) {
            if (ec) {
                break;
            }
            std::error_code fec;
            if (!entry.is_regular_file(fec) || fec) {
                continue;
            }
            if (to_lower_ascii(entry.path().filename().string()) == target_lower) {
                return true;
            }
        }
    }
    return false;
}

struct MachoDynamicInfo {
    bool is_macho = false;
    bool is_64bit_le = false;
    bool is_dylib = false;
    bool parse_ok = false;
    std::string parse_error;
    std::string install_id;
    std::vector<std::string> dylibs;
    std::vector<std::string> rpaths;
};

MachoDynamicInfo inspect_macho_load_commands(const std::vector<uint8_t>& bytes) {
    MachoDynamicInfo info{};
    if (bytes.size() < 4u) {
        return info;
    }
    const uint32_t magic = read_u32_le(bytes.data());
    const bool known_magic = (magic == 0xFEEDFACEu || magic == 0xCEFAEDFEu ||
                              magic == 0xFEEDFACFu || magic == 0xCFFAEDFEu ||
                              magic == 0xCAFEBABEu || magic == 0xBEBAFECAu);
    if (!known_magic) {
        return info;
    }
    info.is_macho = true;
    if (magic != 0xFEEDFACFu) {
        // Fat/universal or 32-bit/BE Mach-O: accept header; macOS otool cross-checks on Apple hosts.
        info.parse_ok = true;
        return info;
    }
    info.is_64bit_le = true;
    if (bytes.size() < 32u) {
        info.parse_error = "Truncated Mach-O 64-bit header";
        return info;
    }

    const uint32_t filetype = read_u32_le(bytes.data() + 12u);
    info.is_dylib = (filetype == 6u); // MH_DYLIB
    const uint32_t ncmds = read_u32_le(bytes.data() + 16u);
    const uint32_t sizeofcmds = read_u32_le(bytes.data() + 20u);
    uint64_t cmds_end = 0ULL;
    if (!core::checked_add<uint64_t>(32ULL, static_cast<uint64_t>(sizeofcmds), cmds_end) ||
        cmds_end > static_cast<uint64_t>(bytes.size())) {
        info.parse_error = "Mach-O load commands exceed file size";
        return info;
    }

    constexpr uint32_t kLcLoadDylib = 0x0Cu;
    constexpr uint32_t kLcIdDylib = 0x0Du;
    constexpr uint32_t kLcLoadWeakDylib = 0x80000018u;
    constexpr uint32_t kLcReexportDylib = 0x8000001Fu;
    constexpr uint32_t kLcLazyLoadDylib = 0x20u;
    constexpr uint32_t kLcLoadUpwardDylib = 0x80000023u;
    constexpr uint32_t kLcRpath = 0x8000001Cu;

    uint64_t pos = 32ULL;
    for (uint32_t i = 0u; i < ncmds; ++i) {
        if (pos + 8ULL > cmds_end) {
            info.parse_error = "Truncated Mach-O load command header";
            return info;
        }
        const uint32_t cmd = read_u32_le(bytes.data() + static_cast<size_t>(pos));
        const uint32_t cmdsize = read_u32_le(bytes.data() + static_cast<size_t>(pos) + 4u);
        uint64_t next_pos = 0ULL;
        if (cmdsize < 8u || !core::checked_add<uint64_t>(pos, static_cast<uint64_t>(cmdsize), next_pos) ||
            next_pos > cmds_end) {
            info.parse_error = "Mach-O load command size out of bounds";
            return info;
        }

        auto read_lc_str = [&](uint32_t str_off, uint32_t min_off, std::string& out_s) -> bool {
            if (str_off < min_off || str_off >= cmdsize) {
                return false;
            }
            const size_t start = static_cast<size_t>(pos + static_cast<uint64_t>(str_off));
            const size_t limit = static_cast<size_t>(next_pos);
            size_t cur = start;
            while (cur < limit && bytes[cur] != 0u) {
                ++cur;
            }
            if (cur >= limit || bytes[cur] != 0u) {
                return false;
            }
            out_s.assign(reinterpret_cast<const char*>(bytes.data() + start), cur - start);
            return !out_s.empty();
        };

        if (cmd == kLcIdDylib) {
            if (cmdsize < 24u) {
                info.parse_error = "Truncated Mach-O LC_ID_DYLIB command";
                return info;
            }
            const uint32_t name_off = read_u32_le(bytes.data() + static_cast<size_t>(pos) + 8u);
            std::string id_name;
            if (!read_lc_str(name_off, 24u, id_name)) {
                info.parse_error = "Invalid or unterminated string in Mach-O LC_ID_DYLIB command";
                return info;
            }
            info.install_id = std::move(id_name);
        } else if (cmd == kLcLoadDylib || cmd == kLcLoadWeakDylib ||
                   cmd == kLcReexportDylib || cmd == kLcLazyLoadDylib ||
                   cmd == kLcLoadUpwardDylib) {
            if (cmdsize < 24u) {
                info.parse_error = "Truncated Mach-O dylib load command";
                return info;
            }
            const uint32_t name_off = read_u32_le(bytes.data() + static_cast<size_t>(pos) + 8u);
            std::string dylib_name;
            if (!read_lc_str(name_off, 24u, dylib_name)) {
                info.parse_error = "Invalid or unterminated string in Mach-O dylib load command";
                return info;
            }
            info.dylibs.push_back(std::move(dylib_name));
        } else if (cmd == kLcRpath) {
            if (cmdsize < 12u) {
                info.parse_error = "Truncated Mach-O LC_RPATH load command";
                return info;
            }
            const uint32_t path_off = read_u32_le(bytes.data() + static_cast<size_t>(pos) + 8u);
            std::string rpath_val;
            if (!read_lc_str(path_off, 12u, rpath_val)) {
                info.parse_error = "Invalid or unterminated string in Mach-O LC_RPATH command";
                return info;
            }
            info.rpaths.push_back(std::move(rpath_val));
        }
        pos = next_pos;
    }

    info.parse_ok = true;
    return info;
}

void audit_macho_dep_and_rpath(VerifyContext& ctx,
                               const fs::path& abs_path,
                               std::string_view rel_path,
                               const std::vector<std::string>& dylibs,
                               const std::vector<std::string>& rpaths,
                               std::string_view source_label) {
    std::error_code bin_ec;
    const fs::path exe_base_dir = fs::is_directory(ctx.opts.bundle_dir / "bin", bin_ec) && !bin_ec
        ? (ctx.opts.bundle_dir / "bin")
        : ctx.opts.bundle_dir;

    for (const std::string& dep : dylibs) {
        if (!ctx.check_forbidden_substrings(dep, "dynamic_deps", rel_path, source_label)) {
            continue;
        }
        const bool is_sys = dep.starts_with("/usr/lib/") ||
                            dep.starts_with("/System/Library/") ||
                            dep.starts_with("/opt/homebrew/") ||
                            dep.starts_with("/usr/local/lib/") ||
                            dep.starts_with("/usr/local/opt/");
        const bool is_loader_path = dep.starts_with("@loader_path/");
        const bool is_exec_path = dep.starts_with("@executable_path/");
        const bool is_rpath_rel = dep.starts_with("@rpath/");
        if (!is_sys && !is_loader_path && !is_exec_path && !is_rpath_rel) {
            ctx.record_fail("dynamic_deps", rel_path,
                            std::string(source_label) +
                            " references non-relocatable Mach-O dependency path: '" + dep + "'");
            continue;
        }
        if (is_loader_path || is_exec_path) {
            const size_t slash = dep.find('/');
            const std::string_view rel_target = (slash != std::string::npos)
                ? std::string_view(dep).substr(slash + 1u)
                : std::string_view{};
            if (!rel_target.empty()) {
                const fs::path base = is_exec_path ? exe_base_dir : abs_path.parent_path();
                const fs::path resolved = (base / fs::path(std::string(rel_target))).lexically_normal();
                std::error_code ec;
                if (!fs::is_regular_file(resolved, ec) || ec) {
                    ctx.record_fail("dynamic_deps", rel_path,
                                    std::string(source_label) + " references missing bundled Mach-O dylib: '" + dep + "'");
                    continue;
                }
            }
        }
        ctx.record_pass();
    }

    for (const std::string& rp : rpaths) {
        if (!ctx.check_forbidden_substrings(rp, "dynamic_deps", rel_path, "Mach-O LC_RPATH")) {
            continue;
        }
        const bool relocatable = rp == "@loader_path" || rp.starts_with("@loader_path/") ||
                                 rp == "@executable_path" || rp.starts_with("@executable_path/");
        if (!relocatable) {
            ctx.record_fail("dynamic_deps", rel_path,
                            "Mach-O LC_RPATH contains non-relocatable build-tree/absolute path: '" + rp + "'");
        } else {
            ctx.record_pass();
        }
    }
}

void audit_rpath_list(VerifyContext& ctx,
                      std::string_view rel_path,
                      std::string_view tag_name,
                      const std::vector<std::string>& raw_entries) {
    for (const std::string& raw : raw_entries) {
        size_t start = 0u;
        for (;;) {
            const size_t colon = raw.find(':', start);
            const std::string_view token = (colon == std::string::npos)
                ? std::string_view(raw).substr(start)
                : std::string_view(raw).substr(start, colon - start);

            if (token.empty()) {
                ctx.record_fail("dynamic_deps", rel_path,
                                std::string(tag_name) + " contains empty/placeholder ':' entry (searches CWD): '" + raw + "'");
            } else {
                const bool origin_rel = token == "$ORIGIN" || token.starts_with("$ORIGIN/") ||
                                        token == "${ORIGIN}" || token.starts_with("${ORIGIN}/");
                if (!origin_rel) {
                    ctx.record_fail("dynamic_deps", rel_path,
                                    std::string(tag_name) + " contains non-$ORIGIN build-tree/absolute path: '" +
                                    std::string(token) + "'");
                } else if (ctx.check_forbidden_substrings(token, "dynamic_deps", rel_path, tag_name)) {
                    ctx.record_pass();
                }
            }

            if (colon == std::string::npos) {
                break;
            }
            start = colon + 1u;
        }
    }
}

void audit_binary_dynamic_deps(VerifyContext& ctx,
                               const fs::path& abs_path,
                               std::string_view rel_path,
                               bool is_executable_binary) {
    auto bytes_res = read_binary_file(abs_path);
    if (!bytes_res) {
        ctx.record_fail("binary", rel_path, "Failed reading binary for dependency audit: " + bytes_res.error().message);
        return;
    }
    const std::vector<uint8_t>& bytes = *bytes_res;
    if (bytes.size() < 4u) {
        ctx.record_fail("binary", rel_path, "Bundled binary/library is truncated or empty");
        return;
    }

    const std::string ext_lower = to_lower_ascii(abs_path.extension().string());
    const ElfDynamicInfo elf = inspect_elf_dynamic_section(bytes);
    const PeImportInfo pe = elf.is_elf ? PeImportInfo{} : inspect_pe_imports(bytes);
    const MachoDynamicInfo macho = (elf.is_elf || pe.is_pe) ? MachoDynamicInfo{} : inspect_macho_load_commands(bytes);

    if (elf.is_elf) {
        if (!elf.parse_ok) {
            ctx.record_fail("dynamic_deps", rel_path, "Corrupt ELF binary: " + elf.parse_error);
            return;
        }
        ctx.record_pass();

        if (elf.rpaths.empty() && elf.runpaths.empty()) {
            ctx.record_pass();
        } else {
            audit_rpath_list(ctx, rel_path, "DT_RPATH", elf.rpaths);
            audit_rpath_list(ctx, rel_path, "DT_RUNPATH", elf.runpaths);
        }

        for (const std::string& lib : elf.needed) {
            if (lib.find('/') != std::string::npos) {
                ctx.record_fail("dynamic_deps", rel_path,
                                "ELF DT_NEEDED contains hardcoded path instead of SONAME: '" + lib + "'");
            }
            (void)ctx.check_forbidden_substrings(lib, "dynamic_deps", rel_path, "ELF DT_NEEDED");
        }

#if defined(__linux__)
        // Cross-check with host `ldd` for unresolved shared libraries ("not found")
        const fs::path ldd_exe = core::os_find_executable("ldd");
        if (!ldd_exe.empty()) {
            std::string ldd_out;
            auto ldd_rc = core::os_run_process(ldd_exe, {abs_path.string()}, &ldd_out);
            if (ldd_rc.has_value() && *ldd_rc == 0) {
                std::istringstream iss(ldd_out);
                std::string line;
                bool ldd_clean = true;
                while (std::getline(iss, line)) {
                    if (line.find("not found") != std::string::npos) {
                        ctx.record_fail("dynamic_deps", rel_path,
                                        "Unresolved shared library reported by ldd: " + line);
                        ldd_clean = false;
                    }
                    if (!ctx.check_forbidden_substrings(line, "dynamic_deps", rel_path, "ldd resolved path")) {
                        ldd_clean = false;
                    }
                }
                if (ldd_clean) {
                    ctx.record_pass();
                }
            }
        }
#endif
    } else if (pe.is_pe || ext_lower == ".exe" || ext_lower == ".dll") {
        if (!pe.is_pe) {
            ctx.record_fail("binary", rel_path, "Invalid Windows PE binary header (expected MZ + PE\\0\\0)");
            return;
        }
        if (!pe.parse_ok) {
            ctx.record_fail("dynamic_deps", rel_path, "Corrupt Windows PE import table: " + pe.parse_error);
            return;
        }
        ctx.record_pass();

        for (const std::string& dll : pe.imported_dlls) {
            if (dll.empty()) {
                ctx.record_fail("dynamic_deps", rel_path, "PE import table contains empty DLL entry");
                continue;
            }
            if (dll.find('/') != std::string::npos ||
                dll.find('\\') != std::string::npos ||
                dll.find(':') != std::string::npos) {
                ctx.record_fail("dynamic_deps", rel_path,
                                "PE import table contains hardcoded path instead of DLL filename: '" + dll + "'");
                continue;
            }
            if (!ctx.check_forbidden_substrings(dll, "dynamic_deps", rel_path, "PE import")) {
                continue;
            }
            if (is_standard_windows_system_dll(dll)) {
                ctx.record_pass();
                continue;
            }
            if (!bundle_contains_dll_icase(abs_path.parent_path(), ctx.opts.bundle_dir, dll)) {
                ctx.record_fail("dynamic_deps", rel_path,
                                "PE binary imports non-system DLL '" + dll + "' which is missing from the deployment bundle");
            } else {
                ctx.record_pass();
            }
        }
    } else if (macho.is_macho) {
        if (!macho.parse_ok) {
            ctx.record_fail("dynamic_deps", rel_path, "Corrupt Mach-O binary: " + macho.parse_error);
            return;
        }
        ctx.record_pass();
        audit_macho_dep_and_rpath(ctx, abs_path, rel_path, macho.dylibs, macho.rpaths, "Mach-O load command");

#if defined(__APPLE__)
        const fs::path otool_exe = core::os_find_executable("otool");
        if (!otool_exe.empty()) {
            std::vector<std::string> otool_dylibs;
            std::vector<std::string> otool_rpaths;

            // For dylibs, `otool -L` prints the dylib's own LC_ID_DYLIB install name on line 2
            // before its linked dependencies. Query LC_ID_DYLIB (native or `otool -D`) so we
            // never misclassify self-ID as an external dependency.
            std::string self_install_id = macho.install_id;
            if (self_install_id.empty() && (macho.is_dylib || ext_lower == ".dylib")) {
                std::string otd_out;
                auto otd_rc = core::os_run_process(otool_exe, {"-D", abs_path.string()}, &otd_out);
                if (otd_rc.has_value() && *otd_rc == 0) {
                    std::istringstream diss(otd_out);
                    std::string dline;
                    if (std::getline(diss, dline) && std::getline(diss, dline)) {
                        while (!dline.empty() && (dline.back() == '\r' || dline.back() == ' ' || dline.back() == '\t')) {
                            dline.pop_back();
                        }
                        self_install_id = dline;
                    }
                }
            }

            std::string ot_out;
            auto ot_rc = core::os_run_process(otool_exe, {"-L", abs_path.string()}, &ot_out);
            if (ot_rc.has_value() && *ot_rc == 0) {
                std::istringstream iss(ot_out);
                std::string line;
                bool first = true;
                bool skipped_self_id = false;
                while (std::getline(iss, line)) {
                    if (first) {
                        first = false;
                        continue;
                    }
                    size_t s = 0u;
                    while (s < line.size() && (line[s] == ' ' || line[s] == '\t')) {
                        ++s;
                    }
                    size_t e = line.find(" (", s);
                    if (e == std::string::npos) {
                        e = line.size();
                    }
                    while (e > s && (line[e - 1u] == '\r' || line[e - 1u] == ' ' || line[e - 1u] == '\t')) {
                        --e;
                    }
                    if (e > s) {
                        std::string entry = line.substr(s, e - s);
                        if (!skipped_self_id &&
                            ((!self_install_id.empty() && entry == self_install_id) ||
                             (self_install_id.empty() && (macho.is_dylib || ext_lower == ".dylib")))) {
                            skipped_self_id = true;
                            continue;
                        }
                        otool_dylibs.push_back(std::move(entry));
                    }
                }
            }

            std::string otl_out;
            auto otl_rc = core::os_run_process(otool_exe, {"-l", abs_path.string()}, &otl_out);
            if (otl_rc.has_value() && *otl_rc == 0) {
                std::istringstream iss(otl_out);
                std::string line;
                bool in_rpath_cmd = false;
                while (std::getline(iss, line)) {
                    if (line.find("cmd LC_RPATH") != std::string::npos) {
                        in_rpath_cmd = true;
                        continue;
                    }
                    if (in_rpath_cmd) {
                        const size_t ppos = line.find("path ");
                        if (ppos != std::string::npos) {
                            const size_t start = ppos + 5u;
                            size_t end = line.find(" (offset", start);
                            if (end == std::string::npos) {
                                end = line.size();
                            }
                            while (end > start && (line[end - 1u] == '\r' || line[end - 1u] == ' ')) {
                                --end;
                            }
                            if (end > start) {
                                otool_rpaths.emplace_back(line.substr(start, end - start));
                            }
                            in_rpath_cmd = false;
                        } else if (line.find("Load command") != std::string::npos) {
                            in_rpath_cmd = false;
                        }
                    }
                }
            }

            audit_macho_dep_and_rpath(ctx, abs_path, rel_path, otool_dylibs, otool_rpaths, "otool -L/-l");
        }
#endif
    } else if (is_executable_binary) {
        ctx.record_fail("binary", rel_path,
                        "Unrecognized/corrupt binary executable format (expected ELF, PE, or Mach-O)");
        return;
    }

#if !defined(_WIN32)
    if (is_executable_binary && (elf.is_elf || macho.is_macho)) {
        std::error_code ec;
        const fs::perms p = fs::status(abs_path, ec).permissions();
        if (ec || (p & fs::perms::owner_exec) == fs::perms::none) {
            ctx.record_fail("binary", rel_path, "Bundled runtime binary is missing executable permission bit");
        } else {
            ctx.record_pass();
        }
    }
#endif
}

bool audit_plugin_abi(VerifyContext& ctx,
                      const fs::path& abs_path,
                      std::string_view rel_path,
                      std::string_view expected_name,
                      const JsonValue* manifest_api_ver) {
    bool ok = true;
    if (manifest_api_ver != nullptr) {
        if (!manifest_api_ver->is_number() ||
            static_cast<uint32_t>(manifest_api_ver->number_val) != STRATUM_PLUGIN_API_VERSION) {
            ctx.record_fail("plugin_abi", rel_path,
                            "Manifest plugin api_version mismatch (expected " +
                            std::to_string(STRATUM_PLUGIN_API_VERSION) + ")");
            ok = false;
        } else {
            ctx.record_pass();
        }
    }

    const std::string ext_lower = to_lower_ascii(abs_path.extension().string());
    const std::string host_ext = to_lower_ascii(core::os_shared_library_extension());
    if (ext_lower != host_ext) {
        // Cross-platform plugin binary (e.g. inspecting a Windows .dll on Linux); cannot dlopen on host OS.
        return ok;
    }

    auto lib_res = core::os_load_library(abs_path);
    if (!lib_res) {
        ctx.record_fail("plugin_abi", rel_path,
                        "Failed loading bundled plugin shared library: " + lib_res.error().message);
        return false;
    }
    struct LibUnloadGuard {
        void* handle = nullptr;
        ~LibUnloadGuard() { core::os_unload_library(handle); }
    } unload_guard{*lib_res};

    auto sym_res = core::os_get_symbol(*lib_res, "stratum_plugin_get_descriptor");
    if (!sym_res) {
        ctx.record_fail("plugin_abi", rel_path,
                        "Bundled plugin missing required ABI symbol 'stratum_plugin_get_descriptor': " +
                        sym_res.error().message);
        return false;
    }

    StratumPluginGetDescriptorFn get_desc = nullptr;
    std::memcpy(&get_desc, &(*sym_res), sizeof(get_desc));
    if (!get_desc) {
        ctx.record_fail("plugin_abi", rel_path, "Null stratum_plugin_get_descriptor function pointer");
        return false;
    }

    const StratumPluginDesc* desc = get_desc();
    if (!desc) {
        ctx.record_fail("plugin_abi", rel_path, "stratum_plugin_get_descriptor() returned nullptr");
        return false;
    }
    if (desc->api_version != STRATUM_PLUGIN_API_VERSION) {
        ctx.record_fail("plugin_abi", rel_path,
                        "Bundled plugin ABI version mismatch: got " + std::to_string(desc->api_version) +
                        ", expected " + std::to_string(STRATUM_PLUGIN_API_VERSION));
        return false;
    }
    if (!desc->name || desc->name[0] == '\0' || !desc->on_load) {
        ctx.record_fail("plugin_abi", rel_path,
                        "Bundled plugin descriptor has empty name or null on_load entry point");
        return false;
    }
    if (!expected_name.empty() && expected_name != std::string_view(desc->name)) {
        ctx.record_fail("plugin_abi", rel_path,
                        "Bundled plugin name mismatch: manifest says '" + std::string(expected_name) +
                        "', binary exports '" + std::string(desc->name) + "'");
        return false;
    }

    ctx.record_pass();
    return ok;
}

// ============================================================================
// Stage 4: Relocated Smoke Launch Helpers
// ============================================================================

bool parse_live_bytes_from_output(std::string_view text, uint64_t& out_live_bytes) noexcept {
    constexpr std::string_view kKey = "live_bytes=";
    const size_t pos = text.rfind(kKey);
    if (pos == std::string_view::npos) {
        return false;
    }
    size_t cur = pos + kKey.size();
    if (cur >= text.size() || !std::isdigit(static_cast<unsigned char>(text[cur]))) {
        return false;
    }
    size_t end = cur;
    while (end < text.size() && std::isdigit(static_cast<unsigned char>(text[end]))) {
        ++end;
    }
    uint64_t val = 0ULL;
    const auto [ptr, ec] = std::from_chars(text.data() + cur, text.data() + end, val);
    if (ec != std::errc{} || ptr != text.data() + end) {
        return false;
    }
    out_live_bytes = val;
    return true;
}

bool validate_nonblank_ppm(const fs::path& ppm_path, std::string& out_error) {
    auto bytes_res = read_binary_file(ppm_path);
    if (!bytes_res) {
        out_error = "Smoke launch did not produce PPM output: " + bytes_res.error().message;
        return false;
    }
    const std::vector<uint8_t>& buf = *bytes_res;
    if (buf.size() < 12u || buf[0] != 'P' || buf[1] != '6') {
        out_error = "Invalid PPM header (expected P6 binary PPM)";
        return false;
    }

    size_t pos = 2u;
    auto read_header_u32 = [&](uint32_t& out_v) -> bool {
        while (pos < buf.size()) {
            const char ch = static_cast<char>(buf[pos]);
            if (std::isspace(static_cast<unsigned char>(ch))) {
                ++pos;
            } else if (ch == '#') {
                while (pos < buf.size() && buf[pos] != '\n') {
                    ++pos;
                }
            } else {
                break;
            }
        }
        const size_t start = pos;
        while (pos < buf.size() && std::isdigit(static_cast<unsigned char>(buf[pos]))) {
            ++pos;
        }
        if (pos == start) {
            return false;
        }
        uint32_t v = 0u;
        const auto [ptr, ec] = std::from_chars(
            reinterpret_cast<const char*>(buf.data() + start),
            reinterpret_cast<const char*>(buf.data() + pos),
            v);
        if (ec != std::errc{} || ptr != reinterpret_cast<const char*>(buf.data() + pos)) {
            return false;
        }
        out_v = v;
        return true;
    };

    uint32_t w = 0u;
    uint32_t h = 0u;
    uint32_t maxval = 0u;
    if (!read_header_u32(w) || !read_header_u32(h) || !read_header_u32(maxval) ||
        w == 0u || h == 0u || maxval != 255u || pos >= buf.size()) {
        out_error = "Malformed PPM dimensions or maxval";
        return false;
    }
    ++pos; // single whitespace separator after maxval

    uint64_t pixel_count = 0ULL;
    uint64_t expected_rgb_bytes = 0ULL;
    if (!core::checked_mul<uint64_t>(w, h, pixel_count) ||
        !core::checked_mul<uint64_t>(pixel_count, 3ULL, expected_rgb_bytes) ||
        static_cast<uint64_t>(buf.size() - pos) < expected_rgb_bytes) {
        out_error = "Truncated PPM pixel payload";
        return false;
    }

    const uint8_t* rgb = buf.data() + pos;
    const uint8_t r0 = rgb[0];
    const uint8_t g0 = rgb[1];
    const uint8_t b0 = rgb[2];
    bool any_nonzero = (r0 != 0u || g0 != 0u || b0 != 0u);
    bool any_distinct = false;
    for (uint64_t i = 1ULL; i < pixel_count; ++i) {
        const uint8_t r = rgb[i * 3ULL + 0ULL];
        const uint8_t g = rgb[i * 3ULL + 1ULL];
        const uint8_t b = rgb[i * 3ULL + 2ULL];
        if (r != 0u || g != 0u || b != 0u) {
            any_nonzero = true;
        }
        if (r != r0 || g != g0 || b != b0) {
            any_distinct = true;
            if (any_nonzero) {
                break;
            }
        }
    }
    if (!any_nonzero) {
        out_error = "Rendered PPM frame is completely black (all-zero pixels)";
        return false;
    }
    if (!any_distinct) {
        out_error = "Rendered PPM frame is a uniform solid color (no rendered geometry/shading)";
        return false;
    }
    return true;
}

Status copy_directory_recursive(const fs::path& src_dir, const fs::path& dst_dir) {
    std::error_code ec;
    fs::create_directories(dst_dir, ec);
    if (ec) {
        return std::unexpected(make_error(
            ErrorCode::IoError, "Failed creating relocation directory: " + ec.message()));
    }
    for (const auto& entry : fs::recursive_directory_iterator(src_dir, ec)) {
        if (ec) {
            return std::unexpected(make_error(
                ErrorCode::IoError, "Failed enumerating bundle directory: " + ec.message()));
        }
        const fs::path rel = fs::relative(entry.path(), src_dir, ec);
        if (ec) {
            return std::unexpected(make_error(
                ErrorCode::IoError, "Failed computing relative path during relocation: " + ec.message()));
        }
        const fs::path target = dst_dir / rel;
        if (entry.is_directory(ec)) {
            fs::create_directories(target, ec);
            if (ec) {
                return std::unexpected(make_error(
                    ErrorCode::IoError, "Failed creating subdirectory during relocation: " + ec.message()));
            }
        } else if (entry.is_regular_file(ec)) {
            if (target.has_parent_path()) {
                fs::create_directories(target.parent_path(), ec);
            }
            fs::copy_file(entry.path(), target, fs::copy_options::overwrite_existing, ec);
            if (ec) {
                return std::unexpected(make_error(
                    ErrorCode::IoError, "Failed copying file during relocation: " + ec.message()));
            }
#if !defined(_WIN32)
            const fs::perms src_perms = fs::status(entry.path(), ec).permissions();
            if (!ec) {
                fs::permissions(target, src_perms, fs::perm_options::replace, ec);
            }
#endif
        }
    }
    return {};
}

void run_smoke_launch_stage(VerifyContext& ctx) {
    const uint64_t seq = g_reloc_seq.fetch_add(1ULL, std::memory_order_relaxed);
    const fs::path temp_root = core::os_temp_dir() /
        ("stratum_deploy_verify_" + std::to_string(core::os_pid()) + "_" + std::to_string(seq));
    const fs::path isolated_cwd = temp_root / "isolated_cwd";
    const fs::path ppm_out = temp_root / "smoke_frame.ppm";

    struct TempCleanupGuard {
        fs::path root;
        ~TempCleanupGuard() {
            if (!root.empty()) {
                std::error_code ec;
                fs::remove_all(root, ec);
            }
        }
    } cleanup{temp_root};

    std::error_code ec;
    fs::create_directories(isolated_cwd, ec);
    if (ec) {
        ctx.record_fail("smoke_launch", "", "Failed creating isolated CWD directory: " + ec.message());
        return;
    }

    fs::path launch_bundle_dir = ctx.opts.bundle_dir;
    if (ctx.opts.relocate_before_smoke) {
        const fs::path reloc_bundle = temp_root / "relocated_bundle";
        if (auto st = copy_directory_recursive(ctx.opts.bundle_dir, reloc_bundle); !st) {
            ctx.record_fail("smoke_launch", "", "Relocation copy failed: " + st.error().message);
            return;
        }
        launch_bundle_dir = reloc_bundle;
        ctx.report.relocated_dir = reloc_bundle.string();
        ctx.record_pass();
    }

    fs::path launcher_exe;
    std::vector<std::string> launch_args;
    std::string launcher_rel;

#if defined(_WIN32)
    launcher_rel = "run.bat";
    const fs::path bat_path = launch_bundle_dir / "run.bat";
    if (!fs::is_regular_file(bat_path, ec) || ec) {
        ctx.record_fail("smoke_launch", launcher_rel,
                        "Cannot execute smoke launch on Windows: missing run.bat");
        return;
    }
    const char* comspec = std::getenv("COMSPEC");
    launcher_exe = (comspec && comspec[0] != '\0') ? fs::path(comspec) : core::os_find_executable("cmd.exe");
    if (launcher_exe.empty()) {
        launcher_exe = fs::path("cmd.exe");
    }
    launch_args.push_back("/d");
    launch_args.push_back("/c");
    launch_args.push_back("call");
    launch_args.push_back(bat_path.string());
#else
    fs::path posix_launcher = launch_bundle_dir / "run.sh";
    launcher_rel = "run.sh";
    #if defined(__APPLE__)
    if (!fs::is_regular_file(posix_launcher, ec) || ec) {
        posix_launcher = launch_bundle_dir / "run.command";
        launcher_rel = "run.command";
    }
    #endif
    if (!fs::is_regular_file(posix_launcher, ec) || ec) {
        ctx.record_fail("smoke_launch", launcher_rel,
                        "Cannot execute smoke launch: missing executable POSIX launcher (" + launcher_rel + ")");
        return;
    }
    launcher_exe = posix_launcher;
#endif

    const uint32_t frames = ctx.opts.smoke_frames > 0u ? ctx.opts.smoke_frames : 1u;
    const std::string backend = ctx.opts.smoke_backend.empty()
        ? std::string("auto")
        : to_lower_ascii(ctx.opts.smoke_backend);

    launch_args.push_back("--headless");
    launch_args.push_back("--frames");
    launch_args.push_back(std::to_string(frames));
    launch_args.push_back("--width");
    launch_args.push_back("320");
    launch_args.push_back("--height");
    launch_args.push_back("180");
    launch_args.push_back("--backend");
    launch_args.push_back(backend);
    if (ctx.opts.require_nonblank_ppm) {
        launch_args.push_back("--dump-ppm");
        launch_args.push_back(ppm_out.string());
    }
    for (const std::string& extra : ctx.opts.extra_args) {
        launch_args.push_back(extra);
    }

    ctx.report.smoke_executed = true;
    std::string proc_out;
    auto rc_res = core::os_run_process(launcher_exe, launch_args, &proc_out, isolated_cwd);
    if (!rc_res) {
        ctx.report.smoke_exit_code = -1;
        ctx.report.smoke_output = proc_out;
        ctx.record_fail("smoke_launch", launcher_rel,
                        "Failed spawning launcher process: " + rc_res.error().message);
        return;
    }

    ctx.report.smoke_exit_code = *rc_res;
    constexpr size_t kMaxSavedOutput = 8192u;
    if (proc_out.size() > kMaxSavedOutput) {
        ctx.report.smoke_output = proc_out.substr(proc_out.size() - kMaxSavedOutput);
    } else {
        ctx.report.smoke_output = proc_out;
    }

    if (*rc_res != 0) {
        ctx.record_fail("smoke_launch", launcher_rel,
                        "Relocated smoke launch exited with non-zero code " + std::to_string(*rc_res) +
                        (proc_out.empty() ? std::string{} : (": " + ctx.report.smoke_output)));
        return;
    }
    ctx.record_pass();

    uint64_t parsed_live = 0ULL;
    if (!parse_live_bytes_from_output(proc_out, parsed_live)) {
        ctx.record_fail("smoke_launch", launcher_rel,
                        "Smoke launch output did not report MemoryTracker 'live_bytes=<N>' telemetry");
    } else {
        ctx.report.smoke_live_bytes = parsed_live;
        if (parsed_live != 0ULL) {
            ctx.record_fail("smoke_launch", launcher_rel,
                            "Smoke launch reported memory leak: live_bytes=" + std::to_string(parsed_live));
        } else {
            ctx.record_pass();
        }
    }

    if (ctx.opts.require_nonblank_ppm) {
        std::string ppm_err;
        if (!validate_nonblank_ppm(ppm_out, ppm_err)) {
            ctx.record_fail("smoke_launch", "smoke_frame.ppm", ppm_err);
        } else {
            ctx.report.smoke_ppm_verified = true;
            ctx.record_pass();
        }
    }
}

} // namespace

// ============================================================================
// Public API Implementations
// ============================================================================

std::string compute_sha256_hex(const void* data, size_t size) {
    Sha256Context sha;
    if (data != nullptr && size > 0u) {
        sha.update(static_cast<const uint8_t*>(data), size);
    }
    return sha.finalize_hex();
}

Result<std::string> compute_file_sha256_hex(const fs::path& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        return std::unexpected(make_error(
            ErrorCode::NotFound, "Failed to open file for SHA-256: " + path.string()));
    }
    Sha256Context sha;
    std::array<uint8_t, 16384> chunk{};
    while (ifs) {
        ifs.read(reinterpret_cast<char*>(chunk.data()), static_cast<std::streamsize>(chunk.size()));
        const std::streamsize got = ifs.gcount();
        if (got > 0) {
            sha.update(chunk.data(), static_cast<size_t>(got));
        }
    }
    if (!ifs.eof() && ifs.fail()) {
        return std::unexpected(make_error(
            ErrorCode::IoError, "I/O error reading file for SHA-256: " + path.string()));
    }
    return sha.finalize_hex();
}

Result<uint64_t> compute_file_fnv1a64(const fs::path& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        return std::unexpected(make_error(
            ErrorCode::NotFound, "Failed to open file for FNV-1a64: " + path.string()));
    }
    uint64_t h = kFnv1a64OffsetBasis;
    std::array<uint8_t, 16384> chunk{};
    while (ifs) {
        ifs.read(reinterpret_cast<char*>(chunk.data()), static_cast<std::streamsize>(chunk.size()));
        const std::streamsize got = ifs.gcount();
        if (got > 0) {
            h = hash_bytes(chunk.data(), static_cast<size_t>(got), h);
        }
    }
    if (!ifs.eof() && ifs.fail()) {
        return std::unexpected(make_error(
            ErrorCode::IoError, "I/O error reading file for FNV-1a64: " + path.string()));
    }
    return h;
}

bool is_safe_bundle_relative_path(std::string_view rel_path) noexcept {
    if (rel_path.empty()) {
        return false;
    }
    if (rel_path.front() == '/' || rel_path.back() == '/') {
        return false;
    }
    if (rel_path.size() >= 2u &&
        std::isalpha(static_cast<unsigned char>(rel_path[0])) &&
        rel_path[1] == ':') {
        return false;
    }
    for (char ch : rel_path) {
        const unsigned char uc = static_cast<unsigned char>(ch);
        if (uc < 0x20u || ch == '\\') {
            return false;
        }
    }

    size_t start = 0u;
    while (start <= rel_path.size()) {
        const size_t slash = rel_path.find('/', start);
        const std::string_view seg = (slash == std::string_view::npos)
            ? rel_path.substr(start)
            : rel_path.substr(start, slash - start);
        if (seg.empty() || seg == "." || seg == "..") {
            return false;
        }
        if (slash == std::string_view::npos) {
            break;
        }
        start = slash + 1u;
    }
    return true;
}

DeployVerifyReport verify_deployment_bundle(const DeployVerifyOptions& opts) {
    DeployVerifyReport report{};
    report.bundle_dir = opts.bundle_dir.string();

    const std::string target_req = opts.target_platform.empty()
        ? std::string("auto")
        : to_lower_ascii(opts.target_platform);
    report.target_platform = target_req;

    VerifyContext ctx{report, opts, {}};

    if (target_req != "auto" && target_req != "linux" &&
        target_req != "windows" && target_req != "macos" && target_req != "all") {
        ctx.record_fail("manifest", "",
                        "Invalid target_platform (expected auto|linux|windows|macos|all): " + opts.target_platform);
        report.passed = false;
        return report;
    }

    const std::string backend_norm = opts.smoke_backend.empty()
        ? std::string("auto")
        : to_lower_ascii(opts.smoke_backend);
    if (backend_norm != "auto" && backend_norm != "vulkan" &&
        backend_norm != "opengl" && backend_norm != "software") {
        ctx.record_fail("smoke_launch", "",
                        "Invalid smoke_backend (expected auto|vulkan|opengl|software): " + opts.smoke_backend);
        report.passed = false;
        return report;
    }

    std::error_code ec;
    if (opts.bundle_dir.empty() || !fs::is_directory(opts.bundle_dir, ec) || ec) {
        ctx.record_fail("manifest", opts.bundle_dir.string(), "Deployment bundle directory does not exist");
        report.passed = false;
        return report;
    }
    ctx.canonical_bundle_root = fs::weakly_canonical(opts.bundle_dir, ec);
    if (ec) {
        ctx.canonical_bundle_root = opts.bundle_dir.lexically_normal();
    }
    ctx.record_pass();

    // ========================================================================
    // Stage 1: Manifest & Checksum Audit
    // ========================================================================
    const fs::path manifest_path = opts.bundle_dir / "manifest.json";
    auto manifest_text = read_text_file(manifest_path);
    if (!manifest_text) {
        ctx.record_fail("manifest", "manifest.json", "Missing or unreadable manifest.json");
        report.passed = false;
        return report;
    }
    auto manifest_res = parse_json(*manifest_text);
    if (!manifest_res || !manifest_res->is_object()) {
        ctx.record_fail("manifest", "manifest.json",
                        manifest_res ? "manifest.json root must be a JSON object"
                                     : ("Failed parsing manifest.json: " + manifest_res.error().message));
        report.passed = false;
        return report;
    }
    const JsonValue& manifest = *manifest_res;
    ctx.record_pass();

    // Verify main_scene entry, existence, checksums (when recorded), and scene parse/portability
    const JsonValue* main_scene_j = manifest.find("main_scene");
    if (!main_scene_j || !main_scene_j->is_string() || main_scene_j->string_val.empty()) {
        ctx.record_fail("manifest", "manifest.json", "manifest.json missing required string field 'main_scene'");
    } else {
        fs::path abs_main_scene;
        if (ctx.resolve_inside_bundle(main_scene_j->string_val, "manifest", abs_main_scene)) {
            ctx.record_pass();
            const JsonValue* ms_sz = manifest.find("main_scene_size");
            const JsonValue* ms_sha = manifest.find("main_scene_sha256");
            const JsonValue* ms_fnv = manifest.find("main_scene_fnv1a64");
            if (ms_sz || ms_sha || ms_fnv) {
                (void)ctx.verify_file_integrity(abs_main_scene, main_scene_j->string_val,
                                                ms_sz, ms_sha, ms_fnv, false);
            }
            auto scene_doc = load_stscene(abs_main_scene);
            if (!scene_doc) {
                ctx.record_fail("manifest", main_scene_j->string_val,
                                "Failed parsing main_scene: " + scene_doc.error().message);
            } else {
                ctx.record_pass();
                audit_scene_uri_portability(ctx, main_scene_j->string_val, *scene_doc);
            }
        }
    }

    // Verify assets[] array
    if (const JsonValue* assets_arr = manifest.find("assets"); assets_arr != nullptr) {
        if (!assets_arr->is_array()) {
            ctx.record_fail("manifest", "manifest.json", "'assets' field must be an array");
        } else {
            for (const JsonValue& entry : assets_arr->array_val) {
                if (!entry.is_object()) {
                    ctx.record_fail("manifest", "manifest.json", "Non-object entry in 'assets' array");
                    continue;
                }
                const JsonValue* p_j = entry.find("packed_path");
                if (!p_j) p_j = entry.find("path");
                if (!p_j) p_j = entry.find("bundle_path");
                if (!p_j || !p_j->is_string()) {
                    ctx.record_fail("manifest", "manifest.json", "Asset entry missing string 'packed_path'");
                    continue;
                }
                fs::path abs_asset;
                if (!ctx.resolve_inside_bundle(p_j->string_val, "manifest", abs_asset)) {
                    continue;
                }
                bool entry_ok = ctx.verify_file_integrity(
                    abs_asset, p_j->string_val,
                    entry.find("byte_size"),
                    entry.find("sha256"),
                    entry.find("fnv1a64"),
                    true);
                if (abs_asset.extension() == ".spv") {
                    std::string spv_err;
                    if (!verify_spirv_header(abs_asset, spv_err)) {
                        ctx.record_fail("shader", p_j->string_val, spv_err);
                        entry_ok = false;
                    } else {
                        ctx.record_pass();
                    }
                }
                if (entry_ok) {
                    ++report.assets_verified;
                }
            }
        }
    }

    // Verify shaders[] array (and cross-check bundle shaders/ directory if present)
    std::unordered_set<std::string> declared_shader_paths;
    const JsonValue* shaders_arr = manifest.find("shaders");
    if (!shaders_arr) {
        if (const JsonValue* dep_j = manifest.find("deployment"); dep_j && dep_j->is_object()) {
            shaders_arr = dep_j->find("shaders");
        }
    }
    if (shaders_arr != nullptr) {
        if (!shaders_arr->is_array()) {
            ctx.record_fail("manifest", "manifest.json", "'shaders' field must be an array");
        } else {
            for (const JsonValue& entry : shaders_arr->array_val) {
                if (!entry.is_object()) {
                    ctx.record_fail("manifest", "manifest.json", "Non-object entry in 'shaders' array");
                    continue;
                }
                const JsonValue* p_j = entry.find("path");
                if (!p_j) p_j = entry.find("packed_path");
                if (!p_j || !p_j->is_string()) {
                    ctx.record_fail("manifest", "manifest.json", "Shader entry missing string 'path'");
                    continue;
                }
                declared_shader_paths.insert(p_j->string_val);
                fs::path abs_shader;
                if (!ctx.resolve_inside_bundle(p_j->string_val, "shader", abs_shader)) {
                    continue;
                }
                bool entry_ok = ctx.verify_file_integrity(
                    abs_shader, p_j->string_val,
                    entry.find("byte_size"),
                    entry.find("sha256"),
                    entry.find("fnv1a64"),
                    true);
                if (abs_shader.extension() == ".spv") {
                    std::string spv_err;
                    if (!verify_spirv_header(abs_shader, spv_err)) {
                        ctx.record_fail("shader", p_j->string_val, spv_err);
                        entry_ok = false;
                    } else {
                        ctx.record_pass();
                    }
                }
                if (entry_ok) {
                    ++report.shaders_verified;
                }
            }
        }
    }

    // Cross-check bundle shaders/ directory on disk so undeclared/untracked .spv files cannot slip past manifest.json
    const fs::path bundle_shaders_dir = opts.bundle_dir / "shaders";
    if (fs::is_directory(bundle_shaders_dir, ec) && !ec) {
        for (const auto& entry : fs::recursive_directory_iterator(bundle_shaders_dir, ec)) {
            if (ec) {
                break;
            }
            std::error_code f_ec;
            if (!entry.is_regular_file(f_ec) || f_ec) {
                continue;
            }
            if (to_lower_ascii(entry.path().extension().string()) != ".spv") {
                continue;
            }
            const fs::path rel = fs::relative(entry.path(), opts.bundle_dir, f_ec);
            if (f_ec) {
                continue;
            }
            const std::string rel_posix = rel.generic_string();
            if (!declared_shader_paths.contains(rel_posix)) {
                ctx.record_fail("shader", rel_posix,
                                "Undeclared .spv shader file in bundle shaders/ directory is missing from manifest.json");
            }
        }
    }

    // Track binaries & plugins for Stage 3 dynamic dependency + ABI checks
    struct BinaryRecord {
        fs::path abs_path;
        std::string rel_path;
        bool is_executable = true;
    };
    struct PluginRecord {
        fs::path abs_path;
        std::string rel_path;
        std::string expected_name;
        const JsonValue* api_ver = nullptr;
        bool checksum_ok = true;
    };
    std::vector<BinaryRecord> binaries_to_audit;
    std::vector<PluginRecord> plugins_to_audit;
    std::unordered_set<std::string> seen_binary_rels;
    std::unordered_set<std::string> seen_plugin_rels;

    // Verify plugins[] array
    const JsonValue* plugins_arr = manifest.find("plugins");
    if (!plugins_arr) {
        if (const JsonValue* dep_j = manifest.find("deployment"); dep_j && dep_j->is_object()) {
            plugins_arr = dep_j->find("plugins");
        }
    }
    if (plugins_arr != nullptr) {
        if (!plugins_arr->is_array()) {
            ctx.record_fail("manifest", "manifest.json", "'plugins' field must be an array");
        } else {
            for (const JsonValue& entry : plugins_arr->array_val) {
                if (!entry.is_object()) {
                    ctx.record_fail("manifest", "manifest.json", "Non-object entry in 'plugins' array");
                    continue;
                }
                const JsonValue* p_j = entry.find("path");
                if (!p_j) p_j = entry.find("packed_path");
                if (!p_j || !p_j->is_string()) {
                    ctx.record_fail("manifest", "manifest.json", "Plugin entry missing string 'path'");
                    continue;
                }
                fs::path abs_plugin;
                if (!ctx.resolve_inside_bundle(p_j->string_val, "plugin_abi", abs_plugin)) {
                    continue;
                }
                const bool chk_ok = ctx.verify_file_integrity(
                    abs_plugin, p_j->string_val,
                    entry.find("byte_size"),
                    entry.find("sha256"),
                    entry.find("fnv1a64"),
                    true);
                std::string exp_name;
                if (const JsonValue* nj = entry.find("name"); nj && nj->is_string()) {
                    exp_name = nj->string_val;
                }
                seen_plugin_rels.insert(p_j->string_val);
                plugins_to_audit.push_back(PluginRecord{abs_plugin, p_j->string_val, exp_name, entry.find("api_version"), chk_ok});
                seen_binary_rels.insert(p_j->string_val);
                binaries_to_audit.push_back(BinaryRecord{abs_plugin, p_j->string_val, false});
                if (chk_ok && !opts.check_dynamic_deps) {
                    ++report.plugins_verified;
                }
            }
        }
    }

    // Verify binaries[] array
    const JsonValue* binaries_arr = manifest.find("binaries");
    if (!binaries_arr) {
        if (const JsonValue* dep_j = manifest.find("deployment"); dep_j && dep_j->is_object()) {
            binaries_arr = dep_j->find("binaries");
        }
    }
    if (binaries_arr != nullptr) {
        if (!binaries_arr->is_array()) {
            ctx.record_fail("manifest", "manifest.json", "'binaries' field must be an array");
        } else {
            for (const JsonValue& entry : binaries_arr->array_val) {
                if (!entry.is_object()) {
                    ctx.record_fail("manifest", "manifest.json", "Non-object entry in 'binaries' array");
                    continue;
                }
                const JsonValue* p_j = entry.find("path");
                if (!p_j) p_j = entry.find("packed_path");
                if (!p_j || !p_j->is_string()) {
                    ctx.record_fail("manifest", "manifest.json", "Binary entry missing string 'path'");
                    continue;
                }
                fs::path abs_bin;
                if (!ctx.resolve_inside_bundle(p_j->string_val, "binary", abs_bin)) {
                    continue;
                }
                const bool chk_ok = ctx.verify_file_integrity(
                    abs_bin, p_j->string_val,
                    entry.find("byte_size"),
                    entry.find("sha256"),
                    entry.find("fnv1a64"),
                    true);
                seen_binary_rels.insert(p_j->string_val);
                binaries_to_audit.push_back(BinaryRecord{abs_bin, p_j->string_val, true});
                if (chk_ok) {
                    ++report.binaries_verified;
                }
            }
        }
    }

    // Inspect deployment metadata & launcher checksums
    const JsonValue* dep_obj = manifest.find("deployment");
    const bool deploy_enabled = (dep_obj && dep_obj->is_object() &&
                                 dep_obj->find("enabled") && dep_obj->find("enabled")->is_bool() &&
                                 dep_obj->find("enabled")->bool_val);
    std::string manifest_target = "auto";
    if (dep_obj && dep_obj->is_object()) {
        if (const JsonValue* tj = dep_obj->find("target"); tj && tj->is_string() && !tj->string_val.empty()) {
            manifest_target = to_lower_ascii(tj->string_val);
        }
        if (const JsonValue* larr = dep_obj->find("launchers"); larr && larr->is_array()) {
            for (const JsonValue& litem : larr->array_val) {
                if (litem.is_string()) {
                    fs::path abs_l;
                    (void)ctx.resolve_inside_bundle(litem.string_val, "launcher", abs_l);
                }
            }
        }
        if (const JsonValue* lentries = dep_obj->find("launcher_entries"); lentries && lentries->is_array()) {
            for (const JsonValue& le : lentries->array_val) {
                if (!le.is_object()) {
                    continue;
                }
                const JsonValue* lp = le.find("path");
                if (!lp || !lp->is_string()) {
                    continue;
                }
                fs::path abs_l;
                if (ctx.resolve_inside_bundle(lp->string_val, "launcher", abs_l)) {
                    (void)ctx.verify_file_integrity(
                        abs_l, lp->string_val,
                        le.find("byte_size"),
                        le.find("sha256"),
                        le.find("fnv1a64"),
                        true);
                }
            }
        }
    }

    // Resolve effective target platform for Stage 2
    std::string effective_target = target_req;
    if (effective_target == "auto") {
        if (deploy_enabled && !manifest_target.empty()) {
            effective_target = manifest_target;
        } else {
            effective_target = std::string(core::os_platform_name());
        }
    }
    report.target_platform = effective_target;

    // ========================================================================
    // Stage 2: Cross-Platform Launcher Audit
    // ========================================================================
    if (opts.check_launchers) {
        const bool require_launchers = deploy_enabled || (target_req != "auto") || opts.smoke_launch || opts.relocate_before_smoke;
        if (require_launchers) {
            const bool check_linux = (effective_target == "linux" || effective_target == "all" || effective_target == "auto");
            const bool check_windows = (effective_target == "windows" || effective_target == "all" || effective_target == "auto");
            const bool check_macos = (effective_target == "macos" || effective_target == "all");

            if (check_linux) {
                (void)audit_posix_launcher(ctx, "run.sh", false);
            }
            if (check_windows) {
                (void)audit_windows_launcher(ctx, "run.bat");
            }
            if (check_macos) {
                (void)audit_macos_launcher(ctx);
            }
        }
    }

    // ========================================================================
    // Stage 3: Dynamic Dependency & Plugin ABI Audit
    // ========================================================================
    if (opts.check_dynamic_deps) {
        // Also scan bundle bin/ and plugins/ directories for any undeclared binaries/plugins on disk
        const fs::path bin_dir = opts.bundle_dir / "bin";
        if (fs::is_directory(bin_dir, ec) && !ec) {
            for (const auto& entry : fs::directory_iterator(bin_dir, ec)) {
                if (ec || !entry.is_regular_file(ec)) continue;
                const std::string rel = "bin/" + entry.path().filename().string();
                if (!seen_binary_rels.contains(rel)) {
                    seen_binary_rels.insert(rel);
                    binaries_to_audit.push_back(BinaryRecord{entry.path(), rel, true});
                }
            }
        }
        const fs::path plugins_dir = opts.bundle_dir / "plugins";
        if (fs::is_directory(plugins_dir, ec) && !ec) {
            for (const auto& entry : fs::directory_iterator(plugins_dir, ec)) {
                if (ec || !entry.is_regular_file(ec)) continue;
                if (!core::os_is_shared_library_extension(entry.path().extension().string())) {
                    continue;
                }
                const std::string rel = "plugins/" + entry.path().filename().string();
                if (!seen_plugin_rels.contains(rel)) {
                    seen_plugin_rels.insert(rel);
                    plugins_to_audit.push_back(PluginRecord{entry.path(), rel, {}, nullptr, true});
                }
                if (!seen_binary_rels.contains(rel)) {
                    seen_binary_rels.insert(rel);
                    binaries_to_audit.push_back(BinaryRecord{entry.path(), rel, false});
                }
            }
        }

        for (const BinaryRecord& b : binaries_to_audit) {
            audit_binary_dynamic_deps(ctx, b.abs_path, b.rel_path, b.is_executable);
        }

        for (const PluginRecord& pr : plugins_to_audit) {
            if (audit_plugin_abi(ctx, pr.abs_path, pr.rel_path, pr.expected_name, pr.api_ver) && pr.checksum_ok) {
                ++report.plugins_verified;
            }
        }
    }

    // ========================================================================
    // Stage 4: Relocated Smoke Launch
    // ========================================================================
    if (opts.smoke_launch || opts.relocate_before_smoke) {
        run_smoke_launch_stage(ctx);
    }

    bool any_error = false;
    for (const DeployVerifyIssue& iss : report.issues) {
        if (iss.severity == DeployIssueSeverity::Error) {
            any_error = true;
            break;
        }
    }
    report.passed = !any_error && (report.checks_total > 0u);
    return report;
}

DeployVerifyReport verify_deployment_bundle(const fs::path& bundle_dir, DeployVerifyOptions opts) {
    opts.bundle_dir = bundle_dir;
    return verify_deployment_bundle(opts);
}

JsonValue deploy_verify_report_to_json(const DeployVerifyReport& report) {
    JsonValue root = JsonValue::make_object();
    root.set("passed", report.passed);
    root.set("checks_total", static_cast<uint64_t>(report.checks_total));
    root.set("checks_passed", static_cast<uint64_t>(report.checks_passed));
    root.set("bundle_dir", report.bundle_dir);
    root.set("relocated_dir", report.relocated_dir);
    root.set("target_platform", report.target_platform);
    root.set("assets_verified", static_cast<uint64_t>(report.assets_verified));
    root.set("shaders_verified", static_cast<uint64_t>(report.shaders_verified));
    root.set("plugins_verified", static_cast<uint64_t>(report.plugins_verified));
    root.set("launchers_verified", static_cast<uint64_t>(report.launchers_verified));
    root.set("binaries_verified", static_cast<uint64_t>(report.binaries_verified));
    root.set("smoke_executed", report.smoke_executed);
    root.set("smoke_exit_code", report.smoke_exit_code);
    root.set("smoke_live_bytes", report.smoke_live_bytes);
    root.set("smoke_ppm_verified", report.smoke_ppm_verified);

    JsonValue issues_arr = JsonValue::make_array();
    for (const DeployVerifyIssue& iss : report.issues) {
        JsonValue ij = JsonValue::make_object();
        ij.set("severity", std::string(to_string(iss.severity)));
        ij.set("category", iss.category);
        ij.set("path", iss.path);
        ij.set("message", iss.message);
        issues_arr.push_back(std::move(ij));
    }
    root.set("issues", std::move(issues_arr));
    return root;
}

std::string format_deploy_verify_report_json(const DeployVerifyReport& report, int indent) {
    return dump_json(deploy_verify_report_to_json(report), indent);
}

} // namespace stratum::scene
