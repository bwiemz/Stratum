#include "stratum/assets/asset_database.hpp"
#include "stratum/assets/asset_registry.hpp"
#include "stratum/assets/gltf_scene.hpp"
#include "stratum/assets/mesh.hpp"
#include "stratum/assets/texture.hpp"
#include "stratum/assets/texture_compress.hpp"
#include "stratum/cli/scene_cli.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/core/os.hpp"
#include "stratum/scene/gltf_import.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/scene/prefab.hpp"
#include "stratum/scene/scene.hpp"
#include "stratum/test/test_harness.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <io.h>
#include <windows.h>
#else
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace {

struct TempDir {
    fs::path path;
    explicit TempDir(const char* prefix) {
        static uint64_t seq = 0;
        path = fs::temp_directory_path() /
               (std::string(prefix) + "_" + std::to_string(stratum::core::os_pid()) + "_" + std::to_string(++seq));
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path, ec);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

// Minimal valid RFC 2083 + RFC 1950/1951 (stored DEFLATE) RGBA8 PNG encoder for synthetic tests.
uint32_t png_crc32(const uint8_t* data, size_t len) noexcept {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= data[i];
        for (int b = 0; b < 8; ++b) {
            crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
        }
    }
    return ~crc;
}

uint32_t zlib_adler32(const uint8_t* data, size_t len) noexcept {
    uint32_t a = 1u;
    uint32_t b = 0u;
    for (size_t i = 0; i < len; ++i) {
        a = (a + data[i]) % 65521u;
        b = (b + a) % 65521u;
    }
    return (b << 16) | a;
}

void push_be32(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
}

void push_le32(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
}

void push_png_chunk(std::vector<uint8_t>& out, const char type[4], const std::vector<uint8_t>& payload) {
    push_be32(out, static_cast<uint32_t>(payload.size()));
    const size_t type_off = out.size();
    out.insert(out.end(), type, type + 4);
    out.insert(out.end(), payload.begin(), payload.end());
    const uint32_t crc = png_crc32(out.data() + type_off, 4u + payload.size());
    push_be32(out, crc);
}

std::vector<uint8_t> encode_rgba8_png(uint32_t w, uint32_t h, const std::vector<uint8_t>& rgba) {
    std::vector<uint8_t> png = {0x89u, 0x50u, 0x4Eu, 0x47u, 0x0Du, 0x0Au, 0x1Au, 0x0Au};

    std::vector<uint8_t> ihdr;
    push_be32(ihdr, w);
    push_be32(ihdr, h);
    ihdr.push_back(8u); // bit depth
    ihdr.push_back(6u); // RGBA
    ihdr.push_back(0u); // deflate
    ihdr.push_back(0u); // adaptive filter
    ihdr.push_back(0u); // non-interlaced
    push_png_chunk(png, "IHDR", ihdr);

    std::vector<uint8_t> raw;
    raw.reserve(static_cast<size_t>(h) * (1u + static_cast<size_t>(w) * 4u));
    for (uint32_t y = 0; y < h; ++y) {
        raw.push_back(0u); // filter None
        const size_t row_off = static_cast<size_t>(y) * w * 4u;
        raw.insert(raw.end(),
                   rgba.begin() + static_cast<std::ptrdiff_t>(row_off),
                   rgba.begin() + static_cast<std::ptrdiff_t>(row_off + static_cast<size_t>(w) * 4u));
    }

    std::vector<uint8_t> idat;
    idat.push_back(0x78u);
    idat.push_back(0x01u);
    size_t pos = 0;
    while (pos < raw.size()) {
        const size_t chunk = std::min<size_t>(65535u, raw.size() - pos);
        const bool is_last = (pos + chunk == raw.size());
        idat.push_back(is_last ? 0x01u : 0x00u);
        const uint16_t len16 = static_cast<uint16_t>(chunk);
        const uint16_t nlen16 = static_cast<uint16_t>(~len16);
        idat.push_back(static_cast<uint8_t>(len16 & 0xFFu));
        idat.push_back(static_cast<uint8_t>((len16 >> 8) & 0xFFu));
        idat.push_back(static_cast<uint8_t>(nlen16 & 0xFFu));
        idat.push_back(static_cast<uint8_t>((nlen16 >> 8) & 0xFFu));
        idat.insert(idat.end(),
                    raw.begin() + static_cast<std::ptrdiff_t>(pos),
                    raw.begin() + static_cast<std::ptrdiff_t>(pos + chunk));
        pos += chunk;
    }
    push_be32(idat, zlib_adler32(raw.data(), raw.size()));
    push_png_chunk(png, "IDAT", idat);
    push_png_chunk(png, "IEND", {});
    return png;
}

std::vector<uint8_t> make_solid_png(uint32_t w, uint32_t h, uint8_t r, uint8_t g, uint8_t b, uint8_t a = 255u) {
    std::vector<uint8_t> rgba(static_cast<size_t>(w) * h * 4u);
    for (size_t i = 0; i < static_cast<size_t>(w) * h; ++i) {
        rgba[i * 4 + 0] = r;
        rgba[i * 4 + 1] = g;
        rgba[i * 4 + 2] = b;
        rgba[i * 4 + 3] = a;
    }
    return encode_rgba8_png(w, h, rgba);
}

std::string base64_encode(const std::vector<uint8_t>& data) {
    static constexpr char kChars[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((data.size() + 2u) / 3u) * 4u);
    for (size_t i = 0; i < data.size(); i += 3u) {
        const uint32_t v0 = data[i];
        const uint32_t v1 = (i + 1u < data.size()) ? data[i + 1u] : 0u;
        const uint32_t v2 = (i + 2u < data.size()) ? data[i + 2u] : 0u;
        const uint32_t triple = (v0 << 16) | (v1 << 8) | v2;
        out.push_back(kChars[(triple >> 18) & 0x3Fu]);
        out.push_back(kChars[(triple >> 12) & 0x3Fu]);
        out.push_back((i + 1u < data.size()) ? kChars[(triple >> 6) & 0x3Fu] : '=');
        out.push_back((i + 2u < data.size()) ? kChars[triple & 0x3Fu] : '=');
    }
    return out;
}

std::vector<uint8_t> pack_glb_container(std::string json_str, std::vector<uint8_t> bin) {
    while ((json_str.size() % 4u) != 0u) json_str.push_back(' ');
    while ((bin.size() % 4u) != 0u) bin.push_back(0u);

    const uint32_t total_len = 12u + 8u + static_cast<uint32_t>(json_str.size()) +
                               (bin.empty() ? 0u : (8u + static_cast<uint32_t>(bin.size())));
    std::vector<uint8_t> out;
    out.reserve(total_len);
    push_le32(out, stratum::assets::kGlbMagic);
    push_le32(out, stratum::assets::kGlbVersion2);
    push_le32(out, total_len);

    push_le32(out, static_cast<uint32_t>(json_str.size()));
    push_le32(out, stratum::assets::kGlbChunkTypeJson);
    out.insert(out.end(), json_str.begin(), json_str.end());

    if (!bin.empty()) {
        push_le32(out, static_cast<uint32_t>(bin.size()));
        push_le32(out, stratum::assets::kGlbChunkTypeBin);
        out.insert(out.end(), bin.begin(), bin.end());
    }
    return out;
}

void write_bytes(const fs::path& p, const std::vector<uint8_t>& bytes) {
    fs::create_directories(p.parent_path());
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    ofs.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
}

void write_text(const fs::path& p, std::string_view text) {
    fs::create_directories(p.parent_path());
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
}

struct BinBuilder {
    std::vector<uint8_t> buf;
    struct BV { size_t offset; size_t length; };
    std::vector<BV> views;

    size_t append(const void* data, size_t len) {
        while ((buf.size() % 4u) != 0u) buf.push_back(0u);
        const size_t off = buf.size();
        const auto* ptr = static_cast<const uint8_t*>(data);
        buf.insert(buf.end(), ptr, ptr + len);
        views.push_back(BV{off, len});
        return views.size() - 1u;
    }
};

// Builds a rich multi-primitive, hierarchical, textured, lit, camera-equipped binary GLB
std::vector<uint8_t> build_rich_test_glb(float y_shift = 0.0f) {
    BinBuilder bb;

    // Primitive 0: quad on XY plane (no normals, no tangents -> tests generation!)
    const float pos0[] = {
        -1.0f, -1.0f + y_shift, 0.0f,
         1.0f, -1.0f + y_shift, 0.0f,
         1.0f,  1.0f + y_shift, 0.0f,
        -1.0f,  1.0f + y_shift, 0.0f,
    };
    const float uv0[] = {
        0.0f, 0.0f,
        1.0f, 0.0f,
        1.0f, 1.0f,
        0.0f, 1.0f,
    };
    const uint16_t idx0[] = {0, 1, 2, 0, 2, 3};

    // Primitive 1: triangle offset in +Z
    const float pos1[] = {
        -0.5f, 0.0f, 0.5f,
         0.5f, 0.0f, 0.5f,
         0.0f, 1.0f, 0.5f,
    };
    const uint16_t idx1[] = {0, 1, 2};

    const size_t bv_pos0 = bb.append(pos0, sizeof(pos0));
    const size_t bv_uv0  = bb.append(uv0, sizeof(uv0));
    const size_t bv_idx0 = bb.append(idx0, sizeof(idx0));
    const size_t bv_pos1 = bb.append(pos1, sizeof(pos1));
    const size_t bv_idx1 = bb.append(idx1, sizeof(idx1));

    // Embedded PNG images:
    // 0: albedo (8x8 sRGB)
    // 1: normal (8x8 linear flat tangent +Z = 128,128,255)
    // 2: occlusion (4x4 -> tests bilinear upsampling to 8x8 ORM! R=128)
    // 3: metallicRoughness (8x8 -> G=180 roughness, B=64 metallic)
    // 4: emissive (8x8 sRGB)
    const auto png_albedo = make_solid_png(8, 8, 220, 140, 60, 255);
    const auto png_normal = make_solid_png(8, 8, 128, 128, 255, 255);
    const auto png_occ    = make_solid_png(4, 4, 128, 0, 0, 255);
    const auto png_mr     = make_solid_png(8, 8, 255, 180, 64, 255);
    const auto png_emis   = make_solid_png(8, 8, 30, 180, 240, 255);

    const size_t bv_img0 = bb.append(png_albedo.data(), png_albedo.size());
    const size_t bv_img1 = bb.append(png_normal.data(), png_normal.size());
    const size_t bv_img2 = bb.append(png_occ.data(), png_occ.size());
    const size_t bv_img3 = bb.append(png_mr.data(), png_mr.size());
    const size_t bv_img4 = bb.append(png_emis.data(), png_emis.size());

    // Build parent node 4x4 column-major matrix: T(1, 2, -3) * Ry(45 deg) * S(1.5, 1.0, 2.0)
    const stratum::Mat4 parent_m = stratum::Mat4::trs(
        stratum::Vec3(1.0f, 2.0f, -3.0f),
        stratum::Quat::from_euler_xyz(0.0f, stratum::radians(45.0f), 0.0f),
        stratum::Vec3(1.5f, 1.0f, 2.0f));
    const float* pm = &parent_m.cols[0].x;

    // Camera rotation (-20 deg pitch around X)
    const stratum::Quat cam_q = stratum::Quat::from_euler_xyz(stratum::radians(-20.0f), 0.0f, 0.0f);
    // Sun rotation (-45 deg pitch, 30 deg yaw)
    const stratum::Quat sun_q = stratum::Quat::from_euler_xyz(stratum::radians(-45.0f), stratum::radians(30.0f), 0.0f);

    std::ostringstream js;
    js << "{\n"
       << "  \"asset\": { \"version\": \"2.0\", \"generator\": \"StratumTest\" },\n"
       << "  \"extensionsUsed\": [\"KHR_lights_punctual\", \"KHR_materials_emissive_strength\"],\n"
       << "  \"scene\": 0,\n"
       << "  \"scenes\": [{ \"name\": \"RichBlenderScene\", \"nodes\": [0, 2, 3, 4, 5] }],\n"
       << "  \"nodes\": [\n"
       << "    { \"name\": \"Assembly\", \"matrix\": [";
    for (int i = 0; i < 16; ++i) {
        if (i > 0) js << ",";
        js << pm[i];
    }
    js << "], \"children\": [1] },\n"
       << "    { \"name\": \"MultiPart\", \"translation\": [2, 1, -1], \"scale\": [0.5, 0.75, 1.25], \"mesh\": 0 },\n"
       << "    { \"name\": \"HeroCamNode\", \"translation\": [0, 4, 8], \"rotation\": ["
       << cam_q.x << "," << cam_q.y << "," << cam_q.z << "," << cam_q.w << "], \"camera\": 0 },\n"
       << "    { \"name\": \"KeySunNode\", \"rotation\": ["
       << sun_q.x << "," << sun_q.y << "," << sun_q.z << "," << sun_q.w
       << "], \"extensions\": { \"KHR_lights_punctual\": { \"light\": 0 } } },\n"
       << "    { \"name\": \"FillLampNode\", \"translation\": [3, 2.5, 1], "
       << "\"extensions\": { \"KHR_lights_punctual\": { \"light\": 1 } } },\n"
       << "    { \"name\": \"StageSpotNode\", \"translation\": [-2, 5, 2], \"rotation\": ["
       << cam_q.x << "," << cam_q.y << "," << cam_q.z << "," << cam_q.w
       << "], \"extensions\": { \"KHR_lights_punctual\": { \"light\": 2 } } }\n"
       << "  ],\n"
       << "  \"cameras\": [\n"
       << "    { \"name\": \"HeroCam\", \"type\": \"perspective\", \"perspective\": "
       << "{ \"yfov\": " << stratum::radians(50.0f) << ", \"znear\": 0.2, \"zfar\": 250.0, \"aspectRatio\": 1.7777 } }\n"
       << "  ],\n"
       << "  \"extensions\": {\n"
       << "    \"KHR_lights_punctual\": {\n"
       << "      \"lights\": [\n"
       << "        { \"name\": \"KeySun\", \"type\": \"directional\", \"color\": [1.0, 0.95, 0.85], \"intensity\": 4.2 },\n"
       << "        { \"name\": \"FillLamp\", \"type\": \"point\", \"color\": [0.4, 0.7, 1.0], \"intensity\": 12.0, \"range\": 15.0 },\n"
       << "        { \"name\": \"StageSpot\", \"type\": \"spot\", \"color\": [1.0, 0.5, 0.2], \"intensity\": 20.0, \"range\": 25.0, "
       << "\"spot\": { \"innerConeAngle\": " << stratum::radians(15.0f) << ", \"outerConeAngle\": " << stratum::radians(35.0f) << " } }\n"
       << "      ]\n"
       << "    }\n"
       << "  },\n"
       << "  \"meshes\": [\n"
       << "    {\n"
       << "      \"name\": \"DualMesh\",\n"
       << "      \"primitives\": [\n"
       << "        { \"attributes\": { \"POSITION\": 0, \"TEXCOORD_0\": 1 }, \"indices\": 2, \"material\": 0 },\n"
       << "        { \"attributes\": { \"POSITION\": 3 }, \"indices\": 4, \"material\": 1 }\n"
       << "      ]\n"
       << "    }\n"
       << "  ],\n"
       << "  \"materials\": [\n"
       << "    {\n"
       << "      \"name\": \"MaskedMetal\",\n"
       << "      \"pbrMetallicRoughness\": {\n"
       << "        \"baseColorFactor\": [0.9, 0.8, 0.7, 1.0],\n"
       << "        \"metallicFactor\": 0.7,\n"
       << "        \"roughnessFactor\": 0.4,\n"
       << "        \"baseColorTexture\": { \"index\": 0 },\n"
       << "        \"metallicRoughnessTexture\": { \"index\": 3 }\n"
       << "      },\n"
       << "      \"normalTexture\": { \"index\": 1, \"scale\": 1.0 },\n"
       << "      \"occlusionTexture\": { \"index\": 2, \"strength\": 0.5 },\n"
       << "      \"emissiveTexture\": { \"index\": 4 },\n"
       << "      \"emissiveFactor\": [0.2, 0.4, 0.8],\n"
       << "      \"extensions\": { \"KHR_materials_emissive_strength\": { \"emissiveStrength\": 2.0 } },\n"
       << "      \"alphaMode\": \"MASK\",\n"
       << "      \"alphaCutoff\": 0.35,\n"
       << "      \"doubleSided\": true\n"
       << "    },\n"
       << "    {\n"
       << "      \"name\": \"GlassBlend\",\n"
       << "      \"pbrMetallicRoughness\": { \"baseColorFactor\": [0.2, 0.6, 0.9, 0.5], \"metallicFactor\": 0.0, \"roughnessFactor\": 0.15 },\n"
       << "      \"alphaMode\": \"BLEND\",\n"
       << "      \"doubleSided\": false\n"
       << "    }\n"
       << "  ],\n"
       << "  \"textures\": [\n"
       << "    { \"source\": 0 }, { \"source\": 1 }, { \"source\": 2 }, { \"source\": 3 }, { \"source\": 4 }\n"
       << "  ],\n"
       << "  \"images\": [\n"
       << "    { \"name\": \"albedo\", \"bufferView\": " << bv_img0 << ", \"mimeType\": \"image/png\" },\n"
       << "    { \"name\": \"normal\", \"bufferView\": " << bv_img1 << ", \"mimeType\": \"image/png\" },\n"
       << "    { \"name\": \"occ\",    \"bufferView\": " << bv_img2 << ", \"mimeType\": \"image/png\" },\n"
       << "    { \"name\": \"mr\",     \"bufferView\": " << bv_img3 << ", \"mimeType\": \"image/png\" },\n"
       << "    { \"name\": \"emis\",   \"bufferView\": " << bv_img4 << ", \"mimeType\": \"image/png\" }\n"
       << "  ],\n"
       << "  \"buffers\": [{ \"byteLength\": " << bb.buf.size() << " }],\n"
       << "  \"bufferViews\": [\n";
    for (size_t i = 0; i < bb.views.size(); ++i) {
        if (i > 0) js << ",\n";
        js << "    { \"buffer\": 0, \"byteOffset\": " << bb.views[i].offset
           << ", \"byteLength\": " << bb.views[i].length << " }";
    }
    js << "\n  ],\n"
       << "  \"accessors\": [\n"
       << "    { \"bufferView\": " << bv_pos0 << ", \"componentType\": 5126, \"count\": 4, \"type\": \"VEC3\" },\n"
       << "    { \"bufferView\": " << bv_uv0  << ", \"componentType\": 5126, \"count\": 4, \"type\": \"VEC2\" },\n"
       << "    { \"bufferView\": " << bv_idx0 << ", \"componentType\": 5123, \"count\": 6, \"type\": \"SCALAR\" },\n"
       << "    { \"bufferView\": " << bv_pos1 << ", \"componentType\": 5126, \"count\": 3, \"type\": \"VEC3\" },\n"
       << "    { \"bufferView\": " << bv_idx1 << ", \"componentType\": 5123, \"count\": 3, \"type\": \"SCALAR\" }\n"
       << "  ]\n"
       << "}\n";

    return pack_glb_container(js.str(), bb.buf);
}

// Writes an external-.bin + base64-data-URI .gltf with skin + animation clip
void write_skinned_external_gltf(const fs::path& gltf_path, float roughness_factor, float tip_y) {
    BinBuilder bb;
    const float pos[] = {
        -0.5f, 0.0f, 0.0f,
         0.5f, 0.0f, 0.0f,
         0.0f, tip_y, 0.0f,
    };
    const float nrm[] = {
        0.0f, 0.0f, 1.0f,
        0.0f, 0.0f, 1.0f,
        0.0f, 0.0f, 1.0f,
    };
    const float uv[] = {0.0f, 0.0f, 1.0f, 0.0f, 0.5f, 1.0f};
    const uint8_t joints[] = {0, 0, 0, 0,  0, 0, 0, 0,  1, 0, 0, 0};
    const float weights[] = {
        1.0f, 0.0f, 0.0f, 0.0f,
        1.0f, 0.0f, 0.0f, 0.0f,
        1.0f, 0.0f, 0.0f, 0.0f,
    };
    const uint16_t idx[] = {0, 1, 2};
    const float ibm[32] = {
        1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1,
        1,0,0,0, 0,1,0,0, 0,0,1,0, 0,-0.5f,0,1
    };
    const float anim_t[] = {0.0f, 1.0f};
    const float anim_r[] = {0,0,0,1, 0,0.3826834f,0,0.9238795f};

    const size_t bv_pos = bb.append(pos, sizeof(pos));
    const size_t bv_nrm = bb.append(nrm, sizeof(nrm));
    const size_t bv_uv  = bb.append(uv, sizeof(uv));
    const size_t bv_jnt = bb.append(joints, sizeof(joints));
    const size_t bv_wgt = bb.append(weights, sizeof(weights));
    const size_t bv_idx = bb.append(idx, sizeof(idx));
    const size_t bv_ibm = bb.append(ibm, sizeof(ibm));
    const size_t bv_at  = bb.append(anim_t, sizeof(anim_t));
    const size_t bv_ar  = bb.append(anim_r, sizeof(anim_r));

    const std::string bin_name = gltf_path.stem().string() + ".bin";
    write_bytes(gltf_path.parent_path() / bin_name, bb.buf);

    const std::string alb_uri = "data:image/png;base64," + base64_encode(make_solid_png(8, 8, 80, 180, 230, 255));
    const std::string nrm_uri = "data:image/png;base64," + base64_encode(make_solid_png(8, 8, 128, 128, 255, 255));
    const std::string mr_uri  = "data:image/png;base64," + base64_encode(make_solid_png(8, 8, 255, 110, 200, 255));

    std::ostringstream js;
    js << "{\n"
       << "  \"asset\": { \"version\": \"2.0\" },\n"
       << "  \"scene\": 0,\n"
       << "  \"scenes\": [{ \"name\": \"RiggedHero\", \"nodes\": [0, 1] }],\n"
       << "  \"nodes\": [\n"
       << "    { \"name\": \"HeroMesh\", \"mesh\": 0, \"skin\": 0 },\n"
       << "    { \"name\": \"RootBone\", \"children\": [2] },\n"
       << "    { \"name\": \"TipBone\", \"translation\": [0, 0.5, 0] }\n"
       << "  ],\n"
       << "  \"skins\": [{ \"joints\": [1, 2], \"inverseBindMatrices\": 6 }],\n"
       << "  \"animations\": [{\n"
       << "    \"name\": \"Idle\",\n"
       << "    \"samplers\": [{ \"input\": 7, \"output\": 8, \"interpolation\": \"LINEAR\" }],\n"
       << "    \"channels\": [{ \"sampler\": 0, \"target\": { \"node\": 2, \"path\": \"rotation\" } }]\n"
       << "  }],\n"
       << "  \"meshes\": [{\n"
       << "    \"name\": \"HeroTri\",\n"
       << "    \"primitives\": [{\n"
       << "      \"attributes\": { \"POSITION\": 0, \"NORMAL\": 1, \"TEXCOORD_0\": 2, \"JOINTS_0\": 3, \"WEIGHTS_0\": 4 },\n"
       << "      \"indices\": 5,\n"
       << "      \"material\": 0\n"
       << "    }]\n"
       << "  }],\n"
       << "  \"materials\": [{\n"
       << "    \"name\": \"HeroMat\",\n"
       << "    \"pbrMetallicRoughness\": {\n"
       << "      \"baseColorFactor\": [1, 1, 1, 1],\n"
       << "      \"metallicFactor\": 0.8,\n"
       << "      \"roughnessFactor\": " << roughness_factor << ",\n"
       << "      \"baseColorTexture\": { \"index\": 0 },\n"
       << "      \"metallicRoughnessTexture\": { \"index\": 2 }\n"
       << "    },\n"
       << "    \"normalTexture\": { \"index\": 1 }\n"
       << "  }],\n"
       << "  \"textures\": [{ \"source\": 0 }, { \"source\": 1 }, { \"source\": 2 }],\n"
       << "  \"images\": [\n"
       << "    { \"uri\": \"" << alb_uri << "\" },\n"
       << "    { \"uri\": \"" << nrm_uri << "\" },\n"
       << "    { \"uri\": \"" << mr_uri << "\" }\n"
       << "  ],\n"
       << "  \"buffers\": [{ \"uri\": \"" << bin_name << "\", \"byteLength\": " << bb.buf.size() << " }],\n"
       << "  \"bufferViews\": [\n";
    for (size_t i = 0; i < bb.views.size(); ++i) {
        if (i > 0) js << ",\n";
        js << "    { \"buffer\": 0, \"byteOffset\": " << bb.views[i].offset
           << ", \"byteLength\": " << bb.views[i].length << " }";
    }
    js << "\n  ],\n"
       << "  \"accessors\": [\n"
       << "    { \"bufferView\": " << bv_pos << ", \"componentType\": 5126, \"count\": 3, \"type\": \"VEC3\" },\n"
       << "    { \"bufferView\": " << bv_nrm << ", \"componentType\": 5126, \"count\": 3, \"type\": \"VEC3\" },\n"
       << "    { \"bufferView\": " << bv_uv  << ", \"componentType\": 5126, \"count\": 3, \"type\": \"VEC2\" },\n"
       << "    { \"bufferView\": " << bv_jnt << ", \"componentType\": 5121, \"count\": 3, \"type\": \"VEC4\" },\n"
       << "    { \"bufferView\": " << bv_wgt << ", \"componentType\": 5126, \"count\": 3, \"type\": \"VEC4\" },\n"
       << "    { \"bufferView\": " << bv_idx << ", \"componentType\": 5123, \"count\": 3, \"type\": \"SCALAR\" },\n"
       << "    { \"bufferView\": " << bv_ibm << ", \"componentType\": 5126, \"count\": 2, \"type\": \"MAT4\" },\n"
       << "    { \"bufferView\": " << bv_at  << ", \"componentType\": 5126, \"count\": 2, \"type\": \"SCALAR\" },\n"
       << "    { \"bufferView\": " << bv_ar  << ", \"componentType\": 5126, \"count\": 2, \"type\": \"VEC4\" }\n"
       << "  ]\n"
       << "}\n";

    write_text(gltf_path, js.str());
}

} // namespace

STRATUM_TEST(glb_unpack_and_corrupt_rejection) {
    // 1. Truncated buffer
    const std::vector<uint8_t> tiny = {0x67, 0x6C, 0x54, 0x46};
    STRATUM_EXPECT_FALSE(stratum::assets::unpack_glb(tiny).has_value());

    // 2. Bad magic
    std::vector<uint8_t> bad_magic(32, 0u);
    STRATUM_EXPECT_FALSE(stratum::assets::unpack_glb(bad_magic).has_value());

    // 3. Unsupported version (v1)
    std::vector<uint8_t> v1;
    push_le32(v1, stratum::assets::kGlbMagic);
    push_le32(v1, 1u);
    push_le32(v1, 24u);
    push_le32(v1, 4u);
    push_le32(v1, stratum::assets::kGlbChunkTypeJson);
    v1.insert(v1.end(), {'{', '}', ' ', ' '});
    STRATUM_EXPECT_FALSE(stratum::assets::unpack_glb(v1).has_value());

    // 4. Chunk length integer overflow / exceeds total length
    std::vector<uint8_t> overflow;
    push_le32(overflow, stratum::assets::kGlbMagic);
    push_le32(overflow, 2u);
    push_le32(overflow, 24u);
    push_le32(overflow, 0xFFFFFFF0u);
    push_le32(overflow, stratum::assets::kGlbChunkTypeJson);
    overflow.insert(overflow.end(), {'{', '}', ' ', ' '});
    STRATUM_EXPECT_FALSE(stratum::assets::unpack_glb(overflow).has_value());

    // 5. Valid GLB header with missing JSON chunk (BIN only)
    std::vector<uint8_t> no_json;
    push_le32(no_json, stratum::assets::kGlbMagic);
    push_le32(no_json, 2u);
    push_le32(no_json, 24u);
    push_le32(no_json, 4u);
    push_le32(no_json, stratum::assets::kGlbChunkTypeBin);
    no_json.insert(no_json.end(), {1, 2, 3, 4});
    STRATUM_EXPECT_FALSE(stratum::assets::unpack_glb(no_json).has_value());

    // 6. Corrupt JSON & out-of-bounds index inside glTF
    STRATUM_EXPECT_FALSE(stratum::assets::parse_gltf_scene("{not valid json").has_value());
    STRATUM_EXPECT_FALSE(stratum::assets::parse_gltf_scene(
        R"({"asset":{"version":"2.0"},"buffers":[{"byteLength":12}],"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":12}],"accessors":[{"bufferView":0,"componentType":5126,"count":10,"type":"VEC3"}]})").has_value());

    // 7. Verifier regression: huge/negative/non-integer doubles in buffer/bufferView/accessor MUST fail cleanly without UB!
    const std::string bin_b64 = "data:application/octet-stream;base64," + base64_encode(std::vector<uint8_t>(32, 0u));
    // Huge byteLength (1e30 -> float-cast-overflow UB if unchecked!)
    STRATUM_EXPECT_FALSE(stratum::assets::parse_gltf_scene(
        "{\"asset\":{\"version\":\"2.0\"},\"buffers\":[{\"uri\":\"" + bin_b64 + "\",\"byteLength\":1e30}]}").has_value());
    // Negative byteLength (-10)
    STRATUM_EXPECT_FALSE(stratum::assets::parse_gltf_scene(
        "{\"asset\":{\"version\":\"2.0\"},\"buffers\":[{\"uri\":\"" + bin_b64 + "\",\"byteLength\":-10}]}").has_value());
    // Non-integer byteLength (12.5)
    STRATUM_EXPECT_FALSE(stratum::assets::parse_gltf_scene(
        "{\"asset\":{\"version\":\"2.0\"},\"buffers\":[{\"uri\":\"" + bin_b64 + "\",\"byteLength\":12.5}]}").has_value());
    // Huge / negative bufferView byteOffset & byteStride
    STRATUM_EXPECT_FALSE(stratum::assets::parse_gltf_scene(
        "{\"asset\":{\"version\":\"2.0\"},\"buffers\":[{\"uri\":\"" + bin_b64 + "\",\"byteLength\":32}],"
        "\"bufferViews\":[{\"buffer\":0,\"byteOffset\":1e30,\"byteLength\":12}]}").has_value());
    STRATUM_EXPECT_FALSE(stratum::assets::parse_gltf_scene(
        "{\"asset\":{\"version\":\"2.0\"},\"buffers\":[{\"uri\":\"" + bin_b64 + "\",\"byteLength\":32}],"
        "\"bufferViews\":[{\"buffer\":0,\"byteOffset\":-4,\"byteLength\":12}]}").has_value());
    STRATUM_EXPECT_FALSE(stratum::assets::parse_gltf_scene(
        "{\"asset\":{\"version\":\"2.0\"},\"buffers\":[{\"uri\":\"" + bin_b64 + "\",\"byteLength\":32}],"
        "\"bufferViews\":[{\"buffer\":0,\"byteOffset\":0,\"byteLength\":12,\"byteStride\":-4}]}").has_value());
    // Negative / huge accessor count & byteOffset
    STRATUM_EXPECT_FALSE(stratum::assets::parse_gltf_scene(
        "{\"asset\":{\"version\":\"2.0\"},\"buffers\":[{\"uri\":\"" + bin_b64 + "\",\"byteLength\":32}],"
        "\"bufferViews\":[{\"buffer\":0,\"byteOffset\":0,\"byteLength\":32}],"
        "\"accessors\":[{\"bufferView\":0,\"componentType\":5126,\"count\":-1,\"type\":\"VEC3\"}],"
        "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0}}]}]}").has_value());
    STRATUM_EXPECT_FALSE(stratum::assets::parse_gltf_scene(
        "{\"asset\":{\"version\":\"2.0\"},\"buffers\":[{\"uri\":\"" + bin_b64 + "\",\"byteLength\":32}],"
        "\"bufferViews\":[{\"buffer\":0,\"byteOffset\":0,\"byteLength\":32}],"
        "\"accessors\":[{\"bufferView\":0,\"byteOffset\":1e30,\"componentType\":5126,\"count\":1,\"type\":\"VEC3\"}],"
        "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0}}]}]}").has_value());

    // 8. Verifier regression: external URI path traversal (../, %2e%2e/, absolute path) MUST be rejected!
    TempDir tmp("gltf_corrupt");
    const fs::path secret_bin = tmp.path / "secret.bin";
    const fs::path secret_png = tmp.path / "secret.png";
    const fs::path sandbox_dir = tmp.path / "sandbox";
    fs::create_directories(sandbox_dir);
    write_bytes(secret_bin, std::vector<uint8_t>(32, 0xABu));
    write_bytes(secret_png, make_solid_png(4, 4, 255, 0, 0, 255));

    // Parent traversal in buffer URI
    STRATUM_EXPECT_FALSE(stratum::assets::parse_gltf_scene(
        R"({"asset":{"version":"2.0"},"buffers":[{"uri":"../secret.bin","byteLength":32}]})",
        sandbox_dir).has_value());
    // Percent-encoded parent traversal in buffer URI
    STRATUM_EXPECT_FALSE(stratum::assets::parse_gltf_scene(
        R"({"asset":{"version":"2.0"},"buffers":[{"uri":"%2e%2e/secret.bin","byteLength":32}]})",
        sandbox_dir).has_value());
    // Absolute path in buffer URI
    STRATUM_EXPECT_FALSE(stratum::assets::parse_gltf_scene(
        "{\"asset\":{\"version\":\"2.0\"},\"buffers\":[{\"uri\":\"" + secret_bin.generic_string() + "\",\"byteLength\":32}]}",
        sandbox_dir).has_value());
    // Parent traversal, %2e%2e, and absolute path in image URI
    STRATUM_EXPECT_FALSE(stratum::assets::parse_gltf_scene(
        R"({"asset":{"version":"2.0"},"images":[{"uri":"../secret.png"}]})",
        sandbox_dir).has_value());
    STRATUM_EXPECT_FALSE(stratum::assets::parse_gltf_scene(
        R"({"asset":{"version":"2.0"},"images":[{"uri":"%2e%2e/secret.png"}]})",
        sandbox_dir).has_value());
    STRATUM_EXPECT_FALSE(stratum::assets::parse_gltf_scene(
        "{\"asset\":{\"version\":\"2.0\"},\"images\":[{\"uri\":\"" + secret_png.generic_string() + "\"}]}",
        sandbox_dir).has_value());

    // 9. Missing/corrupt file on import
    const fs::path bad_glb = tmp.path / "bad.glb";
    write_bytes(bad_glb, overflow);
    STRATUM_EXPECT_FALSE(stratum::scene::import_gltf_asset(bad_glb).has_value());
    STRATUM_EXPECT_FALSE(stratum::scene::import_gltf_asset(tmp.path / "missing.glb").has_value());

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(quat_euler_roundtrip_and_matrix_decomposition) {
    const std::array<stratum::Float3, 5> angles = {{
        {0.0f, 0.0f, 0.0f},
        {25.0f, -40.0f, 15.0f},
        {-60.0f, 35.0f, 120.0f},
        {30.0f, 90.0f, 0.0f},   // +90 gimbal lock
        {-20.0f, -90.0f, 0.0f}, // -90 gimbal lock
    }};

    for (const auto& deg : angles) {
        const stratum::Quat q_orig = stratum::Quat::from_euler_xyz(
            stratum::radians(deg.x), stratum::radians(deg.y), stratum::radians(deg.z));
        const stratum::Float3 recovered = stratum::assets::quat_to_euler_xyz_deg(q_orig);
        const stratum::Quat q_rt = stratum::Quat::from_euler_xyz(
            stratum::radians(recovered.x), stratum::radians(recovered.y), stratum::radians(recovered.z));

        // Quaternions q and -q represent the identical 3D rotation
        const float dot_q = std::abs(q_orig.x * q_rt.x + q_orig.y * q_rt.y +
                                     q_orig.z * q_rt.z + q_orig.w * q_rt.w);
        STRATUM_EXPECT_NEAR(dot_q, 1.0f, 1e-4f);
    }

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(glb_full_scene_import_hierarchy_pbr_orm_cameras_lights) {
    TempDir tmp("gltf_full_scene");
    const fs::path glb_path = tmp.path / "source" / "RichAsset.glb";
    const fs::path out_dir = tmp.path / "imported";
    write_bytes(glb_path, build_rich_test_glb());

    stratum::scene::GltfImportOptions opts{};
    opts.out_dir = out_dir;
    opts.target = stratum::scene::GltfImportTarget::Scene;
    opts.asset_name = "RichScene";
    opts.compression = stratum::assets::TextureCompression::None;

    auto imp = stratum::scene::import_gltf_asset(glb_path, opts);
    STRATUM_EXPECT_TRUE(imp.has_value());
    if (!imp) return;

    STRATUM_EXPECT_FALSE(imp->was_reimport);
    STRATUM_EXPECT_EQ(imp->output_path, out_dir / "RichScene.stscene");
    STRATUM_EXPECT_TRUE(imp->output_uuid.is_valid());
    STRATUM_EXPECT_EQ(imp->mesh_count, 2u);     // 2 primitives in DualMesh
    STRATUM_EXPECT_EQ(imp->texture_count, 4u);  // albedo + normal + emissive + packed ORM!
    STRATUM_EXPECT_EQ(imp->camera_count, 1u);
    STRATUM_EXPECT_EQ(imp->light_count, 3u);    // directional + point + spot
    STRATUM_EXPECT_EQ(imp->entity_count, 4u);   // Assembly, MultiPart, MultiPart_prim0, MultiPart_prim1

    // Load & validate emitted schema v2 .stscene
    auto doc = stratum::scene::load_stscene(imp->output_path);
    STRATUM_EXPECT_TRUE(doc.has_value());
    if (!doc) return;
    STRATUM_EXPECT_EQ(doc->schema_version, stratum::scene::kCurrentSceneSchemaVersion);
    STRATUM_EXPECT_TRUE(stratum::scene::validate_scene(*doc).has_value());

    // Verify camera & KHR_lights_punctual lights
    STRATUM_EXPECT_EQ(doc->cameras.size(), 1u);
    STRATUM_EXPECT_EQ(doc->cameras[0].name, std::string("HeroCam"));
    STRATUM_EXPECT_NEAR(doc->cameras[0].pos.y, 4.0f, 1e-4f);
    STRATUM_EXPECT_NEAR(doc->cameras[0].pos.z, 8.0f, 1e-4f);
    STRATUM_EXPECT_NEAR(doc->cameras[0].fov, 50.0f, 1e-3f);
    STRATUM_EXPECT_NEAR(doc->cameras[0].near_z, 0.2f, 1e-4f);
    STRATUM_EXPECT_NEAR(doc->cameras[0].far_z, 250.0f, 1e-3f);
    STRATUM_EXPECT_TRUE(doc->cameras[0].primary);

    STRATUM_EXPECT_EQ(doc->lights.size(), 3u);
    STRATUM_EXPECT_EQ(doc->lights[0].type, std::string("directional"));
    STRATUM_EXPECT_NEAR(doc->lights[0].intensity, 4.2f, 1e-4f);
    STRATUM_EXPECT_EQ(doc->lights[1].type, std::string("point"));
    STRATUM_EXPECT_NEAR(doc->lights[1].pos.x, 3.0f, 1e-4f);
    STRATUM_EXPECT_NEAR(doc->lights[1].range, 15.0f, 1e-4f);
    STRATUM_EXPECT_EQ(doc->lights[2].type, std::string("spot"));
    STRATUM_EXPECT_NEAR(doc->lights[2].inner_cone_deg, 15.0f, 1e-2f);
    STRATUM_EXPECT_NEAR(doc->lights[2].outer_cone_deg, 35.0f, 1e-2f);

    // Map entities by name and check hierarchy, matrix decomposition, materials & generated tangents
    std::unordered_map<std::string, const stratum::scene::SceneEntity*> by_name;
    for (const auto& e : doc->entities) {
        STRATUM_EXPECT_TRUE(e.id.is_valid());
        by_name.emplace(e.name, &e);
    }
    STRATUM_EXPECT_TRUE(by_name.contains("Assembly"));
    STRATUM_EXPECT_TRUE(by_name.contains("MultiPart"));
    STRATUM_EXPECT_TRUE(by_name.contains("MultiPart_prim0"));
    STRATUM_EXPECT_TRUE(by_name.contains("MultiPart_prim1"));

    const auto* assembly = by_name["Assembly"];
    STRATUM_EXPECT_NEAR(assembly->pos.x, 1.0f, 1e-4f);
    STRATUM_EXPECT_NEAR(assembly->pos.y, 2.0f, 1e-4f);
    STRATUM_EXPECT_NEAR(assembly->pos.z, -3.0f, 1e-4f);
    STRATUM_EXPECT_NEAR(assembly->rot.y, 45.0f, 1e-2f);
    STRATUM_EXPECT_NEAR(assembly->scale.x, 1.5f, 1e-4f);
    STRATUM_EXPECT_NEAR(assembly->scale.z, 2.0f, 1e-4f);

    const auto* mp = by_name["MultiPart"];
    STRATUM_EXPECT_EQ(mp->parent, std::string("Assembly"));
    const auto* prim0 = by_name["MultiPart_prim0"];
    const auto* prim1 = by_name["MultiPart_prim1"];
    STRATUM_EXPECT_EQ(prim0->parent, std::string("MultiPart"));
    STRATUM_EXPECT_EQ(prim1->parent, std::string("MultiPart"));

    // Verify Material 0 (MaskedMetal + KHR_materials_emissive_strength + ORM)
    STRATUM_EXPECT_TRUE(prim0->material.has_value());
    STRATUM_EXPECT_NEAR(prim0->material->metallic, 0.0f, 1e-4f); // the factor 0.7 is part of the ORM texture
    STRATUM_EXPECT_NEAR(prim0->material->roughness, 0.4f, 1e-4f);
    STRATUM_EXPECT_NEAR(prim0->material->emissive, 1.6f, 1e-4f); // 0.8 * 2.0
    STRATUM_EXPECT_TRUE((prim0->material->flags & stratum::assets::kMaterialFlagAlphaMask) != 0u);
    STRATUM_EXPECT_TRUE((prim0->material->flags & stratum::assets::kMaterialFlagDoubleSided) != 0u);
    STRATUM_EXPECT_FALSE(prim0->material->albedo_tex.empty());
    STRATUM_EXPECT_FALSE(prim0->material->normal_tex.empty());
    STRATUM_EXPECT_FALSE(prim0->material->orm_tex.empty());
    STRATUM_EXPECT_FALSE(prim0->material->emissive_tex.empty());

    // Verify Material 1 (GlassBlend)
    STRATUM_EXPECT_TRUE(prim1->material.has_value());
    STRATUM_EXPECT_TRUE((prim1->material->flags & stratum::assets::kMaterialFlagAlphaBlend) != 0u);
    STRATUM_EXPECT_NEAR(prim1->material->albedo.w, 0.5f, 1e-4f);

    // Inspect cooked ORM .sttex: MUST be linear 8x8 with [R~=192 (AO 128 @ strength 0.5), G=180, B=64 * 0.7, A=255]
    auto orm_tex = stratum::assets::load_sttex(out_dir / prim0->material->orm_tex);
    STRATUM_EXPECT_TRUE(orm_tex.has_value());
    if (orm_tex) {
        STRATUM_EXPECT_FALSE(orm_tex->srgb);
        STRATUM_EXPECT_EQ(orm_tex->width, 8u);
        STRATUM_EXPECT_EQ(orm_tex->height, 8u);
        STRATUM_EXPECT_EQ(orm_tex->format, stratum::assets::TextureFormat::RGBA8);
        STRATUM_EXPECT_TRUE(std::abs(static_cast<int>(orm_tex->rgba8[0]) - 192) <= 1);
        STRATUM_EXPECT_EQ(orm_tex->rgba8[1], 180u);
        STRATUM_EXPECT_EQ(orm_tex->rgba8[2], 45u);
        STRATUM_EXPECT_EQ(orm_tex->rgba8[3], 255u);
    }

    // Verify albedo & emissive are sRGB, normal is linear
    auto alb_tex = stratum::assets::load_sttex(out_dir / prim0->material->albedo_tex);
    auto nrm_tex = stratum::assets::load_sttex(out_dir / prim0->material->normal_tex);
    auto emi_tex = stratum::assets::load_sttex(out_dir / prim0->material->emissive_tex);
    STRATUM_EXPECT_TRUE(alb_tex && alb_tex->srgb);
    STRATUM_EXPECT_TRUE(emi_tex && emi_tex->srgb);
    STRATUM_EXPECT_TRUE(nrm_tex && !nrm_tex->srgb);

    // Verify cooked .stmesh generated unit normals (+Z) and orthonormal tangents (+X)
    auto cooked_mesh0 = stratum::assets::load_stmesh(out_dir / prim0->mesh);
    STRATUM_EXPECT_TRUE(cooked_mesh0.has_value());
    if (cooked_mesh0) {
        STRATUM_EXPECT_EQ(cooked_mesh0->vertices.size(), 4u);
        STRATUM_EXPECT_EQ(cooked_mesh0->indices.size(), 6u);
        for (const auto& v : cooked_mesh0->vertices) {
            const stratum::Vec3 n(stratum::assets::decode_oct_snorm16x2(v.normal_oct));
            const stratum::Vec3 t(stratum::assets::decode_oct_snorm16x2(v.tangent_oct));
            STRATUM_EXPECT_NEAR(stratum::length(n), 1.0f, 1e-2f);
            STRATUM_EXPECT_NEAR(stratum::length(t), 1.0f, 1e-2f);
            STRATUM_EXPECT_NEAR(stratum::dot(n, t), 0.0f, 2e-2f);
            STRATUM_EXPECT_TRUE(n.z > 0.98f);
        }
    }

    // Instantiate directly into ECS World + AssetRegistry (CPU-only) and verify zero leaks
    {
        stratum::ecs::World world;
        stratum::assets::AssetRegistry registry;
        auto emap = stratum::scene::instantiate_scene(*doc, world, registry, out_dir);
        STRATUM_EXPECT_TRUE(emap.has_value());
        STRATUM_EXPECT_EQ(emap->entities.size(), 4u);
        STRATUM_EXPECT_EQ(emap->cameras.size(), 1u);
        STRATUM_EXPECT_EQ(emap->lights.size(), 3u);
    }

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(gltf_external_bin_prefab_compression_skin_and_reimport_stability) {
    TempDir tmp("gltf_prefab_reimport");
    const fs::path src_gltf = tmp.path / "source" / "HeroRig.gltf";
    const fs::path out_dir = tmp.path / "project";

    write_skinned_external_gltf(src_gltf, 0.35f, 1.0f);

    stratum::scene::GltfImportOptions opts{};
    opts.out_dir = out_dir;
    opts.target = stratum::scene::GltfImportTarget::Prefab;
    opts.asset_name = "HeroRig";
    opts.compression = stratum::assets::TextureCompression::BC3;

    // 1. Initial import as reusable .stprefab with BC3/BC5 compression + skeleton rig copy
    auto imp1 = stratum::scene::import_gltf_asset(src_gltf, opts);
    STRATUM_EXPECT_TRUE(imp1.has_value());
    if (!imp1) return;

    STRATUM_EXPECT_FALSE(imp1->was_reimport);
    STRATUM_EXPECT_EQ(imp1->output_path, out_dir / "HeroRig.stprefab");
    STRATUM_EXPECT_EQ(imp1->skin_count, 1u);
    STRATUM_EXPECT_EQ(imp1->animation_count, 1u);
    STRATUM_EXPECT_FALSE(imp1->skeleton_files.empty());

    auto pref1 = stratum::scene::load_stprefab(imp1->output_path);
    STRATUM_EXPECT_TRUE(pref1.has_value());
    if (!pref1) return;
    STRATUM_EXPECT_EQ(pref1->schema_version, stratum::scene::kCurrentSceneSchemaVersion);
    STRATUM_EXPECT_TRUE(stratum::scene::validate_prefab(*pref1).has_value());

    // Locate HeroMesh entity & verify skeleton + compressed BC3/BC5 .sttex formats
    const stratum::scene::SceneEntity* hero1 = nullptr;
    for (const auto& e : pref1->entities) {
        if (e.name == "HeroMesh") hero1 = &e;
    }
    STRATUM_EXPECT_TRUE(hero1 != nullptr);
    if (!hero1) return;
    STRATUM_EXPECT_TRUE(hero1->id.is_valid());
    STRATUM_EXPECT_TRUE(hero1->skeleton.has_value());
    STRATUM_EXPECT_TRUE(fs::exists(out_dir / hero1->skeleton->uri));
    STRATUM_EXPECT_TRUE(hero1->material.has_value());

    auto alb1 = stratum::assets::load_sttex(out_dir / hero1->material->albedo_tex);
    auto orm1 = stratum::assets::load_sttex(out_dir / hero1->material->orm_tex);
    auto nrm1 = stratum::assets::load_sttex(out_dir / hero1->material->normal_tex);
    STRATUM_EXPECT_TRUE(alb1 && alb1->format == stratum::assets::TextureFormat::BC3 && alb1->srgb);
    STRATUM_EXPECT_TRUE(orm1 && orm1->format == stratum::assets::TextureFormat::BC3 && !orm1->srgb);
    STRATUM_EXPECT_TRUE(nrm1 && nrm1->format == stratum::assets::TextureFormat::BC5 && !nrm1->srgb);

    // Record .stmeta UUIDs and EntityIds before reimport
    stratum::assets::AssetDatabase db1;
    db1.set_scene_dependency_extractor([](const fs::path& p) { return stratum::scene::extract_scene_dependencies(p); });
    db1.set_prefab_dependency_extractor([](const fs::path& p) { return stratum::scene::extract_prefab_dependencies(p); });
    STRATUM_EXPECT_TRUE(db1.scan(out_dir, false).has_value());

    const auto* rig_rec1 = db1.find_by_path(out_dir / hero1->skeleton->uri);
    STRATUM_EXPECT_TRUE(rig_rec1 != nullptr);
    if (rig_rec1) {
        STRATUM_EXPECT_EQ(rig_rec1->type, stratum::assets::AssetType::Skeleton);
    }

    std::unordered_map<std::string, stratum::assets::AssetUuid> uuids_before;
    for (const auto* r : db1.list_all()) {
        uuids_before.emplace(r->rel_path, r->uuid);
    }
    const stratum::scene::EntityId hero_id_before = hero1->id;

    // Create a scene instancing HeroRig.stprefab with an EntityId-targeted metallic override!
    const fs::path main_scene = out_dir / "main.stscene";
    stratum::scene::SceneDocument sdoc{};
    sdoc.schema_version = stratum::scene::kCurrentSceneSchemaVersion;
    sdoc.name = "HeroShowcase";
    stratum::scene::ScenePrefabInstance pi{};
    pi.instance_id = stratum::scene::EntityId::from_path("HeroShowcase", "HeroInst");
    pi.name = "HeroInst";
    pi.prefab_uri = "HeroRig.stprefab";
    stratum::scene::PrefabOverride ov{};
    ov.target_local_id = hero_id_before;
    ov.target_path = "HeroMesh";
    ov.field_path = "material.metallic";
    ov.value = stratum::scene::JsonValue(0.12);
    pi.overrides.push_back(std::move(ov));
    sdoc.prefab_instances.push_back(std::move(pi));
    STRATUM_EXPECT_TRUE(stratum::scene::save_stscene(main_scene, sdoc).has_value());

    // 2. Edit source .gltf (roughness 0.35 -> 0.72, geometry tip_y 1.0 -> 1.8) and REIMPORT!
    write_skinned_external_gltf(src_gltf, 0.72f, 1.8f);
    auto imp2 = stratum::scene::import_gltf_asset(src_gltf, opts);
    STRATUM_EXPECT_TRUE(imp2.has_value());
    if (!imp2) return;
    STRATUM_EXPECT_TRUE(imp2->was_reimport);
    STRATUM_EXPECT_EQ(imp2->output_uuid, imp1->output_uuid);

    // Verify ALL .stmeta UUIDs and persistent EntityIds survived reimport identically!
    stratum::assets::AssetDatabase db2;
    db2.set_scene_dependency_extractor([](const fs::path& p) { return stratum::scene::extract_scene_dependencies(p); });
    db2.set_prefab_dependency_extractor([](const fs::path& p) { return stratum::scene::extract_prefab_dependencies(p); });
    STRATUM_EXPECT_TRUE(db2.scan(out_dir, false).has_value());
    for (const auto& [rel, old_uuid] : uuids_before) {
        const auto* rec = db2.find_by_path(out_dir / rel);
        STRATUM_EXPECT_TRUE(rec != nullptr);
        if (rec) {
            STRATUM_EXPECT_EQ(rec->uuid, old_uuid);
        }
    }

    auto pref2 = stratum::scene::load_stprefab(imp2->output_path);
    STRATUM_EXPECT_TRUE(pref2.has_value());
    const stratum::scene::SceneEntity* hero2 = nullptr;
    for (const auto& e : pref2->entities) {
        if (e.name == "HeroMesh") hero2 = &e;
    }
    STRATUM_EXPECT_TRUE(hero2 != nullptr);
    STRATUM_EXPECT_EQ(hero2->id, hero_id_before);
    STRATUM_EXPECT_NEAR(hero2->material->roughness, 0.72f, 1e-4f);

    // Re-resolve scene prefab: EntityId override (metallic=0.12) stays intact while new roughness (0.72) propagates!
    auto resolved = stratum::scene::resolve_scene_prefabs(sdoc, out_dir, &db2);
    STRATUM_EXPECT_TRUE(resolved.has_value());
    if (resolved) {
        STRATUM_EXPECT_EQ(resolved->expanded_doc.entities.size(), 1u);
        STRATUM_EXPECT_NEAR(resolved->expanded_doc.entities[0].material->metallic, 0.12f, 1e-4f);
        STRATUM_EXPECT_NEAR(resolved->expanded_doc.entities[0].material->roughness, 0.72f, 1e-4f);
    }

    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

// glTF multiplies a metallic texture by the material's factor; the engine's shaders take the larger of the two. Blender
// writes the factor 1 next to every texture, so without a conversion each textured import would become solid metal.
STRATUM_TEST(metallic_texture_means_the_same_in_glb_and_engine) {
    TempDir tmp("gltf_metal");
    {
        namespace sc = stratum::scene;
        const std::vector<uint8_t> grey(4u * 4u * 3u, uint8_t{100u});
        STRATUM_EXPECT_TRUE(stratum::assets::save_png_rgb24(tmp.path / "orm.png", grey, 4u, 4u).has_value());
        sc::SceneDocument doc{};
        doc.name = "Metal";
        const std::array<std::pair<const char*, float>, 2> materials = {{{"FromTexture", 0.0f}, {"MostlyMetal", 0.9f}}};
        for (const auto& [name, metallic] : materials) {
            sc::SceneEntity e{};
            e.id = sc::EntityId::from_path("Metal", name);
            e.name = name;
            e.mesh = "proc://cube";
            sc::SceneMaterial m{};
            m.metallic = metallic;
            m.orm_tex = "orm.png";
            e.material = m;
            doc.entities.push_back(e);
        }
        STRATUM_EXPECT_TRUE(sc::save_stscene(tmp.path / "metal.stscene", doc).has_value());
        sc::GltfExportOptions eopts{};
        eopts.base_dir = tmp.path;
        const fs::path glb = tmp.path / "metal.glb";
        STRATUM_EXPECT_TRUE(sc::export_scene_to_glb(tmp.path / "metal.stscene", glb, eopts).has_value());

        // Other programs multiply, so the factor must let the texture through
        auto parsed = stratum::assets::load_gltf_scene(glb);
        STRATUM_EXPECT_TRUE(parsed.has_value());
        if (!parsed) return;
        STRATUM_EXPECT_EQ(parsed->materials.size(), 2u);
        for (const auto& m : parsed->materials) STRATUM_EXPECT_NEAR(m.metallic_factor, 1.0f, 1e-6f);

        sc::GltfImportOptions opts{};
        opts.out_dir = tmp.path / "back";
        auto back = sc::import_gltf_asset(glb, opts);
        STRATUM_EXPECT_TRUE(back.has_value());
        if (!back) return;
        auto prefab = sc::load_stprefab(back->output_path);
        STRATUM_EXPECT_TRUE(prefab.has_value());
        if (!prefab) return;
        uint32_t checked = 0u;
        for (const sc::SceneEntity& e : prefab->entities) {
            if (!e.material) continue;
            auto orm = stratum::assets::load_sttex(opts.out_dir / e.material->orm_tex);
            STRATUM_EXPECT_TRUE(orm.has_value());
            if (!orm) return;
            // What the shader sees is unchanged: max(0, 100/255) and max(0.9, 100/255)
            const float seen = std::max(e.material->metallic, static_cast<float>(orm->rgba8[2]) / 255.0f);
            STRATUM_EXPECT_NEAR(seen, e.name.starts_with("MostlyMetal") ? 0.9f : 100.0f / 255.0f, 3e-3f);
            STRATUM_EXPECT_EQ(orm->rgba8[1], 100u);
            ++checked;
        }
        STRATUM_EXPECT_EQ(checked, 2u);
    }
    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(glb_kit_import_writes_one_prefab_per_object) {
    TempDir tmp("gltf_kit");
    {
        namespace sc = stratum::scene;
        const std::vector<uint8_t> pixels(4u * 4u * 3u, uint8_t{180u});
        STRATUM_EXPECT_TRUE(stratum::assets::save_png_rgb24(tmp.path / "stone.png", pixels, 4u, 4u).has_value());

        // A house with a door, turned and off to one side, and a wall, all of the same stone in different colours
        const auto box = [](std::string name, std::string parent, stratum::Float3 pos, stratum::Float3 scale) {
            sc::SceneEntity e{};
            e.id = sc::EntityId::from_path("KitTest", name);
            e.name = std::move(name);
            e.parent = std::move(parent);
            e.pos = pos;
            e.scale = scale;
            e.mesh = "proc://cube";
            sc::SceneMaterial m{};
            m.albedo_tex = "stone.png";
            m.orm_tex = "stone.png";
            m.albedo.x = pos.x < 0.0f ? 0.5f : 1.0f;
            e.material = m;
            return e;
        };
        sc::SceneDocument doc{};
        doc.name = "TownKit";
        doc.entities.push_back(box("House", "", {30.0f, 3.0f, -12.0f}, {8.0f, 6.0f, 5.0f}));
        doc.entities.back().rot = {0.0f, 90.0f, 0.0f};
        doc.entities.push_back(box("Door", "House", {0.0f, -0.3f, 0.55f}, {0.2f, 0.4f, 0.1f}));
        doc.entities.push_back(box("Wall", "", {-20.0f, 2.0f, 0.0f}, {1.5f, 4.0f, 8.0f}));
        const fs::path glb = tmp.path / "town.glb";
        sc::GltfExportOptions eopts{};
        eopts.base_dir = tmp.path;
        STRATUM_EXPECT_TRUE(sc::save_stscene(tmp.path / "town.stscene", doc).has_value());
        auto exported = sc::export_scene_to_glb(tmp.path / "town.stscene", glb, eopts);
        STRATUM_EXPECT_TRUE(exported.has_value());
        if (!exported) return;

        sc::GltfImportOptions opts{};
        opts.out_dir = tmp.path / "kit";
        opts.asset_name = "Town";
        auto kit = sc::import_gltf_kit(glb, opts);
        STRATUM_EXPECT_TRUE(kit.has_value());
        if (!kit) {
            std::fprintf(stderr, "kit: %s\n", kit.error().message.c_str());
            return;
        }
        STRATUM_EXPECT_EQ(kit->pieces.size(), 2u);
        if (kit->pieces.size() != 2u) return;
        STRATUM_EXPECT_FALSE(fs::exists(opts.out_dir / "Town.stprefab"));

        std::unordered_map<std::string, std::string> first_files;
        std::vector<std::string> stone;
        std::vector<std::string> orm;
        std::vector<float> reds;
        for (const sc::GltfKitPiece& piece : kit->pieces) {
            const bool house = piece.name == "House";
            STRATUM_EXPECT_TRUE(house || piece.name == "Wall");
            STRATUM_EXPECT_TRUE(piece.prefab_path == opts.out_dir / (piece.name + ".stprefab"));
            // One piece cannot be imported again on its own, so its settings do not name the file with the whole kit
            auto meta = stratum::assets::load_asset_meta(stratum::assets::meta_path_for(piece.prefab_path));
            STRATUM_EXPECT_TRUE(meta.has_value() && meta->import_source_path.empty());
            // Measured as the piece stands at its own origin: the house is turned, so its width and depth change places,
            // and its door sticks out by half a metre on the side that now looks along +X.
            const stratum::Float3 lo = house ? stratum::Float3{-2.5f, -3.0f, -4.0f} : stratum::Float3{-0.75f, -2.0f, -4.0f};
            const stratum::Float3 hi = house ? stratum::Float3{3.0f, 3.0f, 4.0f} : stratum::Float3{0.75f, 2.0f, 4.0f};
            STRATUM_EXPECT_NEAR(piece.bounds_min.x, lo.x, 1e-3f);
            STRATUM_EXPECT_NEAR(piece.bounds_min.y, lo.y, 1e-3f);
            STRATUM_EXPECT_NEAR(piece.bounds_min.z, lo.z, 1e-3f);
            STRATUM_EXPECT_NEAR(piece.bounds_max.x, hi.x, 1e-3f);
            STRATUM_EXPECT_NEAR(piece.bounds_max.y, hi.y, 1e-3f);
            STRATUM_EXPECT_NEAR(piece.bounds_max.z, hi.z, 1e-3f);

            auto prefab = sc::load_stprefab(piece.prefab_path);
            STRATUM_EXPECT_TRUE(prefab.has_value());
            if (!prefab) return;
            STRATUM_EXPECT_EQ(prefab->entities.size(), house ? 2u : 1u);
            for (const sc::SceneEntity& e : prefab->entities) {
                if (e.parent.empty()) { // its place in the kit file is not part of the prefab
                    STRATUM_EXPECT_NEAR(e.pos.x, 0.0f, 1e-6f);
                    STRATUM_EXPECT_NEAR(e.pos.y, 0.0f, 1e-6f);
                    STRATUM_EXPECT_NEAR(e.pos.z, 0.0f, 1e-6f);
                }
                STRATUM_EXPECT_TRUE(fs::is_regular_file(opts.out_dir / e.mesh));
                STRATUM_EXPECT_TRUE(e.material.has_value());
                if (e.material) {
                    stone.push_back(e.material->albedo_tex);
                    orm.push_back(e.material->orm_tex);
                    reds.push_back(e.material->albedo.x);
                }
            }
            std::ifstream in(piece.prefab_path, std::ios::binary);
            first_files[piece.name] = std::string(std::istreambuf_iterator<char>(in), {});
        }
        STRATUM_EXPECT_EQ(stone.size(), 3u);
        STRATUM_EXPECT_TRUE(!stone.empty() && !stone[0].empty());
        STRATUM_EXPECT_TRUE(std::all_of(stone.begin(), stone.end(), [&](const std::string& s) { return s == stone[0]; }));
        // The colours stay apart, the packed roughness texture is written once
        STRATUM_EXPECT_EQ(std::count(reds.begin(), reds.end(), 0.5f), 1);
        STRATUM_EXPECT_TRUE(!orm.empty() && !orm[0].empty());
        STRATUM_EXPECT_TRUE(std::all_of(orm.begin(), orm.end(), [&](const std::string& s) { return s == orm[0]; }));

        // Importing the same file again changes nothing, ids included
        auto again = sc::import_gltf_kit(glb, opts);
        STRATUM_EXPECT_TRUE(again.has_value());
        if (!again) return;
        for (const sc::GltfKitPiece& piece : again->pieces) {
            std::ifstream in(piece.prefab_path, std::ios::binary);
            STRATUM_EXPECT_TRUE(first_files[piece.name] == std::string(std::istreambuf_iterator<char>(in), {}));
        }

        // What a kit import cannot do is refused instead of ignored
        sc::GltfImportOptions merge = opts;
        merge.preserve_authored_overrides = true;
        STRATUM_EXPECT_FALSE(sc::import_gltf_kit(glb, merge).has_value());
        std::vector<std::string> args = {"stratum", "import", glb.string(), "--out", (tmp.path / "cli").string(),
                                         "--as", "kit", "--name", "Town"};
        const auto run = [](std::vector<std::string> a) {
            std::vector<char*> argv;
            for (std::string& s : a) argv.push_back(s.data());
            return stratum::cli::run_authoring_cli(static_cast<int>(argv.size()), argv.data());
        };
        STRATUM_EXPECT_EQ(run(args), 0);
        STRATUM_EXPECT_TRUE(fs::is_regular_file(tmp.path / "cli" / "House.stprefab"));
        STRATUM_EXPECT_TRUE(fs::is_regular_file(tmp.path / "cli" / "Wall.stprefab"));
        args.push_back("--dry-run");
        STRATUM_EXPECT_TRUE(run(args) != 0);
    }
    STRATUM_EXPECT_EQ(stratum::MemoryTracker::total_live_bytes(), 0ULL);
}

STRATUM_TEST(cli_stratum_import_json_and_direct_glb_loading) {
    TempDir tmp("gltf_cli_json");
    const fs::path glb_path = tmp.path / "prop.glb";
    const fs::path out_dir = tmp.path / "out";
    write_bytes(glb_path, build_rich_test_glb());

    // 1. Direct GLB loading through load_gltf() and AssetRegistry::load_mesh()
    {
        auto direct_mesh = stratum::assets::load_gltf(glb_path);
        STRATUM_EXPECT_TRUE(direct_mesh.has_value());
        if (direct_mesh) {
            STRATUM_EXPECT_EQ(direct_mesh->vertices.size(), 7u); // 4 + 3 vertices across 2 primitives
            STRATUM_EXPECT_EQ(direct_mesh->indices.size(), 9u);  // 6 + 3 indices
        }

        stratum::assets::AssetRegistry reg;
        auto id = reg.load_mesh(glb_path.string());
        STRATUM_EXPECT_TRUE(id.has_value());
        STRATUM_EXPECT_TRUE(reg.get_mesh(*id) != nullptr);
    }

    // 2. Invoke CLI authoring handler `stratum import ... --compress bc5 --json` and verify stdout JSON
    const std::string s_cli = "stratum";
    const std::string s_cmd = "import";
    const std::string s_in = glb_path.string();
    const std::string s_out_f = "--out";
    const std::string s_out = out_dir.string();
    const std::string s_as_f = "--as";
    const std::string s_as = "prefab";
    const std::string s_nm_f = "--name";
    const std::string s_nm = "CliProp";
    const std::string s_cp_f = "--compress";
    const std::string s_cp = "bc5";
    const std::string s_js = "--json";

    std::vector<char*> argv = {
        const_cast<char*>(s_cli.c_str()),
        const_cast<char*>(s_cmd.c_str()),
        const_cast<char*>(s_in.c_str()),
        const_cast<char*>(s_out_f.c_str()),
        const_cast<char*>(s_out.c_str()),
        const_cast<char*>(s_as_f.c_str()),
        const_cast<char*>(s_as.c_str()),
        const_cast<char*>(s_nm_f.c_str()),
        const_cast<char*>(s_nm.c_str()),
        const_cast<char*>(s_cp_f.c_str()),
        const_cast<char*>(s_cp.c_str()),
        const_cast<char*>(s_js.c_str()),
    };

    const int rc = stratum::cli::run_authoring_cli(static_cast<int>(argv.size()), argv.data());
    STRATUM_EXPECT_EQ(rc, 0);
    STRATUM_EXPECT_TRUE(fs::exists(out_dir / "CliProp.stprefab"));
    STRATUM_EXPECT_TRUE(fs::exists(out_dir / "CliProp.stprefab.stmeta"));

    // Verify BC5 compression applied to normal map while albedo/ORM preserved RGB channels via BC3
    auto pdoc = stratum::scene::load_stprefab(out_dir / "CliProp.stprefab");
    STRATUM_EXPECT_TRUE(pdoc.has_value());
    if (pdoc) {
        for (const auto& e : pdoc->entities) {
            if (e.name == "MultiPart_prim0" && e.material) {
                auto nrm = stratum::assets::load_sttex(out_dir / e.material->normal_tex);
                auto orm = stratum::assets::load_sttex(out_dir / e.material->orm_tex);
                STRATUM_EXPECT_TRUE(nrm && nrm->format == stratum::assets::TextureFormat::BC5 && !nrm->srgb);
                STRATUM_EXPECT_TRUE(orm && orm->format == stratum::assets::TextureFormat::BC3 && !orm->srgb);
            }
        }
    }

    // 3. Verifier regression: invalid flags preceding `--json` MUST still emit structured JSON errors on stdout!
    auto run_cli_capture_stdout = [&](std::vector<std::string> args) -> std::pair<int, std::string> {
        std::vector<char*> cargv;
        cargv.reserve(args.size());
        for (auto& a : args) cargv.push_back(a.data());

        const fs::path cap_path = tmp.path / "cli_stdout.txt";
        std::fflush(stdout);
#ifdef _WIN32
        const int kStdoutFd = ::_fileno(stdout);
        const int saved_fd = ::_dup(kStdoutFd);
        FILE* cap_f = std::fopen(cap_path.string().c_str(), "wb");
        if (cap_f) {
            ::_dup2(::_fileno(cap_f), kStdoutFd);
        }
        const int exit_rc = stratum::cli::run_authoring_cli(static_cast<int>(cargv.size()), cargv.data());
        std::fflush(stdout);
        if (saved_fd >= 0) {
            ::_dup2(saved_fd, kStdoutFd);
            ::_close(saved_fd);
        }
#else
        const int saved_fd = ::dup(STDOUT_FILENO);
        FILE* cap_f = std::fopen(cap_path.c_str(), "wb");
        if (cap_f) {
            ::dup2(fileno(cap_f), STDOUT_FILENO);
        }
        const int exit_rc = stratum::cli::run_authoring_cli(static_cast<int>(cargv.size()), cargv.data());
        std::fflush(stdout);
        if (saved_fd >= 0) {
            ::dup2(saved_fd, STDOUT_FILENO);
            ::close(saved_fd);
        }
#endif
        if (cap_f) {
            std::fclose(cap_f);
        }
        std::ifstream ifs(cap_path, std::ios::binary);
        std::ostringstream ss;
        ss << ifs.rdbuf();
        return {exit_rc, ss.str()};
    };

    const std::array<std::vector<std::string>, 4> bad_json_cmds = {{
        {"stratum", "import", glb_path.string(), "--as", "invalid", "--json"},
        {"stratum", "import", glb_path.string(), "--compress", "badfmt", "--json"},
        {"stratum", "import", glb_path.string(), "--max-size", "abc", "--json"},
        {"stratum", "import", "--unknown-flag", "--json"},
    }};
    for (const auto& cmd_args : bad_json_cmds) {
        auto [err_rc, err_out] = run_cli_capture_stdout(cmd_args);
        STRATUM_EXPECT_EQ(err_rc, 1);
        auto parsed_err = stratum::scene::parse_json(err_out);
        STRATUM_EXPECT_TRUE(parsed_err.has_value());
        if (parsed_err) {
            const auto* ok_v = parsed_err->find("ok");
            const auto* err_o = parsed_err->find("error");
            STRATUM_EXPECT_TRUE(ok_v && ok_v->is_bool() && !ok_v->bool_val);
            STRATUM_EXPECT_TRUE(err_o && err_o->is_object());
            if (err_o) {
                STRATUM_EXPECT_TRUE(err_o->find("code") && err_o->find("code")->is_string());
                STRATUM_EXPECT_TRUE(err_o->find("message") && err_o->find("message")->is_string() &&
                                    !err_o->find("message")->string_val.empty());
            }
        }
    }

#ifdef STRATUM_TEST_SOURCE_DIR
    // 4. Validate Blender addon syntax (`py_compile`) & pure-Python helper self-test!
    const fs::path addon = fs::path(STRATUM_TEST_SOURCE_DIR) / "tools" / "blender" / "stratum_bridge.py";
    STRATUM_EXPECT_TRUE(fs::exists(addon));
    auto run_py = [](const std::vector<std::string>& args) -> int {
#ifdef _WIN32
        std::string cmdline;
        for (size_t i = 0; i < args.size(); ++i) {
            if (i > 0) cmdline.push_back(' ');
            const std::string& a = args[i];
            if (!a.empty() && a.find_first_of(" \t\n\v\"") == std::string::npos) {
                cmdline += a;
            } else {
                cmdline.push_back('"');
                size_t bs = 0;
                for (char c : a) {
                    if (c == '\\') {
                        ++bs;
                    } else if (c == '"') {
                        cmdline.append(bs * 2 + 1, '\\');
                        cmdline.push_back('"');
                        bs = 0;
                    } else {
                        cmdline.append(bs, '\\');
                        bs = 0;
                        cmdline.push_back(c);
                    }
                }
                cmdline.append(bs * 2, '\\');
                cmdline.push_back('"');
            }
        }
        STARTUPINFOA si{};
        si.cb = sizeof(si);
        PROCESS_INFORMATION pi{};
        if (!::CreateProcessA(nullptr, cmdline.data(), nullptr, nullptr, FALSE, 0,
                              nullptr, nullptr, &si, &pi)) {
            return -1;
        }
        ::WaitForSingleObject(pi.hProcess, INFINITE);
        DWORD exit_code = 1;
        ::GetExitCodeProcess(pi.hProcess, &exit_code);
        ::CloseHandle(pi.hThread);
        ::CloseHandle(pi.hProcess);
        return static_cast<int>(exit_code);
#else
        const pid_t pid = ::fork();
        if (pid == 0) {
            std::vector<char*> cargs;
            cargs.reserve(args.size() + 1u);
            for (const auto& a : args) cargs.push_back(const_cast<char*>(a.c_str()));
            cargs.push_back(nullptr);
            ::execvp(cargs[0], cargs.data());
            ::_exit(127);
        }
        int status = 0;
        ::waitpid(pid, &status, 0);
        return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
    };
#ifdef _WIN32
    constexpr const char* kPyExe = "python";
#else
    constexpr const char* kPyExe = "python3";
#endif
    const fs::path tmp_pyc = tmp.path / "stratum_bridge.pyc";
    STRATUM_EXPECT_EQ(run_py({kPyExe, "-B", "-c",
                              "import py_compile, sys; py_compile.compile(sys.argv[1], cfile=sys.argv[2], doraise=True)",
                              addon.string(), tmp_pyc.string()}), 0);
    STRATUM_EXPECT_EQ(run_py({kPyExe, "-B", addon.string(), "--self-test"}), 0);
#endif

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
