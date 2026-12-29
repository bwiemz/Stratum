#include "stratum/editor/editor_ui.hpp"
#include "stratum/core/hash.hpp"
#include "stratum/core/memory.hpp"
#include "stratum_editor_shaders.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace stratum::editor {

namespace {

// Compact 8x8 monochrome bitmap font for printable ASCII 32..126 (each glyph = 8 rows of 8 bits, MSB = left pixel).
// Generated cleanly in-repo for crisp zero-dependency UI rendering.
constexpr std::array<uint8_t, 95 * 8> kAsciiFont8x8 = {
    // 32 ' '
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    // 33 '!'
    0x18, 0x18, 0x18, 0x18, 0x18, 0x00, 0x18, 0x00,
    // 34 '"'
    0x6C, 0x6C, 0x24, 0x00, 0x00, 0x00, 0x00, 0x00,
    // 35 '#'
    0x24, 0x7E, 0x24, 0x24, 0x7E, 0x24, 0x00, 0x00,
    // 36 '$'
    0x18, 0x3E, 0x58, 0x3C, 0x1A, 0x7C, 0x18, 0x00,
    // 37 '%'
    0x62, 0x64, 0x08, 0x10, 0x26, 0x46, 0x00, 0x00,
    // 38 '&'
    0x30, 0x48, 0x30, 0x4A, 0x44, 0x3A, 0x00, 0x00,
    // 39 '\''
    0x18, 0x18, 0x30, 0x00, 0x00, 0x00, 0x00, 0x00,
    // 40 '('
    0x0C, 0x18, 0x30, 0x30, 0x30, 0x18, 0x0C, 0x00,
    // 41 ')'
    0x30, 0x18, 0x0C, 0x0C, 0x0C, 0x18, 0x30, 0x00,
    // 42 '*'
    0x00, 0x66, 0x3C, 0xFF, 0x3C, 0x66, 0x00, 0x00,
    // 43 '+'
    0x00, 0x18, 0x18, 0x7E, 0x18, 0x18, 0x00, 0x00,
    // 44 ','
    0x00, 0x00, 0x00, 0x00, 0x00, 0x18, 0x18, 0x30,
    // 45 '-'
    0x00, 0x00, 0x00, 0x7E, 0x00, 0x00, 0x00, 0x00,
    // 46 '.'
    0x00, 0x00, 0x00, 0x00, 0x00, 0x18, 0x18, 0x00,
    // 47 '/'
    0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x00, 0x00,
    // 48 '0'
    0x3C, 0x46, 0x4A, 0x52, 0x62, 0x3C, 0x00, 0x00,
    // 49 '1'
    0x18, 0x38, 0x18, 0x18, 0x18, 0x7E, 0x00, 0x00,
    // 50 '2'
    0x3C, 0x42, 0x0C, 0x30, 0x40, 0x7E, 0x00, 0x00,
    // 51 '3'
    0x3C, 0x42, 0x1C, 0x02, 0x42, 0x3C, 0x00, 0x00,
    // 52 '4'
    0x0C, 0x1C, 0x2C, 0x4C, 0x7E, 0x0C, 0x00, 0x00,
    // 53 '5'
    0x7E, 0x40, 0x7C, 0x02, 0x42, 0x3C, 0x00, 0x00,
    // 54 '6'
    0x3C, 0x40, 0x7C, 0x42, 0x42, 0x3C, 0x00, 0x00,
    // 55 '7'
    0x7E, 0x02, 0x04, 0x08, 0x10, 0x10, 0x00, 0x00,
    // 56 '8'
    0x3C, 0x42, 0x3C, 0x42, 0x42, 0x3C, 0x00, 0x00,
    // 57 '9'
    0x3C, 0x42, 0x42, 0x3E, 0x02, 0x3C, 0x00, 0x00,
    // 58 ':'
    0x00, 0x18, 0x18, 0x00, 0x18, 0x18, 0x00, 0x00,
    // 59 ';'
    0x00, 0x18, 0x18, 0x00, 0x18, 0x18, 0x30, 0x00,
    // 60 '<'
    0x06, 0x18, 0x60, 0x18, 0x06, 0x00, 0x00, 0x00,
    // 61 '='
    0x00, 0x00, 0x7E, 0x00, 0x7E, 0x00, 0x00, 0x00,
    // 62 '>'
    0x60, 0x18, 0x06, 0x18, 0x60, 0x00, 0x00, 0x00,
    // 63 '?'
    0x3C, 0x42, 0x0C, 0x18, 0x00, 0x18, 0x00, 0x00,
    // 64 '@'
    0x3C, 0x42, 0x5E, 0x56, 0x40, 0x3C, 0x00, 0x00,
    // 65 'A'
    0x18, 0x24, 0x42, 0x7E, 0x42, 0x42, 0x00, 0x00,
    // 66 'B'
    0x7C, 0x42, 0x7C, 0x42, 0x42, 0x7C, 0x00, 0x00,
    // 67 'C'
    0x3C, 0x42, 0x40, 0x40, 0x42, 0x3C, 0x00, 0x00,
    // 68 'D'
    0x78, 0x44, 0x42, 0x42, 0x44, 0x78, 0x00, 0x00,
    // 69 'E'
    0x7E, 0x40, 0x7C, 0x40, 0x40, 0x7E, 0x00, 0x00,
    // 70 'F'
    0x7E, 0x40, 0x7C, 0x40, 0x40, 0x40, 0x00, 0x00,
    // 71 'G'
    0x3C, 0x42, 0x40, 0x4E, 0x42, 0x3C, 0x00, 0x00,
    // 72 'H'
    0x42, 0x42, 0x7E, 0x42, 0x42, 0x42, 0x00, 0x00,
    // 73 'I'
    0x3C, 0x18, 0x18, 0x18, 0x18, 0x3C, 0x00, 0x00,
    // 74 'J'
    0x1E, 0x04, 0x04, 0x44, 0x44, 0x38, 0x00, 0x00,
    // 75 'K'
    0x44, 0x48, 0x70, 0x48, 0x44, 0x42, 0x00, 0x00,
    // 76 'L'
    0x40, 0x40, 0x40, 0x40, 0x40, 0x7E, 0x00, 0x00,
    // 77 'M'
    0x42, 0x66, 0x5A, 0x42, 0x42, 0x42, 0x00, 0x00,
    // 78 'N'
    0x42, 0x62, 0x52, 0x4A, 0x46, 0x42, 0x00, 0x00,
    // 79 'O'
    0x3C, 0x42, 0x42, 0x42, 0x42, 0x3C, 0x00, 0x00,
    // 80 'P'
    0x7C, 0x42, 0x42, 0x7C, 0x40, 0x40, 0x00, 0x00,
    // 81 'Q'
    0x3C, 0x42, 0x42, 0x4A, 0x44, 0x3A, 0x00, 0x00,
    // 82 'R'
    0x7C, 0x42, 0x42, 0x7C, 0x48, 0x44, 0x00, 0x00,
    // 83 'S'
    0x3C, 0x40, 0x3C, 0x02, 0x42, 0x3C, 0x00, 0x00,
    // 84 'T'
    0x7E, 0x18, 0x18, 0x18, 0x18, 0x18, 0x00, 0x00,
    // 85 'U'
    0x42, 0x42, 0x42, 0x42, 0x42, 0x3C, 0x00, 0x00,
    // 86 'V'
    0x42, 0x42, 0x42, 0x24, 0x24, 0x18, 0x00, 0x00,
    // 87 'W'
    0x42, 0x42, 0x42, 0x5A, 0x66, 0x42, 0x00, 0x00,
    // 88 'X'
    0x42, 0x24, 0x18, 0x18, 0x24, 0x42, 0x00, 0x00,
    // 89 'Y'
    0x42, 0x24, 0x18, 0x18, 0x18, 0x18, 0x00, 0x00,
    // 90 'Z'
    0x7E, 0x04, 0x08, 0x10, 0x20, 0x7E, 0x00, 0x00,
    // 91 '['
    0x3C, 0x30, 0x30, 0x30, 0x30, 0x30, 0x3C, 0x00,
    // 92 '\\'
    0x40, 0x20, 0x10, 0x08, 0x04, 0x02, 0x00, 0x00,
    // 93 ']'
    0x3C, 0x0C, 0x0C, 0x0C, 0x0C, 0x0C, 0x3C, 0x00,
    // 94 '^'
    0x18, 0x24, 0x42, 0x00, 0x00, 0x00, 0x00, 0x00,
    // 95 '_'
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x7E, 0x00,
    // 96 '`'
    0x30, 0x18, 0x0C, 0x00, 0x00, 0x00, 0x00, 0x00,
    // 97 'a'
    0x00, 0x00, 0x3C, 0x02, 0x3E, 0x42, 0x3E, 0x00,
    // 98 'b'
    0x40, 0x40, 0x7C, 0x42, 0x42, 0x42, 0x7C, 0x00,
    // 99 'c'
    0x00, 0x00, 0x3C, 0x40, 0x40, 0x42, 0x3C, 0x00,
    // 100 'd'
    0x02, 0x02, 0x3E, 0x42, 0x42, 0x42, 0x3E, 0x00,
    // 101 'e'
    0x00, 0x00, 0x3C, 0x42, 0x7E, 0x40, 0x3C, 0x00,
    // 102 'f'
    0x1C, 0x22, 0x20, 0x7C, 0x20, 0x20, 0x20, 0x00,
    // 103 'g'
    0x00, 0x00, 0x3E, 0x42, 0x42, 0x3E, 0x02, 0x3C,
    // 104 'h'
    0x40, 0x40, 0x7C, 0x42, 0x42, 0x42, 0x42, 0x00,
    // 105 'i'
    0x18, 0x00, 0x38, 0x18, 0x18, 0x18, 0x3C, 0x00,
    // 106 'j'
    0x0C, 0x00, 0x1C, 0x0C, 0x0C, 0x4C, 0x38, 0x00,
    // 107 'k'
    0x40, 0x40, 0x44, 0x48, 0x70, 0x48, 0x44, 0x00,
    // 108 'l'
    0x30, 0x10, 0x10, 0x10, 0x10, 0x10, 0x38, 0x00,
    // 109 'm'
    0x00, 0x00, 0x6C, 0x52, 0x52, 0x52, 0x42, 0x00,
    // 110 'n'
    0x00, 0x00, 0x7C, 0x42, 0x42, 0x42, 0x42, 0x00,
    // 111 'o'
    0x00, 0x00, 0x3C, 0x42, 0x42, 0x42, 0x3C, 0x00,
    // 112 'p'
    0x00, 0x00, 0x7C, 0x42, 0x42, 0x7C, 0x40, 0x40,
    // 113 'q'
    0x00, 0x00, 0x3E, 0x42, 0x42, 0x3E, 0x02, 0x02,
    // 114 'r'
    0x00, 0x00, 0x5C, 0x62, 0x40, 0x40, 0x40, 0x00,
    // 115 's'
    0x00, 0x00, 0x3E, 0x40, 0x3C, 0x02, 0x7C, 0x00,
    // 116 't'
    0x20, 0x20, 0x7C, 0x20, 0x20, 0x22, 0x1C, 0x00,
    // 117 'u'
    0x00, 0x00, 0x42, 0x42, 0x42, 0x42, 0x3E, 0x00,
    // 118 'v'
    0x00, 0x00, 0x42, 0x42, 0x24, 0x24, 0x18, 0x00,
    // 119 'w'
    0x00, 0x00, 0x42, 0x42, 0x5A, 0x5A, 0x24, 0x00,
    // 120 'x'
    0x00, 0x00, 0x42, 0x24, 0x18, 0x24, 0x42, 0x00,
    // 121 'y'
    0x00, 0x00, 0x42, 0x42, 0x3E, 0x02, 0x3C, 0x00,
    // 122 'z'
    0x00, 0x00, 0x7E, 0x04, 0x18, 0x20, 0x7E, 0x00,
    // 123 '{'
    0x0E, 0x18, 0x18, 0x70, 0x18, 0x18, 0x0E, 0x00,
    // 124 '|'
    0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x18, 0x00,
    // 125 '}'
    0x70, 0x18, 0x18, 0x0E, 0x18, 0x18, 0x70, 0x00,
    // 126 '~'
    0x32, 0x4C, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
};

struct UiPush {
    float inv_w = 1.0f;
    float inv_h = 1.0f;
};

VkShaderModule create_shader_mod(const rhi::VkContext& ctx, const uint32_t* code, size_t bytes) {
    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = bytes;
    smci.pCode = code;
    VkShaderModule mod = VK_NULL_HANDLE;
    if (ctx.vk().create_shader_module(ctx.device(), &smci, nullptr, &mod) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    return mod;
}

VkRect2D intersect_scissor(VkRect2D a, VkRect2D b) noexcept {
    const int32_t x0 = std::max(a.offset.x, b.offset.x);
    const int32_t y0 = std::max(a.offset.y, b.offset.y);
    const int32_t x1 = std::min(a.offset.x + static_cast<int32_t>(a.extent.width),
                                b.offset.x + static_cast<int32_t>(b.extent.width));
    const int32_t y1 = std::min(a.offset.y + static_cast<int32_t>(a.extent.height),
                                b.offset.y + static_cast<int32_t>(b.extent.height));
    const uint32_t w = (x1 > x0) ? static_cast<uint32_t>(x1 - x0) : 0u;
    const uint32_t h = (y1 > y0) ? static_cast<uint32_t>(y1 - y0) : 0u;
    return VkRect2D{{x0, y0}, {w, h}};
}

} // namespace

UiCanvas::~UiCanvas() {
    shutdown();
}

uint64_t UiCanvas::hash_widget_id(std::string_view id) noexcept {
    const uint64_t h = fnv1a_64(id);
    return h == 0 ? 1ULL : h;
}

Status UiCanvas::init(rhi::VkContext* ctx, VkFormat color_format) {
    shutdown();

    if (!ctx || !ctx->is_initialized()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "UiCanvas requires initialized VkContext"));
    }
    ctx_ = ctx;

    // Build 128x64 R8_UNORM bitmap font atlas (16 columns x 8 rows of 8x8 glyphs)
    const size_t atlas_bytes = static_cast<size_t>(kAtlasWidth) * kAtlasHeight;
    auto* atlas_pixels = static_cast<uint8_t*>(stratum::tracked_alloc(atlas_bytes, 16, MemoryTag::Editor));
    std::memset(atlas_pixels, 0, atlas_bytes);

    // Reserve glyph 0 as solid white block (helpful fallback)
    for (uint32_t r = 0; r < 8; ++r) {
        for (uint32_t c = 0; c < 8; ++c) {
            atlas_pixels[r * kAtlasWidth + c] = 255;
        }
    }

    for (uint32_t code = 32; code <= 126; ++code) {
        const uint32_t cell_x = (code % 16) * 8;
        const uint32_t cell_y = (code / 16) * 8;
        const uint32_t glyph_idx = code - 32;
        for (uint32_t row = 0; row < 8; ++row) {
            const uint8_t bits = kAsciiFont8x8[glyph_idx * 8 + row];
            for (uint32_t col = 0; col < 8; ++col) {
                const bool on = (bits & (0x80u >> col)) != 0;
                atlas_pixels[(cell_y + row) * kAtlasWidth + (cell_x + col)] = on ? 255 : 0;
            }
        }
    }

    auto img_res = ctx_->create_image_ex(
        kAtlasWidth, kAtlasHeight, 1, 1,
        VK_FORMAT_R8_UNORM,
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT,
        VK_IMAGE_VIEW_TYPE_2D,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        1, 0, core::GpuMemoryCategory::UI);
    if (!img_res) {
        stratum::tracked_free(atlas_pixels, atlas_bytes, MemoryTag::Editor);
        shutdown();
        return std::unexpected(img_res.error());
    }
    font_atlas_ = *img_res;

    Status ust = ctx_->upload_image_data(font_atlas_, atlas_pixels, atlas_bytes, false);
    stratum::tracked_free(atlas_pixels, atlas_bytes, MemoryTag::Editor);
    if (!ust) {
        shutdown();
        return ust;
    }

    // Create 1x1 fallback RGBA8 preview texture for binding 1
    auto prev_res = ctx_->create_image_ex(
        1, 1, 1, 1,
        VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT,
        VK_IMAGE_VIEW_TYPE_2D,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        1, 0, core::GpuMemoryCategory::UI);
    if (!prev_res) {
        shutdown();
        return std::unexpected(prev_res.error());
    }
    preview_tex_ = *prev_res;
    const uint8_t fallback_px[4] = {32u, 38u, 48u, 255u};
    if (auto pst = ctx_->upload_image_data(preview_tex_, fallback_px, sizeof(fallback_px), false); !pst) {
        shutdown();
        return pst;
    }
    has_preview_tex_ = false;
    preview_tex_w_ = 0u;
    preview_tex_h_ = 0u;

    const auto& vk = ctx_->vk();
    VkDevice dev = ctx_->device();

    VkSamplerCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sci.magFilter = VK_FILTER_NEAREST;
    sci.minFilter = VK_FILTER_NEAREST;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.maxAnisotropy = 1.0f;
    if (vk.create_sampler(dev, &sci, nullptr, &font_sampler_) != VK_SUCCESS) {
        shutdown();
        return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create UI font sampler"));
    }

    VkSamplerCreateInfo psci = sci;
    psci.magFilter = VK_FILTER_LINEAR;
    psci.minFilter = VK_FILTER_LINEAR;
    if (vk.create_sampler(dev, &psci, nullptr, &preview_sampler_) != VK_SUCCESS) {
        shutdown();
        return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create UI preview sampler"));
    }

    const VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4};
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 2;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &pool_size;
    if (vk.create_descriptor_pool(dev, &dpci, nullptr, &desc_pool_) != VK_SUCCESS) {
        shutdown();
        return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create UI descriptor pool"));
    }

    const VkDescriptorSetLayoutBinding bindings[2] = {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = 2;
    dslci.pBindings = bindings;
    if (vk.create_descriptor_set_layout(dev, &dslci, nullptr, &desc_layout_) != VK_SUCCESS) {
        shutdown();
        return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create UI descriptor set layout"));
    }

    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = desc_pool_;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &desc_layout_;
    if (vk.allocate_descriptor_sets(dev, &dsai, &desc_set_) != VK_SUCCESS) {
        shutdown();
        return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to allocate UI descriptor set"));
    }

    const VkDescriptorImageInfo img_info{
        font_sampler_, font_atlas_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo prev_info{
        preview_sampler_, preview_tex_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet writes[2]{};
    writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[0].dstSet = desc_set_;
    writes[0].dstBinding = 0;
    writes[0].descriptorCount = 1;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[0].pImageInfo = &img_info;
    writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[1].dstSet = desc_set_;
    writes[1].dstBinding = 1;
    writes[1].descriptorCount = 1;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[1].pImageInfo = &prev_info;
    vk.update_descriptor_sets(dev, 2, writes, 0, nullptr);

    const VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(UiPush)};
    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &desc_layout_;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    if (vk.create_pipeline_layout(dev, &plci, nullptr, &pipe_layout_) != VK_SUCCESS) {
        shutdown();
        return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create UI pipeline layout"));
    }

    if (color_format != VK_FORMAT_UNDEFINED) {
        if (auto st = ensure_pipeline(color_format); !st) {
            shutdown();
            return st;
        }
    }

    for (FrameBuffers& fb : frame_buffers_) {
        if (auto st = ensure_frame_buffers(fb, 4096, 6144); !st) {
            shutdown();
            return st;
        }
    }

    initialized_ = true;
    return {};
}

Status UiCanvas::ensure_pipeline(VkFormat color_format) {
    if (pipeline_ != VK_NULL_HANDLE && pipeline_color_format_ == color_format) {
        return {};
    }
    const auto& vk = ctx_->vk();
    VkDevice dev = ctx_->device();

    if (pipeline_ != VK_NULL_HANDLE) {
        vk.device_wait_idle(dev);
        vk.destroy_pipeline(dev, pipeline_, nullptr);
        pipeline_ = VK_NULL_HANDLE;
    }

    VkShaderModule vert_mod = create_shader_mod(*ctx_, shaders::editor_ui_vert_spv, shaders::editor_ui_vert_spv_size);
    VkShaderModule frag_mod = create_shader_mod(*ctx_, shaders::editor_ui_frag_spv, shaders::editor_ui_frag_spv_size);
    if (!vert_mod || !frag_mod) {
        if (vert_mod) vk.destroy_shader_module(dev, vert_mod, nullptr);
        if (frag_mod) vk.destroy_shader_module(dev, frag_mod, nullptr);
        return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create UI shader modules"));
    }

    const VkPipelineShaderStageCreateInfo stages[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vert_mod, "main", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, frag_mod, "main", nullptr},
    };

    const VkVertexInputBindingDescription vbind{0, sizeof(UiVertex), VK_VERTEX_INPUT_RATE_VERTEX};
    const VkVertexInputAttributeDescription vattrs[3] = {
        {0, 0, VK_FORMAT_R32G32_SFLOAT, 0},
        {1, 0, VK_FORMAT_R32G32_SFLOAT, 8},
        {2, 0, VK_FORMAT_R32_UINT, 16},
    };
    VkPipelineVertexInputStateCreateInfo visci{};
    visci.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    visci.vertexBindingDescriptionCount = 1;
    visci.pVertexBindingDescriptions = &vbind;
    visci.vertexAttributeDescriptionCount = 3;
    visci.pVertexAttributeDescriptions = vattrs;

    VkPipelineInputAssemblyStateCreateInfo iasci{};
    iasci.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    iasci.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineViewportStateCreateInfo vsci{};
    vsci.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vsci.viewportCount = 1;
    vsci.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo rsci{};
    rsci.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rsci.polygonMode = VK_POLYGON_MODE_FILL;
    rsci.cullMode = VK_CULL_MODE_NONE;
    rsci.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rsci.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo msci{};
    msci.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    msci.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo dssci{};
    dssci.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    dssci.depthTestEnable = VK_FALSE;
    dssci.depthWriteEnable = VK_FALSE;

    VkPipelineColorBlendAttachmentState cba{};
    cba.blendEnable = VK_TRUE;
    cba.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
    cba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    cba.colorBlendOp = VK_BLEND_OP_ADD;
    cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    cba.alphaBlendOp = VK_BLEND_OP_ADD;
    cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                         VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;

    VkPipelineColorBlendStateCreateInfo cbsci{};
    cbsci.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cbsci.attachmentCount = 1;
    cbsci.pAttachments = &cba;

    const VkDynamicState dyn_states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dsci{};
    dsci.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dsci.dynamicStateCount = 2;
    dsci.pDynamicStates = dyn_states;

    VkPipelineRenderingCreateInfo prci{};
    prci.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    prci.colorAttachmentCount = 1;
    prci.pColorAttachmentFormats = &color_format;

    VkGraphicsPipelineCreateInfo gpci{};
    gpci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gpci.pNext = &prci;
    gpci.stageCount = 2;
    gpci.pStages = stages;
    gpci.pVertexInputState = &visci;
    gpci.pInputAssemblyState = &iasci;
    gpci.pViewportState = &vsci;
    gpci.pRasterizationState = &rsci;
    gpci.pMultisampleState = &msci;
    gpci.pDepthStencilState = &dssci;
    gpci.pColorBlendState = &cbsci;
    gpci.pDynamicState = &dsci;
    gpci.layout = pipe_layout_;

    const VkResult res = vk.create_graphics_pipelines(dev, ctx_->pipeline_cache(), 1, &gpci, nullptr, &pipeline_);
    vk.destroy_shader_module(dev, vert_mod, nullptr);
    vk.destroy_shader_module(dev, frag_mod, nullptr);

    if (res != VK_SUCCESS) {
        return std::unexpected(make_error(ErrorCode::VulkanError, "Failed to create UI graphics pipeline"));
    }
    pipeline_color_format_ = color_format;
    return {};
}

Status UiCanvas::ensure_frame_buffers(FrameBuffers& fb, size_t vtx_count, size_t idx_count) {
    if (vtx_count > fb.vtx_capacity) {
        const size_t new_cap = std::max<size_t>(vtx_count, std::max<size_t>(4096, fb.vtx_capacity * 2));
        ctx_->destroy_buffer(fb.vtx_buf);
        auto res = ctx_->create_buffer(
            new_cap * sizeof(UiVertex),
            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!res) return std::unexpected(res.error());
        fb.vtx_buf = *res;
        fb.vtx_capacity = new_cap;
    }
    if (idx_count > fb.idx_capacity) {
        const size_t new_cap = std::max<size_t>(idx_count, std::max<size_t>(6144, fb.idx_capacity * 2));
        ctx_->destroy_buffer(fb.idx_buf);
        auto res = ctx_->create_buffer(
            new_cap * sizeof(uint32_t),
            VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!res) return std::unexpected(res.error());
        fb.idx_buf = *res;
        fb.idx_capacity = new_cap;
    }
    return {};
}

void UiCanvas::shutdown() noexcept {
    if (ctx_ && ctx_->is_initialized()) {
        const auto& vk = ctx_->vk();
        VkDevice dev = ctx_->device();
        if (vk.device_wait_idle) {
            vk.device_wait_idle(dev);
        }

        for (FrameBuffers& fb : frame_buffers_) {
            ctx_->destroy_buffer(fb.vtx_buf);
            ctx_->destroy_buffer(fb.idx_buf);
            fb.vtx_capacity = 0;
            fb.idx_capacity = 0;
        }

        if (pipeline_ != VK_NULL_HANDLE && vk.destroy_pipeline) {
            vk.destroy_pipeline(dev, pipeline_, nullptr);
            pipeline_ = VK_NULL_HANDLE;
        }
        if (pipe_layout_ != VK_NULL_HANDLE && vk.destroy_pipeline_layout) {
            vk.destroy_pipeline_layout(dev, pipe_layout_, nullptr);
            pipe_layout_ = VK_NULL_HANDLE;
        }
        if (desc_layout_ != VK_NULL_HANDLE && vk.destroy_descriptor_set_layout) {
            vk.destroy_descriptor_set_layout(dev, desc_layout_, nullptr);
            desc_layout_ = VK_NULL_HANDLE;
        }
        if (desc_pool_ != VK_NULL_HANDLE && vk.destroy_descriptor_pool) {
            vk.destroy_descriptor_pool(dev, desc_pool_, nullptr);
            desc_pool_ = VK_NULL_HANDLE;
        }
        if (preview_sampler_ != VK_NULL_HANDLE && vk.destroy_sampler) {
            vk.destroy_sampler(dev, preview_sampler_, nullptr);
            preview_sampler_ = VK_NULL_HANDLE;
        }
        if (font_sampler_ != VK_NULL_HANDLE && vk.destroy_sampler) {
            vk.destroy_sampler(dev, font_sampler_, nullptr);
            font_sampler_ = VK_NULL_HANDLE;
        }
        ctx_->destroy_image(preview_tex_);
        ctx_->destroy_image(font_atlas_);
    }

    has_preview_tex_ = false;
    preview_tex_w_ = 0u;
    preview_tex_h_ = 0u;

    if (tracked_cpu_bytes_ > 0) {
        MemoryTracker::record_free(MemoryTag::Editor, tracked_cpu_bytes_);
        tracked_cpu_bytes_ = 0;
    }

    vertices_.clear();
    vertices_.shrink_to_fit();
    indices_.clear();
    indices_.shrink_to_fit();
    batches_.clear();
    batches_.shrink_to_fit();
    clip_stack_.clear();
    clip_stack_.shrink_to_fit();
    blocker_rects_.clear();
    blocker_rects_.shrink_to_fit();
    frame_text_input_.clear();
    frame_text_input_.shrink_to_fit();

    desc_set_ = VK_NULL_HANDLE;
    pipeline_color_format_ = VK_FORMAT_UNDEFINED;
    active_window_ = nullptr;
    ctx_ = nullptr;
    hovered_id_ = 0;
    active_id_ = 0;
    focused_text_id_ = 0;
    wants_mouse_ = false;
    text_input_enabled_ = false;
    initialized_ = false;
}

void UiCanvas::begin_frame(uint32_t width,
                           uint32_t height,
                           const platform::InputSystem& input,
                           platform::PlatformWindow* window) {
    vertices_.clear();
    indices_.clear();
    batches_.clear();
    clip_stack_.clear();
    blocker_rects_.clear();

    viewport_w_ = std::max(1u, width);
    viewport_h_ = std::max(1u, height);
    prev_mouse_pos_ = mouse_pos_;
    mouse_pos_ = input.mouse_position();
    mouse_down_ = input.is_mouse_button_pressed(1);
    mouse_just_pressed_ = input.just_mouse_button_pressed(1);
    mouse_just_released_ = input.just_mouse_button_released(1);
    wheel_delta_ = input.axis(platform::AxisId::Zoom);
    frame_text_input_.assign(input.text_input());
    active_window_ = window;

    hovered_id_ = 0;
    wants_mouse_ = false;
    text_input_requested_this_frame_ = false;

    if (mouse_just_pressed_) {
        focused_text_id_ = 0;
    }

    const VkRect2D full_sc{{0, 0}, {viewport_w_, viewport_h_}};
    clip_stack_.push_back(full_sc);
    batches_.push_back(UiDrawBatch{full_sc, 0, 0});
}

void UiCanvas::end_frame() {
    if (mouse_just_released_ || !mouse_down_) {
        active_id_ = 0;
    }

    wants_mouse_ = (hovered_id_ != 0) || (active_id_ != 0);
    if (!wants_mouse_) {
        for (const UiRect& r : blocker_rects_) {
            if (r.contains(mouse_pos_.x, mouse_pos_.y)) {
                wants_mouse_ = true;
                break;
            }
        }
    }

    if (active_window_) {
        const bool want_text = (focused_text_id_ != 0);
        if (want_text != text_input_enabled_) {
            active_window_->set_text_input_enabled(want_text);
            text_input_enabled_ = want_text;
        }
    }

    const uint64_t new_bytes =
        static_cast<uint64_t>(vertices_.capacity()) * sizeof(UiVertex) +
        static_cast<uint64_t>(indices_.capacity()) * sizeof(uint32_t);
    if (new_bytes > tracked_cpu_bytes_) {
        MemoryTracker::record_alloc(MemoryTag::Editor, static_cast<size_t>(new_bytes - tracked_cpu_bytes_));
        tracked_cpu_bytes_ = new_bytes;
    } else if (new_bytes < tracked_cpu_bytes_) {
        MemoryTracker::record_free(MemoryTag::Editor, static_cast<size_t>(tracked_cpu_bytes_ - new_bytes));
        tracked_cpu_bytes_ = new_bytes;
    }
}

void UiCanvas::update_current_batch_scissor() {
    const VkRect2D cur = clip_stack_.back();
    if (!batches_.empty()) {
        const VkRect2D& prev = batches_.back().scissor;
        if (prev.offset.x == cur.offset.x && prev.offset.y == cur.offset.y &&
            prev.extent.width == cur.extent.width && prev.extent.height == cur.extent.height) {
            return;
        }
        if (batches_.back().index_count == 0) {
            batches_.back().scissor = cur;
            return;
        }
    }
    batches_.push_back(UiDrawBatch{cur, static_cast<uint32_t>(indices_.size()), 0});
}

void UiCanvas::push_clip_rect(float x, float y, float w, float h) {
    const int32_t rx = std::max<int32_t>(0, static_cast<int32_t>(std::floor(x)));
    const int32_t ry = std::max<int32_t>(0, static_cast<int32_t>(std::floor(y)));
    const uint32_t rw = w > 0.0f ? static_cast<uint32_t>(std::ceil(w)) : 0u;
    const uint32_t rh = h > 0.0f ? static_cast<uint32_t>(std::ceil(h)) : 0u;
    const VkRect2D next = intersect_scissor(clip_stack_.back(), VkRect2D{{rx, ry}, {rw, rh}});
    clip_stack_.push_back(next);
    update_current_batch_scissor();
}

void UiCanvas::pop_clip_rect() {
    if (clip_stack_.size() > 1) {
        clip_stack_.pop_back();
        update_current_batch_scissor();
    }
}

bool UiCanvas::is_clipped_mouse() const noexcept {
    if (clip_stack_.empty()) {
        return false;
    }
    const VkRect2D& sc = clip_stack_.back();
    const float x0 = static_cast<float>(sc.offset.x);
    const float y0 = static_cast<float>(sc.offset.y);
    const float x1 = x0 + static_cast<float>(sc.extent.width);
    const float y1 = y0 + static_cast<float>(sc.extent.height);
    return !(mouse_pos_.x >= x0 && mouse_pos_.x <= x1 &&
             mouse_pos_.y >= y0 && mouse_pos_.y <= y1);
}

void UiCanvas::push_quad(float x0, float y0, float x1, float y1,
                         float u0, float v0, float u1, float v1, uint32_t color) {
    if (x1 <= x0 || y1 <= y0) {
        return;
    }
    if (batches_.empty()) {
        batches_.push_back(UiDrawBatch{clip_stack_.back(), 0, 0});
    }
    const uint32_t base = static_cast<uint32_t>(vertices_.size());
    vertices_.push_back(UiVertex{x0, y0, u0, v0, color});
    vertices_.push_back(UiVertex{x1, y0, u1, v0, color});
    vertices_.push_back(UiVertex{x1, y1, u1, v1, color});
    vertices_.push_back(UiVertex{x0, y1, u0, v1, color});

    indices_.push_back(base + 0);
    indices_.push_back(base + 1);
    indices_.push_back(base + 2);
    indices_.push_back(base + 0);
    indices_.push_back(base + 2);
    indices_.push_back(base + 3);
    batches_.back().index_count += 6;
}

void UiCanvas::add_rect_filled(float x, float y, float w, float h, uint32_t color) {
    push_quad(x, y, x + w, y + h, -1.0f, -1.0f, -1.0f, -1.0f, color);
}

void UiCanvas::add_rect_border(float x, float y, float w, float h, float thickness, uint32_t color) {
    const float t = std::max(1.0f, thickness);
    add_rect_filled(x, y, w, t, color);
    add_rect_filled(x, y + h - t, w, t, color);
    add_rect_filled(x, y + t, t, std::max(0.0f, h - 2.0f * t), color);
    add_rect_filled(x + w - t, y + t, t, std::max(0.0f, h - 2.0f * t), color);
}

void UiCanvas::add_line(float x0, float y0, float x1, float y1, float thickness, uint32_t color) {
    const float dx = x1 - x0;
    const float dy = y1 - y0;
    const float len = std::sqrt(dx * dx + dy * dy);
    if (len < 1e-3f) {
        return;
    }
    const float nx = (-dy / len) * (thickness * 0.5f);
    const float ny = (dx / len) * (thickness * 0.5f);
    if (batches_.empty()) {
        batches_.push_back(UiDrawBatch{clip_stack_.back(), 0, 0});
    }
    const uint32_t base = static_cast<uint32_t>(vertices_.size());
    vertices_.push_back(UiVertex{x0 + nx, y0 + ny, -1.0f, -1.0f, color});
    vertices_.push_back(UiVertex{x1 + nx, y1 + ny, -1.0f, -1.0f, color});
    vertices_.push_back(UiVertex{x1 - nx, y1 - ny, -1.0f, -1.0f, color});
    vertices_.push_back(UiVertex{x0 - nx, y0 - ny, -1.0f, -1.0f, color});
    indices_.push_back(base + 0);
    indices_.push_back(base + 1);
    indices_.push_back(base + 2);
    indices_.push_back(base + 0);
    indices_.push_back(base + 2);
    indices_.push_back(base + 3);
    batches_.back().index_count += 6;
}

void UiCanvas::add_text(float x, float y, std::string_view text, uint32_t color, float scale) {
    const float adv = 8.0f * scale;
    const float glyph_sz = 8.0f * scale;
    float cx = std::floor(x);
    float cy = std::floor(y);
    constexpr float inv_w = 1.0f / static_cast<float>(kAtlasWidth);
    constexpr float inv_h = 1.0f / static_cast<float>(kAtlasHeight);

    for (char raw_ch : text) {
        unsigned char ch = static_cast<unsigned char>(raw_ch);
        if (ch == '\n') {
            cx = std::floor(x);
            cy += glyph_sz + 2.0f * scale;
            continue;
        }
        if (ch < 32 || ch > 126) {
            ch = '?';
        }
        if (ch != ' ') {
            const uint32_t cell_x = (ch % 16) * 8;
            const uint32_t cell_y = (ch / 16) * 8;
            const float u0 = static_cast<float>(cell_x) * inv_w;
            const float v0 = static_cast<float>(cell_y) * inv_h;
            const float u1 = static_cast<float>(cell_x + 8) * inv_w;
            const float v1 = static_cast<float>(cell_y + 8) * inv_h;
            push_quad(cx, cy, cx + glyph_sz, cy + glyph_sz, u0, v0, u1, v1, color);
        }
        cx += adv;
    }
}

void UiCanvas::register_blocker_rect(float x, float y, float w, float h) {
    blocker_rects_.push_back(UiRect{x, y, w, h});
}

void UiCanvas::begin_panel(std::string_view title,
                           float x,
                           float y,
                           float w,
                           float h,
                           uint32_t bg_color) {
    register_blocker_rect(x, y, w, h);
    add_rect_filled(x, y, w, h, bg_color);
    add_rect_filled(x, y, w, 24.0f, pack_rgba(38, 44, 56, 245));
    add_rect_border(x, y, w, h, 1.0f, pack_rgba(68, 76, 92, 255));
    add_text(x + 8.0f, y + 7.0f, title, pack_rgba(225, 232, 245, 255), 1.0f);
    push_clip_rect(x + 1.0f, y + 25.0f, std::max(0.0f, w - 2.0f), std::max(0.0f, h - 26.0f));
}

void UiCanvas::end_panel() {
    pop_clip_rect();
}

void UiCanvas::begin_scroll_region(std::string_view id,
                                   float x,
                                   float y,
                                   float w,
                                   float h,
                                   float& scroll_y,
                                   float content_height) {
    (void)id;
    register_blocker_rect(x, y, w, h);
    const UiRect r{x, y, w, h};
    if (r.contains(mouse_pos_.x, mouse_pos_.y) && !is_clipped_mouse() && std::abs(wheel_delta_) > 1e-4f) {
        scroll_y -= wheel_delta_ * 24.0f;
    }
    const float max_scroll = std::max(0.0f, content_height - h);
    scroll_y = std::clamp(scroll_y, 0.0f, max_scroll);

    if (content_height > h && h > 4.0f) {
        const float ratio = h / content_height;
        const float thumb_h = std::max(16.0f, h * ratio);
        const float thumb_y = y + (max_scroll > 0.0f ? (scroll_y / max_scroll) * (h - thumb_h) : 0.0f);
        add_rect_filled(x + w - 5.0f, y, 4.0f, h, pack_rgba(20, 22, 28, 180));
        add_rect_filled(x + w - 5.0f, thumb_y, 4.0f, thumb_h, pack_rgba(95, 115, 150, 220));
    }

    push_clip_rect(x, y, w, h);
}

void UiCanvas::end_scroll_region() {
    pop_clip_rect();
}

bool UiCanvas::button(std::string_view id,
                      std::string_view label,
                      float x,
                      float y,
                      float w,
                      float h,
                      bool active_highlight) {
    register_blocker_rect(x, y, w, h);
    const uint64_t wid = hash_widget_id(id);
    const UiRect rect{x, y, w, h};
    const bool hovered = rect.contains(mouse_pos_.x, mouse_pos_.y) && !is_clipped_mouse();
    if (hovered) {
        hovered_id_ = wid;
        if (mouse_just_pressed_) {
            active_id_ = wid;
        }
    }
    const bool clicked = hovered && mouse_just_released_ && (active_id_ == wid);

    uint32_t bg = pack_rgba(50, 58, 72, 235);
    if (active_highlight) {
        bg = pack_rgba(56, 110, 185, 245);
    }
    if (active_id_ == wid) {
        bg = pack_rgba(40, 88, 155, 250);
    } else if (hovered) {
        bg = active_highlight ? pack_rgba(72, 130, 210, 250) : pack_rgba(68, 78, 98, 245);
    }

    add_rect_filled(x, y, w, h, bg);
    add_rect_border(x, y, w, h, 1.0f, pack_rgba(92, 105, 128, 255));
    const float tx = x + std::max(4.0f, (w - static_cast<float>(label.size()) * 8.0f) * 0.5f);
    const float ty = y + std::max(2.0f, (h - 8.0f) * 0.5f);
    add_text(tx, ty, label, pack_rgba(240, 245, 252, 255), 1.0f);
    return clicked;
}

bool UiCanvas::checkbox(std::string_view id,
                        std::string_view label,
                        float x,
                        float y,
                        float w,
                        float h,
                        bool& value) {
    register_blocker_rect(x, y, w, h);
    const uint64_t wid = hash_widget_id(id);
    const UiRect rect{x, y, w, h};
    const bool hovered = rect.contains(mouse_pos_.x, mouse_pos_.y) && !is_clipped_mouse();
    if (hovered) {
        hovered_id_ = wid;
        if (mouse_just_pressed_) {
            active_id_ = wid;
        }
    }
    bool changed = false;
    if (hovered && mouse_just_released_ && active_id_ == wid) {
        value = !value;
        changed = true;
    }

    const float box_sz = std::min(16.0f, std::max(10.0f, h - 4.0f));
    const float bx = x + 4.0f;
    const float by = y + (h - box_sz) * 0.5f;
    add_rect_filled(bx, by, box_sz, box_sz, value ? pack_rgba(64, 145, 235, 255) : pack_rgba(36, 40, 48, 255));
    add_rect_border(bx, by, box_sz, box_sz, 1.0f, hovered ? pack_rgba(140, 175, 230, 255) : pack_rgba(92, 105, 128, 255));
    add_text(bx + box_sz + 8.0f, y + (h - 8.0f) * 0.5f, label, pack_rgba(225, 230, 240, 255), 1.0f);
    return changed;
}

bool UiCanvas::slider_float(std::string_view id,
                            std::string_view label,
                            float x,
                            float y,
                            float w,
                            float h,
                            float& value,
                            float min_v,
                            float max_v) {
    register_blocker_rect(x, y, w, h);
    const uint64_t wid = hash_widget_id(id);
    const UiRect rect{x, y, w, h};
    const bool hovered = rect.contains(mouse_pos_.x, mouse_pos_.y) && !is_clipped_mouse();
    if (hovered) {
        hovered_id_ = wid;
        if (mouse_just_pressed_) {
            active_id_ = wid;
        }
    }

    bool changed = false;
    const float span = std::max(1e-6f, max_v - min_v);
    if (active_id_ == wid && mouse_down_) {
        const float t = std::clamp((mouse_pos_.x - x) / std::max(1.0f, w), 0.0f, 1.0f);
        const float nv = min_v + t * span;
        if (std::abs(nv - value) > 1e-6f) {
            value = nv;
            changed = true;
        }
    }

    const float frac = std::clamp((value - min_v) / span, 0.0f, 1.0f);
    add_rect_filled(x, y, w, h, pack_rgba(32, 36, 44, 245));
    add_rect_filled(x, y, w * frac, h, pack_rgba(62, 120, 195, 235));
    add_rect_border(x, y, w, h, 1.0f, hovered || active_id_ == wid ? pack_rgba(130, 170, 230, 255) : pack_rgba(78, 86, 102, 255));

    char buf[64]{};
    std::snprintf(buf, sizeof(buf), "%.*s: %.2f",
                  static_cast<int>(std::min<size_t>(label.size(), 24)), label.data(), value);
    add_text(x + 6.0f, y + (h - 8.0f) * 0.5f, buf, pack_rgba(235, 240, 248, 255), 1.0f);
    return changed;
}

bool UiCanvas::drag_float(std::string_view id,
                          std::string_view label,
                          float x,
                          float y,
                          float w,
                          float h,
                          float& value,
                          float speed,
                          float min_v,
                          float max_v) {
    register_blocker_rect(x, y, w, h);
    const uint64_t wid = hash_widget_id(id);
    const UiRect rect{x, y, w, h};
    const bool hovered = rect.contains(mouse_pos_.x, mouse_pos_.y) && !is_clipped_mouse();
    if (hovered) {
        hovered_id_ = wid;
        if (mouse_just_pressed_) {
            active_id_ = wid;
            drag_start_val_ = value;
            drag_start_mouse_x_ = mouse_pos_.x;
        }
    }

    bool changed = false;
    if (active_id_ == wid && mouse_down_) {
        const float dx = mouse_pos_.x - drag_start_mouse_x_;
        float nv = drag_start_val_ + dx * speed;
        if (max_v > min_v) {
            nv = std::clamp(nv, min_v, max_v);
        }
        if (std::abs(nv - value) > 1e-6f) {
            value = nv;
            changed = true;
        }
    }

    const uint32_t bg = (active_id_ == wid)
        ? pack_rgba(52, 66, 90, 250)
        : (hovered ? pack_rgba(44, 52, 66, 245) : pack_rgba(32, 36, 44, 245));
    add_rect_filled(x, y, w, h, bg);
    add_rect_border(x, y, w, h, 1.0f, hovered || active_id_ == wid ? pack_rgba(120, 165, 225, 255) : pack_rgba(74, 82, 98, 255));

    char buf[64]{};
    std::snprintf(buf, sizeof(buf), "%.*s: %.2f",
                  static_cast<int>(std::min<size_t>(label.size(), 16)), label.data(), value);
    add_text(x + 5.0f, y + (h - 8.0f) * 0.5f, buf, pack_rgba(232, 236, 245, 255), 1.0f);
    return changed;
}

bool UiCanvas::text_input(std::string_view id,
                          std::string_view label,
                          float x,
                          float y,
                          float w,
                          float h,
                          std::string& text) {
    register_blocker_rect(x, y, w, h);
    const uint64_t wid = hash_widget_id(id);
    const UiRect rect{x, y, w, h};
    const bool hovered = rect.contains(mouse_pos_.x, mouse_pos_.y) && !is_clipped_mouse();
    if (hovered) {
        hovered_id_ = wid;
        if (mouse_just_pressed_) {
            active_id_ = wid;
            focused_text_id_ = wid;
        }
    }

    bool changed = false;
    const bool focused = (focused_text_id_ == wid);
    if (focused) {
        text_input_requested_this_frame_ = true;
        for (char raw_c : frame_text_input_) {
            const unsigned char c = static_cast<unsigned char>(raw_c);
            if (c == '\b' || c == 0x7Fu) {
                if (!text.empty()) {
                    text.pop_back();
                    changed = true;
                }
            } else if (c == '\r' || c == '\n') {
                focused_text_id_ = 0;
                changed = true;
            } else if (c >= 32 && c <= 126) {
                if (text.size() < 63) {
                    text.push_back(static_cast<char>(c));
                    changed = true;
                }
            }
        }
    }

    add_rect_filled(x, y, w, h, focused ? pack_rgba(28, 34, 48, 255) : pack_rgba(24, 28, 36, 245));
    add_rect_border(x, y, w, h, 1.0f, focused ? pack_rgba(95, 165, 250, 255) : pack_rgba(78, 86, 102, 255));

    std::string display;
    if (!label.empty()) {
        display.append(label);
        display.append(": ");
    }
    display.append(text);
    if (focused) {
        display.push_back('_');
    }
    const size_t max_chars = static_cast<size_t>(std::max(1.0f, (w - 10.0f) / 8.0f));
    if (display.size() > max_chars) {
        display = display.substr(display.size() - max_chars);
    }
    add_text(x + 5.0f, y + (h - 8.0f) * 0.5f, display, pack_rgba(235, 240, 248, 255), 1.0f);
    return changed;
}

bool UiCanvas::tree_row(std::string_view id,
                        std::string_view label,
                        uint32_t depth,
                        bool selected,
                        bool has_children,
                        bool& expanded,
                        float x,
                        float y,
                        float w,
                        float h) {
    register_blocker_rect(x, y, w, h);
    const uint64_t wid = hash_widget_id(id);
    const UiRect rect{x, y, w, h};
    const bool hovered = rect.contains(mouse_pos_.x, mouse_pos_.y) && !is_clipped_mouse();
    if (hovered) {
        hovered_id_ = wid;
        if (mouse_just_pressed_) {
            active_id_ = wid;
        }
    }

    const float indent = static_cast<float>(depth) * 14.0f;
    const UiRect toggle_rect{x + indent + 2.0f, y, 16.0f, h};

    bool clicked = false;
    if (hovered && mouse_just_released_ && active_id_ == wid) {
        if (has_children && toggle_rect.contains(mouse_pos_.x, mouse_pos_.y)) {
            expanded = !expanded;
        } else {
            clicked = true;
        }
    }

    uint32_t bg = 0;
    if (selected) {
        bg = pack_rgba(52, 98, 165, 235);
    } else if (hovered) {
        bg = pack_rgba(46, 54, 68, 200);
    }
    if (bg != 0) {
        add_rect_filled(x, y, w, h, bg);
    }

    if (has_children) {
        add_text(x + indent + 4.0f, y + (h - 8.0f) * 0.5f, expanded ? "v" : ">",
                 pack_rgba(180, 195, 220, 255), 1.0f);
    }

    const float text_x = x + indent + 20.0f;
    const size_t max_chars = static_cast<size_t>(std::max(1.0f, (x + w - text_x - 4.0f) / 8.0f));
    const std::string_view clipped = label.substr(0, std::min(label.size(), max_chars));
    add_text(text_x, y + (h - 8.0f) * 0.5f, clipped,
             selected ? pack_rgba(255, 255, 255, 255) : pack_rgba(220, 226, 238, 255), 1.0f);

    return clicked;
}

Status UiCanvas::render(const render::OverlayRenderContext& ctx, uint32_t frame_slot) {
    if (!initialized_ || !ctx_ || ctx.cmd == VK_NULL_HANDLE || ctx.target_view == VK_NULL_HANDLE) {
        return {};
    }
    if (indices_.empty()) {
        return {};
    }
    if (auto st = ensure_pipeline(ctx.color_format); !st) {
        return st;
    }

    const uint32_t slot = frame_slot % kMaxFramesInFlight;
    FrameBuffers& fb = frame_buffers_[slot];
    if (auto st = ensure_frame_buffers(fb, vertices_.size(), indices_.size()); !st) {
        return st;
    }

    std::memcpy(fb.vtx_buf.alloc.mapped, vertices_.data(), vertices_.size() * sizeof(UiVertex));
    std::memcpy(fb.idx_buf.alloc.mapped, indices_.data(), indices_.size() * sizeof(uint32_t));

    const auto& vk = ctx_->vk();

    VkRenderingAttachmentInfo color_att{};
    color_att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    color_att.imageView = ctx.target_view;
    color_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    color_att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    color_att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

    VkRenderingInfo ri{};
    ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    ri.renderArea = VkRect2D{{0, 0}, {ctx.width, ctx.height}};
    ri.layerCount = 1;
    ri.colorAttachmentCount = 1;
    ri.pColorAttachments = &color_att;

    vk.cmd_begin_rendering(ctx.cmd, &ri);
    vk.cmd_bind_pipeline(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_);
    vk.cmd_bind_descriptor_sets(ctx.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                pipe_layout_, 0, 1, &desc_set_, 0, nullptr);

    const UiPush push{
        1.0f / static_cast<float>(std::max(1u, ctx.width)),
        1.0f / static_cast<float>(std::max(1u, ctx.height))
    };
    vk.cmd_push_constants(ctx.cmd, pipe_layout_, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(push), &push);

    const VkViewport vp{0.0f, 0.0f, static_cast<float>(ctx.width), static_cast<float>(ctx.height), 0.0f, 1.0f};
    vk.cmd_set_viewport(ctx.cmd, 0, 1, &vp);

    const VkDeviceSize zero_off = 0;
    vk.cmd_bind_vertex_buffers(ctx.cmd, 0, 1, &fb.vtx_buf.buffer, &zero_off);
    vk.cmd_bind_index_buffer(ctx.cmd, fb.idx_buf.buffer, 0, VK_INDEX_TYPE_UINT32);

    for (const UiDrawBatch& b : batches_) {
        if (b.index_count == 0 || b.scissor.extent.width == 0 || b.scissor.extent.height == 0) {
            continue;
        }
        VkRect2D sc = intersect_scissor(b.scissor, VkRect2D{{0, 0}, {ctx.width, ctx.height}});
        if (sc.extent.width == 0 || sc.extent.height == 0) {
            continue;
        }
        vk.cmd_set_scissor(ctx.cmd, 0, 1, &sc);
        vk.cmd_draw_indexed(ctx.cmd, b.index_count, 1, b.index_offset, 0, 0);
    }

    vk.cmd_end_rendering(ctx.cmd);
    return {};
}

Status UiCanvas::set_preview_texture(const uint8_t* rgba8, uint32_t width, uint32_t height) {
    if (!initialized_ || !ctx_ || !ctx_->is_initialized()) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "UiCanvas not initialized"));
    }
    if (!rgba8 || width == 0u || height == 0u) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "Invalid preview texture dimensions"));
    }

    const auto& vk = ctx_->vk();
    VkDevice dev = ctx_->device();
    if (vk.device_wait_idle) {
        vk.device_wait_idle(dev);
    }

    const size_t bytes = static_cast<size_t>(width) * height * 4u;
    const bool need_new_image = (!preview_tex_.is_valid() ||
                                 preview_tex_.width != width ||
                                 preview_tex_.height != height);
    if (need_new_image) {
        // Create & upload into a new GpuImage first so desc_set_ binding 1 NEVER references a destroyed view on failure
        auto img_res = ctx_->create_image_ex(
            width, height, 1, 1,
            VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT,
            VK_IMAGE_VIEW_TYPE_2D,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            1, 0, core::GpuMemoryCategory::UI);
        if (!img_res) {
            return std::unexpected(img_res.error());
        }
        rhi::GpuImage new_tex = *img_res;
        if (auto st = ctx_->upload_image_data(new_tex, rgba8, bytes, false); !st) {
            ctx_->destroy_image(new_tex);
            return st;
        }

        const VkDescriptorImageInfo prev_info{
            preview_sampler_, new_tex.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkWriteDescriptorSet write{};
        write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        write.dstSet = desc_set_;
        write.dstBinding = 1;
        write.descriptorCount = 1;
        write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        write.pImageInfo = &prev_info;
        vk.update_descriptor_sets(dev, 1, &write, 0, nullptr);

        rhi::GpuImage old_tex = preview_tex_;
        preview_tex_ = new_tex;
        ctx_->destroy_image(old_tex);
    } else {
        if (auto st = ctx_->upload_image_data(preview_tex_, rgba8, bytes, false); !st) {
            return st;
        }

        const VkDescriptorImageInfo prev_info{
            preview_sampler_, preview_tex_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkWriteDescriptorSet write{};
        write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        write.dstSet = desc_set_;
        write.dstBinding = 1;
        write.descriptorCount = 1;
        write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        write.pImageInfo = &prev_info;
        vk.update_descriptor_sets(dev, 1, &write, 0, nullptr);
    }

    has_preview_tex_ = true;
    preview_tex_w_ = width;
    preview_tex_h_ = height;
    return {};
}

void UiCanvas::clear_preview_texture() noexcept {
    has_preview_tex_ = false;
    preview_tex_w_ = 0u;
    preview_tex_h_ = 0u;
}

void UiCanvas::add_preview_image(float x, float y, float w, float h, uint32_t tint) {
    if (w <= 0.0f || h <= 0.0f || !has_preview_tex_) {
        return;
    }
    // u in [2.0, 3.0] selects binding 1 preview_tex in editor_ui.frag
    push_quad(x, y, x + w, y + h, 2.0f, 0.0f, 3.0f, 1.0f, tint);
}

} // namespace stratum::editor
