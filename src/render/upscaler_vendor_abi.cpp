#include "stratum/render/upscaler_vendor_abi.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <mutex>

namespace stratum::render {

namespace {

// Not an error: this GPU or its driver cannot run XeSS.
bool is_xess_unsupported(rhi::xess::XessResult rc) noexcept {
    return rc == rhi::xess::kXessResultErrorUnsupportedDevice || rc == rhi::xess::kXessResultErrorUnsupportedDriver;
}

std::wstring utf8_to_wide_ascii_safe(std::string_view s) {
    std::wstring w;
    w.reserve(s.size());
    for (unsigned char c : s) {
        w.push_back(static_cast<wchar_t>(c));
    }
    return w;
}

rhi::ngx::NgxResourceVk make_ngx_image_res(VkImage img,
                                           VkImageView view,
                                           VkFormat fmt,
                                           uint32_t w,
                                           uint32_t h,
                                           VkImageAspectFlags aspect,
                                           bool read_write) noexcept {
    rhi::ngx::NgxResourceVk r{};
    r.type = rhi::ngx::kNgxResourceTypeVkImage;
    r.read_write = read_write ? 1u : 0u;
    r.resource.image_view_info.image = img;
    r.resource.image_view_info.image_view = view;
    r.resource.image_view_info.format = fmt;
    r.resource.image_view_info.width = w;
    r.resource.image_view_info.height = h;
    r.resource.image_view_info.subresource_range = VkImageSubresourceRange{aspect, 0u, 1u, 0u, 1u};
    return r;
}

uint32_t vk_format_to_ffx_format(VkFormat fmt) noexcept {
    switch (fmt) {
        case VK_FORMAT_R32G32B32A32_SFLOAT: return rhi::ffx::kFfxSurfaceFormatR32G32B32A32Float;
        case VK_FORMAT_R16G16B16A16_SFLOAT: return rhi::ffx::kFfxSurfaceFormatR16G16B16A16Float;
        case VK_FORMAT_R32_SFLOAT:          return rhi::ffx::kFfxSurfaceFormatR32Float;
        case VK_FORMAT_D32_SFLOAT:          return rhi::ffx::kFfxSurfaceFormatR32Float;
        case VK_FORMAT_R16G16_SFLOAT:       return rhi::ffx::kFfxSurfaceFormatR16G16Float;
        case VK_FORMAT_R8_UNORM:            return rhi::ffx::kFfxSurfaceFormatR8Unorm;
        default:                            return rhi::ffx::kFfxSurfaceFormatUnknown;
    }
}

rhi::ffx::FfxResource make_ffx_image_res(const rhi::ffx::FfxFsrDispatchTable& ffx,
                                         VkImage img,
                                         VkFormat fmt,
                                         uint32_t w,
                                         uint32_t h,
                                         const wchar_t* name,
                                         uint32_t state) noexcept {
    rhi::ffx::FfxResourceDescription desc{};
    desc.type = rhi::ffx::kFfxResourceTypeTexture2D;
    desc.format = vk_format_to_ffx_format(fmt);
    desc.width = w;
    desc.height = h;
    desc.depth = 1u;
    desc.mip_count = 1u;

    if (img == VK_NULL_HANDLE) {
        rhi::ffx::FfxResource empty{};
        empty.description = desc;
        empty.state = state;
        return empty;
    }
    if (ffx.get_resource_vk != nullptr) {
        return ffx.get_resource_vk(reinterpret_cast<void*>(img), desc, name, state);
    }
    rhi::ffx::FfxResource res{};
    res.resource = reinterpret_cast<void*>(img);
    res.description = desc;
    res.state = state;
    if (name) {
        size_t i = 0u;
        while (i + 1u < 64u && name[i] != L'\0') {
            res.name[i] = name[i];
            ++i;
        }
        res.name[i] = L'\0';
    }
    return res;
}

rhi::xess::XessVkImageViewInfo make_xess_image_info(VkImage img,
                                                    VkImageView view,
                                                    VkFormat fmt,
                                                    uint32_t w,
                                                    uint32_t h,
                                                    VkImageAspectFlags aspect) noexcept {
    rhi::xess::XessVkImageViewInfo info{};
    info.image = img;
    info.image_view = view;
    info.format = fmt;
    info.width = w;
    info.height = h;
    info.subresource_range = VkImageSubresourceRange{aspect, 0u, 1u, 0u, 1u};
    return info;
}

struct TestHookRegistry {
    std::mutex mu;
    bool has_dlss = false;
    DlssTestDispatchHook dlss{};
    bool has_fsr = false;
    FsrTestDispatchHook fsr{};
    bool has_xess = false;
    XessTestDispatchHook xess{};
};

TestHookRegistry& hook_registry() {
    static TestHookRegistry s_reg;
    return s_reg;
}

} // namespace

uint32_t map_quality_to_ngx(UpscalerQuality q) noexcept {
    switch (q) {
        case UpscalerQuality::NativeAA:         return rhi::ngx::kNgxPerfQualityDlaa;
        case UpscalerQuality::UltraQuality:     return rhi::ngx::kNgxPerfQualityUltraQuality;
        case UpscalerQuality::Quality:          return rhi::ngx::kNgxPerfQualityMaxQuality;
        case UpscalerQuality::Balanced:         return rhi::ngx::kNgxPerfQualityBalanced;
        case UpscalerQuality::Performance:      return rhi::ngx::kNgxPerfQualityMaxPerf;
        case UpscalerQuality::UltraPerformance: return rhi::ngx::kNgxPerfQualityUltraPerf;
    }
    return rhi::ngx::kNgxPerfQualityMaxQuality;
}

uint32_t map_quality_to_ffx(UpscalerQuality q) noexcept {
    switch (q) {
        case UpscalerQuality::NativeAA:         return rhi::ffx::kFfxQualityModeNativeAA;
        case UpscalerQuality::UltraQuality:     return rhi::ffx::kFfxQualityModeQuality;
        case UpscalerQuality::Quality:          return rhi::ffx::kFfxQualityModeQuality;
        case UpscalerQuality::Balanced:         return rhi::ffx::kFfxQualityModeBalanced;
        case UpscalerQuality::Performance:      return rhi::ffx::kFfxQualityModePerformance;
        case UpscalerQuality::UltraPerformance: return rhi::ffx::kFfxQualityModeUltraPerformance;
    }
    return rhi::ffx::kFfxQualityModeQuality;
}

uint32_t map_quality_to_xess(UpscalerQuality q) noexcept {
    switch (q) {
        case UpscalerQuality::NativeAA:         return rhi::xess::kXessQualityAA;
        case UpscalerQuality::UltraQuality:     return rhi::xess::kXessQualityUltraQuality;
        case UpscalerQuality::Quality:          return rhi::xess::kXessQualityQuality;
        case UpscalerQuality::Balanced:         return rhi::xess::kXessQualityBalanced;
        case UpscalerQuality::Performance:      return rhi::xess::kXessQualityPerformance;
        case UpscalerQuality::UltraPerformance: return rhi::xess::kXessQualityUltraPerformance;
    }
    return rhi::xess::kXessQualityQuality;
}

bool is_cache_dir_disabled_sentinel(const char* raw) noexcept {
    if (!raw || raw[0] == '\0') return true;
    std::string lower;
    for (const unsigned char* p = reinterpret_cast<const unsigned char*>(raw); *p != '\0'; ++p) {
        if (std::isspace(*p)) continue;
        lower.push_back(static_cast<char>(std::tolower(*p)));
    }
    return lower.empty() || lower == "none" || lower == "off" || lower == "disabled" ||
           lower == "0" || lower == "false";
}

std::string resolve_upscaler_cache_dir(bool create_if_missing) {
    std::error_code ec;
    auto try_dir = [&](const std::filesystem::path& p) -> std::string {
        if (p.empty()) return {};
        if (create_if_missing) {
            std::filesystem::create_directories(p, ec);
            if (!ec && std::filesystem::is_directory(p, ec)) {
                return p.string();
            }
            return {};
        }
        return p.string();
    };
    if (const char* sc = std::getenv("STRATUM_CACHE_DIR"); !is_cache_dir_disabled_sentinel(sc)) {
        if (std::string d = try_dir(std::filesystem::path(sc) / "upscaler"); !d.empty()) {
            return d;
        }
    }
    if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg && xdg[0] != '\0') {
        if (std::string d = try_dir(std::filesystem::path(xdg) / "stratum" / "upscaler"); !d.empty()) {
            return d;
        }
    }
    if (const char* home = std::getenv("HOME"); home && home[0] != '\0') {
        if (std::string d = try_dir(std::filesystem::path(home) / ".cache" / "stratum" / "upscaler"); !d.empty()) {
            return d;
        }
    }
#if defined(_WIN32)
    if (const char* la = std::getenv("LOCALAPPDATA"); la && la[0] != '\0') {
        if (std::string d = try_dir(std::filesystem::path(la) / "Stratum" / "upscaler"); !d.empty()) {
            return d;
        }
    }
#endif
    const std::filesystem::path cwd = std::filesystem::current_path(ec);
    if (!ec && !cwd.empty()) {
        return cwd.string();
    }
    return ".";
}

Status evaluate_plugin_upscaler_dispatch(StratumPluginUpscalerEvaluateFn eval_fn,
                                         const StratumPluginUpscalerDispatchDesc& desc,
                                         void* user_data,
                                         std::string_view provider_name) {
    const std::string_view pname = provider_name.empty() ? std::string_view("plugin-upscaler") : provider_name;
    if (!eval_fn) {
        return std::unexpected(make_error(
            ErrorCode::PluginError,
            std::format("Plugin upscaler '{}' missing evaluate callback", pname)));
    }
    if (desc.vk_command_buffer == nullptr) {
        return std::unexpected(make_error(
            ErrorCode::InvalidArgument,
            std::format("Plugin upscaler '{}' received null command buffer", pname)));
    }
    const int32_t rc = eval_fn(&desc, user_data);
    if (rc != STRATUM_PLUGIN_OK) {
        return std::unexpected(make_error(
            ErrorCode::PluginError,
            std::format("Plugin upscaler '{}' evaluate failed (code {})", pname, rc)));
    }
    return {};
}

// ============================================================================
// 1. DlssNgxAbiSession Implementation
// ============================================================================

Status DlssNgxAbiSession::init(const rhi::ngx::NgxVulkanDispatchTable& table,
                               const VendorUpscalerCreateParams& params,
                               std::string_view runtime_label,
                               bool payload_present,
                               bool require_nvidia_vendor) {
    shutdown();
    start_failed_ = false;
    ngx_ = table;
    create_params_ = params;
    runtime_label_ = runtime_label.empty() ? std::string("libnvidia-ngx") : std::string(runtime_label);

    if (!ngx_.has_core_entry_points()) {
        detail_ = std::format("{} missing required NVSDK_NGX_VULKAN_* core entry points", runtime_label_);
        return std::unexpected(make_error(ErrorCode::PluginError, detail_));
    }

    // 1. Query required Vulkan extensions directly from the runtime
    unsigned int inst_ext_cnt = 0u;
    const char** inst_exts = nullptr;
    unsigned int dev_ext_cnt = 0u;
    const char** dev_exts = nullptr;
    const rhi::ngx::NgxResult ext_rc = ngx_.required_extensions(
        &inst_ext_cnt, &inst_exts, &dev_ext_cnt, &dev_exts);

    if (require_nvidia_vendor && params.vendor_id != rhi::ngx::kNgxVendorIdNvidia) {
        detail_ = std::format("{} detected (req_exts={}/{}); active GPU vendor 0x{:04X} is non-NVIDIA",
                              runtime_label_, inst_ext_cnt, dev_ext_cnt, params.vendor_id);
        return std::unexpected(make_error(ErrorCode::VulkanError, detail_));
    }

    if (ext_rc != rhi::ngx::kNgxSuccess) {
        start_failed_ = payload_present;
        detail_ = std::format("{} NVSDK_NGX_VULKAN_RequiredExtensions failed (0x{:X})", runtime_label_, ext_rc);
        return std::unexpected(make_error(ErrorCode::VulkanError, detail_));
    }

    if (dev_exts != nullptr && params.has_device_extension) {
        for (unsigned int i = 0u; i < dev_ext_cnt; ++i) {
            const char* req = dev_exts[i];
            if (req != nullptr && !params.has_device_extension(req)) {
                detail_ = std::format("{} requires unenabled Vulkan device extension '{}'", runtime_label_, req);
                return std::unexpected(make_error(ErrorCode::VulkanError, detail_));
            }
        }
    }

    // 2. ASan-safe pre-init payload check (prevents tripping NVIDIA driver 620.x stat(NULL) SEGV
    //    when no redistributable DLSS SR payload exists on Linux hosts)
    if (!payload_present) {
        detail_ = std::format(
            "{} live-probed on '{}' (ext_rc=0x{:X}, inst_exts={}, dev_exts={}, dlss_sr_payload=absent)",
            runtime_label_, params.device_name, ext_rc, inst_ext_cnt, dev_ext_cnt);
        return std::unexpected(make_error(ErrorCode::NotFound, detail_));
    }

    // 3. Prepare writable cache path & optional SDK search directory list (never /tmp!)
    const std::string cache_utf8 = params.cache_dir.empty()
        ? resolve_upscaler_cache_dir(/*create_if_missing=*/true)
        : params.cache_dir;
    const std::wstring cache_wide = utf8_to_wide_ascii_safe(cache_utf8);
    std::vector<std::wstring> wide_search_dirs;
    std::vector<const wchar_t*> search_ptrs;
    for (const std::string& d : params.sdk_search_dirs) {
        if (!d.empty()) {
            wide_search_dirs.push_back(utf8_to_wide_ascii_safe(d));
        }
    }
    search_ptrs.reserve(wide_search_dirs.size());
    for (const std::wstring& wd : wide_search_dirs) {
        search_ptrs.push_back(wd.c_str());
    }

    rhi::ngx::NgxFeatureCommonInfo common_info{};
    if (!search_ptrs.empty()) {
        common_info.path_list_info.path = search_ptrs.data();
        common_info.path_list_info.length = static_cast<unsigned int>(search_ptrs.size());
    }

    static constexpr unsigned long long kStratumNgxAppId = 0x5354524154554D01ULL;

    // 4. Optional GetFeatureRequirements probe if exported
    if (ngx_.get_feature_requirements != nullptr) {
        rhi::ngx::NgxFeatureDiscoveryInfo disc{};
        disc.sdk_version = rhi::ngx::kNgxVersionApi;
        disc.feature_id = rhi::ngx::kNgxFeatureSuperSampling;
        disc.identifier.identifier_type = 0u; // 0 = ApplicationId
        disc.identifier.v.application_id = kStratumNgxAppId;
        disc.application_data_path = cache_wide.c_str();
        disc.feature_info = &common_info;
        rhi::ngx::NgxFeatureRequirement req_out{};
        const rhi::ngx::NgxResult req_rc = ngx_.get_feature_requirements(
            params.instance, params.physical_device, &disc, &req_out);
        if (req_rc == rhi::ngx::kNgxSuccess &&
            req_out.feature_supported != static_cast<int32_t>(rhi::ngx::kNgxFeatureSupportFlagSupported)) {
            detail_ = std::format("{} GetFeatureRequirements reported unsupported (code={})",
                                  runtime_label_, req_out.feature_supported);
            return std::unexpected(make_error(ErrorCode::VulkanError, detail_));
        }
    }

    // 5. Initialize NGX Vulkan context
    rhi::ngx::NgxResult init_rc = rhi::ngx::kNgxFailBase;
    if (ngx_.init_ext2 != nullptr) {
        init_rc = ngx_.init_ext2(
            kStratumNgxAppId,
            cache_wide.c_str(),
            params.instance,
            params.physical_device,
            params.device,
            params.get_instance_proc_addr,
            params.get_device_proc_addr,
            rhi::ngx::kNgxVersionApi,
            &common_info);
    } else if (ngx_.init_project_id_ext != nullptr) {
        init_rc = ngx_.init_project_id_ext(
            "stratum-engine-dlss",
            rhi::ngx::kNgxEngineTypeCustom,
            "1.0.0",
            cache_wide.c_str(),
            params.instance,
            params.physical_device,
            params.device,
            params.get_instance_proc_addr,
            params.get_device_proc_addr,
            rhi::ngx::kNgxVersionApi,
            &common_info);
    } else if (ngx_.init != nullptr) {
        init_rc = ngx_.init(
            kStratumNgxAppId,
            cache_wide.c_str(),
            params.instance,
            params.physical_device,
            params.device,
            rhi::ngx::kNgxVersionApi);
    }

    if (init_rc != rhi::ngx::kNgxSuccess) {
        start_failed_ = init_rc != rhi::ngx::kNgxFailFeatureNotSupported;
        detail_ = std::format("{} NGX Vulkan init failed (0x{:X}) on '{}'",
                              runtime_label_, init_rc, params.device_name);
        return std::unexpected(make_error(ErrorCode::VulkanError, detail_));
    }
    ngx_initialized_ = true;

    // 6. Query capability parameters
    rhi::ngx::NgxParameter* caps = nullptr;
    if (ngx_.get_capability_parameters(&caps) == rhi::ngx::kNgxSuccess && caps != nullptr) {
        int sr_avail = 1;
        if (caps->Get(rhi::ngx::kNgxParamSuperSamplingAvailable, &sr_avail) == rhi::ngx::kNgxSuccess &&
            sr_avail == 0) {
            ngx_.destroy_parameters(caps);
            detail_ = std::format("{} capability query reported SuperSampling.Available=0 on '{}'",
                                  runtime_label_, params.device_name);
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, detail_));
        }
        ngx_.destroy_parameters(caps);
    }

    if (!ngx_.has_eval_entry_points()) {
        start_failed_ = true;
        detail_ = std::format("{} missing AllocateParameters/CreateFeature1/EvaluateFeature exports", runtime_label_);
        shutdown();
        return std::unexpected(make_error(ErrorCode::PluginError, detail_));
    }

    if (ngx_.allocate_parameters(&eval_params_) != rhi::ngx::kNgxSuccess || eval_params_ == nullptr) {
        start_failed_ = true;
        detail_ = std::format("{} NVSDK_NGX_VULKAN_AllocateParameters failed", runtime_label_);
        shutdown();
        return std::unexpected(make_error(ErrorCode::VulkanError, detail_));
    }

    if (auto st = create_dlss_feature(params); !st) {
        shutdown();
        return st;
    }

    supported_ = true;
    initialized_ = true;
    detail_ = std::format("{} DLSS-SR active on '{}' ({}x{} -> {}x{}, quality={})",
                          runtime_label_, params.device_name,
                          params.render_width, params.render_height,
                          params.display_width, params.display_height,
                          upscaler_quality_name(params.quality));
    return {};
}

Status DlssNgxAbiSession::create_dlss_feature(const VendorUpscalerCreateParams& params) {
    if (!eval_params_ || !ngx_.create_feature1) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "DLSS parameter block unavailable"));
    }
    eval_params_->Reset();

    // Stratum conventions: HDR input, low-res unjittered MVs, forward depth [0,1] (DepthInverted=0)
    uint32_t create_flags = rhi::ngx::kNgxFeatureFlagIsHdr | rhi::ngx::kNgxFeatureFlagMvLowRes;
    if (params.sharpness > 0.001f) {
        create_flags |= rhi::ngx::kNgxFeatureFlagDoSharpening;
    }

    eval_params_->Set(rhi::ngx::kNgxParamWidth, static_cast<unsigned int>(params.render_width));
    eval_params_->Set(rhi::ngx::kNgxParamHeight, static_cast<unsigned int>(params.render_height));
    eval_params_->Set(rhi::ngx::kNgxParamOutWidth, static_cast<unsigned int>(params.display_width));
    eval_params_->Set(rhi::ngx::kNgxParamOutHeight, static_cast<unsigned int>(params.display_height));
    eval_params_->Set(rhi::ngx::kNgxParamPerfQualityValue, static_cast<int>(map_quality_to_ngx(params.quality)));
    eval_params_->Set(rhi::ngx::kNgxParamDlssFeatureCreateFlags, static_cast<int>(create_flags));
    eval_params_->Set(rhi::ngx::kNgxParamDlssEnableOutputSubrects, 0);

    rhi::ngx::NgxHandle* handle = nullptr;
    rhi::ngx::NgxResult create_rc = rhi::ngx::kNgxFailBase;
    if (params.immediate_submit) {
        Status sub = params.immediate_submit([&](VkCommandBuffer cmd) {
            create_rc = ngx_.create_feature1(
                params.device, cmd, rhi::ngx::kNgxFeatureSuperSampling, eval_params_, &handle);
        });
        if (!sub) {
            start_failed_ = true;
            detail_ = std::format("{} immediate_submit failed during DLSS CreateFeature1: {}",
                                  runtime_label_, sub.error().message);
            return std::unexpected(sub.error());
        }
    } else {
        create_rc = ngx_.create_feature1(
            params.device, VK_NULL_HANDLE, rhi::ngx::kNgxFeatureSuperSampling, eval_params_, &handle);
    }

    if (create_rc != rhi::ngx::kNgxSuccess || handle == nullptr) {
        start_failed_ = create_rc != rhi::ngx::kNgxFailFeatureNotSupported;
        detail_ = std::format("{} NVSDK_NGX_VULKAN_CreateFeature1 failed (0x{:X})", runtime_label_, create_rc);
        return std::unexpected(make_error(ErrorCode::VulkanError, detail_));
    }

    dlss_handle_ = handle;
    return {};
}

void DlssNgxAbiSession::release_dlss_feature() noexcept {
    if (dlss_handle_ && ngx_.release_feature) {
        (void)ngx_.release_feature(dlss_handle_);
        dlss_handle_ = nullptr;
    }
}

Status DlssNgxAbiSession::resize(const VendorUpscalerCreateParams& params) {
    if (!initialized_ || !ngx_initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "DlssNgxAbiSession not initialized"));
    }
    create_params_.render_width = params.render_width;
    create_params_.render_height = params.render_height;
    create_params_.display_width = params.display_width;
    create_params_.display_height = params.display_height;
    create_params_.quality = params.quality;
    create_params_.sharpness = params.sharpness;
    if (params.immediate_submit) {
        create_params_.immediate_submit = params.immediate_submit;
    }

    release_dlss_feature();
    if (auto st = create_dlss_feature(create_params_); !st) {
        initialized_ = false;
        return st;
    }
    detail_ = std::format("{} DLSS-SR active on '{}' ({}x{} -> {}x{}, quality={})",
                          runtime_label_, create_params_.device_name,
                          create_params_.render_width, create_params_.render_height,
                          create_params_.display_width, create_params_.display_height,
                          upscaler_quality_name(create_params_.quality));
    return {};
}

Status DlssNgxAbiSession::evaluate(const VendorUpscalerEvalParams& eval) {
    if (!initialized_ || !dlss_handle_ || !eval_params_ || !ngx_.evaluate_feature) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "DlssNgxAbiSession not ready for evaluate"));
    }

    res_color_ = make_ngx_image_res(eval.color_image, eval.color_view, eval.color_format,
                                    eval.render_width, eval.render_height, VK_IMAGE_ASPECT_COLOR_BIT, false);
    res_depth_ = make_ngx_image_res(eval.depth_image, eval.depth_view, eval.depth_format,
                                    eval.render_width, eval.render_height, VK_IMAGE_ASPECT_DEPTH_BIT, false);
    res_mv_ = make_ngx_image_res(eval.velocity_image, eval.velocity_view, eval.velocity_format,
                                 eval.render_width, eval.render_height, VK_IMAGE_ASPECT_COLOR_BIT, false);
    res_reactive_ = make_ngx_image_res(eval.reactive_image, eval.reactive_view, eval.reactive_format,
                                       eval.render_width, eval.render_height, VK_IMAGE_ASPECT_COLOR_BIT, false);
    res_transparency_ = make_ngx_image_res(eval.transparency_image, eval.transparency_view, eval.transparency_format,
                                           eval.render_width, eval.render_height, VK_IMAGE_ASPECT_COLOR_BIT, false);
    res_exposure_ = make_ngx_image_res(eval.exposure_image, eval.exposure_view, eval.exposure_format,
                                       1u, 1u, VK_IMAGE_ASPECT_COLOR_BIT, false);
    res_output_ = make_ngx_image_res(eval.output_image, eval.output_view, eval.output_format,
                                     eval.display_width, eval.display_height, VK_IMAGE_ASPECT_COLOR_BIT, true);

    eval_params_->Set(rhi::ngx::kNgxParamColor, static_cast<void*>(&res_color_));
    eval_params_->Set(rhi::ngx::kNgxParamDepth, static_cast<void*>(&res_depth_));
    eval_params_->Set(rhi::ngx::kNgxParamMotionVectors, static_cast<void*>(&res_mv_));
    eval_params_->Set(rhi::ngx::kNgxParamOutput, static_cast<void*>(&res_output_));
    eval_params_->Set(rhi::ngx::kNgxParamReactiveMask,
                      (eval.reactive_image != VK_NULL_HANDLE) ? static_cast<void*>(&res_reactive_) : nullptr);
    eval_params_->Set(rhi::ngx::kNgxParamTransparencyMask,
                      (eval.transparency_image != VK_NULL_HANDLE) ? static_cast<void*>(&res_transparency_) : nullptr);
    eval_params_->Set(rhi::ngx::kNgxParamExposureTexture,
                      (eval.exposure_image != VK_NULL_HANDLE) ? static_cast<void*>(&res_exposure_) : nullptr);

    // Spec-exact sign conventions matching Stratum's projection jitter and (curr_ndc - prev_ndc)*0.5 MVs
    eval_params_->Set(rhi::ngx::kNgxParamJitterOffsetX, -eval.curr_jitter_px.x);
    eval_params_->Set(rhi::ngx::kNgxParamJitterOffsetY, -eval.curr_jitter_px.y);
    eval_params_->Set(rhi::ngx::kNgxParamMvScaleX, -static_cast<float>(eval.render_width));
    eval_params_->Set(rhi::ngx::kNgxParamMvScaleY, -static_cast<float>(eval.render_height));
    eval_params_->Set(rhi::ngx::kNgxParamSharpness, std::clamp(eval.sharpness, 0.0f, 1.0f));
    eval_params_->Set(rhi::ngx::kNgxParamPreExposure, std::max(eval.pre_exposure, 0.01f));
    eval_params_->Set(rhi::ngx::kNgxParamReset, eval.reset_history ? 1 : 0);
    eval_params_->Set(rhi::ngx::kNgxParamDlssRenderSubrectDimW, static_cast<unsigned int>(eval.render_width));
    eval_params_->Set(rhi::ngx::kNgxParamDlssRenderSubrectDimH, static_cast<unsigned int>(eval.render_height));

    const rhi::ngx::NgxResult rc = ngx_.evaluate_feature(eval.cmd, dlss_handle_, eval_params_, nullptr);
    if (rc != rhi::ngx::kNgxSuccess) {
        return std::unexpected(make_error(
            ErrorCode::VulkanError,
            std::format("{} NVSDK_NGX_VULKAN_EvaluateFeature failed (0x{:X})", runtime_label_, rc)));
    }
    ++eval_count_;
    return {};
}

void DlssNgxAbiSession::shutdown() noexcept {
    release_dlss_feature();
    if (eval_params_ && ngx_.destroy_parameters) {
        (void)ngx_.destroy_parameters(eval_params_);
        eval_params_ = nullptr;
    }
    if (ngx_initialized_) {
        if (ngx_.shutdown1) {
            (void)ngx_.shutdown1(create_params_.device);
        } else if (ngx_.shutdown) {
            (void)ngx_.shutdown();
        }
        ngx_initialized_ = false;
    }
    initialized_ = false;
    supported_ = false;
    ngx_ = {};
}

// ============================================================================
// 2. FsrFfxAbiSession Implementation
// ============================================================================

Status FsrFfxAbiSession::init(const rhi::ffx::FfxFsrDispatchTable& table,
                              const VendorUpscalerCreateParams& params,
                              std::string_view runtime_label) {
    shutdown();
    start_failed_ = false;
    ffx_ = table;
    create_params_ = params;
    runtime_label_ = runtime_label.empty() ? std::string("libffx_fsr3") : std::string(runtime_label);

    if (!ffx_.has_core_entry_points()) {
        detail_ = std::format("{} missing FidelityFX context create/dispatch/destroy symbols", runtime_label_);
        return std::unexpected(make_error(ErrorCode::PluginError, detail_));
    }

    vk_dev_ctx_.vk_device = params.device;
    vk_dev_ctx_.vk_physical_device = params.physical_device;
    vk_dev_ctx_.vk_device_proc_addr = params.get_device_proc_addr;

    if (ffx_.has_vk_backend_helpers()) {
        const size_t scratch_bytes = ffx_.get_scratch_memory_size_vk(params.physical_device, 1u);
        scratch_mem_.assign(std::max<size_t>(scratch_bytes, 64u), 0u);
        const rhi::ffx::FfxErrorCode iface_rc = ffx_.get_interface_vk(
            &backend_iface_,
            &vk_dev_ctx_,
            scratch_mem_.data(),
            scratch_mem_.size(),
            1u);
        if (iface_rc != rhi::ffx::kFfxOk) {
            start_failed_ = true;
            detail_ = std::format("{} ffxGetInterfaceVK failed (code {})", runtime_label_, iface_rc);
            shutdown();
            return std::unexpected(make_error(ErrorCode::VulkanError, detail_));
        }
    }

    context_ = std::make_unique<rhi::ffx::FfxUpscalerContext>();
    rhi::ffx::FfxFsr3UpscalerContextDescription cdesc{};
    // Stratum: HDR color, forward depth [0,1] (NOT inverted), low-res unjittered MVs
    cdesc.flags = rhi::ffx::kFfxFsr3FlagEnableHighDynamicRange;
    cdesc.max_render_size = rhi::ffx::FfxDimensions2D{params.render_width, params.render_height};
    cdesc.max_upscale_size = rhi::ffx::FfxDimensions2D{params.display_width, params.display_height};
    cdesc.backend_interface = backend_iface_;

    const rhi::ffx::FfxErrorCode crc = ffx_.context_create(context_.get(), &cdesc);
    if (crc != rhi::ffx::kFfxOk) {
        start_failed_ = true;
        detail_ = std::format("{} FidelityFX context create failed (code {})", runtime_label_, crc);
        shutdown();
        return std::unexpected(make_error(ErrorCode::VulkanError, detail_));
    }

    context_created_ = true;
    supported_ = true;
    initialized_ = true;
    detail_ = std::format("{} {} active on '{}' ({}x{} -> {}x{}, quality={})",
                          runtime_label_, ffx_.is_fsr3 ? "FSR3" : "FSR2",
                          params.device_name,
                          params.render_width, params.render_height,
                          params.display_width, params.display_height,
                          upscaler_quality_name(params.quality));
    return {};
}

Status FsrFfxAbiSession::resize(const VendorUpscalerCreateParams& params) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "FsrFfxAbiSession not initialized"));
    }
    const rhi::ffx::FfxFsrDispatchTable saved_tbl = ffx_;
    const std::string saved_lbl = runtime_label_;
    VendorUpscalerCreateParams merged = create_params_;
    merged.render_width = params.render_width;
    merged.render_height = params.render_height;
    merged.display_width = params.display_width;
    merged.display_height = params.display_height;
    merged.quality = params.quality;
    merged.sharpness = params.sharpness;
    return init(saved_tbl, merged, saved_lbl);
}

Status FsrFfxAbiSession::evaluate(const VendorUpscalerEvalParams& eval) {
    if (!initialized_ || !context_created_ || !context_ || !ffx_.context_dispatch) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "FsrFfxAbiSession not ready for dispatch"));
    }

    rhi::ffx::FfxFsr3UpscalerDispatchDescription dd{};
    dd.command_list = reinterpret_cast<void*>(eval.cmd);
    dd.color = make_ffx_image_res(ffx_, eval.color_image, eval.color_format,
                                  eval.render_width, eval.render_height, L"Color",
                                  rhi::ffx::kFfxResourceStateComputeRead);
    dd.depth = make_ffx_image_res(ffx_, eval.depth_image, eval.depth_format,
                                  eval.render_width, eval.render_height, L"Depth",
                                  rhi::ffx::kFfxResourceStateComputeRead);
    dd.motion_vectors = make_ffx_image_res(ffx_, eval.velocity_image, eval.velocity_format,
                                           eval.render_width, eval.render_height, L"MotionVectors",
                                           rhi::ffx::kFfxResourceStateComputeRead);
    dd.exposure = make_ffx_image_res(ffx_, eval.exposure_image, eval.exposure_format,
                                     1u, 1u, L"Exposure",
                                     rhi::ffx::kFfxResourceStateComputeRead);
    dd.reactive = make_ffx_image_res(ffx_, eval.reactive_image, eval.reactive_format,
                                     eval.render_width, eval.render_height, L"Reactive",
                                     rhi::ffx::kFfxResourceStateComputeRead);
    dd.transparency_and_composition = make_ffx_image_res(ffx_, eval.transparency_image, eval.transparency_format,
                                                         eval.render_width, eval.render_height, L"Transparency",
                                                         rhi::ffx::kFfxResourceStateComputeRead);
    dd.output = make_ffx_image_res(ffx_, eval.output_image, eval.output_format,
                                   eval.display_width, eval.display_height, L"Output",
                                   rhi::ffx::kFfxResourceStateUnorderedAccess);

    dd.jitter_offset = rhi::ffx::FfxFloatCoords2D{-eval.curr_jitter_px.x, -eval.curr_jitter_px.y};
    dd.motion_vector_scale = rhi::ffx::FfxFloatCoords2D{
        -static_cast<float>(eval.render_width),
        -static_cast<float>(eval.render_height)
    };
    dd.render_size = rhi::ffx::FfxDimensions2D{eval.render_width, eval.render_height};
    dd.upscale_size = rhi::ffx::FfxDimensions2D{eval.display_width, eval.display_height};
    dd.sharpness = std::clamp(eval.sharpness, 0.0f, 1.0f);
    dd.enable_sharpening = (dd.sharpness > 0.001f);
    dd.frame_time_delta_ms = std::clamp(eval.delta_ms, 0.1f, 1000.0f);
    dd.pre_exposure = std::max(eval.pre_exposure, 0.01f);
    dd.reset = eval.reset_history;
    dd.camera_near = std::max(eval.near_z, 1e-4f);
    dd.camera_far = std::max(eval.far_z, dd.camera_near + 1.0f);
    dd.camera_fov_angle_vertical = std::clamp(eval.fov_y_rad, 0.1f, 3.0f);
    dd.view_space_to_meters_factor = 1.0f;

    const rhi::ffx::FfxErrorCode drc = ffx_.context_dispatch(context_.get(), &dd);
    if (drc != rhi::ffx::kFfxOk) {
        return std::unexpected(make_error(
            ErrorCode::VulkanError,
            std::format("{} FidelityFX dispatch failed (code {})", runtime_label_, drc)));
    }
    ++eval_count_;
    return {};
}

void FsrFfxAbiSession::shutdown() noexcept {
    if (context_created_ && context_ && ffx_.context_destroy) {
        (void)ffx_.context_destroy(context_.get());
    }
    context_created_ = false;
    context_.reset();
    scratch_mem_.clear();
    scratch_mem_.shrink_to_fit();
    backend_iface_ = {};
    initialized_ = false;
    supported_ = false;
    ffx_ = {};
}

// ============================================================================
// 3. XessVkAbiSession Implementation
// ============================================================================

Status XessVkAbiSession::init(const rhi::xess::XessVulkanDispatchTable& table,
                              const VendorUpscalerCreateParams& params,
                              std::string_view runtime_label) {
    shutdown();
    start_failed_ = false;
    xess_ = table;
    create_params_ = params;
    runtime_label_ = runtime_label.empty() ? std::string("libxess") : std::string(runtime_label);

    if (!xess_.has_core_entry_points()) {
        detail_ = std::format("{} missing required xessVKCreateContext/Init/Execute/Destroy exports", runtime_label_);
        return std::unexpected(make_error(ErrorCode::PluginError, detail_));
    }

    if (xess_.get_required_device_extensions != nullptr && params.has_device_extension) {
        uint32_t ext_cnt = 0u;
        const char* const* exts = nullptr;
        const rhi::xess::XessResult erc = xess_.get_required_device_extensions(
            params.instance, params.physical_device, &ext_cnt, &exts);
        if (erc == rhi::xess::kXessResultSuccess && exts != nullptr) {
            for (uint32_t i = 0u; i < ext_cnt; ++i) {
                if (exts[i] != nullptr && !params.has_device_extension(exts[i])) {
                    detail_ = std::format("{} requires unenabled Vulkan device extension '{}'",
                                          runtime_label_, exts[i]);
                    return std::unexpected(make_error(ErrorCode::VulkanError, detail_));
                }
            }
        }
    }

    rhi::xess::XessContextHandle* ctx_handle = nullptr;
    const rhi::xess::XessResult crc = xess_.create_context(
        params.instance, params.physical_device, params.device, &ctx_handle);
    if (crc != rhi::xess::kXessResultSuccess || ctx_handle == nullptr) {
        start_failed_ = !is_xess_unsupported(crc);
        detail_ = std::format("{} xessVKCreateContext failed (code {}) on '{}'",
                              runtime_label_, crc, params.device_name);
        return std::unexpected(make_error(ErrorCode::VulkanError, detail_));
    }
    context_ = ctx_handle;

    const rhi::xess::Xess2d out_res{params.display_width, params.display_height};
    const uint32_t xess_q = map_quality_to_xess(params.quality);
    if (xess_.get_optimal_input_resolution != nullptr) {
        rhi::xess::Xess2d min_r{}, max_r{};
        if (xess_.get_optimal_input_resolution(context_, &out_res, xess_q, &optimal_input_, &min_r, &max_r) !=
            rhi::xess::kXessResultSuccess) {
            optimal_input_ = rhi::xess::Xess2d{params.render_width, params.render_height};
        }
    } else {
        optimal_input_ = rhi::xess::Xess2d{params.render_width, params.render_height};
    }

    rhi::xess::XessVkInitParams ip{};
    ip.output_resolution = out_res;
    ip.quality_setting = xess_q;
    // Stratum conventions: HDR input/output, low-res unjittered MVs, forward depth [0,1], responsive pixel mask enabled
    ip.init_flags = rhi::xess::kXessInitFlagResponsivePixelMask;
    ip.pipeline_cache = params.pipeline_cache;

    const rhi::xess::XessResult irc = xess_.init(context_, &ip);
    if (irc != rhi::xess::kXessResultSuccess) {
        start_failed_ = !is_xess_unsupported(irc);
        detail_ = std::format("{} xessVKInit failed (code {}) on '{}'",
                              runtime_label_, irc, params.device_name);
        shutdown();
        return std::unexpected(make_error(ErrorCode::VulkanError, detail_));
    }

    if (xess_.set_jitter_scale != nullptr) {
        (void)xess_.set_jitter_scale(context_, 1.0f, 1.0f);
    }
    if (xess_.set_velocity_scale != nullptr) {
        (void)xess_.set_velocity_scale(
            context_,
            -static_cast<float>(params.render_width),
            -static_cast<float>(params.render_height));
    }

    supported_ = true;
    initialized_ = true;
    detail_ = std::format("{} XeSS active on '{}' ({}x{} -> {}x{}, quality={})",
                          runtime_label_, params.device_name,
                          params.render_width, params.render_height,
                          params.display_width, params.display_height,
                          upscaler_quality_name(params.quality));
    return {};
}

Status XessVkAbiSession::resize(const VendorUpscalerCreateParams& params) {
    if (!initialized_) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "XessVkAbiSession not initialized"));
    }
    const rhi::xess::XessVulkanDispatchTable saved_tbl = xess_;
    const std::string saved_lbl = runtime_label_;
    VendorUpscalerCreateParams merged = create_params_;
    merged.render_width = params.render_width;
    merged.render_height = params.render_height;
    merged.display_width = params.display_width;
    merged.display_height = params.display_height;
    merged.quality = params.quality;
    merged.sharpness = params.sharpness;
    return init(saved_tbl, merged, saved_lbl);
}

Status XessVkAbiSession::evaluate(const VendorUpscalerEvalParams& eval) {
    if (!initialized_ || !context_ || !xess_.execute) {
        return std::unexpected(make_error(ErrorCode::InvalidArgument, "XessVkAbiSession not ready for execute"));
    }

    if (xess_.set_velocity_scale != nullptr) {
        (void)xess_.set_velocity_scale(
            context_,
            -static_cast<float>(eval.render_width),
            -static_cast<float>(eval.render_height));
    }

    rhi::xess::XessVkExecuteParams ep{};
    ep.color_texture = make_xess_image_info(eval.color_image, eval.color_view, eval.color_format,
                                            eval.render_width, eval.render_height, VK_IMAGE_ASPECT_COLOR_BIT);
    ep.velocity_texture = make_xess_image_info(eval.velocity_image, eval.velocity_view, eval.velocity_format,
                                               eval.render_width, eval.render_height, VK_IMAGE_ASPECT_COLOR_BIT);
    ep.depth_texture = make_xess_image_info(eval.depth_image, eval.depth_view, eval.depth_format,
                                            eval.render_width, eval.render_height, VK_IMAGE_ASPECT_DEPTH_BIT);
    ep.exposure_scale_texture = make_xess_image_info(eval.exposure_image, eval.exposure_view, eval.exposure_format,
                                                     1u, 1u, VK_IMAGE_ASPECT_COLOR_BIT);
    ep.responsive_pixel_mask_texture = make_xess_image_info(eval.reactive_image, eval.reactive_view, eval.reactive_format,
                                                            eval.render_width, eval.render_height, VK_IMAGE_ASPECT_COLOR_BIT);
    ep.output_texture = make_xess_image_info(eval.output_image, eval.output_view, eval.output_format,
                                             eval.display_width, eval.display_height, VK_IMAGE_ASPECT_COLOR_BIT);
    ep.jitter_offset_x = -eval.curr_jitter_px.x;
    ep.jitter_offset_y = -eval.curr_jitter_px.y;
    ep.exposure_scale = std::max(eval.pre_exposure, 0.01f);
    ep.reset_history = eval.reset_history ? 1u : 0u;
    ep.input_width = eval.render_width;
    ep.input_height = eval.render_height;

    const rhi::xess::XessResult erc = xess_.execute(context_, eval.cmd, &ep);
    if (erc != rhi::xess::kXessResultSuccess) {
        return std::unexpected(make_error(
            ErrorCode::VulkanError,
            std::format("{} xessVKExecute failed (code {})", runtime_label_, erc)));
    }
    ++eval_count_;
    return {};
}

void XessVkAbiSession::shutdown() noexcept {
    if (context_ && xess_.destroy_context) {
        (void)xess_.destroy_context(context_);
        context_ = nullptr;
    }
    initialized_ = false;
    supported_ = false;
    xess_ = {};
}

// ============================================================================
// Test Hook Registry
// ============================================================================

void set_dlss_test_dispatch_hook(const DlssTestDispatchHook* hook) {
    auto& reg = hook_registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    if (hook) {
        reg.has_dlss = true;
        reg.dlss = *hook;
    } else {
        reg.has_dlss = false;
        reg.dlss = {};
    }
}

void set_fsr_test_dispatch_hook(const FsrTestDispatchHook* hook) {
    auto& reg = hook_registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    if (hook) {
        reg.has_fsr = true;
        reg.fsr = *hook;
    } else {
        reg.has_fsr = false;
        reg.fsr = {};
    }
}

void set_xess_test_dispatch_hook(const XessTestDispatchHook* hook) {
    auto& reg = hook_registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    if (hook) {
        reg.has_xess = true;
        reg.xess = *hook;
    } else {
        reg.has_xess = false;
        reg.xess = {};
    }
}

bool get_dlss_test_dispatch_hook(DlssTestDispatchHook& out) {
    auto& reg = hook_registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    if (!reg.has_dlss) return false;
    out = reg.dlss;
    return true;
}

bool get_fsr_test_dispatch_hook(FsrTestDispatchHook& out) {
    auto& reg = hook_registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    if (!reg.has_fsr) return false;
    out = reg.fsr;
    return true;
}

bool get_xess_test_dispatch_hook(XessTestDispatchHook& out) {
    auto& reg = hook_registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    if (!reg.has_xess) return false;
    out = reg.xess;
    return true;
}

ScopedDlssTestHook::ScopedDlssTestHook(const DlssTestDispatchHook& hook) {
    auto& reg = hook_registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    had_prev_ = reg.has_dlss;
    if (had_prev_) {
        prev_ = reg.dlss;
    }
    reg.has_dlss = true;
    reg.dlss = hook;
}

ScopedDlssTestHook::~ScopedDlssTestHook() {
    set_dlss_test_dispatch_hook(had_prev_ ? &prev_ : nullptr);
}

ScopedFsrTestHook::ScopedFsrTestHook(const FsrTestDispatchHook& hook) {
    auto& reg = hook_registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    had_prev_ = reg.has_fsr;
    if (had_prev_) {
        prev_ = reg.fsr;
    }
    reg.has_fsr = true;
    reg.fsr = hook;
}

ScopedFsrTestHook::~ScopedFsrTestHook() {
    set_fsr_test_dispatch_hook(had_prev_ ? &prev_ : nullptr);
}

ScopedXessTestHook::ScopedXessTestHook(const XessTestDispatchHook& hook) {
    auto& reg = hook_registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    had_prev_ = reg.has_xess;
    if (had_prev_) {
        prev_ = reg.xess;
    }
    reg.has_xess = true;
    reg.xess = hook;
}

ScopedXessTestHook::~ScopedXessTestHook() {
    set_xess_test_dispatch_hook(had_prev_ ? &prev_ : nullptr);
}

} // namespace stratum::render
