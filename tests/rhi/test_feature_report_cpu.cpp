#include "stratum/core/memory.hpp"
#include "stratum/rhi/feature_report.hpp"
#include "stratum/scene/json.hpp"
#include "stratum/test/test_harness.hpp"

#include <cstdlib>
#include <string>
#include <vector>

using namespace stratum;
using namespace stratum::rhi;

namespace {

struct ScopedEnvVar {
    std::string name;
    bool had_prev = false;
    std::string prev_val;

    ScopedEnvVar(std::string n, const char* val) : name(std::move(n)) {
        if (const char* cur = std::getenv(name.c_str())) {
            had_prev = true;
            prev_val = cur;
        }
#if defined(_WIN32)
        _putenv_s(name.c_str(), val ? val : "");
#else
        if (val) {
            setenv(name.c_str(), val, 1);
        } else {
            unsetenv(name.c_str());
        }
#endif
    }

    ~ScopedEnvVar() {
#if defined(_WIN32)
        _putenv_s(name.c_str(), had_prev ? prev_val.c_str() : "");
#else
        if (had_prev) {
            setenv(name.c_str(), prev_val.c_str(), 1);
        } else {
            unsetenv(name.c_str());
        }
#endif
    }
};

VulkanDeviceSummary make_sample_nvidia_device() {
    VulkanDeviceSummary d{};
    d.index = 0u;
    d.device_name = "NVIDIA RTX PRO 4500 Blackwell";
    d.vendor_id = 0x10DEu;
    d.vendor_name = "NVIDIA";
    d.device_id = 0x2C31u;
    d.device_type = static_cast<uint32_t>(VulkanDeviceType::DiscreteGpu);
    d.device_type_name = "discrete";
    d.driver_id = 4u;
    d.driver_name = "NVIDIA";
    d.driver_info = "620.85.02";
    d.raw_driver_version = 0x9B154080u;
    d.raw_api_version = (1u << 22u) | (4u << 12u) | 357u;
    d.api_version = "1.4.357";
    d.conformance_version = "1.4.3.3";
    d.dedicated_vram_bytes = 34207694848ULL;
    d.hardware_accelerated = true;
    d.meets_minimum_requirements = true;
    d.has_memory_budget = true;
    d.has_swapchain = true;
    d.has_swapchain_colorspace = true;
    d.has_hdr10_st2084 = true;
    d.has_scrgb_linear = true;
    d.has_bindless_textures = true;
    d.has_fill_mode_non_solid = true;
    d.has_texture_compression_bc = true;
    d.has_mesh_shader = true;
    d.has_fragment_stores_and_atomics = true;
    d.has_sparse_binding = true;
    d.has_sparse_residency_image2d = true;
    d.has_acceleration_structure = true;
    d.has_ray_query = true;
    d.has_ray_tracing_pipeline = true;
    d.has_timeline_semaphore = true;
    d.has_timestamps = true;
    d.timestamp_valid_bits = 64u;
    d.timestamp_period_ns = 1.0f;
    d.has_multi_draw_indirect = true;
    d.has_draw_indirect_first_instance = true;
    d.has_dynamic_rendering = true;
    d.has_synchronization2 = true;
    d.max_image_dimension_2d = 32768u;
    return d;
}

VulkanDeviceSummary make_sample_amd_device() {
    VulkanDeviceSummary d{};
    d.index = 1u;
    d.device_name = "AMD Ryzen 7 9800X3D 8-Core Processor (RADV RAPHAEL_MENDOCINO)";
    d.vendor_id = 0x1002u;
    d.vendor_name = "AMD";
    d.device_id = 0x13C0u;
    d.device_type = static_cast<uint32_t>(VulkanDeviceType::IntegratedGpu);
    d.device_type_name = "integrated";
    d.driver_id = 3u;
    d.driver_name = "radv";
    d.driver_info = "Mesa 26.3.3-arch3.1";
    d.raw_driver_version = 0x06803003u;
    d.raw_api_version = (1u << 22u) | (4u << 12u) | 363u;
    d.api_version = "1.4.363";
    d.conformance_version = "1.4.5.3";
    d.dedicated_vram_bytes = 23073378304ULL;
    d.hardware_accelerated = true;
    d.meets_minimum_requirements = true;
    d.has_memory_budget = true;
    d.has_swapchain = true;
    d.has_swapchain_colorspace = true;
    d.has_bindless_textures = true;
    d.has_fill_mode_non_solid = true;
    d.has_texture_compression_bc = true;
    d.has_mesh_shader = true;
    d.has_fragment_stores_and_atomics = true;
    d.has_sparse_binding = true;
    d.has_sparse_residency_image2d = true;
    d.has_acceleration_structure = true;
    d.has_ray_query = true;
    d.has_ray_tracing_pipeline = true;
    d.has_timeline_semaphore = true;
    d.has_timestamps = true;
    d.timestamp_valid_bits = 64u;
    d.timestamp_period_ns = 10.0f;
    d.has_multi_draw_indirect = true;
    d.has_draw_indirect_first_instance = true;
    d.has_dynamic_rendering = true;
    d.has_synchronization2 = true;
    d.max_image_dimension_2d = 16384u;
    return d;
}

VulkanDeviceSummary make_sample_lavapipe_device() {
    VulkanDeviceSummary d{};
    d.index = 2u;
    d.device_name = "llvmpipe (LLVM 19.1.0, 256 bits)";
    d.vendor_id = 0x10005u;
    d.vendor_name = "Mesa";
    d.device_id = 0u;
    d.device_type = static_cast<uint32_t>(VulkanDeviceType::Cpu);
    d.device_type_name = "cpu";
    d.driver_id = 13u;
    d.driver_name = "llvmpipe";
    d.driver_info = "Mesa 26.0.0 (LLVM 19.1.0)";
    d.raw_api_version = (1u << 22u) | (3u << 12u) | 289u;
    d.api_version = "1.3.289";
    d.conformance_version = "1.3.1.1";
    d.dedicated_vram_bytes = 0ULL;
    d.hardware_accelerated = false;
    d.meets_minimum_requirements = true;
    d.has_dynamic_rendering = true;
    d.has_synchronization2 = true;
    d.has_timeline_semaphore = true;
    d.has_timestamps = false;
    d.timestamp_valid_bits = 0u;
    d.timestamp_period_ns = 0.0f;
    d.max_image_dimension_2d = 16384u;
    return d;
}

} // namespace

STRATUM_TEST(FeatureStateTransitionsAndHelpers) {
    FeatureStatusEntry e{};
    STRATUM_EXPECT_EQ(e.state(), FeatureState::Unsupported);
    STRATUM_EXPECT_EQ(to_string(e.state()), std::string_view("unsupported"));

    e.hardware_supported = true;
    STRATUM_EXPECT_EQ(e.state(), FeatureState::SupportedInactive);
    STRATUM_EXPECT_EQ(to_string(e.state()), std::string_view("supported_inactive"));

    e.requested = true;
    e.active = true;
    e.fallback_active = false;
    STRATUM_EXPECT_EQ(e.state(), FeatureState::Active);
    STRATUM_EXPECT_EQ(to_string(e.state()), std::string_view("active"));

    // Fallback takes precedence when active is false and fallback_active is true
    e.active = false;
    e.fallback_active = true;
    STRATUM_EXPECT_EQ(e.state(), FeatureState::FallbackActive);
    STRATUM_EXPECT_EQ(to_string(e.state()), std::string_view("fallback_active"));

    // Even when hardware_supported is false, requested fallback reports FallbackActive
    e.hardware_supported = false;
    STRATUM_EXPECT_EQ(e.state(), FeatureState::FallbackActive);

    FeatureState parsed{};
    STRATUM_EXPECT_TRUE(parse_feature_state("unsupported", parsed));
    STRATUM_EXPECT_EQ(parsed, FeatureState::Unsupported);
    STRATUM_EXPECT_TRUE(parse_feature_state("SUPPORTED_INACTIVE", parsed));
    STRATUM_EXPECT_EQ(parsed, FeatureState::SupportedInactive);
    STRATUM_EXPECT_TRUE(parse_feature_state("Active", parsed));
    STRATUM_EXPECT_EQ(parsed, FeatureState::Active);
    STRATUM_EXPECT_TRUE(parse_feature_state("fallback_active", parsed));
    STRATUM_EXPECT_EQ(parsed, FeatureState::FallbackActive);
    STRATUM_EXPECT_FALSE(parse_feature_state("bogus_state", parsed));

    STRATUM_EXPECT_EQ(vulkan_vendor_name(0x10DEu), std::string_view("NVIDIA"));
    STRATUM_EXPECT_EQ(vulkan_vendor_name(0x1002u), std::string_view("AMD"));
    STRATUM_EXPECT_EQ(vulkan_vendor_name(0x8086u), std::string_view("Intel"));
    STRATUM_EXPECT_EQ(vulkan_vendor_name(0x10005u), std::string_view("Mesa"));
    STRATUM_EXPECT_EQ(vulkan_driver_id_name(3u), std::string_view("MESA_RADV"));
    STRATUM_EXPECT_EQ(vulkan_driver_id_name(4u), std::string_view("NVIDIA_PROPRIETARY"));
    STRATUM_EXPECT_EQ(vulkan_driver_id_name(13u), std::string_view("MESA_LLVMPIPE"));
    STRATUM_EXPECT_EQ(format_vulkan_api_version((1u << 22u) | (4u << 12u) | 357u), std::string("1.4.357"));

    uint32_t dt = 99u;
    STRATUM_EXPECT_TRUE(parse_vulkan_device_type("discrete", dt));
    STRATUM_EXPECT_EQ(dt, static_cast<uint32_t>(VulkanDeviceType::DiscreteGpu));
    STRATUM_EXPECT_TRUE(parse_vulkan_device_type("igpu", dt));
    STRATUM_EXPECT_EQ(dt, static_cast<uint32_t>(VulkanDeviceType::IntegratedGpu));
    STRATUM_EXPECT_TRUE(parse_vulkan_device_type("software", dt));
    STRATUM_EXPECT_EQ(dt, static_cast<uint32_t>(VulkanDeviceType::Cpu));
    STRATUM_EXPECT_FALSE(parse_vulkan_device_type("quantum_gpu", dt));
}

STRATUM_TEST(VkDeviceSelectionParsingEnvAndMatching) {
    // Empty / auto
    auto r_empty = parse_vk_device_selection("");
    STRATUM_EXPECT_TRUE(r_empty.has_value() && r_empty->is_empty());
    STRATUM_EXPECT_EQ(r_empty->describe(), std::string("auto"));

    auto r_auto = parse_vk_device_selection("AUTO");
    STRATUM_EXPECT_TRUE(r_auto.has_value() && r_auto->is_empty());

    // Index selectors
    auto r_idx0 = parse_vk_device_selection("0");
    STRATUM_EXPECT_TRUE(r_idx0.has_value() && r_idx0->gpu_index == 0);
    auto r_idx1 = parse_vk_device_selection("index=1");
    STRATUM_EXPECT_TRUE(r_idx1.has_value() && r_idx1->gpu_index == 1);
    auto r_gpu2 = parse_vk_device_selection("gpu=2");
    STRATUM_EXPECT_TRUE(r_gpu2.has_value() && r_gpu2->gpu_index == 2);

    // Negative, overflowing, bare-hex, composed-auto, & malformed selectors rejected cleanly
    STRATUM_EXPECT_FALSE(parse_vk_device_selection("-1").has_value());
    STRATUM_EXPECT_FALSE(parse_vk_device_selection("index=-3").has_value());
    STRATUM_EXPECT_FALSE(parse_vk_device_selection("type=not_a_type").has_value());
    STRATUM_EXPECT_FALSE(parse_vk_device_selection("vendor=0xZZZ").has_value());
    STRATUM_EXPECT_FALSE(parse_vk_device_selection("vendor=0x").has_value());
    STRATUM_EXPECT_FALSE(parse_vk_device_selection("vendor=0").has_value());
    STRATUM_EXPECT_FALSE(parse_vk_device_selection("unknown_key=foo").has_value());
    STRATUM_EXPECT_FALSE(parse_vk_device_selection("0,,1").has_value());
    STRATUM_EXPECT_FALSE(parse_vk_device_selection("name=").has_value());
    STRATUM_EXPECT_FALSE(parse_vk_device_selection("0x").has_value());
    STRATUM_EXPECT_FALSE(parse_vk_device_selection("0X").has_value());
    STRATUM_EXPECT_FALSE(parse_vk_device_selection("999999999999999999999").has_value());
    STRATUM_EXPECT_FALSE(parse_vk_device_selection("-999999999999999999999").has_value());
    STRATUM_EXPECT_FALSE(parse_vk_device_selection("2147483648").has_value());
    STRATUM_EXPECT_FALSE(parse_vk_device_selection("+1").has_value());
    STRATUM_EXPECT_FALSE(parse_vk_device_selection("0,auto").has_value());
    STRATUM_EXPECT_FALSE(parse_vk_device_selection("auto,1").has_value());
    STRATUM_EXPECT_FALSE(parse_vk_device_selection("vendor=amd,auto").has_value());

    // vendor= numeric IDs ALWAYS parse as hex (with or without 0x prefix)
    auto r_v_nv_hex = parse_vk_device_selection("vendor=10de");
    STRATUM_EXPECT_TRUE(r_v_nv_hex.has_value() && r_v_nv_hex->vendor_id == 0x10DEu);
    auto r_v_amd_hex = parse_vk_device_selection("vendor=1002");
    STRATUM_EXPECT_TRUE(r_v_amd_hex.has_value() && r_v_amd_hex->vendor_id == 0x1002u);
    auto r_v_mesa_hex = parse_vk_device_selection("vendor=10005");
    STRATUM_EXPECT_TRUE(r_v_mesa_hex.has_value() && r_v_mesa_hex->vendor_id == 0x10005u);
    auto r_v_nv_0x = parse_vk_device_selection("vendor=0x10DE");
    STRATUM_EXPECT_TRUE(r_v_nv_0x.has_value() && r_v_nv_0x->vendor_id == 0x10DEu);

    // Type, vendor, name, and composed selectors
    auto r_int = parse_vk_device_selection("integrated");
    STRATUM_EXPECT_TRUE(r_int.has_value() && r_int->device_type.has_value() &&
                        *r_int->device_type == static_cast<uint32_t>(VulkanDeviceType::IntegratedGpu));

    auto r_nv = parse_vk_device_selection("nvidia");
    STRATUM_EXPECT_TRUE(r_nv.has_value() && r_nv->vendor_id == 0x10DEu);

    auto r_hex = parse_vk_device_selection("0x1002");
    STRATUM_EXPECT_TRUE(r_hex.has_value() && r_hex->vendor_id == 0x1002u);

    auto r_sub = parse_vk_device_selection("RAPHAEL_MENDOCINO");
    STRATUM_EXPECT_TRUE(r_sub.has_value() && r_sub->name_substr == "RAPHAEL_MENDOCINO");

    auto r_comp = parse_vk_device_selection("vendor=amd,type=integrated,name=radv");
    STRATUM_EXPECT_TRUE(r_comp.has_value());
    if (r_comp) {
        STRATUM_EXPECT_EQ(r_comp->vendor_id, 0x1002u);
        STRATUM_EXPECT_TRUE(r_comp->device_type.has_value());
        STRATUM_EXPECT_EQ(*r_comp->device_type, static_cast<uint32_t>(VulkanDeviceType::IntegratedGpu));
        STRATUM_EXPECT_EQ(r_comp->name_substr, std::string("radv"));
    }

    // Matching logic against NVIDIA Blackwell (GPU0), AMD RADV (GPU1), and Lavapipe (GPU2)
    const VulkanDeviceSummary nv = make_sample_nvidia_device();
    const VulkanDeviceSummary amd = make_sample_amd_device();
    const VulkanDeviceSummary lvp = make_sample_lavapipe_device();

    STRATUM_EXPECT_TRUE(matches_vk_device_selection(nv, *r_idx0));
    STRATUM_EXPECT_FALSE(matches_vk_device_selection(amd, *r_idx0));
    STRATUM_EXPECT_TRUE(matches_vk_device_selection(amd, *r_idx1));
    STRATUM_EXPECT_TRUE(matches_vk_device_selection(amd, *r_comp));
    STRATUM_EXPECT_FALSE(matches_vk_device_selection(nv, *r_comp));
    STRATUM_EXPECT_FALSE(matches_vk_device_selection(lvp, *r_comp));

    auto r_cpu = parse_vk_device_selection("cpu");
    STRATUM_EXPECT_TRUE(r_cpu.has_value());
    STRATUM_EXPECT_FALSE(matches_vk_device_selection(nv, *r_cpu));
    STRATUM_EXPECT_FALSE(matches_vk_device_selection(amd, *r_cpu));
    STRATUM_EXPECT_TRUE(matches_vk_device_selection(lvp, *r_cpu));

    auto r_miss = parse_vk_device_selection("NonExistentGpuXYZ");
    STRATUM_EXPECT_TRUE(r_miss.has_value());
    STRATUM_EXPECT_FALSE(matches_vk_device_selection(nv, *r_miss));
    STRATUM_EXPECT_FALSE(matches_vk_device_selection(amd, *r_miss));
    STRATUM_EXPECT_FALSE(matches_vk_device_selection(lvp, *r_miss));

    // Environment variable parsing (STRATUM_VK_DEVICE + STRATUM_VK_GPU_TYPE)
    {
        ScopedEnvVar e1("STRATUM_VK_DEVICE", "vendor=amd");
        ScopedEnvVar e2("STRATUM_VK_GPU_TYPE", "integrated");
        auto env_sel = parse_vk_device_selection_from_env();
        STRATUM_EXPECT_TRUE(env_sel.has_value());
        if (env_sel) {
            STRATUM_EXPECT_EQ(env_sel->vendor_id, 0x1002u);
            STRATUM_EXPECT_TRUE(env_sel->device_type.has_value());
            STRATUM_EXPECT_EQ(*env_sel->device_type, static_cast<uint32_t>(VulkanDeviceType::IntegratedGpu));
            STRATUM_EXPECT_TRUE(matches_vk_device_selection(amd, *env_sel));
            STRATUM_EXPECT_FALSE(matches_vk_device_selection(nv, *env_sel));
        }
    }
    {
        ScopedEnvVar e1("STRATUM_VK_DEVICE", "auto");
        ScopedEnvVar e2("STRATUM_VK_GPU_TYPE", "  AUTO  ");
        auto env_auto = parse_vk_device_selection_from_env();
        STRATUM_EXPECT_TRUE(env_auto.has_value() && env_auto->is_empty());
    }
    {
        ScopedEnvVar e1("STRATUM_VK_DEVICE", nullptr);
        ScopedEnvVar e2("STRATUM_VK_GPU_TYPE", "invalid_gpu_type");
        auto bad_env = parse_vk_device_selection_from_env();
        STRATUM_EXPECT_FALSE(bad_env.has_value());
        STRATUM_EXPECT_EQ(bad_env.error().code, ErrorCode::InvalidArgument);
    }
}

STRATUM_TEST(HardwareFeatureReportDeterministicJsonRoundTrip) {
    HardwareFeatureReport rep{};
    rep.backend = "vulkan";
    rep.vulkan_active = true;
    rep.selected_device = make_sample_amd_device();
    rep.enumerated_devices = {
        make_sample_nvidia_device(),
        make_sample_amd_device(),
        make_sample_lavapipe_device()
    };
    rep.validation_layer_available = true;
    rep.sync_validation_available = true;
    rep.sparse_probe_verified = true;
    rep.vt_active_mode = "physical_tile_atlas";
    rep.upscaler_requested = "dlss";
    rep.upscaler_active = "NativeTSR";
    rep.upscaler_ngx_detected = true;
    rep.upscaler_dlss_supported = false;
    rep.upscaler_fsr_detected = false;

    rep.features = {
        {std::string(kFeatureMeshShader), true, true, true, false, "vk_ext_mesh_shader",
         "Active on \"RADV\" via task+mesh pipeline"},
        {std::string(kFeatureRayQuery), true, true, true, false, "vk_khr_ray_query",
         "Active for RT shadows & GI"},
        {std::string(kFeatureRtPipeline), true, true, true, false, "vk_khr_ray_tracing_pipeline_sbt",
         "Active with aligned SBT"},
        {std::string(kFeatureSparseResidency2D), true, true, false, true, "physical_tile_atlas",
         "sparse_probe_verified=true; live VT active_mode=\"physical_tile_atlas\""},
        {std::string(kFeatureFragmentStores), true, true, true, false, "vt_feedback_storage_image",
         "1/4-res feedback image active"},
        {std::string(kFeatureDescriptorIndexing), true, true, true, false, "bindless_1024_update_after_bind",
         "1024 bindless slots"},
        {std::string(kFeatureTimelineSemaphore), true, false, false, false, "binary_semaphore_fence",
         "Probed & enabled on VkDevice; pacing via binary semaphores"},
        {std::string(kFeatureTimestamps), true, true, true, false, "vk_query_pool_timestamp",
         "64 valid bits, 10.00 ns"},
        {std::string(kFeatureDynamicRenderingSync2), true, true, true, false, "vk13_dynamic_rendering_sync2",
         "Vulkan 1.3 core"},
        {std::string(kFeatureHdrSwapchain), false, false, false, false, "headless_offscreen_ldr",
         "Headless mode\nNo swapchain surface"},
        {std::string(kFeatureUpscaler), false, true, false, true, "native_tsr_fallback",
         "DLSS unavailable on non-NVIDIA vendor 0x1002 -> fallback NativeTSR"},
        {std::string(kFeaturePipelineCache), true, true, true, false, "warm",
         "Loaded 262144 bytes from C:\\cache\\stpc"},
        {std::string(kFeatureSyncValidation), true, true, true, false, "khronos_sync_validation",
         "VVL SyncVal active"}
    };

    STRATUM_EXPECT_EQ(rep.features.size(), 13u);
    STRATUM_EXPECT_EQ(rep.count_by_state(FeatureState::Active), 9u);
    STRATUM_EXPECT_EQ(rep.count_by_state(FeatureState::FallbackActive), 2u);
    STRATUM_EXPECT_EQ(rep.count_by_state(FeatureState::SupportedInactive), 1u);
    STRATUM_EXPECT_EQ(rep.count_by_state(FeatureState::Unsupported), 1u);
    STRATUM_EXPECT_EQ(rep.active_feature_names().size(), 9u);
    STRATUM_EXPECT_EQ(rep.fallback_feature_names().size(), 2u);

    const FeatureStatusEntry* sparse = rep.find_feature(kFeatureSparseResidency2D);
    STRATUM_EXPECT_TRUE(sparse != nullptr);
    if (sparse) {
        STRATUM_EXPECT_TRUE(sparse->hardware_supported);
        STRATUM_EXPECT_FALSE(sparse->active);
        STRATUM_EXPECT_TRUE(sparse->fallback_active);
        STRATUM_EXPECT_EQ(sparse->state(), FeatureState::FallbackActive);
        STRATUM_EXPECT_EQ(sparse->active_path, std::string("physical_tile_atlas"));
    }

    // Determinism & full round-trip via pure-CPU JSON serializer/parser
    const std::string j1 = to_json(rep, 2);
    const std::string j2 = to_json(rep, 2);
    STRATUM_EXPECT_EQ(j1, j2);

    // Must also parse cleanly as strict RFC-8259 JSON via stratum_scene::parse_json
    auto scene_parsed = scene::parse_json(j1);
    STRATUM_EXPECT_TRUE(scene_parsed.has_value() && scene_parsed->is_object());
    if (scene_parsed) {
        STRATUM_EXPECT_EQ(scene_parsed->find("backend")->string_val, std::string("vulkan"));
        STRATUM_EXPECT_EQ(scene_parsed->find("enumerated_devices")->array_val.size(), 3u);
        STRATUM_EXPECT_EQ(scene_parsed->find("features")->array_val.size(), 13u);
    }

    auto rep_parsed = parse_hardware_feature_report_json(j1);
    STRATUM_EXPECT_TRUE(rep_parsed.has_value());
    if (rep_parsed) {
        STRATUM_EXPECT_TRUE(*rep_parsed == rep);
    }

    // Compact JSON (indent=0) round-trip too
    const std::string compact = to_json(rep, 0);
    auto rep_compact = parse_hardware_feature_report_json(compact);
    STRATUM_EXPECT_TRUE(rep_compact.has_value() && *rep_compact == rep);

    // Device summary standalone round-trip including lossless float32 timestamp_period_ns clocks
    for (float ts_period : {1.0f, 10.0f, 83.3333359f, 41.6666679f, 52.0833321f, 0.00012345679f}) {
        VulkanDeviceSummary nv = make_sample_nvidia_device();
        nv.timestamp_period_ns = ts_period;
        auto nv_rt = parse_vulkan_device_summary_json(to_json(nv, 2));
        STRATUM_EXPECT_TRUE(nv_rt.has_value());
        if (nv_rt) {
            STRATUM_EXPECT_EQ(nv_rt->timestamp_period_ns, ts_period);
            STRATUM_EXPECT_TRUE(*nv_rt == nv);
        }
    }

    // Strict RFC-8259 JSON syntax & present-key type mismatch rejection
    STRATUM_EXPECT_FALSE(parse_hardware_feature_report_json("{not json").has_value());
    STRATUM_EXPECT_FALSE(parse_hardware_feature_report_json("[]").has_value());
    STRATUM_EXPECT_FALSE(parse_hardware_feature_report_json(R"({"vulkan_active": true})").has_value());
    // Unescaped RFC-8259 control characters (< 0x20) rejected
    STRATUM_EXPECT_FALSE(parse_hardware_feature_report_json("{\"backend\":\"vul\nkan\"}").has_value());
    STRATUM_EXPECT_FALSE(parse_hardware_feature_report_json("{\"backend\":\"vul\tkan\"}").has_value());
    {
        std::string with_nul = "{\"backend\":\"vul";
        with_nul.push_back('\0');
        with_nul += "kan\"}";
        STRATUM_EXPECT_FALSE(parse_hardware_feature_report_json(with_nul).has_value());
    }
    // Illegal RFC-8259 leading zeros in numbers rejected
    STRATUM_EXPECT_FALSE(parse_vulkan_device_summary_json(R"({"device_name":"GPU","index":01})").has_value());
    STRATUM_EXPECT_FALSE(parse_vulkan_device_summary_json(R"({"device_name":"GPU","timestamp_period_ns":-01})").has_value());
    STRATUM_EXPECT_FALSE(parse_vulkan_device_summary_json(R"({"device_name":"GPU","index":00})").has_value());
    // Type mismatches on present keys rejected with ParseError (never coerced to defaults!)
    STRATUM_EXPECT_FALSE(parse_hardware_feature_report_json(
        R"({"backend":"vulkan","vulkan_active":"yes"})").has_value());
    STRATUM_EXPECT_FALSE(parse_hardware_feature_report_json(
        R"({"backend":"vulkan","features":[{"name":"mesh_shader","active":123}]})").has_value());
    STRATUM_EXPECT_FALSE(parse_hardware_feature_report_json(
        R"({"backend":"vulkan","features":[{"name":"mesh_shader","state":"bogus_state"}]})").has_value());
    STRATUM_EXPECT_FALSE(parse_hardware_feature_report_json(
        R"({"backend":"vulkan","features":[{"name":"mesh_shader","state":42}]})").has_value());
    STRATUM_EXPECT_FALSE(parse_hardware_feature_report_json(
        R"({"backend":"vulkan","summary":123})").has_value());
    STRATUM_EXPECT_FALSE(parse_vulkan_device_summary_json(
        R"({"device_name":"GPU","dedicated_vram_bytes":-1})").has_value());
    STRATUM_EXPECT_FALSE(parse_vulkan_device_summary_json(
        R"({"device_name":"GPU","hardware_accelerated":"true"})").has_value());

    // Non-Vulkan CPU-only helper report
    const HardwareFeatureReport sw_rep = make_non_vulkan_feature_report("software");
    STRATUM_EXPECT_EQ(sw_rep.backend, std::string("software"));
    STRATUM_EXPECT_FALSE(sw_rep.vulkan_active);
    STRATUM_EXPECT_FALSE(sw_rep.selected_device.has_value());
    STRATUM_EXPECT_EQ(sw_rep.features.size(), 13u);
    STRATUM_EXPECT_EQ(sw_rep.count_by_state(FeatureState::Unsupported), 13u);
    auto sw_rt = parse_hardware_feature_report_json(to_json(sw_rep, 2));
    STRATUM_EXPECT_TRUE(sw_rt.has_value() && *sw_rt == sw_rep);

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

int main() {
    return stratum::test::run_all_tests();
}
