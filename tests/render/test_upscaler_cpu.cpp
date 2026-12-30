#include "stratum/core/math.hpp"
#include "stratum/core/memory.hpp"
#include "stratum/render/upscaler_core.hpp"
#include "stratum/render/upscaler_vendor_abi.hpp"
#include "stratum/rhi/feature_report.hpp"
#include "stratum/test/test_harness.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

using namespace stratum;
using namespace stratum::render;

namespace {

// ============================================================================
// Pure-CPU Mock NVIDIA NGX Parameter Bag & Dispatch Table
// ============================================================================
struct MockNgxParamBag final : public rhi::ngx::NgxParameter {
    std::unordered_map<std::string, unsigned long long> u64s;
    std::unordered_map<std::string, float> f32s;
    std::unordered_map<std::string, double> f64s;
    std::unordered_map<std::string, unsigned int> u32s;
    std::unordered_map<std::string, int> i32s;
    std::unordered_map<std::string, rhi::ngx::NgxD3d11Resource*> d3d11s;
    std::unordered_map<std::string, rhi::ngx::NgxD3d12Resource*> d3d12s;
    std::unordered_map<std::string, void*> ptrs;

    void Set(const char* name, unsigned long long value) override { u64s[name] = value; }
    void Set(const char* name, float value) override { f32s[name] = value; }
    void Set(const char* name, double value) override { f64s[name] = value; }
    void Set(const char* name, unsigned int value) override { u32s[name] = value; }
    void Set(const char* name, int value) override { i32s[name] = value; }
    void Set(const char* name, rhi::ngx::NgxD3d11Resource* value) override { d3d11s[name] = value; }
    void Set(const char* name, rhi::ngx::NgxD3d12Resource* value) override { d3d12s[name] = value; }
    void Set(const char* name, void* value) override { ptrs[name] = value; }

    rhi::ngx::NgxResult Get(const char* name, unsigned long long* out) const override {
        auto it = u64s.find(name);
        if (it == u64s.end()) return rhi::ngx::kNgxFailInvalidParameter;
        *out = it->second;
        return rhi::ngx::kNgxSuccess;
    }
    rhi::ngx::NgxResult Get(const char* name, float* out) const override {
        auto it = f32s.find(name);
        if (it == f32s.end()) return rhi::ngx::kNgxFailInvalidParameter;
        *out = it->second;
        return rhi::ngx::kNgxSuccess;
    }
    rhi::ngx::NgxResult Get(const char* name, double* out) const override {
        auto it = f64s.find(name);
        if (it == f64s.end()) return rhi::ngx::kNgxFailInvalidParameter;
        *out = it->second;
        return rhi::ngx::kNgxSuccess;
    }
    rhi::ngx::NgxResult Get(const char* name, unsigned int* out) const override {
        auto it = u32s.find(name);
        if (it == u32s.end()) return rhi::ngx::kNgxFailInvalidParameter;
        *out = it->second;
        return rhi::ngx::kNgxSuccess;
    }
    rhi::ngx::NgxResult Get(const char* name, int* out) const override {
        auto it = i32s.find(name);
        if (it == i32s.end()) return rhi::ngx::kNgxFailInvalidParameter;
        *out = it->second;
        return rhi::ngx::kNgxSuccess;
    }
    rhi::ngx::NgxResult Get(const char* name, rhi::ngx::NgxD3d11Resource** out) const override {
        auto it = d3d11s.find(name);
        if (it == d3d11s.end()) return rhi::ngx::kNgxFailInvalidParameter;
        *out = it->second;
        return rhi::ngx::kNgxSuccess;
    }
    rhi::ngx::NgxResult Get(const char* name, rhi::ngx::NgxD3d12Resource** out) const override {
        auto it = d3d12s.find(name);
        if (it == d3d12s.end()) return rhi::ngx::kNgxFailInvalidParameter;
        *out = it->second;
        return rhi::ngx::kNgxSuccess;
    }
    rhi::ngx::NgxResult Get(const char* name, void** out) const override {
        auto it = ptrs.find(name);
        if (it == ptrs.end()) return rhi::ngx::kNgxFailInvalidParameter;
        *out = it->second;
        return rhi::ngx::kNgxSuccess;
    }
    void Reset() override {
        u64s.clear(); f32s.clear(); f64s.clear(); u32s.clear(); i32s.clear();
        d3d11s.clear(); d3d12s.clear(); ptrs.clear();
    }
};

struct MockNgxState {
    uint32_t init_calls = 0u;
    uint32_t shutdown_calls = 0u;
    uint32_t create_calls = 0u;
    uint32_t release_calls = 0u;
    uint32_t eval_calls = 0u;
    uint32_t destroy_params_calls = 0u;
    uint32_t last_render_w = 0u;
    uint32_t last_render_h = 0u;
    uint32_t last_out_w = 0u;
    uint32_t last_out_h = 0u;
    float last_jitter_x = 0.0f;
    float last_jitter_y = 0.0f;
    float last_mv_scale_x = 0.0f;
    float last_mv_scale_y = 0.0f;
    float last_sharpness = 0.0f;
    float last_pre_exposure = 0.0f;
    int last_reset = 0;
    bool had_color = false;
    bool had_output = false;
    bool had_depth = false;
    bool had_mv = false;
    bool had_reactive = false;
    bool had_transparency = false;
    bool had_exposure = false;
    bool simulate_unsupported = false;
    int dummy_handle_storage = 42;
};

MockNgxState* g_ngx_state = nullptr;

rhi::ngx::NgxResult mock_ngx_req_exts(unsigned int* ic, const char*** ie,
                                      unsigned int* dc, const char*** de) {
    if (ic) *ic = 0u;
    if (ie) *ie = nullptr;
    if (dc) *dc = 0u;
    if (de) *de = nullptr;
    return rhi::ngx::kNgxSuccess;
}

rhi::ngx::NgxResult mock_ngx_get_reqs(VkInstance, VkPhysicalDevice,
                                      const rhi::ngx::NgxFeatureDiscoveryInfo* disc,
                                      rhi::ngx::NgxFeatureRequirement* out_req) {
    if (!disc || disc->identifier.identifier_type != 0u ||
        disc->identifier.v.application_id == 0ULL ||
        disc->application_data_path == nullptr ||
        disc->feature_info == nullptr) {
        return rhi::ngx::kNgxFailInvalidParameter;
    }
    if (out_req && g_ngx_state) {
        out_req->feature_supported = g_ngx_state->simulate_unsupported ? -1 : 0;
    }
    return rhi::ngx::kNgxSuccess;
}

rhi::ngx::NgxResult mock_ngx_init_ext2(unsigned long long, const wchar_t*,
                                       VkInstance, VkPhysicalDevice, VkDevice,
                                       PFN_vkGetInstanceProcAddr, PFN_vkGetDeviceProcAddr,
                                       uint32_t, const rhi::ngx::NgxFeatureCommonInfo*) {
    if (g_ngx_state) ++g_ngx_state->init_calls;
    return rhi::ngx::kNgxSuccess;
}

rhi::ngx::NgxResult mock_ngx_shutdown1(VkDevice) {
    if (g_ngx_state) ++g_ngx_state->shutdown_calls;
    return rhi::ngx::kNgxSuccess;
}

rhi::ngx::NgxResult mock_ngx_get_caps(rhi::ngx::NgxParameter** out_p) {
    auto* bag = new MockNgxParamBag();
    bag->Set(rhi::ngx::kNgxParamSuperSamplingAvailable,
             (g_ngx_state && g_ngx_state->simulate_unsupported) ? 0 : 1);
    *out_p = bag;
    return rhi::ngx::kNgxSuccess;
}

rhi::ngx::NgxResult mock_ngx_alloc_params(rhi::ngx::NgxParameter** out_p) {
    *out_p = new MockNgxParamBag();
    return rhi::ngx::kNgxSuccess;
}

rhi::ngx::NgxResult mock_ngx_destroy_params(rhi::ngx::NgxParameter* p) {
    if (g_ngx_state) ++g_ngx_state->destroy_params_calls;
    delete static_cast<MockNgxParamBag*>(p);
    return rhi::ngx::kNgxSuccess;
}

rhi::ngx::NgxResult mock_ngx_create_feature1(VkDevice, VkCommandBuffer, uint32_t feature_id,
                                             rhi::ngx::NgxParameter* params,
                                             rhi::ngx::NgxHandle** out_handle) {
    if (feature_id != rhi::ngx::kNgxFeatureSuperSampling || !params || !out_handle || !g_ngx_state) {
        return rhi::ngx::kNgxFailInvalidParameter;
    }
    ++g_ngx_state->create_calls;
    (void)params->Get(rhi::ngx::kNgxParamWidth, &g_ngx_state->last_render_w);
    (void)params->Get(rhi::ngx::kNgxParamHeight, &g_ngx_state->last_render_h);
    (void)params->Get(rhi::ngx::kNgxParamOutWidth, &g_ngx_state->last_out_w);
    (void)params->Get(rhi::ngx::kNgxParamOutHeight, &g_ngx_state->last_out_h);
    *out_handle = reinterpret_cast<rhi::ngx::NgxHandle*>(&g_ngx_state->dummy_handle_storage);
    return rhi::ngx::kNgxSuccess;
}

rhi::ngx::NgxResult mock_ngx_release_feature(rhi::ngx::NgxHandle*) {
    if (g_ngx_state) ++g_ngx_state->release_calls;
    return rhi::ngx::kNgxSuccess;
}

rhi::ngx::NgxResult mock_ngx_eval_feature(VkCommandBuffer, const rhi::ngx::NgxHandle*,
                                          const rhi::ngx::NgxParameter* params, void*) {
    if (!params || !g_ngx_state) return rhi::ngx::kNgxFailInvalidParameter;
    ++g_ngx_state->eval_calls;
    (void)params->Get(rhi::ngx::kNgxParamJitterOffsetX, &g_ngx_state->last_jitter_x);
    (void)params->Get(rhi::ngx::kNgxParamJitterOffsetY, &g_ngx_state->last_jitter_y);
    (void)params->Get(rhi::ngx::kNgxParamMvScaleX, &g_ngx_state->last_mv_scale_x);
    (void)params->Get(rhi::ngx::kNgxParamMvScaleY, &g_ngx_state->last_mv_scale_y);
    (void)params->Get(rhi::ngx::kNgxParamSharpness, &g_ngx_state->last_sharpness);
    (void)params->Get(rhi::ngx::kNgxParamPreExposure, &g_ngx_state->last_pre_exposure);
    (void)params->Get(rhi::ngx::kNgxParamReset, &g_ngx_state->last_reset);
    void* ptr = nullptr;
    g_ngx_state->had_color = (params->Get(rhi::ngx::kNgxParamColor, &ptr) == rhi::ngx::kNgxSuccess && ptr != nullptr);
    ptr = nullptr;
    g_ngx_state->had_output = (params->Get(rhi::ngx::kNgxParamOutput, &ptr) == rhi::ngx::kNgxSuccess && ptr != nullptr);
    ptr = nullptr;
    g_ngx_state->had_depth = (params->Get(rhi::ngx::kNgxParamDepth, &ptr) == rhi::ngx::kNgxSuccess && ptr != nullptr);
    ptr = nullptr;
    g_ngx_state->had_mv = (params->Get(rhi::ngx::kNgxParamMotionVectors, &ptr) == rhi::ngx::kNgxSuccess && ptr != nullptr);
    ptr = nullptr;
    g_ngx_state->had_reactive = (params->Get(rhi::ngx::kNgxParamReactiveMask, &ptr) == rhi::ngx::kNgxSuccess && ptr != nullptr);
    ptr = nullptr;
    g_ngx_state->had_transparency = (params->Get(rhi::ngx::kNgxParamTransparencyMask, &ptr) == rhi::ngx::kNgxSuccess && ptr != nullptr);
    ptr = nullptr;
    g_ngx_state->had_exposure = (params->Get(rhi::ngx::kNgxParamExposureTexture, &ptr) == rhi::ngx::kNgxSuccess && ptr != nullptr);
    return rhi::ngx::kNgxSuccess;
}

rhi::ngx::NgxVulkanDispatchTable make_mock_ngx_table() {
    rhi::ngx::NgxVulkanDispatchTable t{};
    t.required_extensions = &mock_ngx_req_exts;
    t.get_feature_requirements = &mock_ngx_get_reqs;
    t.init_ext2 = &mock_ngx_init_ext2;
    t.shutdown1 = &mock_ngx_shutdown1;
    t.get_capability_parameters = &mock_ngx_get_caps;
    t.allocate_parameters = &mock_ngx_alloc_params;
    t.destroy_parameters = &mock_ngx_destroy_params;
    t.create_feature1 = &mock_ngx_create_feature1;
    t.release_feature = &mock_ngx_release_feature;
    t.evaluate_feature = &mock_ngx_eval_feature;
    return t;
}

// ============================================================================
// Pure-CPU Mock AMD FidelityFX FSR 2 / FSR 3 Dispatch Table
// ============================================================================
struct MockFsrState {
    uint32_t scratch_calls = 0u;
    uint32_t iface_calls = 0u;
    uint32_t create_calls = 0u;
    uint32_t dispatch_calls = 0u;
    uint32_t destroy_calls = 0u;
    rhi::ffx::FfxDimensions2D max_render{};
    rhi::ffx::FfxDimensions2D max_upscale{};
    rhi::ffx::FfxFsr3UpscalerDispatchDescription last_dispatch{};
};

MockFsrState* g_fsr_state = nullptr;

size_t mock_ffx_scratch_size(VkPhysicalDevice, size_t max_ctx) {
    if (g_fsr_state) ++g_fsr_state->scratch_calls;
    return 4096u * std::max<size_t>(max_ctx, 1u);
}

rhi::ffx::FfxErrorCode mock_ffx_get_iface(rhi::ffx::FfxInterface* out_if, void*, void*, size_t, size_t) {
    if (g_fsr_state) ++g_fsr_state->iface_calls;
    if (out_if) out_if->opaque[0] = 0xF5330001ULL;
    return rhi::ffx::kFfxOk;
}

rhi::ffx::FfxResource mock_ffx_get_res(void* vk_img, rhi::ffx::FfxResourceDescription desc,
                                       const wchar_t*, uint32_t state) {
    rhi::ffx::FfxResource r{};
    r.resource = vk_img;
    r.description = desc;
    r.state = state;
    return r;
}

rhi::ffx::FfxErrorCode mock_ffx_create(rhi::ffx::FfxUpscalerContext* ctx,
                                       const rhi::ffx::FfxFsr3UpscalerContextDescription* desc) {
    if (!ctx || !desc || !g_fsr_state) return rhi::ffx::kFfxErrorInvalidPointer;
    ++g_fsr_state->create_calls;
    g_fsr_state->max_render = desc->max_render_size;
    g_fsr_state->max_upscale = desc->max_upscale_size;
    ctx->data[0] = 0xCAFEBABEu;
    return rhi::ffx::kFfxOk;
}

rhi::ffx::FfxErrorCode mock_ffx_dispatch(rhi::ffx::FfxUpscalerContext* ctx,
                                         const rhi::ffx::FfxFsr3UpscalerDispatchDescription* desc) {
    if (!ctx || !desc || !g_fsr_state || ctx->data[0] != 0xCAFEBABEu) {
        return rhi::ffx::kFfxErrorInvalidArgument;
    }
    ++g_fsr_state->dispatch_calls;
    g_fsr_state->last_dispatch = *desc;
    return rhi::ffx::kFfxOk;
}

rhi::ffx::FfxErrorCode mock_ffx_destroy(rhi::ffx::FfxUpscalerContext* ctx) {
    if (!ctx || !g_fsr_state) return rhi::ffx::kFfxErrorInvalidPointer;
    ++g_fsr_state->destroy_calls;
    ctx->data[0] = 0u;
    return rhi::ffx::kFfxOk;
}

rhi::ffx::FfxFsrDispatchTable make_mock_fsr_table(bool is_fsr3) {
    rhi::ffx::FfxFsrDispatchTable t{};
    t.is_fsr3 = is_fsr3;
    t.get_scratch_memory_size_vk = &mock_ffx_scratch_size;
    t.get_interface_vk = &mock_ffx_get_iface;
    t.get_resource_vk = &mock_ffx_get_res;
    t.context_create = &mock_ffx_create;
    t.context_dispatch = &mock_ffx_dispatch;
    t.context_destroy = &mock_ffx_destroy;
    return t;
}

// ============================================================================
// Pure-CPU Mock Intel XeSS Dispatch Table
// ============================================================================
struct MockXessState {
    uint32_t create_calls = 0u;
    uint32_t init_calls = 0u;
    uint32_t opt_res_calls = 0u;
    uint32_t exec_calls = 0u;
    uint32_t destroy_calls = 0u;
    float vel_scale_x = 0.0f;
    float vel_scale_y = 0.0f;
    rhi::xess::XessVkInitParams last_init{};
    rhi::xess::XessVkExecuteParams last_exec{};
    int dummy_ctx = 99;
};

MockXessState* g_xess_state = nullptr;

rhi::xess::XessResult mock_xess_version(rhi::xess::XessVersion* out_v) {
    if (out_v) *out_v = {1u, 3u, 1u, 0u};
    return rhi::xess::kXessResultSuccess;
}

rhi::xess::XessResult mock_xess_create(VkInstance, VkPhysicalDevice, VkDevice,
                                       rhi::xess::XessContextHandle** out_ctx) {
    if (!out_ctx || !g_xess_state) return rhi::xess::kXessResultErrorInvalidArgument;
    ++g_xess_state->create_calls;
    *out_ctx = reinterpret_cast<rhi::xess::XessContextHandle*>(&g_xess_state->dummy_ctx);
    return rhi::xess::kXessResultSuccess;
}

rhi::xess::XessResult mock_xess_opt_res(rhi::xess::XessContextHandle*,
                                        const rhi::xess::Xess2d* out_res,
                                        uint32_t,
                                        rhi::xess::Xess2d* opt,
                                        rhi::xess::Xess2d*,
                                        rhi::xess::Xess2d*) {
    if (g_xess_state) ++g_xess_state->opt_res_calls;
    if (opt && out_res) {
        opt->x = (out_res->x * 2u) / 3u;
        opt->y = (out_res->y * 2u) / 3u;
    }
    return rhi::xess::kXessResultSuccess;
}

rhi::xess::XessResult mock_xess_vel_scale(rhi::xess::XessContextHandle*, float x, float y) {
    if (g_xess_state) {
        g_xess_state->vel_scale_x = x;
        g_xess_state->vel_scale_y = y;
    }
    return rhi::xess::kXessResultSuccess;
}

rhi::xess::XessResult mock_xess_init(rhi::xess::XessContextHandle*,
                                     const rhi::xess::XessVkInitParams* p) {
    if (!p || !g_xess_state) return rhi::xess::kXessResultErrorInvalidArgument;
    ++g_xess_state->init_calls;
    g_xess_state->last_init = *p;
    return rhi::xess::kXessResultSuccess;
}

rhi::xess::XessResult mock_xess_exec(rhi::xess::XessContextHandle*,
                                     VkCommandBuffer,
                                     const rhi::xess::XessVkExecuteParams* p) {
    if (!p || !g_xess_state) return rhi::xess::kXessResultErrorInvalidArgument;
    ++g_xess_state->exec_calls;
    g_xess_state->last_exec = *p;
    return rhi::xess::kXessResultSuccess;
}

rhi::xess::XessResult mock_xess_destroy(rhi::xess::XessContextHandle*) {
    if (g_xess_state) ++g_xess_state->destroy_calls;
    return rhi::xess::kXessResultSuccess;
}

rhi::xess::XessVulkanDispatchTable make_mock_xess_table() {
    rhi::xess::XessVulkanDispatchTable t{};
    t.get_version = &mock_xess_version;
    t.create_context = &mock_xess_create;
    t.get_optimal_input_resolution = &mock_xess_opt_res;
    t.set_velocity_scale = &mock_xess_vel_scale;
    t.init = &mock_xess_init;
    t.execute = &mock_xess_exec;
    t.destroy_context = &mock_xess_destroy;
    return t;
}

VendorUpscalerEvalParams make_synthetic_eval(uint32_t rw, uint32_t rh,
                                             uint32_t dw, uint32_t dh,
                                             Float2 jitter, bool reset) {
    VendorUpscalerEvalParams e{};
    e.cmd = reinterpret_cast<VkCommandBuffer>(static_cast<uintptr_t>(0x1001u));
    e.render_width = rw;
    e.render_height = rh;
    e.display_width = dw;
    e.display_height = dh;
    auto fake_img = [](uintptr_t v) noexcept -> VkImage {
        return reinterpret_cast<VkImage>(v);
    };
    auto fake_view = [](uintptr_t v) noexcept -> VkImageView {
        return reinterpret_cast<VkImageView>(v);
    };
    e.color_image = fake_img(0x2001u);
    e.color_view = fake_view(0x3001u);
    e.depth_image = fake_img(0x2002u);
    e.depth_view = fake_view(0x3002u);
    e.velocity_image = fake_img(0x2003u);
    e.velocity_view = fake_view(0x3003u);
    e.reactive_image = fake_img(0x2004u);
    e.reactive_view = fake_view(0x3004u);
    e.transparency_image = fake_img(0x2005u);
    e.transparency_view = fake_view(0x3005u);
    e.exposure_image = fake_img(0x2006u);
    e.exposure_view = fake_view(0x3006u);
    e.output_image = fake_img(0x2007u);
    e.output_view = fake_view(0x3007u);
    e.curr_jitter_px = jitter;
    e.sharpness = 0.45f;
    e.pre_exposure = 1.25f;
    e.near_z = 0.1f;
    e.far_z = 500.0f;
    e.fov_y_rad = radians(60.0f);
    e.delta_ms = 16.6667f;
    e.frame_index = 7u;
    e.reset_history = reset;
    return e;
}

} // namespace

STRATUM_TEST(upscaler_presets_resolution_rounding_and_spec_lod_bias) {
    STRATUM_EXPECT_EQ(sizeof(GpuUpscaleUniforms), 208u);
    STRATUM_EXPECT_EQ(sizeof(GpuUpscaleUniforms) % 16u, 0u);

    // Canonical scale presets at 1280x720 with spec mip-LOD bias = -log2(display_w / render_w)
    const UpscalerResolution r_nat = compute_upscaler_resolution(1280u, 720u, UpscalerQuality::NativeAA);
    STRATUM_EXPECT_EQ(r_nat.render_width, 1280u);
    STRATUM_EXPECT_EQ(r_nat.render_height, 720u);
    STRATUM_EXPECT_NEAR(r_nat.scale_factor, 1.0f, 1e-4f);
    STRATUM_EXPECT_NEAR(r_nat.mip_lod_bias, 0.0f, 1e-5f);
    STRATUM_EXPECT_EQ(r_nat.jitter_phase_count, 8u);

    const UpscalerResolution r_uq = compute_upscaler_resolution(1280u, 720u, UpscalerQuality::UltraQuality);
    STRATUM_EXPECT_EQ(r_uq.render_width % 2u, 0u);
    STRATUM_EXPECT_EQ(r_uq.render_height % 2u, 0u);
    STRATUM_EXPECT_TRUE(r_uq.render_width > 960u && r_uq.render_width < 1020u);
    STRATUM_EXPECT_NEAR(r_uq.mip_lod_bias,
                        -std::log2(1280.0f / static_cast<float>(r_uq.render_width)), 1e-4f);

    const UpscalerResolution r_q = compute_upscaler_resolution(1280u, 720u, UpscalerQuality::Quality);
    STRATUM_EXPECT_EQ(r_q.render_width % 2u, 0u);
    STRATUM_EXPECT_EQ(r_q.render_height % 2u, 0u);
    STRATUM_EXPECT_EQ(r_q.render_width, 858u);
    STRATUM_EXPECT_EQ(r_q.render_height, 482u);
    STRATUM_EXPECT_NEAR(r_q.mip_lod_bias, -std::log2(1280.0f / 858.0f), 1e-4f);
    STRATUM_EXPECT_EQ(r_q.jitter_phase_count, 18u);

    const UpscalerResolution r_b = compute_upscaler_resolution(1280u, 720u, UpscalerQuality::Balanced);
    STRATUM_EXPECT_EQ(r_b.render_width % 2u, 0u);
    STRATUM_EXPECT_EQ(r_b.render_height % 2u, 0u);
    STRATUM_EXPECT_TRUE(r_b.render_width < r_q.render_width);
    STRATUM_EXPECT_NEAR(r_b.mip_lod_bias,
                        -std::log2(1280.0f / static_cast<float>(r_b.render_width)), 1e-4f);

    const UpscalerResolution r_p = compute_upscaler_resolution(1280u, 720u, UpscalerQuality::Performance);
    STRATUM_EXPECT_EQ(r_p.render_width, 640u);
    STRATUM_EXPECT_EQ(r_p.render_height, 360u);
    STRATUM_EXPECT_NEAR(r_p.scale_factor, 0.5f, 1e-4f);
    STRATUM_EXPECT_NEAR(r_p.mip_lod_bias, -1.0f, 1e-4f);
    STRATUM_EXPECT_EQ(r_p.jitter_phase_count, 32u);

    const UpscalerResolution r_up = compute_upscaler_resolution(1280u, 720u, UpscalerQuality::UltraPerformance);
    STRATUM_EXPECT_EQ(r_up.render_width % 2u, 0u);
    STRATUM_EXPECT_EQ(r_up.render_height % 2u, 0u);
    STRATUM_EXPECT_TRUE(r_up.render_width < r_p.render_width);
    STRATUM_EXPECT_EQ(r_up.jitter_phase_count, 64u);
    STRATUM_EXPECT_NEAR(r_up.mip_lod_bias,
                        -std::log2(1280.0f / static_cast<float>(r_up.render_width)), 1e-4f);

    // Odd & tiny display dimensions round safely without crashing or exceeding display size
    const UpscalerResolution r_odd = compute_upscaler_resolution(1281u, 721u, UpscalerQuality::Quality);
    STRATUM_EXPECT_EQ(r_odd.render_width % 2u, 0u);
    STRATUM_EXPECT_EQ(r_odd.render_height % 2u, 0u);
    STRATUM_EXPECT_TRUE(r_odd.render_width <= r_odd.display_width);
    STRATUM_EXPECT_TRUE(r_odd.render_height <= r_odd.display_height);

    const UpscalerResolution r_tiny = compute_upscaler_resolution(1u, 1u, UpscalerQuality::UltraPerformance);
    STRATUM_EXPECT_TRUE(r_tiny.render_width >= 2u && r_tiny.render_height >= 2u);

    // CLI string parsers & names roundtrip (all 6 qualities + all 6 backends + off + legacy aliases)
    for (UpscalerQuality q : {UpscalerQuality::NativeAA, UpscalerQuality::UltraQuality,
                              UpscalerQuality::Quality, UpscalerQuality::Balanced,
                              UpscalerQuality::Performance, UpscalerQuality::UltraPerformance}) {
        UpscalerQuality parsed{};
        STRATUM_EXPECT_TRUE(parse_upscaler_quality(upscaler_quality_name(q), parsed));
        STRATUM_EXPECT_EQ(static_cast<uint32_t>(parsed), static_cast<uint32_t>(q));
    }
    for (UpscalerBackend b : {UpscalerBackend::Auto, UpscalerBackend::NativeTsr,
                              UpscalerBackend::Dlss, UpscalerBackend::Fsr,
                              UpscalerBackend::Xess, UpscalerBackend::Plugin}) {
        UpscalerBackend parsed{};
        STRATUM_EXPECT_TRUE(parse_upscaler_backend(upscaler_backend_name(b), parsed));
        STRATUM_EXPECT_EQ(static_cast<uint32_t>(parsed), static_cast<uint32_t>(b));
    }
    bool enabled = true;
    UpscalerBackend cli_b = UpscalerBackend::Auto;
    STRATUM_EXPECT_TRUE(parse_upscaler_cli_option("off", enabled, cli_b));
    STRATUM_EXPECT_FALSE(enabled);
    STRATUM_EXPECT_TRUE(parse_upscaler_cli_option("xess", enabled, cli_b));
    STRATUM_EXPECT_TRUE(enabled);
    STRATUM_EXPECT_EQ(cli_b, UpscalerBackend::Xess);
    STRATUM_EXPECT_TRUE(parse_upscaler_cli_option("tsr", enabled, cli_b));
    STRATUM_EXPECT_TRUE(enabled);
    STRATUM_EXPECT_EQ(cli_b, UpscalerBackend::NativeTsr);

    UpscalerQuality bad_q{};
    UpscalerBackend bad_b{};
    STRATUM_EXPECT_FALSE(parse_upscaler_quality("bogus", bad_q));
    STRATUM_EXPECT_FALSE(parse_upscaler_backend("bogus", bad_b));
    STRATUM_EXPECT_FALSE(parse_upscaler_cli_option("bogus", enabled, cli_b));
}

STRATUM_TEST(halton_jitter_coverage_and_camera_cut_reset_detection) {
    STRATUM_EXPECT_NEAR(halton_sequence(1u, 2u), 0.5f, 1e-5f);
    STRATUM_EXPECT_NEAR(halton_sequence(2u, 2u), 0.25f, 1e-5f);
    STRATUM_EXPECT_NEAR(halton_sequence(3u, 2u), 0.75f, 1e-5f);
    STRATUM_EXPECT_NEAR(halton_sequence(4u, 2u), 0.125f, 1e-5f);
    STRATUM_EXPECT_NEAR(halton_sequence(1u, 3u), 1.0f / 3.0f, 1e-5f);
    STRATUM_EXPECT_NEAR(halton_sequence(2u, 3u), 2.0f / 3.0f, 1e-5f);

    // 32-phase Performance jitter covers all 4 quadrants evenly and stays within [-0.5, +0.5)
    std::array<uint32_t, 4> quads{0u, 0u, 0u, 0u};
    for (uint32_t f = 0u; f < 32u; ++f) {
        const Float2 j = compute_halton_jitter_pixels(f, 32u);
        STRATUM_EXPECT_TRUE(j.x >= -0.5f && j.x < 0.5f);
        STRATUM_EXPECT_TRUE(j.y >= -0.5f && j.y < 0.5f);
        const uint32_t q = (j.x >= 0.0f ? 1u : 0u) | (j.y >= 0.0f ? 2u : 0u);
        ++quads[q];
    }
    for (uint32_t c : quads) {
        STRATUM_EXPECT_TRUE(c >= 6u);
    }
    const Float2 j0 = compute_halton_jitter_pixels(0u, 32u);
    const Float2 j32 = compute_halton_jitter_pixels(32u, 32u);
    STRATUM_EXPECT_NEAR(j0.x, j32.x, 1e-6f);
    STRATUM_EXPECT_NEAR(j0.y, j32.y, 1e-6f);

    // Projection jitter offset matches Vulkan right-handed perspective_vk sign convention
    const Mat4 proj = Mat4::perspective_vk(radians(60.0f), 16.0f / 9.0f, 0.1f, 200.0f);
    const Float2 j_px{0.25f, -0.25f};
    const Mat4 jproj = apply_projection_jitter(proj, j_px, 640u, 360u);
    const Vec4 view_pt(0.0f, 0.0f, -5.0f, 1.0f);
    const Vec4 clip_unjit = proj * view_pt;
    const Vec4 clip_jit = jproj * view_pt;
    const float ndc_dx = (clip_jit.x / clip_jit.w) - (clip_unjit.x / clip_unjit.w);
    const float ndc_dy = (clip_jit.y / clip_jit.w) - (clip_unjit.y / clip_unjit.w);
    STRATUM_EXPECT_NEAR(ndc_dx * 0.5f * 640.0f, -j_px.x, 1e-4f);
    STRATUM_EXPECT_NEAR(ndc_dy * 0.5f * 360.0f, -j_px.y, 1e-4f);

    // Camera-cut / teleport / rotation snap / FOV cut / explicit reset detection
    CameraCutCheckInput steady{};
    steady.has_prev_frame = true;
    steady.prev_pos = Vec3(0.0f, 2.0f, 5.0f);
    steady.curr_pos = Vec3(0.2f, 2.0f, 5.0f);
    steady.prev_fwd = Vec3(0.0f, 0.0f, -1.0f);
    steady.curr_fwd = normalize(Vec3(0.05f, 0.0f, -1.0f));
    steady.prev_fov_deg = 60.0f;
    steady.curr_fov_deg = 60.5f;
    STRATUM_EXPECT_FALSE(detect_upscaler_camera_cut(steady));

    CameraCutCheckInput first_frame = steady;
    first_frame.has_prev_frame = false;
    STRATUM_EXPECT_TRUE(detect_upscaler_camera_cut(first_frame));

    CameraCutCheckInput explicit_rst = steady;
    explicit_rst.explicit_reset = true;
    STRATUM_EXPECT_TRUE(detect_upscaler_camera_cut(explicit_rst));

    CameraCutCheckInput teleport = steady;
    teleport.curr_pos = Vec3(12.0f, 2.0f, 5.0f);
    STRATUM_EXPECT_TRUE(detect_upscaler_camera_cut(teleport));

    CameraCutCheckInput snap_rot = steady;
    snap_rot.curr_fwd = Vec3(0.0f, 0.0f, 1.0f);
    STRATUM_EXPECT_TRUE(detect_upscaler_camera_cut(snap_rot));

    CameraCutCheckInput fov_cut = steady;
    fov_cut.curr_fov_deg = 95.0f;
    STRATUM_EXPECT_TRUE(detect_upscaler_camera_cut(fov_cut));
}

STRATUM_TEST(upscaler_vendor_mock_abi_dispatch_lifecycles) {
    // Cache directory resolver must return a non-empty directory and never hardcode bare "/tmp"
    const std::string cache_dir = resolve_upscaler_cache_dir();
    STRATUM_EXPECT_FALSE(cache_dir.empty());
    STRATUM_EXPECT_TRUE(cache_dir != "/tmp");

    VendorUpscalerCreateParams cparams{};
    cparams.instance = reinterpret_cast<VkInstance>(static_cast<uintptr_t>(0x100u));
    cparams.physical_device = reinterpret_cast<VkPhysicalDevice>(static_cast<uintptr_t>(0x200u));
    cparams.device = reinterpret_cast<VkDevice>(static_cast<uintptr_t>(0x300u));
    cparams.vendor_id = rhi::ngx::kNgxVendorIdNvidia;
    cparams.device_name = "Mock RTX GPU";
    cparams.render_width = 858u;
    cparams.render_height = 482u;
    cparams.display_width = 1280u;
    cparams.display_height = 720u;
    cparams.quality = UpscalerQuality::Quality;
    cparams.sharpness = 0.45f;
    cparams.cache_dir = cache_dir;
    cparams.immediate_submit = [](std::function<void(VkCommandBuffer)> fn) -> Status {
        fn(reinterpret_cast<VkCommandBuffer>(static_cast<uintptr_t>(0x9001u)));
        return {};
    };

    // 1. NVIDIA DLSS NGX ABI Session: init -> evaluate -> reset -> resize -> destroy + missing payload guard
    {
        MockNgxState st{};
        g_ngx_state = &st;
        const auto tbl = make_mock_ngx_table();

        // Missing DLSS payload must reject cleanly BEFORE calling Init_Ext2 (ASan-safe contract!)
        DlssNgxAbiSession missing_payload;
        STRATUM_EXPECT_FALSE(missing_payload.init(tbl, cparams, "mock-ngx", /*payload_present=*/false).has_value());
        STRATUM_EXPECT_EQ(st.init_calls, 0u);
        STRATUM_EXPECT_FALSE(missing_payload.hardware_supported());

        // Non-NVIDIA GPU must reject cleanly
        VendorUpscalerCreateParams amd_params = cparams;
        amd_params.vendor_id = 0x1002u;
        DlssNgxAbiSession wrong_vendor;
        STRATUM_EXPECT_FALSE(wrong_vendor.init(tbl, amd_params, "mock-ngx", true, true).has_value());
        STRATUM_EXPECT_EQ(st.init_calls, 0u);

        // Full lifecycle with valid payload
        DlssNgxAbiSession dlss;
        STRATUM_EXPECT_TRUE(dlss.init(tbl, cparams, "mock-ngx", /*payload_present=*/true).has_value());
        STRATUM_EXPECT_TRUE(dlss.is_initialized());
        STRATUM_EXPECT_TRUE(dlss.hardware_supported());
        STRATUM_EXPECT_EQ(st.init_calls, 1u);
        STRATUM_EXPECT_EQ(st.create_calls, 1u);
        STRATUM_EXPECT_EQ(st.last_render_w, 858u);
        STRATUM_EXPECT_EQ(st.last_out_w, 1280u);

        // Evaluate frame 0 (steady) + frame 1 (reset)
        const auto ev0 = make_synthetic_eval(858u, 482u, 1280u, 720u, Float2{0.25f, -0.15f}, false);
        STRATUM_EXPECT_TRUE(dlss.evaluate(ev0).has_value());
        STRATUM_EXPECT_EQ(st.eval_calls, 1u);
        STRATUM_EXPECT_TRUE(st.had_color && st.had_output && st.had_depth && st.had_mv);
        STRATUM_EXPECT_TRUE(st.had_reactive && st.had_transparency && st.had_exposure);
        STRATUM_EXPECT_NEAR(st.last_jitter_x, -0.25f, 1e-5f);
        STRATUM_EXPECT_NEAR(st.last_jitter_y,  0.15f, 1e-5f);
        STRATUM_EXPECT_NEAR(st.last_mv_scale_x, -858.0f, 1e-4f);
        STRATUM_EXPECT_NEAR(st.last_mv_scale_y, -482.0f, 1e-4f);
        STRATUM_EXPECT_NEAR(st.last_sharpness, 0.45f, 1e-5f);
        STRATUM_EXPECT_NEAR(st.last_pre_exposure, 1.25f, 1e-5f);
        STRATUM_EXPECT_EQ(st.last_reset, 0);

        const auto ev_rst = make_synthetic_eval(858u, 482u, 1280u, 720u, Float2{-0.1f, 0.2f}, true);
        STRATUM_EXPECT_TRUE(dlss.evaluate(ev_rst).has_value());
        STRATUM_EXPECT_EQ(st.last_reset, 1);

        // Resize recreates DLSS feature cleanly
        VendorUpscalerCreateParams rparams = cparams;
        rparams.render_width = 640u;
        rparams.render_height = 360u;
        rparams.quality = UpscalerQuality::Performance;
        STRATUM_EXPECT_TRUE(dlss.resize(rparams).has_value());
        STRATUM_EXPECT_EQ(st.release_calls, 1u);
        STRATUM_EXPECT_EQ(st.create_calls, 2u);
        STRATUM_EXPECT_EQ(st.last_render_w, 640u);

        dlss.shutdown();
        STRATUM_EXPECT_EQ(st.release_calls, 2u);
        STRATUM_EXPECT_EQ(st.shutdown_calls, 1u);
        STRATUM_EXPECT_TRUE(st.destroy_params_calls >= 2u);
        g_ngx_state = nullptr;
    }

    // 2. AMD FidelityFX FSR 3 & FSR 2 ABI Session: init -> eval -> reset -> resize -> destroy
    for (bool is_fsr3 : {true, false}) {
        MockFsrState st{};
        g_fsr_state = &st;
        const auto tbl = make_mock_fsr_table(is_fsr3);

        // Empty dispatch table fails gracefully
        FsrFfxAbiSession empty_fsr;
        STRATUM_EXPECT_FALSE(empty_fsr.init(rhi::ffx::FfxFsrDispatchTable{}, cparams, "missing").has_value());

        FsrFfxAbiSession fsr;
        STRATUM_EXPECT_TRUE(fsr.init(tbl, cparams, is_fsr3 ? "mock-fsr3" : "mock-fsr2").has_value());
        STRATUM_EXPECT_TRUE(fsr.is_initialized());
        STRATUM_EXPECT_TRUE(fsr.hardware_supported());
        STRATUM_EXPECT_EQ(st.create_calls, 1u);
        STRATUM_EXPECT_EQ(st.max_render.width, 858u);
        STRATUM_EXPECT_EQ(st.max_upscale.width, 1280u);

        const auto ev = make_synthetic_eval(858u, 482u, 1280u, 720u, Float2{0.3f, -0.2f}, true);
        STRATUM_EXPECT_TRUE(fsr.evaluate(ev).has_value());
        STRATUM_EXPECT_EQ(st.dispatch_calls, 1u);
        STRATUM_EXPECT_TRUE(st.last_dispatch.color.resource != nullptr);
        STRATUM_EXPECT_TRUE(st.last_dispatch.depth.resource != nullptr);
        STRATUM_EXPECT_TRUE(st.last_dispatch.motion_vectors.resource != nullptr);
        STRATUM_EXPECT_TRUE(st.last_dispatch.reactive.resource != nullptr);
        STRATUM_EXPECT_TRUE(st.last_dispatch.transparency_and_composition.resource != nullptr);
        STRATUM_EXPECT_TRUE(st.last_dispatch.exposure.resource != nullptr);
        STRATUM_EXPECT_TRUE(st.last_dispatch.output.resource != nullptr);
        STRATUM_EXPECT_NEAR(st.last_dispatch.jitter_offset.x, -0.3f, 1e-5f);
        STRATUM_EXPECT_NEAR(st.last_dispatch.jitter_offset.y,  0.2f, 1e-5f);
        STRATUM_EXPECT_NEAR(st.last_dispatch.motion_vector_scale.x, -858.0f, 1e-4f);
        STRATUM_EXPECT_NEAR(st.last_dispatch.motion_vector_scale.y, -482.0f, 1e-4f);
        STRATUM_EXPECT_NEAR(st.last_dispatch.sharpness, 0.45f, 1e-5f);
        STRATUM_EXPECT_NEAR(st.last_dispatch.pre_exposure, 1.25f, 1e-5f);
        STRATUM_EXPECT_TRUE(st.last_dispatch.reset);

        VendorUpscalerCreateParams rparams = cparams;
        rparams.render_width = 640u;
        rparams.render_height = 360u;
        STRATUM_EXPECT_TRUE(fsr.resize(rparams).has_value());
        STRATUM_EXPECT_EQ(st.destroy_calls, 1u);
        STRATUM_EXPECT_EQ(st.create_calls, 2u);
        STRATUM_EXPECT_EQ(st.max_render.width, 640u);

        fsr.shutdown();
        STRATUM_EXPECT_EQ(st.destroy_calls, 2u);
        g_fsr_state = nullptr;
    }

    // 3. Intel XeSS Vulkan ABI Session: init -> eval -> reset -> resize -> destroy
    {
        MockXessState st{};
        g_xess_state = &st;
        const auto tbl = make_mock_xess_table();

        XessVkAbiSession empty_xess;
        STRATUM_EXPECT_FALSE(empty_xess.init(rhi::xess::XessVulkanDispatchTable{}, cparams, "missing").has_value());

        XessVkAbiSession xess;
        STRATUM_EXPECT_TRUE(xess.init(tbl, cparams, "mock-xess").has_value());
        STRATUM_EXPECT_TRUE(xess.is_initialized());
        STRATUM_EXPECT_TRUE(xess.hardware_supported());
        STRATUM_EXPECT_EQ(st.create_calls, 1u);
        STRATUM_EXPECT_EQ(st.init_calls, 1u);
        STRATUM_EXPECT_EQ(st.opt_res_calls, 1u);
        STRATUM_EXPECT_EQ(xess.optimal_input_resolution().x, 853u);
        STRATUM_EXPECT_EQ(st.last_init.quality_setting, rhi::xess::kXessQualityQuality);
        STRATUM_EXPECT_NEAR(st.vel_scale_x, -858.0f, 1e-4f);
        STRATUM_EXPECT_NEAR(st.vel_scale_y, -482.0f, 1e-4f);

        const auto ev = make_synthetic_eval(858u, 482u, 1280u, 720u, Float2{0.125f, -0.375f}, true);
        STRATUM_EXPECT_TRUE(xess.evaluate(ev).has_value());
        STRATUM_EXPECT_EQ(st.exec_calls, 1u);
        STRATUM_EXPECT_TRUE(st.last_exec.color_texture.image != VK_NULL_HANDLE);
        STRATUM_EXPECT_TRUE(st.last_exec.velocity_texture.image != VK_NULL_HANDLE);
        STRATUM_EXPECT_TRUE(st.last_exec.depth_texture.image != VK_NULL_HANDLE);
        STRATUM_EXPECT_TRUE(st.last_exec.responsive_pixel_mask_texture.image != VK_NULL_HANDLE);
        STRATUM_EXPECT_TRUE(st.last_exec.exposure_scale_texture.image != VK_NULL_HANDLE);
        STRATUM_EXPECT_TRUE(st.last_exec.output_texture.image != VK_NULL_HANDLE);
        STRATUM_EXPECT_NEAR(st.last_exec.jitter_offset_x, -0.125f, 1e-5f);
        STRATUM_EXPECT_NEAR(st.last_exec.jitter_offset_y,  0.375f, 1e-5f);
        STRATUM_EXPECT_NEAR(st.last_exec.exposure_scale, 1.25f, 1e-5f);
        STRATUM_EXPECT_EQ(st.last_exec.reset_history, 1u);

        VendorUpscalerCreateParams rparams = cparams;
        rparams.render_width = 640u;
        rparams.render_height = 360u;
        rparams.quality = UpscalerQuality::Performance;
        STRATUM_EXPECT_TRUE(xess.resize(rparams).has_value());
        STRATUM_EXPECT_EQ(st.init_calls, 2u);
        STRATUM_EXPECT_EQ(st.last_init.quality_setting, rhi::xess::kXessQualityPerformance);

        xess.shutdown();
        STRATUM_EXPECT_EQ(st.create_calls, 2u);
        STRATUM_EXPECT_EQ(st.destroy_calls, 2u);
        g_xess_state = nullptr;
    }

    // 4. Scoped test hook registration & cleanup
    {
        DlssTestDispatchHook h{};
        h.table = make_mock_ngx_table();
        h.label = "scoped-mock-dlss";
        {
            ScopedDlssTestHook guard(h);
            DlssTestDispatchHook fetched{};
            STRATUM_EXPECT_TRUE(get_dlss_test_dispatch_hook(fetched));
            STRATUM_EXPECT_EQ(fetched.label, std::string("scoped-mock-dlss"));
        }
        DlssTestDispatchHook after{};
        STRATUM_EXPECT_FALSE(get_dlss_test_dispatch_hook(after));
    }
}

STRATUM_TEST(upscaler_kernels_metrics_and_feature_report_json_roundtrip) {
    // Lanczos-2 & Catmull-Rom properties
    STRATUM_EXPECT_NEAR(lanczos2_weight(0.0f), 1.0f, 1e-5f);
    STRATUM_EXPECT_NEAR(lanczos2_weight(1.0f), 0.0f, 1e-5f);
    STRATUM_EXPECT_NEAR(lanczos2_weight(2.0f), 0.0f, 1e-5f);
    STRATUM_EXPECT_NEAR(lanczos2_weight(-0.4f), lanczos2_weight(0.4f), 1e-6f);

    for (float t : {0.0f, 0.15f, 0.37f, 0.5f, 0.82f, 1.0f}) {
        float w[4]{};
        catmull_rom_weights(t, w);
        STRATUM_EXPECT_NEAR(w[0] + w[1] + w[2] + w[3], 1.0f, 1e-5f);
    }

    // Reactive weight behavior
    STRATUM_EXPECT_NEAR(compute_reactive_weight(0.4f, 0.5f, 0.0f, 0.0f), 0.0f, 1e-5f);
    STRATUM_EXPECT_TRUE(compute_reactive_weight(3.5f, 3.5f, 0.0f, 0.0f) > 0.5f);
    STRATUM_EXPECT_TRUE(compute_reactive_weight(0.4f, 0.5f, 8.0f, 0.0f) > 0.5f);
    STRATUM_EXPECT_TRUE(compute_reactive_weight(0.4f, 0.5f, 0.0f, 0.9f) > 0.4f);

    // Uniform sanitization rejects NaN/Inf safely & preserves inv/prev matrices
    const float kNan = std::numeric_limits<float>::quiet_NaN();
    const float kInf = std::numeric_limits<float>::infinity();
    const UpscalerResolution res = compute_upscaler_resolution(1280u, 720u, UpscalerQuality::Performance);
    const GpuUpscaleUniforms u = build_upscale_uniforms(
        res, Float2{kNan, kInf}, Float2{-kInf, kNan},
        kNan, -1.0f, kInf, kNan, 5u, false, false);
    STRATUM_EXPECT_EQ(u.dims[0], 640u);
    STRATUM_EXPECT_EQ(u.dims[1], 360u);
    STRATUM_EXPECT_EQ(u.dims[2], 1280u);
    STRATUM_EXPECT_EQ(u.dims[3], 720u);
    STRATUM_EXPECT_TRUE(std::isfinite(u.jitter_px.x) && std::isfinite(u.jitter_px.y));
    STRATUM_EXPECT_TRUE(std::isfinite(u.params0.x) && u.params0.x >= 0.0f && u.params0.x <= 1.0f);
    STRATUM_EXPECT_TRUE(std::isfinite(u.params1.x) && u.params1.x > 0.0f);
    STRATUM_EXPECT_TRUE(std::isfinite(u.params1.y) && u.params1.y > u.params1.x);

    // PSNR, SSIM & Laplacian sharpness metrics
    constexpr uint32_t kW = 16u, kH = 16u;
    std::vector<uint8_t> sharp(kW * kH * 3u, 0u);
    std::vector<uint8_t> smooth(kW * kH * 3u, 128u);
    for (uint32_t y = 0u; y < kH; ++y) {
        for (uint32_t x = 0u; x < kW; ++x) {
            const uint8_t v = ((x + y) % 2u == 0u) ? 230u : 25u;
            const size_t i = (static_cast<size_t>(y) * kW + x) * 3u;
            sharp[i + 0u] = sharp[i + 1u] = sharp[i + 2u] = v;
        }
    }
    STRATUM_EXPECT_TRUE(std::isinf(compute_rgb_psnr_db(sharp, sharp)));
    STRATUM_EXPECT_NEAR(compute_rgb_ssim(sharp, sharp, kW, kH), 1.0, 1e-6);
    STRATUM_EXPECT_TRUE(compute_rgb_ssim(sharp, smooth, kW, kH) < 0.25);
    STRATUM_EXPECT_TRUE(compute_rgb_laplacian_sharpness(sharp, kW, kH) >
                        compute_rgb_laplacian_sharpness(smooth, kW, kH) + 100.0);

    // HardwareFeatureReport 4-upscaler JSON round-trip
    rhi::HardwareFeatureReport rep = rhi::make_non_vulkan_feature_report("vulkan", "test");
    rep.vulkan_active = true;
    rep.upscaler_requested = "auto";
    rep.upscaler_active = "native_tsr";
    rep.upscaler_quality = "quality";
    rep.upscaler_ngx_detected = true;
    rep.upscaler_dlss_supported = false;
    rep.upscaler_fsr_detected = false;
    rep.upscaler_fsr_supported = false;
    rep.upscaler_xess_detected = false;
    rep.upscaler_xess_supported = false;
    rep.upscaler_render_width = 858u;
    rep.upscaler_render_height = 482u;
    rep.upscaler_display_width = 1280u;
    rep.upscaler_display_height = 720u;
    rep.upscaler_mip_lod_bias = res.mip_lod_bias;
    rep.upscaler_jitter_phase_count = 18u;
    rep.upscalers = {
        rhi::UpscalerBackendReport{"dlss", true, false, false, true, false, true, "native_tsr_fallback",
                                   858u, 482u, 1280u, 720u, res.mip_lod_bias, 18u, "NGX found; DLSS payload missing"},
        rhi::UpscalerBackendReport{"fsr", false, false, false, true, false, false, "unavailable",
                                   858u, 482u, 1280u, 720u, res.mip_lod_bias, 18u, "libffx_fsr3_x64.so not installed"},
        rhi::UpscalerBackendReport{"xess", false, false, false, true, false, false, "unavailable",
                                   858u, 482u, 1280u, 720u, res.mip_lod_bias, 18u, "libxess.so not installed"},
        rhi::UpscalerBackendReport{"native_tsr", true, true, true, true, true, true, "native_tsr_fallback",
                                   858u, 482u, 1280u, 720u, res.mip_lod_bias, 18u, "Built-in NativeTSR + RCAS active"},
    };
    const std::string json_text = rhi::to_json(rep, 2);
    auto parsed = rhi::parse_hardware_feature_report_json(json_text);
    STRATUM_EXPECT_TRUE(parsed.has_value());
    STRATUM_EXPECT_EQ(parsed->upscalers.size(), 4u);
    STRATUM_EXPECT_EQ(parsed->upscaler_quality, std::string("quality"));
    STRATUM_EXPECT_EQ(parsed->upscaler_render_width, 858u);
    STRATUM_EXPECT_EQ(parsed->upscaler_display_width, 1280u);
    STRATUM_EXPECT_EQ(parsed->upscaler_jitter_phase_count, 18u);
    STRATUM_EXPECT_NEAR(parsed->upscaler_mip_lod_bias, res.mip_lod_bias, 1e-4f);
    const auto* dlss_u = parsed->find_upscaler("dlss");
    const auto* fsr_u = parsed->find_upscaler("fsr");
    const auto* xess_u = parsed->find_upscaler("xess");
    const auto* tsr_u = parsed->find_upscaler("native_tsr");
    STRATUM_EXPECT_TRUE(dlss_u != nullptr && fsr_u != nullptr && xess_u != nullptr && tsr_u != nullptr);
    STRATUM_EXPECT_TRUE(dlss_u->runtime_library_found && !dlss_u->sdk_payload_present && !dlss_u->hardware_supported);
    STRATUM_EXPECT_TRUE(!fsr_u->runtime_library_found && !xess_u->runtime_library_found);
    STRATUM_EXPECT_TRUE(tsr_u->active && tsr_u->hardware_supported && tsr_u->sdk_payload_present);

    // NGX 17-slot vtable + 56-byte NgxFeatureDiscoveryInfo ABI layout verification
#if INTPTR_MAX == INT64_MAX
    STRATUM_EXPECT_EQ(sizeof(rhi::ngx::NgxFeatureDiscoveryInfo), 0x38u);
    STRATUM_EXPECT_EQ(offsetof(rhi::ngx::NgxFeatureDiscoveryInfo, application_data_path), 0x28u);
    STRATUM_EXPECT_EQ(offsetof(rhi::ngx::NgxFeatureDiscoveryInfo, feature_info), 0x30u);
#endif
    {
        MockNgxParamBag bag;
        rhi::ngx::NgxParameter* iface = &bag;
        auto* fake_d11 = reinterpret_cast<rhi::ngx::NgxD3d11Resource*>(0x1100u);
        auto* fake_d12 = reinterpret_cast<rhi::ngx::NgxD3d12Resource*>(0x1200u);
        void* fake_vk = reinterpret_cast<void*>(0x2000u);
        iface->Set("u64", 123456789ULL);
        iface->Set("f32", 2.5f);
        iface->Set("f64", 3.25);
        iface->Set("u32", 77u);
        iface->Set("i32", -42);
        iface->Set("d11", fake_d11);
        iface->Set("d12", fake_d12);
        iface->Set("vk", fake_vk);

        unsigned long long out_u64 = 0ULL;
        float out_f32 = 0.0f;
        double out_f64 = 0.0;
        unsigned int out_u32 = 0u;
        int out_i32 = 0;
        rhi::ngx::NgxD3d11Resource* out_d11 = nullptr;
        rhi::ngx::NgxD3d12Resource* out_d12 = nullptr;
        void* out_vk = nullptr;
        STRATUM_EXPECT_EQ(iface->Get("u64", &out_u64), rhi::ngx::kNgxSuccess);
        STRATUM_EXPECT_EQ(iface->Get("f32", &out_f32), rhi::ngx::kNgxSuccess);
        STRATUM_EXPECT_EQ(iface->Get("f64", &out_f64), rhi::ngx::kNgxSuccess);
        STRATUM_EXPECT_EQ(iface->Get("u32", &out_u32), rhi::ngx::kNgxSuccess);
        STRATUM_EXPECT_EQ(iface->Get("i32", &out_i32), rhi::ngx::kNgxSuccess);
        STRATUM_EXPECT_EQ(iface->Get("d11", &out_d11), rhi::ngx::kNgxSuccess);
        STRATUM_EXPECT_EQ(iface->Get("d12", &out_d12), rhi::ngx::kNgxSuccess);
        STRATUM_EXPECT_EQ(iface->Get("vk", &out_vk), rhi::ngx::kNgxSuccess);
        STRATUM_EXPECT_EQ(out_u64, 123456789ULL);
        STRATUM_EXPECT_NEAR(out_f32, 2.5f, 1e-6f);
        STRATUM_EXPECT_NEAR(out_f64, 3.25, 1e-9);
        STRATUM_EXPECT_EQ(out_u32, 77u);
        STRATUM_EXPECT_EQ(out_i32, -42);
        STRATUM_EXPECT_EQ(out_d11, fake_d11);
        STRATUM_EXPECT_EQ(out_d12, fake_d12);
        STRATUM_EXPECT_EQ(out_vk, fake_vk);

        iface->Reset();
        STRATUM_EXPECT_NE(iface->Get("vk", &out_vk), rhi::ngx::kNgxSuccess);
    }

    // resolve_upscaler_cache_dir ignores STRATUM_CACHE_DIR disable sentinels ("none"/"off"/"disabled"/"0")
    {
        const char* prev_raw = std::getenv("STRATUM_CACHE_DIR");
        const bool had_prev = (prev_raw != nullptr);
        const std::string prev_val = had_prev ? std::string(prev_raw) : std::string();
        auto set_env = [](const char* val) {
#if defined(_WIN32)
            (void)::_putenv_s("STRATUM_CACHE_DIR", val ? val : "");
#else
            if (val) (void)::setenv("STRATUM_CACHE_DIR", val, 1);
            else (void)::unsetenv("STRATUM_CACHE_DIR");
#endif
        };

        for (const char* sentinel : {"none", "NONE", "off", "disabled", "0"}) {
            set_env(sentinel);
            const std::string resolved = resolve_upscaler_cache_dir(/*create_if_missing=*/false);
            STRATUM_EXPECT_FALSE(resolved.empty());
            STRATUM_EXPECT_NE(resolved, std::string(sentinel) + "/upscaler");
            STRATUM_EXPECT_NE(resolved, std::string(sentinel) + "\\upscaler");
            std::error_code ec;
            STRATUM_EXPECT_FALSE(std::filesystem::exists(std::filesystem::path(sentinel) / "upscaler", ec));
        }

        set_env(had_prev ? prev_val.c_str() : nullptr);
    }

    STRATUM_EXPECT_EQ(MemoryTracker::total_live_bytes(), 0ULL);
}

int main() {
    const int rc = stratum::run_all_tests();
    if (stratum::MemoryTracker::total_live_bytes() != 0ULL) {
        std::fprintf(stderr, "Memory leak detected in test_upscaler_cpu: %llu bytes live\n",
                     static_cast<unsigned long long>(stratum::MemoryTracker::total_live_bytes()));
        return 1;
    }
    return rc;
}
