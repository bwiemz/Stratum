// A shared library with the entry points of Intel XeSS that the engine calls. It draws nothing. test_upscaler_gpu loads
// it through STRATUM_XESS_LIBRARY, in the same way as the real one, and STRATUM_TEST_FAKE_XESS chooses what goes wrong.
#include "stratum/rhi/xess_abi.hpp"

#include <cstdlib>
#include <string_view>

#if defined(_WIN32)
    #define FAKE_XESS_API extern "C" __declspec(dllexport)
#else
    #define FAKE_XESS_API extern "C" __attribute__((visibility("default")))
#endif

using namespace stratum::rhi::xess;

namespace {

int g_context = 0;

XessResult result_unless(std::string_view fault, XessResult error) {
    const char* chosen = std::getenv("STRATUM_TEST_FAKE_XESS");
    return chosen != nullptr && chosen == fault ? error : kXessResultSuccess;
}

} // namespace

FAKE_XESS_API XessResult xessVKCreateContext(VkInstance, VkPhysicalDevice, VkDevice, XessContextHandle** out_context) {
    *out_context = reinterpret_cast<XessContextHandle*>(&g_context);
    return result_unless("unsupported", kXessResultErrorUnsupportedDevice);
}

FAKE_XESS_API XessResult xessVKInit(XessContextHandle*, const XessVkInitParams*) {
    return result_unless("init", kXessResultErrorDeviceOutOfMemory);
}

FAKE_XESS_API XessResult xessVKExecute(XessContextHandle*, VkCommandBuffer, const XessVkExecuteParams*) {
    return result_unless("execute", kXessResultErrorDevice);
}

FAKE_XESS_API XessResult xessDestroyContext(XessContextHandle*) {
    return kXessResultSuccess;
}
