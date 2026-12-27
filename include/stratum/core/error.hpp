#pragma once

#include <cstdint>
#include <expected>
#include <string>
#include <string_view>
#include <utility>

namespace stratum {

enum class ErrorCode : uint32_t {
    Ok = 0,
    InvalidArgument,
    NotFound,
    IoError,
    ParseError,
    ValidationError,
    OutOfMemory,
    VulkanError,
    Unsupported,
    Internal,
    AudioError,
    ScriptError,
    NetworkError,
    EditorError,
    PluginError,
    Conflict
};

struct Error {
    ErrorCode code = ErrorCode::Ok;
    std::string message;
};

template <typename T>
using Result = std::expected<T, Error>;

using Status = std::expected<void, Error>;

[[nodiscard]] inline Error make_error(ErrorCode code, std::string message) {
    return Error{code, std::move(message)};
}

[[nodiscard]] constexpr std::string_view to_string(ErrorCode code) noexcept {
    switch (code) {
        case ErrorCode::Ok: return "Ok";
        case ErrorCode::InvalidArgument: return "InvalidArgument";
        case ErrorCode::NotFound: return "NotFound";
        case ErrorCode::IoError: return "IoError";
        case ErrorCode::ParseError: return "ParseError";
        case ErrorCode::ValidationError: return "ValidationError";
        case ErrorCode::OutOfMemory: return "OutOfMemory";
        case ErrorCode::VulkanError: return "VulkanError";
        case ErrorCode::Unsupported: return "Unsupported";
        case ErrorCode::Internal: return "Internal";
        case ErrorCode::AudioError: return "AudioError";
        case ErrorCode::ScriptError: return "ScriptError";
        case ErrorCode::NetworkError: return "NetworkError";
        case ErrorCode::EditorError: return "EditorError";
        case ErrorCode::PluginError: return "PluginError";
        case ErrorCode::Conflict: return "Conflict";
    }
    return "Unknown";
}

} // namespace stratum

namespace stratum::core {
using stratum::Error;
using stratum::ErrorCode;
using stratum::Result;
using stratum::Status;
using stratum::make_error;
using stratum::to_string;
} // namespace stratum::core
