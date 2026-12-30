#pragma once

#include <cerrno>
#include <charconv>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <string>
#include <system_error>
#include <type_traits>

#if defined(__APPLE__)
    #include <locale.h>
    #include <xlocale.h>
#elif defined(_WIN32)
    #include <locale.h>
#elif defined(__EMSCRIPTEN__) || defined(__wasm__) || defined(STRATUM_TARGET_WASM)
    #include <locale>
    #include <sstream>
#else
    #include <locale.h>
#endif

namespace stratum::core {

namespace detail {

template <typename FloatT>
concept HasStdFromCharsFp = std::floating_point<FloatT> &&
    requires(const char* first, const char* last, FloatT& value) {
        { std::from_chars(first, last, value) } -> std::same_as<std::from_chars_result>;
    };

// Scans the longest valid std::from_chars (chars_format::general, decimal) floating-point prefix
// in [first, last). Rejects leading whitespace, leading '+', and hex floats ('0x...'), matching
// std::from_chars semantics exactly.
[[nodiscard]] inline const char* scan_decimal_fp_prefix(const char* first, const char* last) noexcept {
    if (!first || !last || first >= last) {
        return first;
    }
    const char* p = first;
    if (*p == '-') {
        ++p;
        if (p >= last) {
            return first;
        }
    }

    bool any_digit = false;
    while (p < last && *p >= '0' && *p <= '9') {
        any_digit = true;
        ++p;
    }

    if (p < last && *p == '.') {
        const char* after_dot = p + 1;
        bool frac_digit = false;
        while (after_dot < last && *after_dot >= '0' && *after_dot <= '9') {
            frac_digit = true;
            ++after_dot;
        }
        if (any_digit || frac_digit) {
            any_digit = true;
            p = after_dot;
        }
    }

    if (!any_digit) {
        return first;
    }

    if (p < last && (*p == 'e' || *p == 'E')) {
        const char* exp_p = p + 1;
        if (exp_p < last && (*exp_p == '+' || *exp_p == '-')) {
            ++exp_p;
        }
        const char* exp_digits_start = exp_p;
        while (exp_p < last && *exp_p >= '0' && *exp_p <= '9') {
            ++exp_p;
        }
        if (exp_p > exp_digits_start) {
            p = exp_p;
        }
    }

    return p;
}

#if defined(__APPLE__) || (!defined(_WIN32) && !defined(__EMSCRIPTEN__) && !defined(__wasm__) && !defined(STRATUM_TARGET_WASM))
class PosixCLocaleGuard {
public:
    PosixCLocaleGuard() noexcept : loc_(::newlocale(LC_NUMERIC_MASK, "C", nullptr)) {}
    ~PosixCLocaleGuard() noexcept {
        if (loc_ != nullptr) {
            ::freelocale(loc_);
            loc_ = nullptr;
        }
    }
    PosixCLocaleGuard(const PosixCLocaleGuard&) = delete;
    PosixCLocaleGuard& operator=(const PosixCLocaleGuard&) = delete;

    [[nodiscard]] locale_t get() const noexcept { return loc_; }

private:
    locale_t loc_ = nullptr;
};

[[nodiscard]] inline locale_t cached_posix_c_locale() noexcept {
    static const PosixCLocaleGuard s_guard{};
    return s_guard.get();
}
#elif defined(_WIN32)
class Win32CLocaleGuard {
public:
    Win32CLocaleGuard() noexcept : loc_(::_create_locale(LC_NUMERIC, "C")) {}
    ~Win32CLocaleGuard() noexcept {
        if (loc_ != nullptr) {
            ::_free_locale(loc_);
            loc_ = nullptr;
        }
    }
    Win32CLocaleGuard(const Win32CLocaleGuard&) = delete;
    Win32CLocaleGuard& operator=(const Win32CLocaleGuard&) = delete;

    [[nodiscard]] _locale_t get() const noexcept { return loc_; }

private:
    _locale_t loc_ = nullptr;
};

[[nodiscard]] inline _locale_t cached_win32_c_locale() noexcept {
    static const Win32CLocaleGuard s_guard{};
    return s_guard.get();
}
#endif

// Portable C-locale floating-point parser matching std::from_chars semantics for Apple Clang libc++
// (which omits floating-point std::from_chars in Xcode 16 / macOS 15) and exposed for direct testing.
template <std::floating_point FloatT>
[[nodiscard]] inline std::from_chars_result from_chars_fp_fallback(
    const char* first,
    const char* last,
    FloatT& value) noexcept {
    const char* scan_end = scan_decimal_fp_prefix(first, last);
    if (scan_end == first) {
        return std::from_chars_result{first, std::errc::invalid_argument};
    }

    const size_t len = static_cast<size_t>(scan_end - first);
    char stack_buf[128];
    std::string heap_buf;
    const char* cstr = nullptr;
    if (len < sizeof(stack_buf)) {
        std::memcpy(stack_buf, first, len);
        stack_buf[len] = '\0';
        cstr = stack_buf;
    } else {
        try {
            heap_buf.assign(first, len);
            cstr = heap_buf.c_str();
        } catch (...) {
            return std::from_chars_result{first, std::errc::result_out_of_range};
        }
    }

#if defined(__EMSCRIPTEN__) || defined(__wasm__) || defined(STRATUM_TARGET_WASM)
    try {
        std::istringstream iss(std::string(cstr, len));
        iss.imbue(std::locale::classic());
        FloatT parsed{};
        iss >> parsed;
        if (iss.fail()) {
            return std::from_chars_result{scan_end, std::errc::result_out_of_range};
        }
        value = parsed;
        return std::from_chars_result{scan_end, std::errc{}};
    } catch (...) {
        return std::from_chars_result{first, std::errc::result_out_of_range};
    }
#else
    errno = 0;
    char* endp = nullptr;
    FloatT parsed{};
#if defined(_WIN32)
    const _locale_t loc = cached_win32_c_locale();
    if constexpr (std::is_same_v<FloatT, float>) {
        parsed = loc ? ::_strtof_l(cstr, &endp, loc) : std::strtof(cstr, &endp);
    } else if constexpr (std::is_same_v<FloatT, double>) {
        parsed = loc ? ::_strtod_l(cstr, &endp, loc) : std::strtod(cstr, &endp);
    } else {
        parsed = loc ? ::_strtold_l(cstr, &endp, loc) : std::strtold(cstr, &endp);
    }
#else
    const locale_t loc = cached_posix_c_locale();
    if constexpr (std::is_same_v<FloatT, float>) {
        parsed = loc ? ::strtof_l(cstr, &endp, loc) : std::strtof(cstr, &endp);
    } else if constexpr (std::is_same_v<FloatT, double>) {
        parsed = loc ? ::strtod_l(cstr, &endp, loc) : std::strtod(cstr, &endp);
    } else {
        parsed = loc ? ::strtold_l(cstr, &endp, loc) : std::strtold(cstr, &endp);
    }
#endif
    const int err = errno;
    if (endp == nullptr || endp == cstr) {
        return std::from_chars_result{first, std::errc::invalid_argument};
    }
    const size_t consumed = static_cast<size_t>(endp - cstr);
    if (err == ERANGE && (!std::isfinite(parsed) || parsed == static_cast<FloatT>(0))) {
        return std::from_chars_result{first + consumed, std::errc::result_out_of_range};
    }
    value = parsed;
    return std::from_chars_result{first + consumed, std::errc{}};
#endif
}

} // namespace detail

// Locale-independent floating-point from_chars portable across GCC, Clang/libstdc++, MSVC,
// and Apple Clang/libc++ (macOS 15 / Xcode 16).
template <std::floating_point FloatT>
[[nodiscard]] inline std::from_chars_result from_chars_fp(
    const char* first,
    const char* last,
    FloatT& value) noexcept {
#if defined(__APPLE__)
    return detail::from_chars_fp_fallback(first, last, value);
#else
    if constexpr (detail::HasStdFromCharsFp<FloatT>) {
        return std::from_chars(first, last, value);
    } else {
        return detail::from_chars_fp_fallback(first, last, value);
    }
#endif
}

} // namespace stratum::core
