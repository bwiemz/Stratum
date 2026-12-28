#pragma once

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>
#if defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#endif

namespace stratum::test {

struct TestFailure {
    const char* file;
    int line;
    std::string message;
};

struct TestCase {
    const char* name;
    void (*fn)();
};

inline std::vector<TestCase>& test_registry() {
    static std::vector<TestCase> cases;
    return cases;
}

inline std::vector<TestFailure>*& current_failures() {
    static std::vector<TestFailure>* ptr = nullptr;
    return ptr;
}

struct TestRegistrar {
    TestRegistrar(const char* name, void (*fn)()) {
        test_registry().push_back(TestCase{name, fn});
    }
};

namespace detail {

template <typename T>
inline std::string format_value(const T& v) {
    if constexpr (requires(std::ostringstream& os, const T& x) { os << x; }) {
        std::ostringstream oss;
        oss << v;
        return oss.str();
    } else {
        return "<value>";
    }
}

inline void record_failure(const char* file, int line, std::string msg) {
    if (auto* failures = current_failures()) {
        failures->push_back(TestFailure{file, line, std::move(msg)});
    }
}

template <typename A, typename B>
inline bool expect_eq(const A& a, const B& b, const char* expr_a, const char* expr_b,
                      const char* file, int line) {
    if (a == b) {
        return true;
    }
    record_failure(file, line,
                   std::string("Expected ") + expr_a + " == " + expr_b +
                   " (got " + format_value(a) + " vs " + format_value(b) + ")");
    return false;
}

template <typename A, typename B>
inline bool expect_ne(const A& a, const B& b, const char* expr_a, const char* expr_b,
                      const char* file, int line) {
    if (a != b) {
        return true;
    }
    record_failure(file, line,
                   std::string("Expected ") + expr_a + " != " + expr_b +
                   " (both " + format_value(a) + ")");
    return false;
}

inline bool expect_near(double a, double b, double eps, const char* expr_a, const char* expr_b,
                        const char* file, int line) {
    const double diff = std::abs(a - b);
    if (diff <= eps) {
        return true;
    }
    std::ostringstream oss;
    oss << "Expected |" << expr_a << " - " << expr_b << "| <= " << eps
        << " (got " << a << " vs " << b << ", diff=" << diff << ")";
    record_failure(file, line, oss.str());
    return false;
}

} // namespace detail

inline int run_all_tests() {
    // Isolate default pipeline/shader cache writes into a per-process temp directory
    // whenever STRATUM_CACHE_DIR is unset or empty so tests NEVER pollute user home dirs.
    std::filesystem::path isolated_cache_dir;
    bool created_isolated_cache = false;
    const char* env_cd = std::getenv("STRATUM_CACHE_DIR");
    if (env_cd == nullptr || env_cd[0] == '\0') {
        std::error_code ec;
        const std::filesystem::path tmp_root = std::filesystem::temp_directory_path(ec);
        if (!ec && !tmp_root.empty()) {
            const auto stamp = static_cast<unsigned long long>(
                std::chrono::steady_clock::now().time_since_epoch().count());
#if defined(_WIN32)
            const auto pid = static_cast<unsigned long long>(::_getpid());
#else
            const auto pid = static_cast<unsigned long long>(::getpid());
#endif
            isolated_cache_dir = tmp_root /
                ("stratum_test_cache_" + std::to_string(pid) + "_" + std::to_string(stamp));
            std::filesystem::create_directories(isolated_cache_dir, ec);
            if (!ec) {
                const std::string dir_str = isolated_cache_dir.string();
#if defined(_WIN32)
                if (::_putenv_s("STRATUM_CACHE_DIR", dir_str.c_str()) == 0) {
                    created_isolated_cache = true;
                }
#else
                if (::setenv("STRATUM_CACHE_DIR", dir_str.c_str(), 1) == 0) {
                    created_isolated_cache = true;
                }
#endif
            }
        }
    }

    uint32_t passed = 0;
    uint32_t failed = 0;

    for (const TestCase& tc : test_registry()) {
        std::vector<TestFailure> failures;
        current_failures() = &failures;
        tc.fn();
        current_failures() = nullptr;

        if (failures.empty()) {
            std::printf("[PASS] %s\n", tc.name);
            ++passed;
        } else {
            std::printf("[FAIL] %s\n", tc.name);
            for (const TestFailure& f : failures) {
                std::printf("  %s:%d: %s\n", f.file, f.line, f.message.c_str());
            }
            ++failed;
        }
    }

    if (created_isolated_cache && !isolated_cache_dir.empty()) {
        std::error_code ec;
        std::filesystem::remove_all(isolated_cache_dir, ec);
    }

    std::printf("\nSummary: %u passed, %u failed (%zu total)\n",
                passed, failed, test_registry().size());
    return failed == 0 ? 0 : 1;
}

} // namespace stratum::test

namespace stratum {
using test::run_all_tests;
} // namespace stratum

#define STRATUM_TEST(name)                                                       \
    static void stratum_test_fn_##name();                                        \
    static ::stratum::test::TestRegistrar stratum_test_reg_##name(               \
        #name, &stratum_test_fn_##name);                                         \
    static void stratum_test_fn_##name()

#define STRATUM_EXPECT_TRUE(expr)                                                \
    do {                                                                         \
        if (!(expr)) {                                                           \
            ::stratum::test::detail::record_failure(                             \
                __FILE__, __LINE__, std::string("Expected true: ") + #expr);     \
        }                                                                        \
    } while (false)

#define STRATUM_EXPECT_FALSE(expr)                                               \
    do {                                                                         \
        if ((expr)) {                                                            \
            ::stratum::test::detail::record_failure(                             \
                __FILE__, __LINE__, std::string("Expected false: ") + #expr);    \
        }                                                                        \
    } while (false)

#define STRATUM_EXPECT_EQ(a, b)                                                  \
    ::stratum::test::detail::expect_eq((a), (b), #a, #b, __FILE__, __LINE__)

#define STRATUM_EXPECT_NE(a, b)                                                  \
    ::stratum::test::detail::expect_ne((a), (b), #a, #b, __FILE__, __LINE__)

#define STRATUM_EXPECT_NEAR(a, b, eps)                                           \
    ::stratum::test::detail::expect_near(                                        \
        static_cast<double>(a), static_cast<double>(b),                          \
        static_cast<double>(eps), #a, #b, __FILE__, __LINE__)
