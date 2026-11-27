#include "windows_timing.hpp"

#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <system_error>

using Json = nlohmann::json;

namespace {
void win_check(bool ok, const char* operation) {
    if (!ok) throw std::system_error(static_cast<int>(GetLastError()), std::system_category(), operation);
}

}

Int performance_tick() {
    LARGE_INTEGER result;
    win_check(QueryPerformanceCounter(&result), "QueryPerformanceCounter");
    return result.QuadPart;
}

Json build_settings() {
    static_assert(Clock::is_steady, "benchmark requires a monotonic clock");
#ifdef NDEBUG
    constexpr bool ndebug = true;
#else
    constexpr bool ndebug = false;
#endif
#if defined(__OPTIMIZE__) || (defined(_MSC_VER) && !defined(_DEBUG))
    constexpr bool optimized = true;
#else
    constexpr bool optimized = false;
#endif
    return {{"configuration", RETIMING_BUILD_CONFIG}, {"compiler", RETIMING_COMPILER},
            {"release_flags", RETIMING_RELEASE_FLAGS}, {"ndebug", ndebug},
            {"optimized", optimized}, {"steady_clock", true}};
}
