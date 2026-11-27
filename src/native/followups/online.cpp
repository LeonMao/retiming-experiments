#include "retiming.hpp"
#include "windows_timing.hpp"

#include <string>

using Json = nlohmann::json;

namespace {
std::string response;

const char* reply(const Json& value) {
    response = value.dump();
    return response.c_str();
}

Input read_domain(const Json& value) {
    Input input;
    input.id = value.at("id").get<std::string>();
    input.x = value.at("x").get<Times>();
    input.lower = value.at("lo").get<Times>();
    input.upper = value.at("hi").get<Times>();
    input.cost = value.at("c").get<Times>();
    input.allowed = value.at("A").get<std::vector<int>>();
    input.coordinates = value.at("cells").get<std::vector<std::pair<int, int>>>();
    input.routes = value.at("routes").get<std::vector<std::vector<int>>>();
    input.orders = value.at("orders").get<std::vector<std::vector<int>>>();
    input.weights = value.at("weights").get<Times>();
    input.offset = value.at("offset").get<Int>();
    input.delayed = value.at("delayed").get<int>();
    for (const auto& row : value.at("extra"))
        input.extra.push_back({row[0].get<int>(), row[1].get<int>(), row[2].get<Int>()});
    require(!input.x.empty() && input.x.size() == input.lower.size() &&
            input.x.size() == input.upper.size() && input.x.size() == input.cost.size(),
            "invalid online visit arrays");
    require(!input.routes.empty(), "online input requires physical routes");
    return input;
}
}

extern "C" __declspec(dllexport) const char* retiming_start(int, int mode) {
    try {
        require(mode == 0, "expected default scheduling");
        const auto build = build_settings();
        require(build.at("configuration") == "Release" && build.at("ndebug") == true &&
                build.at("optimized") == true && Clock::is_steady, "timing requires Release");
        return reply({{"build", build}, {"highs", highs_version()}});
    } catch (const std::exception& error) {
        return reply({{"error", error.what()}});
    }
}

extern "C" __declspec(dllexport) void retiming_stop() {}

extern "C" __declspec(dllexport) const char* retiming_once(int arm, const char* request) {
    try {
        require(arm >= 0 && arm < 4, "invalid online arm");
        const Arm arms[]{Arm::Full, Arm::BSign, Arm::ULB, Arm::TwoStage};
        const auto input = read_domain(Json::parse(request));
        auto result = run(input, arms[arm], false);
        return reply({{"y", std::move(result.y)}, {"sol", result.sol}, {"total_ns", result.total_ns},
                      {"stages", result.stages}, {"dimensions", result.dimensions}, {"branch", result.branch}});
    } catch (const std::exception& error) {
        return reply({{"error", error.what()}});
    }
}

extern "C" __declspec(dllexport) Int retiming_tick() { return performance_tick(); }
