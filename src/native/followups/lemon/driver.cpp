#include "retiming.hpp"
#include "windows_timing.hpp"

#include <algorithm>
#include <array>
#include <iostream>
#include <memory>

using Json = nlohmann::json;
std::string lemon_version();

namespace {
const std::array<Arm, 3> arms{Arm::Full, Arm::BSign, Arm::ULB};
const std::array<std::string, 3> names{"Full", "B-sign", "ULB"};

Input decode(const Json& v) {
    Input row;
    v.at("id").get_to(row.id);
    v.at("x").get_to(row.x);
    v.at("lo").get_to(row.lower);
    v.at("hi").get_to(row.upper);
    v.at("c").get_to(row.cost);
    v.at("A").get_to(row.allowed);
    v.at("cells").get_to(row.coordinates);
    v.at("routes").get_to(row.routes);
    v.at("orders").get_to(row.orders);
    v.at("weights").get_to(row.weights);
    v.at("offset").get_to(row.offset);
    v.at("delayed").get_to(row.delayed);
    for (const auto& edge : v.at("extra"))
        row.extra.push_back({edge[0].get<int>(), edge[1].get<int>(), edge[2].get<Int>()});
    require(!row.x.empty() && row.x.size() == row.lower.size() &&
            row.x.size() == row.upper.size() && row.x.size() == row.cost.size(), "invalid input");
    require(!row.routes.empty(), "missing physical trajectories");
    return row;
}

Json record(Result result, int arm, std::vector<Times>& schedules) {
    auto found = std::find(schedules.begin(), schedules.end(), result.y);
    auto index = static_cast<std::size_t>(found - schedules.begin());
    if (found == schedules.end()) schedules.push_back(std::move(result.y));
    return {{"arm", names[arm]}, {"sol", result.sol}, {"schedule", index},
            {"total_ns", result.total_ns}, {"stages", result.stages},
            {"dimensions", result.dimensions}, {"branch", result.branch}};
}
}

int main(int argc, char** argv) {
    std::string current;
    try {
        require(argc == 3 && std::string(argv[1]) == "--mode",
                "usage: retiming_lemon --mode verify|benchmark|probe");
        const std::string mode = argv[2];
        require(mode == "verify" || mode == "benchmark" || mode == "probe", "unknown mode");
        auto build = build_settings();
        Json header{{"lemon", lemon_version()}, {"solver", "NetworkSimplex"}, {"build", build}, {"mode", mode}};
        if (mode != "verify") {
            require(build.at("configuration") == "Release" && build.at("ndebug") == true &&
                    build.at("optimized") == true && Clock::is_steady, "timing requires Release");
        }
        std::cout << header.dump() << std::endl;
        if (mode == "probe") return 0;
        std::vector<Input> inputs;
        std::string line;
        while (std::getline(std::cin, line)) {
            if (!line.empty()) inputs.push_back(decode(Json::parse(line)));
        }
        require(!inputs.empty(), "no flow domains");
        std::vector<std::vector<Times>> schedules(inputs.size());
        if (mode == "verify") {
            for (std::size_t i = 0; i < inputs.size(); ++i) {
                current = inputs[i].id;
                auto runs = Json::array();
                for (std::size_t arm = 0; arm < arms.size(); ++arm)
                    runs.push_back(record(run(inputs[i], arms[arm], false), arm, schedules[i]));
                std::cout << Json{{"id", current}, {"runs", std::move(runs)},
                                  {"schedules", std::move(schedules[i])}}.dump() << '\n';
            }
        } else {
            std::vector<std::array<int, 3>> orders;
            std::array<int, 3> order{0, 1, 2};
            do { orders.push_back(order); } while (std::next_permutation(order.begin(), order.end()));
            for (int block = 0; block < 26; ++block) {
                for (std::size_t k = 0; k < inputs.size(); ++k) {
                    const auto i = (k + block) % inputs.size();
                    current = inputs[i].id;
                    const auto& permutation = orders[(i + block) % orders.size()];
                    std::array<Result, 3> results;
                    auto start = performance_tick();
                    for (std::size_t j = 0; j < arms.size(); ++j)
                        results[j] = run(inputs[i], arms[permutation[j]], false);
                    auto stop = performance_tick();
                    auto runs = Json::array();
                    for (std::size_t j = 0; j < arms.size(); ++j)
                        runs.push_back(record(std::move(results[j]), permutation[j], schedules[i]));
                    std::cout << Json{{"id", current}, {"block", block - 1},
                                     {"qpc_start", start}, {"qpc_stop", stop},
                                     {"runs", std::move(runs)}}.dump() << std::endl;
                }
            }
            for (std::size_t i = 0; i < inputs.size(); ++i)
                std::cout << Json{{"id", inputs[i].id}, {"schedules", std::move(schedules[i])}}.dump() << '\n';
        }
        std::cout.flush();
        require(static_cast<bool>(std::cout), "failed to flush native flow logs");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << current << ": " << error.what() << '\n';
        return 1;
    }
}
