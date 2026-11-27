#include "retiming.hpp"
#include "windows_timing.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <iostream>
#include <memory>
#include <numeric>

using Json = nlohmann::json;

namespace {
const std::array<Arm, 4> arms{Arm::Full, Arm::BSign, Arm::ULB, Arm::TwoStage};
const std::array<std::string, 4> names{"Full", "B-sign", "ULB", "Two-stage"};

std::vector<Edge> read_edges(const Json& value) {
    std::vector<Edge> out;
    out.reserve(value.size());
    for (const auto& row : value) out.push_back({row[0].get<int>(), row[1].get<int>(), row[2].get<Int>()});
    return out;
}

Input read_input(const Json& value) {
    Input in;
    in.id = value.at("id").get<std::string>();
    in.x = value.at("x").get<Times>();
    in.lower = value.at("lo").get<Times>();
    in.upper = value.at("hi").get<Times>();
    in.cost = value.at("c").get<Times>();
    in.allowed = value.at("A").get<std::vector<int>>();
    in.coordinates = value.at("cells").get<std::vector<std::pair<int, int>>>();
    in.routes = value.at("routes").get<std::vector<std::vector<int>>>();
    in.orders = value.at("orders").get<std::vector<std::vector<int>>>();
    in.weights = value.at("weights").get<Times>();
    in.offset = value.at("offset").get<Int>();
    in.delayed = value.at("delayed").get<int>();
    in.extra = read_edges(value.at("extra"));
    in.old_rows = read_edges(value.at("old_rows"));
    require(!in.x.empty() && in.x.size() == in.lower.size() &&
                in.x.size() == in.upper.size() && in.x.size() == in.cost.size(),
            "invalid input visit arrays");
    require(!in.routes.empty(), "benchmark input requires physical routes");
    return in;
}

Json lifts(const Support& s) {
    return {{"hm", s.hm}, {"hp", s.hp}, {"lm", s.advance}, {"lp", s.delay},
            {"minus", s.minus}, {"plus", s.plus}};
}

struct Schedules {
    // Deduplication happens after the timed call. The Python audit resolves each index.
    std::vector<Times> times;

    std::size_t index(Times y) {
        auto at = std::find(times.begin(), times.end(), y);
        if (at != times.end()) return static_cast<std::size_t>(at - times.begin());
        times.push_back(std::move(y));
        return times.size() - 1;
    }
};

Json record(Result r, int arm, Schedules& schedules) {
    Json out{{"arm", names[arm]}, {"sol", r.sol}, {"schedule", schedules.index(std::move(r.y))},
             {"total_ns", r.total_ns}, {"stages", r.stages}, {"dimensions", r.dimensions},
             {"branch", r.branch}, {"advance_seed", r.advance_seed}, {"delay_seed", r.delay_seed},
             {"advance_lp", r.advance_lp}};
    if (r.has_cut) {
        out["cut"] = r.cut;
        out["target"] = r.target;
    }
    return out;
}

Json audit(const Input& in, Schedules& schedules) {
    const auto rows = chain_rows(in);
    const auto first = earliest(in.lower, in.upper, rows);
    auto edge_values = Json::array();
    for (const auto& e : rows) edge_values.push_back({e.from, e.to, e.lag});
    auto native_support = lifts(support(compact(in, rows)));
    require(native_support == lifts(support(compact(in, in.old_rows))), "chain support differs");
    auto checks = Json::array();
    for (int j = 0; j < 4; ++j) checks.push_back(record(run(in, arms[j], false), j, schedules));
    auto old = record(run(in, Arm::Full, true), 0, schedules);
    for (const auto& value : checks) require(value.at("sol") == old.at("sol"), "chain objective differs");
    return {{"id", in.id}, {"rows", std::move(edge_values)}, {"earliest", first},
            {"support", std::move(native_support)}, {"runs", std::move(checks)}, {"old_full", old}};
}

void self_test() {
    require(earliest({0, 1}, {2, 2}, {{0, 1, 0}, {1, 0, 0}}) == Times{1, 1},
            "zero-lag synchronization");
    auto reject = [](const Times& hi, const std::vector<Edge>& edges) {
        try { earliest({0, 0}, hi, edges); }
        catch (const std::runtime_error&) { return; }
        throw std::runtime_error("accepted infeasible temporal model");
    };
    reject({10, 10}, {{0, 1, 1}, {1, 0, 0}});
    reject({0, 0}, {{0, 1, 1}});
    Input fixture;
    fixture.allowed = {0, 1};
    fixture.x = {0, 0};
    fixture.lower = {0, 0};
    fixture.upper = {1, 1};
    fixture.extra = {{0, 1, 0}};
    auto branch = [&](Times cost, const char* expected, std::size_t submitted, Int sol) {
        fixture.cost = std::move(cost);
        const auto out = run(fixture, Arm::TwoStage, false);
        require(out.branch == expected && out.dimensions.size() == submitted && out.sol == sol,
                "wrong two-stage dispatcher result");
    };
    branch({0, 0}, "empty", 0, 0);
    branch({-1, 2}, "cut_pass", 0, 0);
    branch({-2, 1}, "fallback", 1, -1);
    fixture.x = {1, 1};
    fixture.upper = {2, 2};
    branch({1, 1}, "no_delay_seed", 1, 0);
    branch({2, -1}, "fallback", 2, -2);
    fixture.extra = {{1, 0, 0}};
    branch({2, -1}, "cut_pass", 1, 0);
    fixture.x = {1, 1};
    fixture.lower = {1, 1};
    fixture.upper = {1, 1};
    fixture.cost = {-1, 0};
    fixture.extra = {};
    require(support(compact(fixture, {})).plus.empty(), "fixed deadline delay support");
    fixture.upper[0] = 11;
    require(support(compact(fixture, {})).plus == std::vector<int>{0}, "relaxed deadline delay support");

    Input physical;
    physical.x = {0, 1, 0, 1};
    physical.lower = {0, 1, 0, 1};
    physical.upper = {0, 1, 0, 1};
    physical.cost = {0, 1, 0, 1};
    physical.weights = {1, 1};
    physical.allowed = {0, 1, 2, 3};
    physical.coordinates = {{0, 0}, {1, 0}};
    physical.routes = {{0, 1}, {1, 0}};
    physical.orders = {{0, 3}, {2, 1}};
    const auto rows = chain_rows(physical);
    require(std::count_if(rows.begin(), rows.end(), [](const Edge& e) {
        return e.lag == 1 && e.from % 2 == 1;
    }) == 1, "opposite-edge guard missing");
    bool rejected = false;
    try { validate(physical, physical.x, {}); }
    catch (const std::runtime_error&) { rejected = true; }
    require(rejected, "validator accepted an edge exchange");
    physical.orders[0] = {3, 0};
    rejected = false;
    try { chain_rows(physical); }
    catch (const std::runtime_error&) { rejected = true; }
    require(rejected, "chain accepted a nonfinal terminal visit");

    const auto wide = earliest({0, 0, 1}, {9, 9, 9}, {{0, 1, 0}, {1, 0, 0}, {2, 1, 1}});
    require(wide == Times{2, 2, 1}, "collapsed-window propagation");
}
}

int main(int argc, char** argv) {
    std::string current;
    try {
        require(argc >= 2, "usage: native_retiming --mode verify|benchmark|probe");
        std::string mode = argv[1];
        if (mode == "self-test") {
            self_test();
            std::cout << "native checks passed, HiGHS " << highs_version() << '\n';
            return 0;
        }
        require(mode == "--mode" && argc == 3, "invalid native options");
        mode = argv[2];
        require(mode == "verify" || mode == "benchmark" || mode == "probe", "unknown mode");
        const auto build = build_settings();
        auto header = Json{{"highs", highs_version()}, {"mode", mode}, {"build", build}};
        if (mode != "verify") {
            require(build.at("configuration") == "Release" && build.at("ndebug") == true &&
                        build.at("optimized") == true && Clock::is_steady, "timing requires an optimized Release build");
        }
        std::cout << header.dump() << std::endl;
        if (mode == "probe") return 0;
        std::vector<Input> inputs;
        std::string line;
        while (std::getline(std::cin, line)) {
            if (!line.empty()) inputs.push_back(read_input(Json::parse(line)));
        }
        require(!inputs.empty(), "no input domains");
        std::vector<Schedules> schedules(inputs.size());
        if (mode == "verify") {
            for (std::size_t i = 0; i < inputs.size(); ++i) {
                current = inputs[i].id;
                auto a = audit(inputs[i], schedules[i]);
                a["schedules"] = std::move(schedules[i].times);
                std::cout << a.dump() << '\n';
            }
        } else {
            std::vector<std::array<int, 4>> permutations;
            std::array<int, 4> order{0, 1, 2, 3};
            do { permutations.push_back(order); } while (std::next_permutation(order.begin(), order.end()));
            for (int block = 0; block < 26; ++block) {
                for (std::size_t k = 0; k < inputs.size(); ++k) {
                    const auto i = (k + block) % inputs.size();
                    current = inputs[i].id;
                    const auto& arm_order = permutations[(block + i) % permutations.size()];
                    std::array<Result, 4> results;
                    const auto start = performance_tick();
                    for (std::size_t arm = 0; arm < arm_order.size(); ++arm)
                        results[arm] = run(inputs[i], arms[arm_order[arm]], false);
                    const auto stop = performance_tick();
                    auto runs = Json::array();
                    for (std::size_t arm = 0; arm < arm_order.size(); ++arm)
                        runs.push_back(record(std::move(results[arm]), arm_order[arm], schedules[i]));
                    std::cout << Json{{"id", current}, {"block", block - 1},
                                     {"qpc_start", start}, {"qpc_stop", stop},
                                     {"runs", std::move(runs)}}.dump() << std::endl;
                }
            }
            for (std::size_t i = 0; i < inputs.size(); ++i)
                std::cout << Json{{"id", inputs[i].id}, {"schedules", std::move(schedules[i].times)}}.dump() << '\n';
            std::cout.flush();
            require(bool(std::cout), "unable to flush timing records");
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << current << ": " << error.what() << '\n';
        return 1;
    }
}
