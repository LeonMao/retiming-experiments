#pragma once

#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using Int = std::int64_t;
using Times = std::vector<Int>;
using Clock = std::chrono::steady_clock;

struct Edge {
    int from, to;
    Int lag;
};

struct Input {
    std::string id;
    Times x, lower, upper, cost, weights;
    Int offset = 0;
    int delayed = -1;
    std::vector<int> allowed;
    std::vector<std::pair<int, int>> coordinates;
    std::vector<std::vector<int>> routes, orders;
    std::vector<Edge> extra, old_rows;
};

struct Domain {
    std::vector<int> nodes;
    Times lower, upper, cost;
    // z_from - z_to <= lag (lag is now the slack at the reference).
    std::vector<Edge> rows;
};

struct LpResult {
    Times y;
    Int assembly_ns, solve_ns, recover_ns;
};

inline void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

inline Int elapsed(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
}

std::vector<Edge> chain_rows(const Input& in);
Times earliest(const Times& lower, const Times& upper, const std::vector<Edge>& rows);
Int validate(const Input& in, const Times& y, const std::vector<Edge>& rows);
LpResult solve_lp(const Domain& d, const Times& reference);
std::string highs_version();
