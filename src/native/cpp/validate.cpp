#include "model.hpp"

#include <algorithm>
#include <limits>

Int validate(const Input& in, const Times& y, const std::vector<Edge>& rows) {
    const auto n = in.x.size();
    require(y.size() == n && in.lower.size() == n && in.upper.size() == n && in.cost.size() == n,
            "schedule dimensions");
    std::vector<bool> allowed(n);
    for (int id : in.allowed) {
        require(id >= 0 && id < static_cast<int>(n) && !allowed[id], "invalid allowed ID");
        allowed[id] = true;
    }
    __int128_t affine = in.offset;
    for (std::size_t i = 0; i < n; ++i) {
        require(in.lower[i] <= y[i] && y[i] <= in.upper[i], "schedule violates window");
        require(allowed[i] || y[i] == in.x[i], "schedule changes fixed visit");
        affine += __int128_t(in.cost[i]) * y[i];
    }
    for (const auto& e : rows)
        require(y[e.to] - y[e.from] >= e.lag, "schedule violates candidate row");
    if (in.delayed >= 0) {
        const auto id = static_cast<std::size_t>(in.delayed);
        require(id + 1 < n && y[id] == 0 && y[id + 1] >= 10, "event delay at join");
    }
    require(affine >= std::numeric_limits<Int>::min() && affine <= std::numeric_limits<Int>::max(),
            "objective overflow");
    // Route-free models are only used by the dispatcher and bound regression fixtures.
    if (in.routes.empty()) return static_cast<Int>(affine);

    const auto robots = in.routes.size();
    require(in.weights.size() == robots, "weight coverage");
    std::vector<std::size_t> offset(robots), current(robots);
    std::vector<int> previous(robots), before(in.coordinates.size(), -1),
        occupied(in.coordinates.size(), -1);
    std::size_t position = 0;
    for (std::size_t a = 0; a < robots; ++a) {
        const auto& route = in.routes[a];
        require(!route.empty() && position + route.size() <= n && y[position] == 0,
                "suffix start time");
        offset[a] = position;
        position += route.size();
    }
    require(position == n, "validator visit coverage");
    const Int horizon = *std::max_element(y.begin(), y.end());
    __int128_t physical = 0;
    for (Int t = 0; t <= horizon; ++t) {
        std::fill(occupied.begin(), occupied.end(), -1);
        for (std::size_t a = 0; a < robots; ++a) {
            const auto& route = in.routes[a];
            if (current[a] + 1 < route.size() && y[offset[a] + current[a] + 1] == t) ++current[a];
            const int cell = route[current[a]];
            require(occupied[cell] < 0, "vertex conflict");
            occupied[cell] = static_cast<int>(a);
            if (t != 0) {
                const int old = previous[a];
                const int other = before[cell];
                require(old == cell || other < 0 ||
                            in.routes[other][current[other]] != old || other > static_cast<int>(a),
                        "opposite-edge exchange");
                if (old != route.back() || cell != route.back()) physical += in.weights[a];
            }
            previous[a] = cell;
        }
        before.swap(occupied);
    }
    require(physical == affine, "frame SOL and affine cost differ");
    return static_cast<Int>(affine);
}
