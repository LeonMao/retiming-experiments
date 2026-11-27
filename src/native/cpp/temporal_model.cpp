#include "model.hpp"

#include <algorithm>
#include <functional>
#include <limits>
#include <map>
#include <queue>

std::vector<Edge> chain_rows(const Input& in) {
    if (in.routes.empty()) return in.extra;
    const int n = static_cast<int>(in.x.size());
    std::vector<int> owner(n), cell(n), next(n, -1), rank(n, -1);
    std::vector<Edge> rows = in.extra;
    std::map<std::pair<int, int>, std::vector<int>> moves;
    int visit = 0;
    for (int robot = 0; robot < static_cast<int>(in.routes.size()); ++robot) {
        const auto& route = in.routes[robot];
        require(!route.empty(), "empty robot route");
        for (std::size_t k = 0; k < route.size(); ++k, ++visit) {
            require(visit < n && route[k] >= 0 &&
                        route[k] < static_cast<int>(in.coordinates.size()), "route index");
            owner[visit] = robot;
            cell[visit] = route[k];
            if (!k) continue;
            const auto [a, b] = in.coordinates[route[k - 1]];
            const auto [c, d] = in.coordinates[route[k]];
            require(std::abs(a - c) + std::abs(b - d) == 1, "non-grid route edge");
            next[visit - 1] = visit;
            rows.push_back({visit - 1, visit, 1});
            moves[{route[k - 1], route[k]}].push_back(visit);
        }
    }
    require(visit == n && in.orders.size() == in.coordinates.size(), "visit coverage");
    std::vector<int> last(in.routes.size(), -1), last_cell(in.routes.size(), -1);
    for (int c = 0; c < static_cast<int>(in.orders.size()); ++c) {
        const auto& order = in.orders[c];
        for (int k = 0; k < static_cast<int>(order.size()); ++k) {
            const int i = order[k];
            require(i >= 0 && i < n && cell[i] == c && rank[i] < 0, "invalid cell order");
            require(last_cell[owner[i]] != c || last[owner[i]] < i, "cell order contradicts route order");
            last[owner[i]] = i;
            last_cell[owner[i]] = c;
            rank[i] = k;
            if (k + 1 == static_cast<int>(order.size())) continue;
            require(next[i] >= 0, "terminal visit precedes another visit");
            require(order[k + 1] >= 0 && order[k + 1] < n, "invalid cell order successor");
            if (owner[i] != owner[order[k + 1]]) rows.push_back({next[i], order[k + 1], 0});
        }
    }
    require(std::none_of(rank.begin(), rank.end(), [](int r) { return r < 0; }),
            "missing visit in cell order");
    for (const auto& [cells, first] : moves) {
        if (cells.first >= cells.second) continue;
        const auto opposite = moves.find({cells.second, cells.first});
        if (opposite == moves.end()) continue;
        for (int a : first) for (int b : opposite->second) {
            if (owner[a] == owner[b]) continue;
            if (rank[a - 1] < rank[b]) rows.push_back({a, b, 1});
            else rows.push_back({b, a, 1});
        }
    }
    return rows;
}

Times earliest(const Times& lower, const Times& upper, const std::vector<Edge>& rows) {
    const int n = static_cast<int>(lower.size());
    std::vector<std::vector<int>> graph(n), reverse(n);
    for (const auto& e : rows) {
        require(e.from >= 0 && e.from < n && e.to >= 0 && e.to < n && e.lag >= 0, "invalid temporal edge");
        graph[e.from].push_back(e.to);
        reverse[e.to].push_back(e.from);
    }
    std::vector<int> finish, component(n, -1);
    std::vector<bool> seen(n);
    // Iterative DFS also handles long robot routes without a recursion limit.
    for (int start = 0; start < n; ++start) {
        if (seen[start]) continue;
        std::vector<std::pair<int, std::size_t>> stack{{start, 0}};
        seen[start] = true;
        while (!stack.empty()) {
            auto& [u, edge] = stack.back();
            if (edge == graph[u].size()) {
                finish.push_back(u);
                stack.pop_back();
            } else {
                const int v = graph[u][edge++];
                if (!seen[v]) {
                    seen[v] = true;
                    stack.emplace_back(v, 0);
                }
            }
        }
    }
    int count = 0;
    for (auto i = finish.rbegin(); i != finish.rend(); ++i) {
        if (component[*i] >= 0) continue;
        std::vector<int> stack{*i};
        component[*i] = count;
        while (!stack.empty()) {
            const int u = stack.back();
            stack.pop_back();
            for (int v : reverse[u]) if (component[v] < 0) {
                component[v] = count;
                stack.push_back(v);
            }
        }
        ++count;
    }
    Times lo(count, std::numeric_limits<Int>::min()), hi(count, std::numeric_limits<Int>::max());
    for (int u = 0; u < n; ++u) {
        lo[component[u]] = std::max(lo[component[u]], lower[u]);
        hi[component[u]] = std::min(hi[component[u]], upper[u]);
    }
    std::vector<std::vector<std::pair<int, Int>>> dag(count);
    std::vector<int> indegree(count);
    for (const auto& e : rows) {
        const int a = component[e.from], b = component[e.to];
        if (a == b) require(e.lag == 0, "positive-lag cycle");
        else {
            dag[a].push_back({b, e.lag});
            ++indegree[b];
        }
    }
    std::queue<int> pending;
    for (int i = 0; i < count; ++i) if (!indegree[i]) pending.push(i);
    while (!pending.empty()) {
        const int u = pending.front();
        pending.pop();
        require(lo[u] <= hi[u], "time-window conflict");
        for (const auto& [v, lag] : dag[u]) {
            require(lo[u] <= std::numeric_limits<Int>::max() - lag, "time-window overflow");
            lo[v] = std::max(lo[v], lo[u] + lag);
            if (--indegree[v] == 0) pending.push(v);
        }
    }
    Times result(n);
    for (int u = 0; u < n; ++u) result[u] = lo[component[u]];
    return result;
}
