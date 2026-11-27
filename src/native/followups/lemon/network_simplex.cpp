#include "model.hpp"

#include <lemon/config.h>
#include <lemon/network_simplex.h>
#include <lemon/smart_graph.h>
#include <limits>

std::string lemon_version() { return LEMON_VERSION; }

// This target links NetworkSimplex at the shared displacement solve boundary.
// All native graph construction, selection, and physical validation are shared.
LpResult solve_lp(const Domain& d, const Times& reference) {
    const auto start = Clock::now();
    using Wide = __int128_t;
    using Graph = lemon::SmartDigraph;
    using Simplex = lemon::NetworkSimplex<Graph, Int, Int>;
    const auto n = d.nodes.size();
    require(n > 0, "empty graph sent to NetworkSimplex");
    Graph graph;
    std::vector<Graph::Node> node;
    node.reserve(n + 1);
    for (std::size_t i = 0; i <= n; ++i) node.push_back(graph.addNode());
    Graph::NodeMap<Int> supply(graph);
    Graph::ArcMap<Int> cost(graph);
    Wide anchor = 0;
    const auto add_row = [&](std::size_t u, std::size_t v, Int value) {
        require(value >= 0, "negative row slack in feasible reference");
        cost[graph.addArc(node[u], node[v])] = value;
    };
    for (const auto& e : d.rows) add_row(e.from, e.to, e.lag);
    for (std::size_t i = 0; i < n; ++i) {
        require(d.cost[i] != std::numeric_limits<Int>::min() &&
                d.lower[i] != std::numeric_limits<Int>::min(), "network value overflow");
        add_row(n, i, -d.lower[i]);
        add_row(i, n, d.upper[i]);
        supply[node[i]] = -d.cost[i];
        anchor += d.cost[i];
    }
    require(anchor > std::numeric_limits<Int>::min() && anchor <= std::numeric_limits<Int>::max(),
            "anchor supply overflow");
    supply[node[n]] = static_cast<Int>(anchor);
    Simplex solver(graph);
    solver.costMap(cost).supplyMap(supply);
    const auto assembly = elapsed(start);
    const auto before_solve = Clock::now();
    require(solver.run() == Simplex::OPTIMAL, "NetworkSimplex did not find an optimum");
    const auto solve = elapsed(before_solve);
    const auto recover = Clock::now();
    Times y = reference, displacement(n + 1);
    std::vector<Wide> balance(n + 1);
    Wide primal = 0, flow_cost = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const auto z = Wide(solver.potential(node[n])) - solver.potential(node[i]);
        require(d.lower[i] <= z && z <= d.upper[i], "flow primal bound");
        displacement[i] = static_cast<Int>(z);
        y[d.nodes[i]] += displacement[i];
        primal += z * d.cost[i];
    }
    for (Graph::ArcIt arc(graph); arc != lemon::INVALID; ++arc) {
        const auto u = graph.id(graph.source(arc)), v = graph.id(graph.target(arc));
        const auto f = solver.flow(arc);
        require(f >= 0 && Wide(displacement[u]) - displacement[v] <= cost[arc],
                "flow primal or dual row");
        balance[u] += f;
        balance[v] -= f;
        flow_cost += Wide(f) * cost[arc];
    }
    for (std::size_t i = 0; i <= n; ++i) require(balance[i] == supply[node[i]], "flow balance");
    require(primal == -flow_cost, "flow primal-dual gap");
    return {std::move(y), assembly, solve, elapsed(recover)};
}
