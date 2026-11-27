#include "retiming.hpp"

#include <algorithm>
#include <functional>
#include <limits>
#include <queue>
#include <tuple>
#include <unordered_map>

extern "C" int tight_cut(int n, int m, const Int* cost, const Int* upper,
                         const Int* z, const Int* rows, Int* answer);

namespace {
using Graph = std::vector<std::vector<std::pair<int, Int>>>;

void distances(Times& time, const Graph& graph) {
    using Entry = std::pair<Int, int>;
    std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> queue;
    for (int u = 0; u < static_cast<int>(time.size()); ++u) queue.emplace(time[u], u);
    while (!queue.empty()) {
        const auto [value, u] = queue.top();
        queue.pop();
        if (value != time[u]) continue;
        for (const auto& [v, length] : graph[u]) {
            if (value + length >= time[v]) continue;
            time[v] = value + length;
            queue.emplace(time[v], v);
        }
    }
}

struct Capacities {
    Graph forward, reverse;
    Times hm, hp, advance, delay;
    bool has_advance = false, has_delay = false;

    explicit Capacities(const Domain& d)
        : forward(d.nodes.size()), reverse(d.nodes.size()), hm(d.lower), hp(d.upper),
          advance(hm.size()), delay(hm.size()) {
        for (const auto& e : d.rows) {
            forward[e.from].emplace_back(e.to, e.lag);
            reverse[e.to].emplace_back(e.from, e.lag);
        }
        for (auto& a : hm) a = -a;
        distances(hm, forward);
        distances(hp, reverse);
        for (std::size_t i = 0; i < hm.size(); ++i) {
            if (d.cost[i] > 0) advance[i] = -hm[i];
            if (d.cost[i] < 0) delay[i] = -hp[i];
            has_advance |= advance[i] < 0;
            has_delay |= delay[i] < 0;
        }
    }
};

Domain select(const Domain& base, const Capacities& cap, bool bounds_only, bool advance_only) {
    Domain out;
    const int n = static_cast<int>(base.nodes.size());
    std::vector<int> index(n, -1);
    for (int u = 0; u < n; ++u) {
        const bool keep = bounds_only ? (cap.hm[u] || cap.hp[u])
                                      : (cap.advance[u] < 0 || (!advance_only && cap.delay[u] < 0));
        if (!keep) continue;
        index[u] = static_cast<int>(out.nodes.size());
        out.nodes.push_back(base.nodes[u]);
        out.cost.push_back(base.cost[u]);
        out.lower.push_back(-cap.hm[u]);
        out.upper.push_back(advance_only ? 0 : cap.hp[u]);
    }
    for (const auto& e : base.rows) {
        const int a = index[e.from], b = index[e.to];
        if (a >= 0 && b >= 0) out.rows.push_back({a, b, e.lag});
        else if (a >= 0) out.upper[a] = std::min(out.upper[a], e.lag);
        else if (b >= 0) out.lower[b] = std::max(out.lower[b], -e.lag);
    }
    return out;
}

std::pair<Int, Int> cut_certificate(const Domain& d, const Times& y, const Times& x) {
    __int128_t target = 0, positive = 0;
    for (Int c : d.cost) {
        if (c < 0) target -= c;
        else positive = std::max(positive, static_cast<__int128_t>(c));
    }
    require(target + positive + 1 <= std::numeric_limits<Int>::max(), "cut capacity overflow");
    Times z, rows;
    z.reserve(d.nodes.size());
    rows.reserve(3 * d.rows.size());
    for (int u : d.nodes) z.push_back(y[u] - x[u]);
    for (const auto& e : d.rows) rows.insert(rows.end(), {e.from, e.to, e.lag});
    Int answer[2];
    require(tight_cut(static_cast<int>(d.nodes.size()), static_cast<int>(d.rows.size()),
                      d.cost.data(), d.upper.data(), z.data(), rows.data(), answer) == 0,
            "cut flow certificate");
    require(0 <= answer[0] && answer[0] <= answer[1] && answer[1] == target,
            "unexpected cut value");
    return {answer[0], answer[1]};
}
}

Domain compact(const Input& in, const std::vector<Edge>& rows) {
    Domain d;
    const int n = static_cast<int>(in.x.size());
    std::vector<int> index(n, -1);
    for (int id : in.allowed) {
        require(id >= 0 && id < n && index[id] < 0, "invalid adjustable visit");
        index[id] = static_cast<int>(d.nodes.size());
        d.nodes.push_back(id);
        d.lower.push_back(in.lower[id] - in.x[id]);
        d.upper.push_back(in.upper[id] - in.x[id]);
        d.cost.push_back(in.cost[id]);
        require(d.lower.back() <= 0 && d.upper.back() >= 0, "reference outside bounds");
    }
    std::unordered_map<std::uint64_t, std::size_t> parallel;
    for (const auto& e : rows) {
        const auto slack = in.x[e.to] - in.x[e.from] - e.lag;
        require(slack >= 0, "reference violates temporal row");
        const int a = index[e.from], b = index[e.to];
        if (a == b) continue;
        if (a < 0) d.lower[b] = std::max(d.lower[b], -slack);
        else if (b < 0) d.upper[a] = std::min(d.upper[a], slack);
        else {
            const auto key = (std::uint64_t(a) << 32) | std::uint32_t(b);
            const auto [entry, inserted] = parallel.emplace(key, d.rows.size());
            if (inserted) d.rows.push_back({a, b, slack});
            else d.rows[entry->second].lag = std::min(d.rows[entry->second].lag, slack);
        }
    }
    return d;
}

Support support(const Domain& base) {
    Capacities cap(base);
    if (cap.has_advance) distances(cap.advance, cap.reverse);
    if (cap.has_delay) distances(cap.delay, cap.forward);
    Support out{cap.hm, cap.hp, cap.advance, cap.delay, {}, {}};
    for (std::size_t k = 0; k < base.nodes.size(); ++k) {
        if (out.advance[k] < 0) out.minus.push_back(base.nodes[k]);
        if (out.delay[k] < 0) out.plus.push_back(base.nodes[k]);
        out.advance[k] = -out.advance[k];
        out.delay[k] = -out.delay[k];
    }
    return out;
}

Result run(const Input& in, Arm arm, bool legacy) {
    const auto begin = Clock::now();
    auto start = begin;
    const auto rows = legacy ? in.old_rows : chain_rows(in);
    const Domain base = compact(in, rows);
    Result out;
    out.stages["build_ns"] = elapsed(start);
    out.y = in.x;
    auto lp = [&](const Domain& d) {
        if (d.nodes.empty()) return;
        out.dimensions.emplace_back(d.nodes.size(), d.rows.size());
        auto solved = solve_lp(d, in.x);
        out.stages["assembly_ns"] += solved.assembly_ns;
        out.stages["solve_ns"] += solved.solve_ns;
        out.stages["recover_ns"] += solved.recover_ns;
        out.y = std::move(solved.y);
    };
    if (arm == Arm::Full) lp(base);
    else {
        start = Clock::now();
        Capacities cap(base);
        out.stages["capacity_ns"] = elapsed(start);
        out.advance_seed = cap.has_advance;
        out.delay_seed = cap.has_delay;
        auto reduction = [&](bool advance_only) {
            const auto then = Clock::now();
            if (arm != Arm::BSign) {
                if (cap.has_advance && !out.advance_lp) distances(cap.advance, cap.reverse);
                if (!advance_only && cap.has_delay) distances(cap.delay, cap.forward);
            }
            const auto d = select(base, cap, arm == Arm::BSign, advance_only);
            out.stages["selection_ns"] += elapsed(then);
            lp(d);
        };
        if (!cap.has_advance && !cap.has_delay) out.branch = "empty";
        else if (arm != Arm::TwoStage) reduction(false);
        else {
            if (cap.has_advance) {
                reduction(true);
                out.advance_lp = true;
            }
            if (!cap.has_delay) out.branch = "no_delay_seed";
            else {
                start = Clock::now();
                std::tie(out.cut, out.target) = cut_certificate(base, out.y, in.x);
                out.stages["cut_ns"] = elapsed(start);
                out.has_cut = true;
                out.branch = out.cut == out.target ? "cut_pass" : "fallback";
                if (out.cut < out.target) reduction(false);
            }
        }
    }
    start = Clock::now();
    out.sol = validate(in, out.y, rows);
    out.stages["validate_ns"] = elapsed(start);
    out.total_ns = elapsed(begin);
    return out;
}
