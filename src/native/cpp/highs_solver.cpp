#include "model.hpp"

#include "interfaces/highs_c_api.h"

#include <cmath>
#include <memory>

#ifdef RETIMING_PRESOLVE_STUDY
extern const char* study_presolve;
extern void study_dimensions(void*);
#endif

namespace {
using Wide = __int128_t;

Int integral(double value) {
    require(std::isfinite(value) && std::abs(value) < 0x1p52, "invalid integer LP value");
    const auto rounded = std::llround(value);
    require(std::abs(value - rounded) < 1e-6, "nonintegral LP primal or dual");
    return rounded;
}

void ok(HighsInt code) {
    require(code == kHighsStatusOk, "HiGHS API call failed");
}
}

std::string highs_version() {
    return Highs_version();
}

LpResult solve_lp(const Domain& d, const Times& reference) {
    const auto start = Clock::now();
    const HighsInt n = static_cast<HighsInt>(d.nodes.size());
    const HighsInt m = static_cast<HighsInt>(d.rows.size());
    require(n > 0, "zero-column LP submitted");
    std::unique_ptr<void, decltype(&Highs_destroy)> highs(Highs_create(), Highs_destroy);
    require(bool(highs), "HiGHS allocation");
    auto* h = highs.get();
    ok(Highs_setBoolOptionValue(h, "output_flag", 0));
    ok(Highs_setIntOptionValue(h, "threads", 1));
    ok(Highs_setIntOptionValue(h, "simplex_strategy", 1));
#ifdef RETIMING_PRESOLVE_STUDY
    ok(Highs_setStringOptionValue(h, "presolve", study_presolve));
#else
    ok(Highs_setStringOptionValue(h, "presolve", "on"));
#endif
    ok(Highs_setStringOptionValue(h, "solver", "simplex"));
    std::vector<double> c(d.cost.begin(), d.cost.end()), lo(d.lower.begin(), d.lower.end()),
        hi(d.upper.begin(), d.upper.end()), row_lo(m, -Highs_getInfinity(h)), row_hi;
    std::vector<HighsInt> starts{0}, indices;
    std::vector<double> values;
    indices.reserve(2 * m);
    values.reserve(2 * m);
    for (const auto& e : d.rows) {
        indices.push_back(e.from);
        indices.push_back(e.to);
        values.push_back(1);
        values.push_back(-1);
        row_hi.push_back(e.lag);
        starts.push_back(static_cast<HighsInt>(indices.size()));
    }
    ok(Highs_passLp(h, n, m, static_cast<HighsInt>(indices.size()),
                    kHighsMatrixFormatRowwise, kHighsObjSenseMinimize, 0, c.data(),
                    lo.data(), hi.data(), row_lo.data(), row_hi.data(), starts.data(),
                    indices.data(), values.data()));
    const Int assembly = elapsed(start);
#ifdef RETIMING_PRESOLVE_STUDY
    study_dimensions(h);
#endif
    const auto run_begin = Clock::now();
    ok(Highs_run(h));
    require(Highs_getModelStatus(h) == kHighsModelStatusOptimal, "LP did not attain optimum");
    const Int solve = elapsed(run_begin);
    const auto recover = Clock::now();
    std::vector<double> primal(n), dual(n), row_primal(m), row_dual(m);
    ok(Highs_getSolution(h, primal.data(), dual.data(), row_primal.data(), row_dual.data()));
    Times y = reference, z(n);
    std::vector<Wide> balance(n);
    Wide primal_value = 0, dual_value = 0;
    for (HighsInt i = 0; i < n; ++i) {
        z[i] = integral(primal[i]);
        const auto dj = integral(dual[i]);
        require(d.lower[i] <= z[i] && z[i] <= d.upper[i], "LP primal bound");
        balance[i] = dj;
        primal_value += Wide(d.cost[i]) * z[i];
        dual_value += Wide(dj) * (dj >= 0 ? d.lower[i] : d.upper[i]);
        y[d.nodes[i]] += z[i];
    }
    for (HighsInt i = 0; i < m; ++i) {
        const auto& e = d.rows[i];
        const auto dj = integral(row_dual[i]);
        require(dj <= 0 && z[e.from] - z[e.to] <= e.lag, "LP row certificate");
        balance[e.from] += dj;
        balance[e.to] -= dj;
        dual_value += Wide(dj) * e.lag;
    }
    for (HighsInt i = 0; i < n; ++i) require(balance[i] == d.cost[i], "LP dual balance");
    require(primal_value == dual_value, "LP primal-dual gap");
    highs.reset();
    return {std::move(y), assembly, solve, elapsed(recover)};
}
