#pragma once
#include "model.hpp"

#include <map>

enum class Arm {Full, BSign, ULB, TwoStage};

struct Support {
    Times hm, hp, advance, delay;
    std::vector<int> minus, plus;
};

struct Result {
    Times y;
    std::map<std::string, Int> stages;
    std::vector<std::pair<std::size_t, std::size_t>> dimensions;
    std::string branch = "direct";
    bool advance_seed = false, delay_seed = false, has_cut = false, advance_lp = false;
    Int sol = 0, cut = 0, target = 0, total_ns = 0;
};

Domain compact(const Input& in, const std::vector<Edge>& rows);
Support support(const Domain& base);
Result run(const Input& in, Arm arm, bool legacy);
