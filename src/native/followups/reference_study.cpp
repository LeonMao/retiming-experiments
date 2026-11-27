// Use the registered decoder and comparators unchanged.
#define main registered_main
#include "../cpp/benchmark.cpp"
#undef main
#include <limits>

extern "C" int tight_cut(int, int, const Int*, const Int*, const Int*, const Int*, Int*);

// At the reference all displacements vanish. Reversing displacement negates
// the costs, reverses tight arcs, and turns the effective lower bound into a cap.
bool reference_cut(const Domain& d, bool advance) {
    Times cost, upper, zero(d.nodes.size(), 0), rows;
    __int128 total = 0, largest = 0;
    for (size_t i=0; i<zero.size(); ++i) {
        require(d.cost[i] != std::numeric_limits<Int>::min() &&
                d.lower[i] != std::numeric_limits<Int>::min(), "negation overflow");
        const Int c = advance ? -d.cost[i] : d.cost[i];
        cost.push_back(c);
        upper.push_back(advance ? -d.lower[i] : d.upper[i]);
        if (c < 0) total -= c;
        else largest = std::max(largest, static_cast<__int128>(c));
    }
    if (total == 0) return true;
    require(total + largest + 1 <= std::numeric_limits<Int>::max(), "cut overflow");
    for (const auto& e : d.rows) {
        if (e.lag == 0) rows.insert(rows.end(), {advance ? e.to : e.from, advance ? e.from : e.to, 0});
    }
    Int answer[2];
    require(tight_cut(zero.size(), rows.size()/3, cost.data(), upper.data(), zero.data(),
                      rows.data(), answer)==0 && answer[1]==total,"reference cut invalid");
    return answer[0] == answer[1];
}

Result reference_run(const Input& in, bool synthetic) {
    auto begin = Clock::now();
    auto rows = synthetic ? in.old_rows : chain_rows(in);
    auto d = compact(in, rows);
    Result out;
    out.y = in.x;
    auto start = Clock::now();
    if (!reference_cut(d, false)) out.branch = "delay_improves";
    else if (!reference_cut(d, true)) out.branch = "advance_improves";
    else out.branch = "certified";
    out.stages["cert_ns"] = elapsed(start);
    if (out.branch != "certified") {
        out.y = solve_lp(d,in.x).y;
        out.dimensions.emplace_back(d.nodes.size(),d.rows.size());
    }
    out.sol = validate(in,out.y,rows);
    out.total_ns = elapsed(begin);
    return out;
}

int main(int argc, char** argv) {
    try {
        require(argc==2 && highs_version()=="1.12.0", "unexpected options or HiGHS version");
        std::string mode=argv[1];
        require(mode=="verify" || mode=="reference" || mode=="scale","unknown study");
        int ordinal=0;
        std::string line;
        while(std::getline(std::cin,line)) {
            Json j=Json::parse(line);
            bool synthetic=j.value("synthetic",false);
            Input in;
            if(synthetic) {
                in.id=j.at("id"); in.x=j.at("x").get<Times>(); in.cost=j.at("c").get<Times>();
                in.lower=j.at("lo").get<Times>(); in.upper=j.at("hi").get<Times>();
                in.allowed=j.at("A").get<std::vector<int>>(); in.old_rows=read_edges(j.at("arcs"));
            } else in=read_input(j);
            auto full=run(in,Arm::Full,synthetic);
            Int gold=full.sol;
            if(!j.at("gold").is_null()) require(gold==j.at("gold").get<Int>(),"archive disagreement");
            auto reference=reference_run(in,synthetic);
            auto rows=synthetic ? in.old_rows : chain_rows(in);
            Int initial=validate(in,in.x,rows);
            require(reference.sol==gold && (reference.branch=="certified")==(initial==gold),"wrong reference certificate");
            auto s=support(compact(in,rows));
            std::vector<int> retained=s.minus;
            retained.insert(retained.end(),s.plus.begin(),s.plus.end());
            std::sort(retained.begin(),retained.end());
            retained.erase(std::unique(retained.begin(),retained.end()),retained.end());
            Json out={{"id",in.id},{"gold",gold},{"reference_sol",initial},{"branch",reference.branch},
                      {"visits",in.allowed.size()},{"support",retained.size()},{"blocks",Json::array()}};
            if(mode!="verify") {
                const bool compare=mode=="reference";
                std::vector<std::string> methods=compare ? std::vector<std::string>{"Full","ULB","Two-stage","Ref-cut"}
                                                         : std::vector<std::string>{"B-sign","ULB"};
                std::vector<int> ord(methods.size());
                std::iota(ord.begin(),ord.end(),0);
                std::vector<std::vector<int>> permutations;
                do {permutations.push_back(ord);} while(std::next_permutation(ord.begin(),ord.end()));
                for(int b=-2;b<24;++b) {
                    Json calls=Json::array();
                    for(int a:permutations[(b+2+ordinal)%permutations.size()]) {
                        auto name=methods[a];
                        Result r;
                        if(name=="Ref-cut") r=reference_run(in,false);
                        else r=run(in,name=="Full"?Arm::Full:name=="ULB"?Arm::ULB:name=="B-sign"?Arm::BSign:Arm::TwoStage,false);
                        require(r.sol==gold,"timed objective mismatch");
                        calls.push_back({name,r.total_ns,r.stages,r.dimensions,r.branch});
                    }
                    out["blocks"].push_back({{"block",b},{"calls",calls}});
                }
                ++ordinal;
            }
            std::cout<<out.dump()<<std::endl;
        }
    } catch(const std::exception& e) {std::cerr<<e.what()<<std::endl;return 1;}
}

