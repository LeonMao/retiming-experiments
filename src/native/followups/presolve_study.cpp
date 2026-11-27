// Use the registered input decoder, without changing the registered executable.
#define main registered_main
#include "../cpp/benchmark.cpp"
#undef main
#include "interfaces/highs_c_api.h"

const char* study_presolve = "on";
static bool sizing = true;
static Json dimensions;

void study_dimensions(void* h) {
    if (!sizing) return;
    require(Highs_presolve(h) == kHighsStatusOk, "presolve diagnostic failed");
    dimensions = {{"submitted", {Highs_getNumRow(h), Highs_getNumCol(h), Highs_getNumNz(h)}},
                  {"presolved", {Highs_getPresolvedNumRow(h), Highs_getPresolvedNumCol(h),
                                  Highs_getPresolvedNumNz(h)}}};
}

int main() {
    std::array<int,3> order{0,1,2};
    std::vector<std::array<int,3>> orders;
    do { orders.push_back(order); } while (std::next_permutation(order.begin(),order.end()));
    try {
        require(highs_version()=="1.12.0","unexpected HiGHS version");
        std::string line;
        int ordinal=0;
        while(std::getline(std::cin,line)) {
            const auto data=Json::parse(line);
            const auto in=read_input(data);
            const Int gold=data.at("gold");
            Json result={{"id",in.id},{"blocks",Json::array()}};
            sizing=true;
            study_presolve="on";
            for(int j=0;j<3;++j) {
                dimensions=nullptr;
                const auto r=run(in,arms[j],false);
                require(r.sol==gold,"sizing optimum mismatch");
                require(r.dimensions==data.at("submitted").at(names[j]).get<decltype(r.dimensions)>(),
                        "submitted dimensions differ from archive");
                result["sizes"][names[j]]=dimensions;
            }
            if(data.at("timed")==true) {
                sizing=false;
                for(int b=-2;b<24;++b) {
                    Json block={{"block",b},{"calls",Json::array()}};
                    for(int pass=0;pass<2;++pass) {
                        study_presolve=(b+2+ordinal+pass)%2 ? "off":"on";
                        for(int j:orders[(b+2+ordinal)%6]) {
                            const auto r=run(in,arms[j],false);
                            require(r.sol==gold,"timed optimum mismatch");
                            block["calls"].push_back({names[j],study_presolve,r.total_ns});
                        }
                    }
                    result["blocks"].push_back(std::move(block));
                }
                ++ordinal;
            }
            std::cout<<result.dump()<<std::endl;
        }
    } catch(const std::exception& e) {std::cerr<<e.what()<<std::endl;return 1;}
}
