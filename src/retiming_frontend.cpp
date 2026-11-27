// Shared compiled B-sign/ULB front end for the two Maze sensitivity measurements.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <exception>
#include <functional>
#include <queue>
#include <unordered_map>
#include <utility>
#include <vector>

using I=std::int64_t;
using Arc=std::pair<int,I>;
using Graph=std::vector<std::vector<Arc>>;
using Clock=std::chrono::steady_clock;
struct Row {int u,v; I slack;};

static void distances(std::vector<I>& d,const Graph& adj) {
    using Entry=std::pair<I,int>;
    std::priority_queue<Entry,std::vector<Entry>,std::greater<Entry>> heap;
    for (int i=0;i<int(d.size());++i) heap.emplace(d[i],i);
    while (!heap.empty()) {
        auto [val,u]=heap.top(); heap.pop();
        if (d[u]!=val) continue;
        for (auto [v,slack]:adj[u]) {
            I candidate=val+slack;
            if (candidate<d[v]) { d[v]=candidate; heap.emplace(candidate,v); }
        }
    }
}

extern "C" __declspec(dllexport) int reduce_retiming(
    int n,int na,int m,int ulb,const I* x,const I* lo,const I* hi,const I* cost,
    const I* allowed,const I* arcs,I* variables,I* output_rows,I* counts,I* times) {
    try {
        auto begin=Clock::now();
        std::vector<int> index(n,-1);
        std::vector<I> hm(na),hp(na);
        for (int i=0;i<na;++i) {
            int u=allowed[i];
            if (u<0 || u>=n || (i && allowed[i-1]>=u)) return 1;
            index[u]=i; hm[i]=x[u]-lo[u]; hp[i]=hi[u]-x[u];
            if (hm[i]<0 || hp[i]<0) return 1;
        }
        std::vector<Row> rows;
        std::unordered_map<std::uint64_t,std::size_t> pos;
        for (int j=0;j<m;++j) {
            I u=arcs[3*j],v=arcs[3*j+1];
            if (u<0 || v<0 || u>=n || v>=n) return 1;
            I s=x[v]-x[u]-arcs[3*j+2];
            if (s<0) return 1;
            int a=index[u], b=index[v];
            if (a<0 && b>=0) hm[b]=std::min(hm[b],s);
            if (a>=0 && b<0) hp[a]=std::min(hp[a],s);
            if (a<0 || b<0) continue;
            std::uint64_t key=(std::uint64_t(a)<<32)|std::uint32_t(b);
            auto put=pos.emplace(key,rows.size());
            if (put.second) rows.push_back({a,b,s});
            else {
                I& existing=rows[put.first->second].slack;
                existing=std::min(existing,s);
            }
        }
        auto compact=Clock::now();
        Graph forward(na),reverse(na);
        for (const Row& r:rows) {
            forward[r.u].emplace_back(r.v,r.slack);
            reverse[r.v].emplace_back(r.u,r.slack);
        }
        distances(hm,forward); distances(hp,reverse);
        std::vector<I> minus(na),plus(na);
        bool advance=false,delay=false;
        for (int i=0;i<na;++i) {
            if (cost[allowed[i]]>0) minus[i]=-hm[i];
            if (cost[allowed[i]]<0) plus[i]=-hp[i];
            advance|=minus[i]<0; delay|=plus[i]<0;
        }
        auto caps=Clock::now();
        int kept=0,nr=0;
        if (advance || delay) {
            if (ulb && advance) distances(minus,reverse);
            if (ulb && delay) distances(plus,forward);
            std::vector<int> remap(na,-1);
            for (int i=0;i<na;++i) {
                bool keep=ulb?(minus[i]<0 || plus[i]<0):(hm[i] || hp[i]);
                if (!keep) continue;
                remap[i]=kept;
                I* dst=variables+4*kept++;
                dst[0]=allowed[i]; dst[1]=-hm[i]; dst[2]=hp[i]; dst[3]=cost[allowed[i]];
            }
            for (const Row& r:rows) {
                int a=remap[r.u],b=remap[r.v];
                if (a<0 && b>=0) variables[4*b+1]=std::max(variables[4*b+1],-r.slack);
                if (a>=0 && b<0) variables[4*a+2]=std::min(variables[4*a+2],r.slack);
                if (a>=0 && b>=0) {
                    I* dst=output_rows+3*nr++;
                    dst[0]=a; dst[1]=b; dst[2]=r.slack;
                }
            }
        }
        counts[0]=kept; counts[1]=nr;
        auto ns=[](auto d){return std::chrono::duration_cast<std::chrono::nanoseconds>(d).count();};
        times[0]=ns(compact-begin); times[1]=ns(caps-compact); times[2]=ns(Clock::now()-caps);
        return 0;
    } catch (const std::exception&) { return 2; }
}
