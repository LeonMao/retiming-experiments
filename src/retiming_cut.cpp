// Integral tight-arc certificate on the compact displacement domain.
#include <boost/graph/adjacency_list.hpp>
#include <boost/graph/push_relabel_max_flow.hpp>
#include <algorithm>
#include <cstdint>
#include <vector>

using I = std::int64_t;
using Traits = boost::adjacency_list_traits<boost::vecS, boost::vecS, boost::directedS>;
using Props = boost::property<boost::edge_capacity_t, I,
              boost::property<boost::edge_residual_capacity_t, I,
              boost::property<boost::edge_reverse_t, Traits::edge_descriptor>>>;
using Graph = boost::adjacency_list<boost::vecS, boost::vecS, boost::directedS, boost::no_property, Props>;

extern "C" __declspec(dllexport) int tight_cut(int n, int m, const I* c, const I* upper,
    const I* z, const I* rows, I* answer) {
    try {
        Graph g(n+2);
        int source=n, sink=n+1;
        auto cap=get(boost::edge_capacity,g);
        auto rev=get(boost::edge_reverse,g);
        auto residual=get(boost::edge_residual_capacity,g);
        auto arc=[&](int u,int v,I capacity) {
            auto a=add_edge(u,v,g).first, b=add_edge(v,u,g).first;
            cap[a]=capacity; cap[b]=0; rev[a]=b; rev[b]=a;
        };
        I target=0;
        for(int i=0;i<n;++i) target+=std::max<I>(0,-c[i]);
        for(int i=0;i<n;++i) {
            if(c[i]<0) arc(source,i,-c[i]);
            I exit_capacity=std::max<I>(0,c[i])+(z[i]==upper[i]?target+1:0);
            if(exit_capacity) arc(i,sink,exit_capacity);
        }
        for(int j=0;j<m;++j) {
            int u=rows[3*j], v=rows[3*j+1];
            if(u!=v && z[u]-z[v]==rows[3*j+2]) arc(u,v,target+1);
        }
        I value=boost::push_relabel_max_flow(g,source,sink);
        std::vector<bool> seen(n+2);
        std::vector<int> queue{source};
        seen[source]=true;
        for(std::size_t j=0;j<queue.size();++j) {
            for(auto e:boost::make_iterator_range(out_edges(queue[j],g))) {
                int v=boost::target(e,g);
                if(residual[e]>0 && !seen[v]) { seen[v]=true; queue.push_back(v); }
            }
        }
        I cut=0;
        std::vector<I> balance(n+2);
        for(auto e:boost::make_iterator_range(edges(g))) {
            if(cap[e]==0) continue;
            auto u=boost::source(e,g), v=boost::target(e,g);
            I flow=cap[e]-residual[e];
            if(flow<0 || flow>cap[e]) return 1;
            balance[u]-=flow; balance[v]+=flow;
            if(seen[u] && !seen[v]) cut+=cap[e];
        }
        balance[source]+=value; balance[sink]-=value;
        if(seen[sink] || cut!=value || std::any_of(balance.begin(),balance.end(),[](I v){return v!=0;})) return 2;
        answer[0]=value; answer[1]=target;
        return 0;
    } catch (...) { return 3; }
}
