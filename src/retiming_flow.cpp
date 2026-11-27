// Integer displacement model for the Boost min-cost-flow baseline.
#include <boost/graph/adjacency_list.hpp>
#include <boost/graph/successive_shortest_path_nonnegative_weights.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <vector>

using namespace boost;
using I = std::int64_t;
using Traits = adjacency_list_traits<vecS, vecS, directedS>;
using Edge = Traits::edge_descriptor;
using Props = property<edge_capacity_t, I, property<edge_residual_capacity_t, I,
              property<edge_reverse_t, Edge, property<edge_weight_t, double>>>>;
using Graph = adjacency_list<vecS, vecS, directedS, no_property, Props>;
using Clock = std::chrono::steady_clock;
struct Row { int u, v; I slack; Edge edge; };

static I elapsed(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count();
}

// Anchored potentials recover a schedule even when the optimum is nonunique.
// The Python caller supplies the compact graph, including fixed-endpoint bounds.
extern "C" __declspec(dllexport) int solve_retiming_flow(
    int n, int m, const I* bounds_lo, const I* bounds_hi, const I* c,
    const I* edge_data, I* z, I* times, char* error, int error_size) {
    try {
        auto begin = Clock::now();
        const int anchor=n, src=n+1, sink=n+2;
        Graph g(n+3);
        auto capacity=get(edge_capacity,g);
        auto residual=get(edge_residual_capacity,g);
        auto reverse=get(edge_reverse,g);
        auto weight=get(edge_weight,g);
        auto arc = [&](int u, int v, I cap, I cost) {
            auto e=add_edge(u,v,g).first, back=add_edge(v,u,g).first;
            capacity[e]=cap; capacity[back]=0;
            reverse[e]=back; reverse[back]=e;
            weight[e]=static_cast<double>(cost); weight[back]=-static_cast<double>(cost);
            return e;
        };
        std::vector<I> demand(c,c+n);
        I sum=0, supply=0;
        for (I v : demand) sum+=v;
        demand.push_back(-sum);
        for (I v : demand) if (v>0) supply+=v;
        std::vector<Row> rows;
        rows.reserve(m+2*n);
        auto row = [&](int u,int v,I slack) {
            if (slack<0) throw std::runtime_error("reference infeasible");
            rows.push_back({u,v,slack,arc(u,v,supply+1,slack)});
        };
        for (int j=0;j<m;++j) row(edge_data[3*j],edge_data[3*j+1],edge_data[3*j+2]);
        for (int i=0;i<n;++i) {
            row(anchor,i,-bounds_lo[i]); row(i,anchor,bounds_hi[i]);
        }
        std::vector<Edge> sinks;
        for (int i=0;i<=n;++i) {
            if (demand[i]<0) arc(src,i,-demand[i],0);
            if (demand[i]>0) sinks.push_back(arc(i,sink,demand[i],0));
        }
        auto built=Clock::now();
        successive_shortest_path_nonnegative_weights(g,src,sink);
        auto solved=Clock::now();
        for (auto e:sinks) if (residual[e]!=0) throw std::runtime_error("unsatisfied flow");
        // Bellman--Ford from a virtual zero-cost source on the original residual arcs.
        // The finite forward capacities exceed all supply, so every forward arc remains.
        std::vector<I> d(n+1,0), balance(n+1,0);
        I dual_cost=0;
        for (const auto &r:rows) {
            I f=capacity[r.edge]-residual[r.edge];
            if (f<0 || residual[r.edge]<=0) throw std::runtime_error("invalid residual capacity");
            balance[r.u]-=f; balance[r.v]+=f; dual_cost+=f*r.slack;
        }
        if (balance!=demand) throw std::runtime_error("node balance");
        for (int pass=0;pass<=n;++pass) {
            bool changed=false;
            for (const auto &r:rows) {
                if (d[r.v]>d[r.u]+r.slack) {d[r.v]=d[r.u]+r.slack; changed=true;}
                if (residual[reverse[r.edge]] && d[r.u]>d[r.v]-r.slack) {
                    d[r.u]=d[r.v]-r.slack; changed=true;
                }
            }
            if (!changed) break;
            if (pass==n) throw std::runtime_error("negative residual cycle");
        }
        I primal=0;
        for (int i=0;i<n;++i) {
            z[i]=d[anchor]-d[i];
            if (z[i]<bounds_lo[i] || z[i]>bounds_hi[i]) throw std::runtime_error("bounds");
            primal+=z[i]*c[i];
        }
        for (int j=0;j<m;++j)
            if (z[edge_data[3*j]]-z[edge_data[3*j+1]]>edge_data[3*j+2])
                throw std::runtime_error("violated row");
        if (primal!=-dual_cost) throw std::runtime_error("primal dual gap");
        auto end=Clock::now();
        times[0]=elapsed(begin,built); times[1]=elapsed(built,solved); times[2]=elapsed(solved,end);
        return 0;
    } catch (const std::exception& ex) {
        std::snprintf(error,error_size,"%s",ex.what()); return 1;
    }
}
