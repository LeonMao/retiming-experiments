#include <boost/graph/adjacency_list.hpp>
#include <boost/graph/successive_shortest_path_nonnegative_weights.hpp>
#include <boost/graph/bellman_ford_shortest_paths.hpp>
#include <nlohmann/json.hpp>
#include <chrono>
#include <cmath>
#include <map>
#include <tuple>
#include <iostream>
using json=nlohmann::json;
using namespace boost;
using Traits=adjacency_list_traits<vecS,vecS,directedS>;
using Props=property<edge_capacity_t,long long,property<edge_residual_capacity_t,long long,
  property<edge_reverse_t,Traits::edge_descriptor,property<edge_weight_t,double>>>>;
using Graph=adjacency_list<vecS,vecS,directedS,no_property,Props>;
struct Constraint {int u,v,l;};
struct Visit {std::pair<int,int> p;int old,id;};

int main() {
  auto begin=std::chrono::steady_clock::now();
  try {
    json input;std::cin>>input;int n=input.at("frames")[0].size(),d=input.at("delay"),a=input.at("delayed_agent");
    if(d<0 || a<0 || a>=n) throw std::runtime_error("invalid delay input");
    std::vector<std::vector<Visit>> routes(n);
    std::map<std::pair<int,int>,std::vector<std::tuple<int,int,int>>> resources;
    std::vector<long long> seed(1,0),c(1,0);int count=1;
    for(int i=0;i<n;++i) {
      for(int t=0;t<int(input["frames"].size());++t) {
        auto p=input["frames"][t][i];std::pair<int,int> xy={int(p[0]),int(p[1])};
        if(routes[i].empty() || routes[i].back().p!=xy) {
          int k=routes[i].size();routes[i].push_back({xy,t,count++});
          seed.push_back(k==0?0:t+d);c.push_back(0);
          resources[xy].emplace_back(t,i,k);
        }
      }
    }
    std::vector<Constraint> cons;long long constant=0;
    auto constraint=[&](int u,int v,int l){cons.push_back({u,v,l});};
    for(int i=0;i<n;++i) {
      int start=routes[i][0].id;constraint(0,start,0);constraint(start,0,0);
      for(int k=0;k+1<int(routes[i].size());++k) {
        int u=routes[i][k].id,v=routes[i][k+1].id;constraint(u,v,1);
        if(routes[i][k].p!=routes[i].back().p) {--c[u];++c[v];}
        else ++constant;
      }
    }
    for(auto& [p,rr]:resources) {
      std::sort(rr.begin(),rr.end());
      for(int q=1;q<int(rr.size());++q) {
        auto [t,i,k]=rr[q-1];auto [t2,j,l]=rr[q];
        if(k+1>=int(routes[i].size()) || routes[i][k+1].old>t2)
          throw std::runtime_error("invalid original occupancy order");
        constraint(routes[i][k+1].id,routes[j][l].id,0);
      }
    }
    if(routes[a].size()>1)constraint(0,routes[a][1].id,d+1);
    for(auto e:cons)if(seed[e.v]-seed[e.u]<e.l)throw std::runtime_error("fallback seed infeasible");
    long long F=0;for(auto x:c)if(x>0)F+=x;
    int S=count,T=count+1;Graph g(count+2);
    auto cap=get(edge_capacity,g);auto res=get(edge_residual_capacity,g);
    auto rev=get(edge_reverse,g);auto weight=get(edge_weight,g);
    std::vector<long long> potential(count+2);
    for(int v=0;v<count;++v)potential[v]=-seed[v];
    potential[S]=0;potential[T]=-(*std::max_element(seed.begin(),seed.end()));
    auto arc=[&](int u,int v,long long capacity,long long cost) {
      auto e=add_edge(u,v,g).first,back=add_edge(v,u,g).first;
      cap[e]=capacity;cap[back]=0;rev[e]=back;rev[back]=e;
      long long w=cost+potential[u]-potential[v];
      if(w<0)throw std::runtime_error("negative reweighted forward cost");
      weight[e]=double(w);weight[back]=-double(w);return e;
    };
    std::vector<Traits::edge_descriptor> original,supply;
    for(auto e:cons)original.push_back(arc(e.u,e.v,F+1,-e.l));
    for(int v=0;v<count;++v) {
      if(c[v]<0)supply.push_back(arc(S,v,-c[v],0));
      if(c[v]>0)arc(v,T,c[v],0);
    }
    auto solve_begin=std::chrono::steady_clock::now();
    successive_shortest_path_nonnegative_weights(g,S,T);
    double solve_s=std::chrono::duration<double>(std::chrono::steady_clock::now()-solve_begin).count();
    long long sent=0;for(auto e:supply)sent+=cap[e]-res[e];
    if(sent!=F)throw std::runtime_error("dual flow not fully supplied");
    // Recover event times from residual shortest-path potentials using BGL.
    std::vector<double> distance(count+2,0);
    auto rg=make_filtered_graph(g,is_residual_edge<decltype(res)>(res));
    bool ok=bellman_ford_shortest_paths(rg,count+2,
      weight_map(weight).distance_map(make_iterator_property_map(distance.begin(),get(vertex_index,g))));
    if(!ok)throw std::runtime_error("negative residual cycle after optimization");
    std::vector<long long> times(count);
    for(int v=0;v<count;++v) {
      double x=-distance[v]-potential[v]+distance[0]+potential[0];
      if(!std::isfinite(x) || std::abs(x)>1e12 || std::abs(x-std::round(x))>1e-8)
        throw std::runtime_error("noninteger event potential");
      times[v]=std::llround(x);
    }
    std::vector<long long> flows;long long dual=constant,primal=constant;
    for(int v=0;v<count;++v)primal+=c[v]*times[v];
    for(int k=0;k<int(cons.size());++k) {
      auto e=cons[k];long long f=cap[original[k]]-res[original[k]];flows.push_back(f);
      if(times[e.v]-times[e.u]<e.l || f<0 || (f>0 && times[e.v]-times[e.u]!=e.l))
        throw std::runtime_error("primal/dual complementary slackness failed");
      dual+=e.l*f;
    }
    if(primal!=dual)throw std::runtime_error("primal dual gap");
    int horizon=0;json arrivals=json::array();
    for(auto& r:routes) {
      json ar=json::array();for(auto v:r)ar.push_back(times[v.id]);arrivals.push_back(ar);
      horizon=std::max(horizon,int(times[r.back().id]));
    }
    if(horizon<0 || horizon>100000)throw std::runtime_error("unreasonable output horizon");
    json frames=json::array();std::vector<int> progress(n,0);
    for(int t=0;t<=horizon;++t) {
      json frame=json::array();
      for(int i=0;i<n;++i) {
        while(progress[i]+1<int(routes[i].size()) && times[routes[i][progress[i]+1].id]<=t)++progress[i];
        auto p=routes[i][progress[i]].p;frame.push_back({p.first,p.second});
      }
      frames.push_back(frame);
    }
    json constraints=json::array();for(auto e:cons)constraints.push_back({e.u,e.v,e.l});
    json result={{"frames",frames},{"arrivals",arrivals},{"times",times},{"coefficients",c},
      {"constraints",constraints},{"flows",flows},{"constant",constant},{"objective_SOL",primal},
      {"dual_SOL",dual},{"flow_units",F},{"solver_s",solve_s},
      {"adapter_wall_s",std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count()}};
    std::cout<<result.dump()<<std::endl;
  } catch(const std::exception& e) {std::cerr<<e.what()<<std::endl;return 2;}
}
