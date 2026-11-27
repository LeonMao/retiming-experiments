#include <algorithm>
#include <deque>
#include <vector>

// Each patch replaces whole directed constraints at the given row indices.
// patch records are [row, from, to, lag]. Raw edges use agent/visit indices.
extern "C" int guarded_probe(int n,int nr,int na,const int* offsets,const int* raw,
    const int* lo,const int* hi,const int* coef,const int* base,int count,
    const int* starts,const int* patches,int* output,const int* beneficiary,int* personal) {
    std::vector<int> src(nr),dst(nr),lag(nr),head(n),link(nr),time(n);
    for(int r=0;r<nr;++r){
        const int* e=raw+5*r;
        if(e[0]<0||e[0]>=na||e[2]<0||e[2]>=na) return -1;
        src[r]=offsets[e[0]]+e[1];dst[r]=offsets[e[2]]+e[3];lag[r]=e[4];
        if(src[r]<offsets[e[0]]||src[r]>=offsets[e[0]+1]||
           dst[r]<offsets[e[2]]||dst[r]>=offsets[e[2]+1]||lag[r]<0)return -1;
    }
    const auto orig_src=src,orig_dst=dst,orig_lag=lag;
    std::vector<char> queued(n);
    for(int g=0;g<count;++g){
        for(int p=starts[g];p<starts[g+1];++p){
            const int* e=patches+4*p;
            if(e[0]<0||e[0]>=nr||e[1]<0||e[1]>=n||e[2]<0||e[2]>=n||e[3]<0)return -1;
            src[e[0]]=e[1];dst[e[0]]=e[2];lag[e[0]]=e[3];
        }
        std::fill(head.begin(),head.end(),-1);
        for(int r=nr-1;r>=0;--r){link[r]=head[src[r]];head[src[r]]=r;}
        std::copy(lo,lo+n,time.begin());
        std::deque<int> q;
        std::fill(queued.begin(),queued.end(),1);
        for(int a=0;a<n;++a)q.push_back(a);
        bool feasible=true;
        while(!q.empty()&&feasible){
            int a=q.front();q.pop_front();queued[a]=0;
            for(int r=head[a];r!=-1;r=link[r]){
                int b=dst[r],t=time[a]+lag[r];
                if(t<=time[b])continue;
                if(t>hi[b]){feasible=false;break;}
                time[b]=t;
                if(!queued[b]){q.push_back(b);queued[b]=1;}
            }
        }
        int gain=0;
        if(feasible)for(int a=0;a<n;++a)gain+=coef[a]*(base[a]-time[a]);
        const int agent=beneficiary[g];
        if(agent<0 || agent>=na)return -1;
        personal[g]=0;
        if(feasible){
            for(int k=offsets[agent];k<offsets[agent+1];++k)
                personal[g]+=coef[k]*(base[k]-time[k]);
        }
        output[2*g]=feasible;output[2*g+1]=gain;
        for(int p=starts[g];p<starts[g+1];++p){
            int r=patches[4*p];src[r]=orig_src[r];dst[r]=orig_dst[r];lag[r]=orig_lag[r];
        }
    }
    return 0;
}
