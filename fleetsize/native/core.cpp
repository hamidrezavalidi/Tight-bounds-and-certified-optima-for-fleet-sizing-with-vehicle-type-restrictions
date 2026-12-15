// Two-type fleet search. A row is the set of feasible next trips.
// Only direct arcs are required. Dormant trip loops are implicit.
#include <algorithm>
#include <cstring>
#include <cmath>
#include <vector>
#include <numeric>
#include <chrono>
#include <random>
#include <cstdint>
#include <cstdio>
#ifdef _MSC_VER
#include <intrin.h>
#define API extern "C" __declspec(dllexport)
inline int first(uint64_t x){unsigned long k;_BitScanForward64(&k,x);return int(k);}
inline int last(uint64_t x){unsigned long k;_BitScanReverse64(&k,x);return int(k);}
#else
#define API extern "C" __attribute__((visibility("default")))
inline int first(uint64_t x){return __builtin_ctzll(x);}
inline int last(uint64_t x){return 63-__builtin_clzll(x);}
#endif
using namespace std;
using I=vector<int>;
using U=uint64_t;
using Bits=vector<U>;
using Clock=chrono::steady_clock;
inline double secs(Clock::time_point t){return chrono::duration<double>(Clock::now()-t).count();}
inline U bit(int i){return U(1)<<(i&63);}
inline bool has(const Bits &v,int i){return (v[i>>6]&bit(i))!=0;}
inline void put(Bits &v,int i){v[i>>6]|=bit(i);}
inline void drop(Bits &v,int i){v[i>>6]&=~bit(i);}
struct Matrix {
    int n,m;
    const U* a;
    I lo,hi;
    Matrix(int n,const U* a):n(n),m((n+63)/64),a(a),lo(n),hi(n,m){
        for(int i=0;i<n;i++){
            auto r=row(i);
            while(lo[i]<m&&!r[lo[i]])lo[i]++;
            while(hi[i]>lo[i]&&!r[hi[i]-1])hi[i]--;
        }
    }
    const U* row(int i)const{return a+size_t(i)*m;}
    int pick(int i,const Bits &s)const{
        auto r=row(i);
        for(int b=lo[i];b<hi[i];b++){
            U t=r[b]&s[b];if(t)return b*64+first(t);
        }
        return -1;
    }
    // Remove and visit all eligible neighbors. Early exit if fn returns true.
    template<class Fn> bool scan(int i,Bits &s,Fn fn)const{
        auto r=row(i);
        for(int b=lo[i];b<hi[i];b++){
            U t=r[b]&s[b];
            while(t){int j=b*64+first(t);t&=t-1;s[b]^=bit(j);
                if(fn(j))return true;}
        }
        return false;
    }
};
// Construct direct and reverse matrices using suffixes on terminal event lists.
API void links(int n,int T,const double *start,const double *ready,const int *orig,const int *dest,
              const double *dh,double tol,U *a,U *b){
    int m=(n+63)/64;
    for(int rev=0;rev<2;rev++){
        U* out=rev?b:a;
        fill(out,out+size_t(n)*m,U(0));
        vector<I> rows(T),cols(T);
        for(int i=0;i<n;i++){
            rows[rev?orig[i]:dest[i]].push_back(i);
            cols[rev?dest[i]:orig[i]].push_back(i);
        }
        auto x=[&](int i){return rev?-start[i]:ready[i];};
        auto y=[&](int i){return rev?-ready[i]:start[i];};
        for(auto& r:rows)sort(r.begin(),r.end(),[&](int i,int j){return x(i)<x(j);});
        for(auto& c:cols)sort(c.begin(),c.end(),[&](int i,int j){return y(i)<y(j);});
        // For each pair of terminals, compatible columns form a suffix.
        for(int t=0;t<T;t++)if(!rows[t].empty()){
            for(int v=0;v<T;v++)if(!cols[v].empty()){
                double h=rev?dh[size_t(v)*T+t]:dh[size_t(t)*T+v];
                auto &c=cols[v];int j=0,end=int(c.size());
                for(int i:rows[t]){
                    while(j<end && (rev?ready[c[j]]+h-tol>start[i]:ready[i]+h-tol>start[c[j]]))j++;
                    if(j==end)break;
                    U* r=out+size_t(i)*m;
                    for(int l=j;l<end;l++){int k=c[l];r[k>>6]|=bit(k);}
                }
            }
        }
    }
}
API void close_order(int n,U *a,U *b){
    int m=(n+63)/64;
    for(int i=n-1;i>=0;i--){
        U* r=a+size_t(i)*m;
        Bits todo(r,r+m);
        for(int j=i>>6;j<m;j++)while(todo[j]){
            int k=64*j+first(todo[j]);todo[j]&=todo[j]-1;
            const U* s=a+size_t(k)*m;
            for(int h=j;h<m;h++){r[h]|=s[h];todo[h]&=~s[h];}
        }
    }
    for(int i=0;i<n;i++){
        U* r=b+size_t(i)*m;
        Bits todo(r,r+m);
        for(int j=i>>6;j>=0;j--)while(todo[j]){
            int k=64*j+last(todo[j]);todo[j]^=bit(k);
            const U* s=b+size_t(k)*m;
            for(int h=0;h<=j;h++){r[h]|=s[h];todo[h]&=~s[h];}
        }
    }
}
struct Match {
    int n,m,fleet=0;
    I next,prev;
    Bits on,reach,neighbor;
    Match(int n):n(n),m((n+63)/64),next(n,-1),prev(n,-1),on(m),reach(m),neighbor(m){}
    void set(int i,bool active){
        if(active){put(on,i);return;}
        drop(on,i);
        if(next[i]>=0)prev[next[i]]=-1;
        if(prev[i]>=0)next[prev[i]]=-1;
        prev[i]=next[i]=-1;
    }
    int optimize(const Matrix& a){
        Bits unused(m);I q; q.reserve(n);
        for(int i=0;i<n;i++)if(has(on,i)&&prev[i]<0)put(unused,i);
        // Give late departures the least available later start before the BFS.
        for(int i=n-1;i>=0;i--)if(next[i]<0&&has(on,i)){
            int j=a.pick(i,unused);
            if(j<0)q.push_back(i);
            else {prev[j]=i;next[i]=j;drop(unused,j);}
        }
        fleet=int(q.size());
        while(true){
            Bits unseen=on;
            vector<Bits> layer;
            I dist(n,-1);
            int roots=int(q.size()),h=0,d=0;
            for(int i:q)dist[i]=0;
            bool end=false;
            while(h<int(q.size())&&!end){
                int e=int(q.size());layer.emplace_back(m,0);
                while(h<e){
                    int i=q[h++];
                    a.scan(i,unseen,[&](int j){
                        int k=prev[j];
                        if(k<0){end=true;put(layer.back(),j);}
                        else{q.push_back(k);dist[k]=d+1;put(layer.back(),j);}
                        return false;
                    });
                }
                d++;
            }
            if(!end){
                fill(reach.begin(),reach.end(),0);
                for(int i:q)put(reach,i);
                for(int j=0;j<m;j++)neighbor[j]=on[j]&~unseen[j];
                return fleet;
            }
            auto dfs=[&](auto&& self,int i)->bool{
                int z=dist[i];if(z>=d)return false;
                return a.scan(i,layer[z],[&](int j){
                    int k=prev[j];
                    if(k<0||self(self,k)){
                        prev[j]=i;next[i]=j;return true;
                    }
                    return false;
                });
            };
            int r=0;
            for(int t=0;t<roots;t++){
                int i=q[t];
                if(dfs(dfs,i))fleet--;
                else q[r++]=i;
            }
            q.resize(r);
        }
    }
};
API int certify(int n,const U* matrix,const int* x,int* nxt,int* hall,int* cost){
    Matrix a(n,matrix);
    for(int c=0;c<2;c++){
        Match g(n);
        for(int i=0;i<n;i++)if(x[i]==c)g.set(i,true);
        cost[c]=g.optimize(a);
        for(int i=0;i<n;i++)if(x[i]==c){nxt[i]=g.next[i];hall[i]=has(g.reach,i);}
    }
    return cost[0]+cost[1];
}

// All states for a shortest alternating augmentation. A forward self-link
// drops an active trip. A reversed self-link puts a dormant trip in service.
struct Improve{
    int n,m;
    Matrix a,b;
    const int *allow;
    mt19937 rng;
    Improve(int n,const U* A,const U* B,const int* l,int seed):
        n(n),m((n+63)/64),a(n,A),b(n,B),allow(l),rng(seed){}
    // Vertices reachable by alternating steps, with first/last arcs optionally
    // touching a dormant trip. For reverse search use the transpose.
    Bits area(const Match& x,bool rev,const Bits& test){
        I q;
        auto &f=rev?x.prev:x.next;
        auto &p=rev?x.next:x.prev;
        auto &g=rev?b:a;
        Bits free=x.on;
        for(int t=0;t<m;t++)free[t]|=test[t];
        for(int i=0;i<n;i++)if(has(x.on,i)&&f[i]<0)q.push_back(i);
        for(size_t j=0;j<q.size();j++)g.scan(q[j],free,[&](int k){
            if(p[k]>=0)q.push_back(p[k]);return false;
        });
        Bits ret(m);for(int t=0;t<m;t++)ret[t]=test[t]&~free[t];
        return ret;
    }
    bool aug(Match& g,const Bits &canOut,const Bits &canIn,I& changed,bool shuffleq){
        // Shortest number of flips, ties may use randomized traversal.
        I predR(n,-1),q,options;
        Bits free=g.on;
        for(int i=0;i<n;i++){
            if(has(g.on,i)&&g.next[i]<0)q.push_back(i);
            if(has(canIn,i))put(free,i);
        }
        if(shuffleq)shuffle(q.begin(),q.end(),rng);
        int goal=-1,h=0;
        auto visit=[&](int i,int j){
            predR[j]=i;
            if(!has(g.on,j)){options.push_back(~j);return false;}
            if(g.prev[j]<0){goal=j;return true;}
            q.push_back(g.prev[j]);return false;
        };
        for(int step=0;goal<0;step++){
            while(h<int(q.size())&&goal<0){
                int i=q[h++];
                if(has(canOut,i))options.push_back(i);
                a.scan(i,free,[&](int j){return visit(i,j);});
            }
            if(goal>=0)break;
            if(options.empty())return false;
            if(shuffleq)shuffle(options.begin(),options.end(),rng);
            int tail=int(q.size());
            for(int i:options){
                if(i<0)q.push_back(~i);
                else if(has(free,i)){
                    drop(free,i);
                    if(visit(i,i))break;
                }
            }
            if(shuffleq)shuffle(q.begin()+tail,q.end(),rng);
            options.clear();
        }
        // Trace the entire path before mutating any matching entries.
        I l,r;
        for(int j=goal;j>=0;){
            int i=predR[j];
            l.push_back(i);r.push_back(j);
            if(i==j)changed.push_back(i);
            if(!has(g.on,i)){changed.push_back(i);j=i;}
            else j=g.next[i];
        }
        for(int i:changed)g.on[i>>6]^=bit(i);
        for(int t=0;t<int(l.size());t++){
            int i=l[t],j=r[t];g.next[i]=i==j?-1:j;g.prev[j]=i==j?-1:i;
        }
        --g.fleet;
        return true;
    }
    int run(int *assignment,int limit,double sec,int goal,int trace){
        auto start=Clock::now();
        Match g[2]={Match(n),Match(n)};
        for(int i=0;i<n;i++)g[assignment[i]].set(i,true);
        int best=g[0].optimize(a)+g[1].optimize(a);
        int cur=best;
        Bits flex(m);
        for(int i=0;i<n;i++)if(allow[i]==3)put(flex,i);
        int turn=g[0].fleet<g[1].fleet;
        I tabu(n,0);
        int stale=0;
        for(int it=1;it<=limit && best>goal && secs(start)<sec;it++){
            int c=turn;
            Match& x=g[c]; Match& y=g[1-c];
            Bits out(m),in(m);
            for(int i=0;i<n;i++)if(allow[i]==3&&tabu[i]<it){
                if(has(x.on,i))put(out,i);else put(in,i);
            }
            Bits f=area(y,false,out),r=area(y,true,out);
            bool strict=stale<8 || (rng()%5)!=0;
            if(strict)for(int j=0;j<m;j++)out[j]&=f[j]|r[j];
            Match orig=x;
            I changed,all;
            int batch=1;
            if(stale<6 && best-goal>=8)batch=min(8,max(1,(best-goal)/4));
            for(int k=0;k<batch;k++){
                changed.clear();
                if(!aug(x,out,in,changed,true))break;
                for(int i:changed){drop(out,i);drop(in,i);all.push_back(i);}
            }
            if(all.empty()){
                x=orig;turn=1-c;stale++;continue;
            }
            Match other=y;
            for(int i:all)y.set(i,!has(x.on,i));
            int v=x.fleet+y.optimize(a);
            if(v<best){
                best=v;stale=0;
                for(int i=0;i<n;i++)assignment[i]=has(g[1].on,i);
            }else stale++;
            if(trace>1||(trace&&v==best)){
                fprintf(stderr,"step %d %d [%d %d] %d flips %d best %d %.4fs\n",
                        it,c,g[0].fleet,g[1].fleet,v,int(all.size()),best,secs(start));fflush(stderr);
            }
            for(int i:all)tabu[i]=it+2+int(rng()%5);
            if(v>cur){
                x=orig;y=other;turn=1-c;
            }else{
                turn=v==cur?1-c:((rng()%4)?c:1-c);cur=v;
            }
        }
        return best;
    }
};
API int improve(int n,const U* a,const U* b,const int* L,int* x,int seed,int limit,double sec,int goal,int trace){
    Improve worker(n,a,b,L,seed);
    return worker.run(x,limit,sec,goal,trace);
}

struct Evaluate {
    int n,m;
    Matrix a,b;
    Match g[2];
    Evaluate(int n,const U* A,const U* B):n(n),m((n+63)/64),a(n,A),b(n,B),g{Match(n),Match(n)}{}
    void cut(int c,bool rev,int* dest){
        Match& x=g[c];
        auto &f=rev?x.prev:x.next;
        auto &p=rev?x.next:x.prev;
        auto &mat=rev?b:a;
        Bits s=x.reach,t=x.neighbor;
        if(rev){
            fill(s.begin(),s.end(),0);
            I q;Bits unseen=x.on;
            for(int i=0;i<n;i++)if(has(x.on,i)&&f[i]<0)q.push_back(i);
            for(size_t i=0;i<q.size();i++){
                int l=q[i];put(s,l);
                mat.scan(l,unseen,[&](int j){
                    q.push_back(p[j]);return false;
                });
            }
            for(int j=0;j<m;j++)t[j]=x.on[j]&~unseen[j];
        }
        // Lift the Hall set on the active subgraph, then take all neighbors.
        Bits blocked(m);for(int j=0;j<m;j++)blocked[j]=x.on[j]&~t[j];
        I extra;
        for(int i=0;i<n;i++)if(!has(x.on,i)&&mat.pick(i,blocked)<0){put(s,i);extra.push_back(i);}
        Bits border(m,~U(0));for(int j=0;j<m;j++)border[j]&=~x.on[j];
        for(int i=0;i<n;i++)if(has(s,i)){
            auto r=mat.row(i);for(int j=mat.lo[i];j<mat.hi[i];j++)t[j]|=r[j]&border[j];
        }
        for(int i=0;i<n;i++)dest[i]=int(has(s,i))-int(has(t,i));
    }
    void solve(const int *x,int* prices,int* costs){
        for(int c=0;c<2;c++){
            for(int i=0;i<n;i++)if(has(g[c].on,i)!=(x[i]==c))g[c].set(i,x[i]==c);
            costs[c]=g[c].optimize(a);
            cut(c,false,prices+2*c*n);
            cut(c,true,prices+(2*c+1)*n);
        }
    }
};
API Evaluate* evalnew(int n,const U* a,const U* b){return new Evaluate(n,a,b);}
API void evaldelete(Evaluate* g){delete g;}
API void evalsolve(Evaluate* g,const int *x,int* prices,int* costs){g->solve(x,prices,costs);}


