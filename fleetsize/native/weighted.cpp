// Maximum flow for near-integral bipartite demands, using packed adjacency.
// Capacities are quantized integers. No numerical tolerance in separation.
#include "core.cpp"
using Amount=long long;
struct Load {
    int n,m;
    const Matrix &a,&b;
    I supply,demand,dist;
    Bits on;
    using Arc=pair<int,int>;
    vector<vector<Arc>> back;
    Load(const Matrix&A,const Matrix&B):n(A.n),m(A.m),a(A),b(B),supply(n),demand(n),dist(n),on(m),back(n){}
    void push(int i,int j,int u){
        for(auto& p:back[j])if(p.first==i){p.second+=u;return;}
        back[j].emplace_back(i,u);
    }
    // Re-use positive flows. Delete flow if capacities have fallen.
    void start(const int* cap,int c,int D){
        fill(on.begin(),on.end(),0);
        for(int i=0;i<n;i++){
            demand[i]=supply[i]=c?cap[i]:D-cap[i];
            if(demand[i])put(on,i);
        }
        Bits unused(m);
        for(int j=0;j<n;j++){
            int k=0;
            for(auto [i,u]:back[j]){
                int v=min(u,min(supply[i],demand[j]));
                if(v){back[j][k++]={i,v};supply[i]-=v;demand[j]-=v;}
            }
            back[j].resize(k);
            if(demand[j])put(unused,j);
        }
        for(int i=n-1;i>=0;i--)while(supply[i]){
            int j=a.pick(i,unused);
            if(j<0)break;
            int v=min(supply[i],demand[j]);
            push(i,j,v);supply[i]-=v;demand[j]-=v;
            if(!demand[j])drop(unused,j);
        }
    }
    void price(const Matrix& mat,const I& q,const Bits& unseen,int8_t *out){
        Bits s(m),t(m);
        for(int i:q)put(s,i);
        for(int i=0;i<n;i++){
            if(!has(on,i)&&mat.pick(i,unseen)<0)put(s,i);
            if(has(s,i)){
                auto row=mat.row(i);
                for(int j=mat.lo[i];j<mat.hi[i];j++)t[j]|=row[j];
            }
        }
        for(int i=0;i<n;i++)out[i]=int(has(s,i))-int(has(t,i));
    }
    Amount solve(int8_t* p){
        I q;q.reserve(n);
        for(int i=n-1;i>=0;i--)if(supply[i])q.push_back(i);
        while(true){
            Bits unseen=on;
            vector<Bits> layer;
            fill(dist.begin(),dist.end(),-1);
            int roots=int(q.size()),h=0;
            for(int i:q)dist[i]=0;
            bool end=false;
            while(h<int(q.size())&&!end){
                int e=int(q.size());layer.emplace_back(m,0);
                while(h<e){
                    int i=q[h++];
                    a.scan(i,unseen,[&](int j){
                        put(layer.back(),j);
                        if(demand[j])end=true;
                        for(auto [k,u]:back[j])if(u&&dist[k]<0){
                            q.push_back(k);dist[k]=int(layer.size());
                        }
                        return false;
                    });
                }
            }
            if(!end){price(a,q,unseen,p);break;}
            auto dfs=[&](auto&& self,int i,int u)->int{
                int d=dist[i];
                if(d>=int(layer.size()))return 0;
                int remaining=u;
                while(remaining){
                    int j=a.pick(i,layer[d]);
                    if(j<0)break;
                    int v=min(remaining,demand[j]);
                    demand[j]-=v;
                    if(!v)for(auto& arc:back[j]){
                        int k=arc.first;
                        if(arc.second&&dist[k]==d+1){
                            int w=self(self,k,min(arc.second,remaining-v));
                            arc.second-=w;v+=w;
                            if(v==remaining)break;
                        }
                    }
                    if(v<remaining)drop(layer[d],j);
                    if(v){push(i,j,v);remaining-=v;}
                }
                return u-remaining;
            };
            int r=0;
            for(int t=0;t<roots;t++){
                int i=q[t];supply[i]-=dfs(dfs,i,supply[i]);
                if(supply[i])q[r++]=i;
            }
            q.resize(r);
        }
        Amount total=accumulate(supply.begin(),supply.end(),Amount(0));
        // Reverse residual reachability.
        I head(n,-1),link,dest;
        Bits unseen=on,seen(m);q.clear();
        for(int j=0;j<n;j++){
            if(demand[j]){q.push_back(j);put(seen,j);}
            for(auto [i,u]:back[j])if(u){
                link.push_back(head[i]);head[i]=int(dest.size());dest.push_back(j);
            }
        }
        for(size_t h=0;h<q.size();h++){
            b.scan(q[h],unseen,[&](int i){
                for(int k=head[i];k>=0;k=link[k])if(!has(seen,dest[k])){
                    q.push_back(dest[k]);put(seen,dest[k]);
                }
                return false;
            });
        }
        price(b,q,unseen,p+n);
        return total;
    }
};
struct Weighted {
    Matrix a,b;
    Load g[2];
    Weighted(int n,const U*A,const U*B):a(n,A),b(n,B),g{Load(a,b),Load(a,b)}{}
};
API Weighted* weightnew(int n,const U*a,const U*b){return new Weighted(n,a,b);}
API void weightdelete(Weighted* f){delete f;}
API void weightsolve(Weighted* f,const int*x,int D,int8_t*p,Amount*k){
    for(int c=0;c<2;c++){
        f->g[c].start(x,c,D);
        k[c]=f->g[c].solve(p+2*c*f->a.n);
    }
}
