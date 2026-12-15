// Progressive assignment on paths of the endpoint-compatible relaxation.
#include "core.cpp"
struct Fixer {
    int n,m;
    Matrix a,b;
    I l,next,prev;
    Bits can[4];
    mt19937 rng;
    I pre,suc;
    Fixer(int n,const U*A,const U*B,const int*L,const int*link,int seed):
        n(n),m((n+63)>>6),a(n,A),b(n,B),l(L,L+n),next(link,link+n),prev(n,-1),rng(seed),pre(n),suc(n){
        for(auto &s:can)s.resize(m);
        for(int i=0;i<n;i++){
            for(int h=1;h<=3;h++)if(l[i]&h)put(can[h],i);
            if(next[i]>=0)prev[next[i]]=i;
        }
    }
    int color(int i){return i<0?3:l[i];}
    void set(int i,int c){
        l[i]=c;
        if(c==3){put(can[1],i);put(can[2],i);}
        else drop(can[3-c],i);
    }
    // Remove u->v. A restoring augmenting path must touch u or v when
    // the previous matching was maximum. Search from both in turn.
    bool repair(int u,int v){
        next[u]=prev[v]=-1;
        Bits left=can[3],right=can[3],newL=left,newR=right;
        drop(left,u);drop(right,v);
        I q{u},r{v};
        int idx=0,idy=0;
        int s=-1,t=-1;
        while((idx<int(q.size())||idy<int(r.size()))&&s<0){
            if(idx<int(q.size())){
                int i=q[idx++];auto row=a.row(i);
                for(int k=a.lo[i];k<a.hi[i]&&s<0;k++){
                    U z=row[k]&can[l[i]][k];
                    if(z&~right[k]){s=i;t=k*64+first(z&~right[k]);break;}
                    z&=newR[k];newR[k]^=z;
                    while(z){
                        int j=k*64+first(z);z&=z-1;
                        int h=prev[j];
                        if(h<0){s=i;t=j;break;}
                        if(has(left,h)){drop(left,h);pre[h]=i;q.push_back(h);}
                    }
                }
            }
            if(idy<int(r.size())&&s<0){
                int j=r[idy++];auto row=b.row(j);
                for(int k=b.hi[j]-1;k>=b.lo[j]&&s<0;k--){
                    U z=row[k]&can[l[j]][k];
                    if(z&~left[k]){t=j;s=k*64+last(z&~left[k]);break;}
                    z&=newL[k];newL[k]^=z;
                    while(z){
                        int i=k*64+last(z);z^=bit(i);
                        int h=next[i];
                        if(h<0){s=i;t=j;break;}
                        if(has(right,h)){drop(right,h);suc[h]=j;r.push_back(h);}
                    }
                }
            }
        }
        if(s<0)return false;

        // Trace both halves in the old matching before writing any link.
        I ll{s},rr{t};
        for(int i=s;next[i]>=0;){rr.push_back(next[i]);i=pre[i];ll.push_back(i);}
        for(int j=t;prev[j]>=0;){ll.push_back(prev[j]);j=suc[j];rr.push_back(j);}
        for(int z=0;z<int(ll.size());z++){next[ll[z]]=rr[z];prev[rr[z]]=ll[z];}
        return true;
    }
    int run(int *x,const int *order,int bias,int *stats){
        int loss=0,trials=0,forced=0;
        for(int z=0;z<n;z++){
            int i=order[z];if(l[i]!=3)continue;
            int u=prev[i],v=next[i],ca=color(u),cb=color(v);
            int c=ca&cb;
            if(c){
                if(c==3)c=bias?bias:1+(rng()&1);
                set(i,c);continue;
            }
            forced++;
            bool first=bool(rng()&1);
            for(int k=0;k<2;k++){
                int d=first?ca:cb;
                int s=first?i:u,t=first?v:i;
                set(i,d);trials++;
                if(repair(s,t))break;
                if(k==1){loss++;break;}
                set(i,3);next[s]=t;prev[t]=s;
                first=!first;
            }
        }
        stats[0]=forced;stats[1]=trials;
        for(int i=0;i<n;i++){
            if(next[i]>=0&&(prev[next[i]]!=i||l[i]!=l[next[i]]||!(a.row(i)[next[i]>>6]&bit(next[i]))))return -1;
            if(prev[i]>=0&&next[prev[i]]!=i)return -2;
            x[i]=l[i]-1;
        }
        return loss;
    }
};
API int fix(int n,const U*a,const U*b,const int*L,const int*link,int seed,int*x,const int*order,int bias,int*stats){
    Fixer f(n,a,b,L,link,seed);
    return f.run(x,order,bias,stats);
}
