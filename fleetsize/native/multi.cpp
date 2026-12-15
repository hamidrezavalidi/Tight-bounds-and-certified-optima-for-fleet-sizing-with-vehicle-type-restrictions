// Three-type progressive assignment. The initial matching permits arcs
// between endpoints with a common allowed type. Singletons constrain
// subsequent decisions. The two-ended repair follows fixing.cpp.
#include "core.cpp"
struct MultiFix {
    int n,m;
    Matrix a,b;
    I l,next,prev;
    Bits can[8];
    mt19937 rng;
    I pre,suc;

    MultiFix(int n,const U*A,const U*B,const int*L,int seed):
        n(n),m((n+63)>>6),a(n,A),b(n,B),l(L,L+n),rng(seed),pre(n),suc(n){
        for(auto& p:can)p.resize(m);
        for(int i=0;i<n;i++)set(i,l[i]);
    }
    void set(int i,int mask){
        l[i]=mask;
        for(int h=1;h<=7;h++){
            if(mask&h)put(can[h],i);
            else drop(can[h],i);
        }
    }
    int start(int *w){
        // Materialize the filtered matrix only during the initial solve.
        Bits pairs(size_t(n)*m);
        Match g(n);
        for(int i=0;i<n;i++){
            auto row=a.row(i);
            auto out=pairs.data()+size_t(i)*m;
            const Bits& ok=can[l[i]];
            for(int j=a.lo[i];j<a.hi[i];j++)out[j]=row[j]&ok[j];
            g.set(i,true);
        }
        g.optimize(Matrix(n,pairs.data()));
        int pivot=n;
        for(int i=0;i<n;i++){
            w[i]=int(has(g.reach,i))-int(has(g.neighbor,i));
            if(has(g.reach,i))pivot=min(i,pivot);
        }
        next.swap(g.next);
        prev.swap(g.prev);
        return pivot;
    }
    // Remove u->v. A restoring augmenting path must touch u or v when
    // the previous matching was maximum. Search from both in turn.
    bool repair(int u,int v){
        next[u]=prev[v]=-1;
        Bits left=can[7],right=can[7],newL=left,newR=right;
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

    int run(int *x,int *w,int *order,int mode){
        int pivot=start(w);
        if(mode==4)pivot+=accumulate(w,w+n,0)/2;
        iota(order,order+n,0);
        if(mode==1)reverse(order,order+n);
        if(mode==2)for(int i=n-1;i>0;i--)swap(order[i],order[rng()%(i+1)]);
        if(mode==3||mode==4){
            stable_sort(order,order+n,[&](int i,int j){return abs(i-pivot)<abs(j-pivot);});
        }
        // All two-element lists precede all three-element lists.
        stable_partition(order,order+n,[&](int i){return l[i]!=7;});
        int loss=0;
        for(int z=0;z<n;z++){
            int i=order[z],old=l[i];
            if(!(old&(old-1)))continue;
            int u=prev[i],v=next[i];
            int ca=old&(u<0?7:l[u]),cb=old&(v<0?7:l[v]);
            if(!ca||!cb)return -1;
            int common=ca&cb;
            int choices[3],k=0;
            for(int bit=1;bit<=4;bit<<=1)if(bit&(common?common:(ca|cb)))choices[k++]=bit;
            if(common){
                set(i,choices[k==1?0:rng()%k]);
                continue;
            }
            // Two disjoint nonempty supports imply both endpoints exist.
            // Keep one incident matched edge, then try to restore the other.
            while(k){
                int j=int(rng()%k),d=choices[j];
                choices[j]=choices[--k];
                int s=(ca&d)?i:u,t=(ca&d)?v:i;
                set(i,d);
                if(repair(s,t))break;
                if(!k){loss++;break;}
                set(i,old);
                next[s]=t;prev[t]=s;
            }
        }
        int cost=0;
        for(int i=0;i<n;i++){
            if(next[i]>=0){
                int j=next[i];
                if(prev[j]!=i||l[i]!=l[j]||!(a.row(i)[j>>6]&bit(j)))return -2;
            }else cost++;
            if(prev[i]>=0&&next[prev[i]]!=i)return -3;
            if(l[i]&(l[i]-1))return -4;
            x[i]=first(l[i]);
        }
        if(cost!=loss+accumulate(w,w+n,0))return -5;
        return loss;
    }
};
API int multi(int n,const U*a,const U*b,const int*L,int seed,int*x,int*w,int *order,int mode){
    MultiFix f(n,a,b,L,seed);
    return f.run(x,w,order,mode);
}
