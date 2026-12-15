// Three-class oracle, one matching and one capacitated network per class.
#include "weighted.cpp"
struct Many {
    Evaluate g;
    Match h[2];
    Load flow[3];
    Many(int n,const U*a,const U*b):g(n,a,b),h{Match(n),Match(n)},
        flow{Load(g.a,g.b),Load(g.a,g.b),Load(g.a,g.b)}{}
    void cost(const int*x,int *k,int *p){
        for(int c=0;c<3;c++){
            if(c)std::swap(g.g[0],h[c-1]);
            auto &t=g.g[0];
            for(int i=0;i<g.n;i++)if(has(t.on,i)!=(x[i]==c))t.set(i,x[i]==c);
            k[c]=t.optimize(g.a);
            g.cut(0,0,p+g.n*(2*c));
            g.cut(0,1,p+g.n*(2*c+1));
            if(c)std::swap(g.g[0],h[c-1]);
        }
    }
};
API Many* colorsnew(int n,const U*a,const U*b){return new Many(n,a,b);}
API void colorsdelete(Many* f){delete f;}
API void colorsint(Many* f,const int*x,int*k,int*p){f->cost(x,k,p);}
API void colorsfrac(Many* f,const int*z,int D,Amount*k,int8_t*p){
    int n=f->g.n;
    for(int c=0;c<3;c++){
        f->flow[c].start(z+c*n,1,D);
        k[c]=f->flow[c].solve(p+2*c*n);
    }
}
