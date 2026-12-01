/* PI v2: compact context neural language model.
   CPU-only; byte vocabulary; trained embeddings + context MLP.
   Pi-inspired deterministic initialization seed; not literal pi digit addressing. */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

#define V 256
#define K 8
#define E 16
#define D (K*E)
#define H 64
#define LR 0.01f

static float emb[V][E], w1[H][D], b1[H], w2[V][H], b2[V];
static uint64_t rng=3141592653589793238ULL;

static uint32_t r32(void){
    rng ^= rng<<13; rng ^= rng>>7; rng ^= rng<<17;
    return (uint32_t)(rng>>32);
}
static float rndf(void){ return ((r32()/(float)UINT32_MAX)*2.0f-1.0f); }

static void init(void){
    for(int v=0;v<V;v++) for(int e=0;e<E;e++) emb[v][e]=rndf()*0.10f;
    for(int h=0;h<H;h++){
        for(int d=0;d<D;d++) w1[h][d]=rndf()*0.035f;
        b1[h]=0;
    }
    for(int v=0;v<V;v++){
        for(int h=0;h<H;h++) w2[v][h]=rndf()*0.035f;
        b2[v]=0;
    }
}
static void forward(const unsigned char ctx[K], float x[D], float a[H], float z[V], float p[V]){
    for(int k=0;k<K;k++) for(int e=0;e<E;e++) x[k*E+e]=emb[ctx[k]][e];
    for(int h=0;h<H;h++){
        float s=b1[h];
        for(int d=0;d<D;d++) s+=w1[h][d]*x[d];
        a[h]=tanhf(s);
    }
    float mx=-1e30f;
    for(int v=0;v<V;v++){
        float s=b2[v];
        for(int h=0;h<H;h++) s+=w2[v][h]*a[h];
        z[v]=s; if(s>mx)mx=s;
    }
    float sum=0;
    for(int v=0;v<V;v++){p[v]=expf(z[v]-mx);sum+=p[v];}
    if(sum<=0 || !isfinite(sum)){for(int v=0;v<V;v++)p[v]=1.0f/V;}
    else for(int v=0;v<V;v++)p[v]/=sum;
}
static void train_one(const unsigned char ctx[K], int target){
    float x[D],a[H],z[V],p[V],dh[H]={0},dx[D]={0};
    forward(ctx,x,a,z,p);
    for(int v=0;v<V;v++){
        float g=p[v]-(v==target);
        b2[v]-=LR*g;
        for(int h=0;h<H;h++){
            dh[h]+=g*w2[v][h];
            w2[v][h]-=LR*g*a[h];
        }
    }
    for(int h=0;h<H;h++){
        float g=dh[h]*(1-a[h]*a[h]);
        b1[h]-=LR*g;
        for(int d=0;d<D;d++){
            dx[d]+=g*w1[h][d];
            w1[h][d]-=LR*g*x[d];
        }
    }
    for(int k=0;k<K;k++)for(int e=0;e<E;e++)
        emb[ctx[k]][e]-=LR*dx[k*E+e];
}
static void shift(unsigned char ctx[K], unsigned char c){
    memmove(ctx,ctx+1,K-1);ctx[K-1]=c;
}
static int save_model(const char *path){
    FILE*f=fopen(path,"wb");if(!f){perror(path);return 0;}
    int ok=fwrite(emb,sizeof emb,1,f)==1 &&
           fwrite(w1,sizeof w1,1,f)==1 && fwrite(b1,sizeof b1,1,f)==1 &&
           fwrite(w2,sizeof w2,1,f)==1 && fwrite(b2,sizeof b2,1,f)==1;
    fclose(f);return ok;
}
static int load_model(const char *path){
    FILE*f=fopen(path,"rb");if(!f)return 0;
    int ok=fread(emb,sizeof emb,1,f)==1 &&
           fread(w1,sizeof w1,1,f)==1 && fread(b1,sizeof b1,1,f)==1 &&
           fread(w2,sizeof w2,1,f)==1 && fread(b2,sizeof b2,1,f)==1;
    fclose(f);return ok;
}
static void train_file(const char *path,int epochs){
    FILE*f=fopen(path,"rb");if(!f){perror(path);return;}
    for(int ep=0;ep<epochs;ep++){
        rewind(f);unsigned char ctx[K];memset(ctx,' ',K);int c;long n=0;
        while((c=fgetc(f))!=EOF){
            train_one(ctx,(unsigned char)c);shift(ctx,(unsigned char)c);n++;
        }
        fprintf(stderr,"epoch %d/%d bytes=%ld\n",ep+1,epochs,n);
    }
    fclose(f);
}
static int sample(const float p[V]){
    int best=0;for(int v=1;v<V;v++)if(p[v]>p[best])best=v;return best;
}
static void generate(const char *prompt,int n){
    unsigned char ctx[K];memset(ctx,' ',K);
    for(const unsigned char*q=(const unsigned char*)prompt;*q;q++)shift(ctx,*q);
    printf("%s",prompt);
    for(int i=0;i<n;i++){
        float x[D],a[H],z[V],p[V];forward(ctx,x,a,z,p);
        int c=sample(p);putchar(c);shift(ctx,(unsigned char)c);
    }
    putchar('\n');
}
static void stats(void){
    size_t bytes=sizeof emb+sizeof w1+sizeof b1+sizeof w2+sizeof b2;
    printf("PI v2 context neural model\ncontext=%d embedding=%d hidden=%d vocab=%d\nparameters=%zu weight_bytes=%zu\n",
        K,E,H,V,(size_t)(V*E+H*D+H+V*H+V),bytes);
}
int main(int argc,char**argv){
    init();
    if(argc<2){puts("PI v2 commands: stats | train FILE EPOCHS MODEL | chat MODEL");return 0;}
    if(!strcmp(argv[1],"stats")){stats();return 0;}
    if(!strcmp(argv[1],"train")){
        if(argc<5){puts("usage: pi2 train FILE EPOCHS MODEL");return 2;}
        int ep=atoi(argv[3]);if(ep<1)ep=1;
        train_file(argv[2],ep);
        if(!save_model(argv[4])){puts("save failed");return 1;}
        puts("saved");return 0;
    }
    if(!strcmp(argv[1],"chat")){
        if(argc<3){puts("usage: pi2 chat MODEL");return 2;}
        if(!load_model(argv[2])){puts("could not load model");return 1;}
        char line[4096];
        while(fgets(line,sizeof line,stdin))generate(line,240);
        return 0;
    }
    puts("unknown command");return 2;
}
