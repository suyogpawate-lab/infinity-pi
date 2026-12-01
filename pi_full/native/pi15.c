/* PI15: tiny online-trained byte RNN. π-inspired deterministic initialization. */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#define V 256
#define H 32
#define LR .025f
static float wx[H][V], wh[H][H], wo[V][H], bh[H], bo[V];
static uint64_t rng=3141592653589793ULL;
static float rnd(){rng^=rng<<13;rng^=rng>>7;rng^=rng<<17;return ((float)(rng%1000000)/500000.f-1.f);}
static void init(){for(int i=0;i<H;i++){for(int j=0;j<V;j++)wx[i][j]=rnd()*.08f;for(int j=0;j<H;j++)wh[i][j]=rnd()*.06f;}for(int i=0;i<V;i++)for(int j=0;j<H;j++)wo[i][j]=rnd()*.08f;}
static void step(int c,float *prev,float *state){for(int i=0;i<H;i++){float x=wx[i][c]+bh[i];for(int j=0;j<H;j++)x+=wh[i][j]*prev[j];state[i]=tanhf(x);} }
static void logits(float *s,float *z){for(int i=0;i<V;i++){z[i]=bo[i];for(int j=0;j<H;j++)z[i]+=wo[i][j]*s[j];}}
static int sample(float *z){
    /* Sample only printable ASCII and newline without modifying logits. */
    float mx = z[10];
    for(int i=32;i<=126;i++)
        if(z[i]>mx) mx=z[i];

    float sum=0.0f;
    float prob[96];

    for(int i=0;i<96;i++)
        prob[i]=0.0f;

    prob[0]=expf(z[10]-mx);
    sum+=prob[0];

    for(int i=32;i<=126;i++){
        prob[i-31]=expf(z[i]-mx);
        sum+=prob[i-31];
    }

    if(!(sum>0.0f) || !isfinite(sum))
        return 32;

    float r=((float)rand()/(float)RAND_MAX)*sum;

    r-=prob[0];
    if(r<=0.0f)
        return 10;

    for(int i=32;i<=126;i++){
        r-=prob[i-31];
        if(r<=0.0f)
            return i;
    }

    return 126;
}
static void train_file(const char *path,int epochs){
 FILE*f=fopen(path,"rb"); if(!f){perror(path);return;}
 for(int ep=0;ep<epochs;ep++){rewind(f);int prevbyte=-1;float state[H]={0},prev[H]={0};int c;
 while((c=fgetc(f))!=EOF){if(prevbyte>=0){step(prevbyte,state,prev);float z[V],d[V],dh[H]={0};logits(prev,z);float mx=z[0];for(int i=1;i<V;i++)if(z[i]>mx)mx=z[i];float sum=0;for(int i=0;i<V;i++){z[i]=expf(z[i]-mx);sum+=z[i];}
 for(int i=0;i<V;i++){d[i]=z[i]/sum-(i==c);for(int j=0;j<H;j++)dh[j]+=d[i]*wo[i][j];}
 for(int i=0;i<V;i++){bo[i]-=LR*d[i];for(int j=0;j<H;j++)wo[i][j]-=LR*d[i]*prev[j];}
 for(int j=0;j<H;j++){float g=dh[j]*(1-prev[j]*prev[j]);bh[j]-=LR*g;wx[j][prevbyte]-=LR*g;for(int k=0;k<H;k++)wh[j][k]-=LR*g*state[k];}
 memcpy(state,prev,sizeof state);}prevbyte=c;}}
 fclose(f);}

static void save(const char*p){FILE*f=fopen(p,"wb");if(!f){perror(p);return;}fwrite(wx,sizeof wx,1,f);fwrite(wh,sizeof wh,1,f);fwrite(wo,sizeof wo,1,f);fwrite(bh,sizeof bh,1,f);fwrite(bo,sizeof bo,1,f);fclose(f);}
static int load(const char*p){FILE*f=fopen(p,"rb");if(!f)return 0;int ok=fread(wx,sizeof wx,1,f)&&fread(wh,sizeof wh,1,f)&&fread(wo,sizeof wo,1,f)&&fread(bh,sizeof bh,1,f)&&fread(bo,sizeof bo,1,f);fclose(f);return ok;}
static void generate(const char*prompt,int n){float s[H]={0},p[H]={0},z[V];int c=32;for(const unsigned char*q=(const unsigned char*)prompt;*q;q++){step(*q,s,p);memcpy(s,p,sizeof s);putchar(*q);c=*q;}for(int i=0;i<n;i++){step(c,s,p);logits(p,z);c=sample(z);putchar(c);memcpy(s,p,sizeof s);}putchar('\n');}
int main(int argc,char**argv){if(argc<2){puts("PI15 commands: train FILE [epochs] [model]; chat [model]; stats");return 0;}init();if(!strcmp(argv[1],"train")){if(argc<3)return 2;int ep=argc>3?atoi(argv[3]):1;train_file(argv[2],ep);save(argc>4?argv[4]:"pi15.bin");puts("trained and saved");}else if(!strcmp(argv[1],"chat")){if(argc>2)load(argv[2]);char line[2048];while(fgets(line,sizeof line,stdin)){generate(line,256);}}else if(!strcmp(argv[1],"stats")){printf("parameter_count=%d weight_bytes=%zu\n",H*V+H*H+V*H+H+V,sizeof(wx)+sizeof(wh)+sizeof(wo)+sizeof(bh)+sizeof(bo));}return 0;}
