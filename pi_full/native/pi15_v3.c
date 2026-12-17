/* PI15 v3: native word-token causal-attention language model.
 * Independent architecture/checkpoint; does not load or alter PI15 v2 weights.
 * UTF-8 token strings are preserved as tokens. Unknown words map to <unk>.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <ctype.h>

#define V 512
#define D 32
#define C 32
#define TOK 128
#define LR 0.012f
#define MAGIC "PI15V3A"
static char vocab[V][TOK];
static int nv=4;
static float E[V][D], WQ[D][D], WK[D][D], WV[D][D], WO[D][D], U[V][D], b[D], bo[V];
static const char *special[]={"<pad>","<unk>","<bos>","<eos>"};
static uint64_t rng=3141592653589793ULL;
static float rnd(void){rng^=rng<<13;rng^=rng>>7;rng^=rng<<17;return ((float)(rng%2000001)/1000000.f-1.f);}
static int wordeq(const char*a,const char*b){return strcmp(a,b)==0;}
static int findtok(const char*s){for(int i=0;i<nv;i++)if(wordeq(vocab[i],s))return i;return 1;}
static void addtok(const char*s){if(nv>=V||findtok(s)!=1||wordeq(s,"<unk>"))return;snprintf(vocab[nv++],TOK,"%s",s);}
static int next_token(FILE*f,char*out){int c,n=0; do{c=fgetc(f);}while(c!=EOF&&isspace((unsigned char)c)); if(c==EOF)return 0;
 do{if(n<TOK-1)out[n++]=(char)c;c=fgetc(f);}while(c!=EOF&&!isspace((unsigned char)c));out[n]=0;return n>0;}
static void init(void){for(int i=0;i<nv;i++)for(int j=0;j<D;j++)E[i][j]=rnd()*.12f;
 for(int i=0;i<D;i++){for(int j=0;j<D;j++){WQ[i][j]=rnd()*.08f;WK[i][j]=rnd()*.08f;WV[i][j]=rnd()*.08f;WO[i][j]=rnd()*.08f;}b[i]=0;}
 for(int i=0;i<V;i++){bo[i]=0;for(int j=0;j<D;j++)U[i][j]=rnd()*.08f;}}
static void softmax(float*x,int n){float m=x[0],s=0;for(int i=1;i<n;i++)if(x[i]>m)m=x[i];for(int i=0;i<n;i++){x[i]=expf(fmaxf(-40.f,x[i]-m));s+=x[i];}for(int i=0;i<n;i++)x[i]/=s;}
static int forward(const int*ids,int n,float*prob,float*att,float*ctx,float*hidden,float*keys,float*vals,float*q){
 int last=ids[n-1];for(int j=0;j<D;j++){q[j]=0;for(int k=0;k<D;k++)q[j]+=WQ[j][k]*E[last][k];}
 float scores[C];for(int t=0;t<n;t++){int id=ids[t];for(int j=0;j<D;j++){keys[t*D+j]=0;vals[t*D+j]=0;for(int k=0;k<D;k++){keys[t*D+j]+=WK[j][k]*E[id][k];vals[t*D+j]+=WV[j][k]*E[id][k];}}float s=0;for(int j=0;j<D;j++)s+=q[j]*keys[t*D+j];scores[t]=s/sqrtf((float)D);}
 softmax(scores,n);for(int t=0;t<n;t++)att[t]=scores[t];for(int j=0;j<D;j++){ctx[j]=0;for(int t=0;t<n;t++)ctx[j]+=att[t]*vals[t*D+j];hidden[j]=tanhf(b[j]+({float z=0;for(int k=0;k<D;k++)z+=WO[j][k]*ctx[k];z;}));}
 for(int i=0;i<nv;i++){prob[i]=bo[i];for(int j=0;j<D;j++)prob[i]+=U[i][j]*hidden[j];}softmax(prob,nv);return 1;}
static double train_one(const int*ids,int n,int target){
 float p[V],att[C],ctx[D],h[D],keys[C*D],vals[C*D],q[D];
 forward(ids,n,p,att,ctx,h,keys,vals,q);
 double loss=-log(fmax(1e-9f,p[target]));
 float gU[V][D]={0},gbo[V]={0},gWO[D][D]={0},gb[D]={0};
 float gWQ[D][D]={0},gWK[D][D]={0},gWV[D][D]={0};
 float gE[C][D]={0},dh[D]={0},dctx[D]={0},dq[D]={0},da[C]={0},ds[C]={0};
 for(int i=0;i<nv;i++){
   float d=p[i]-(i==target); gbo[i]=d;
   for(int j=0;j<D;j++){gU[i][j]=d*h[j];dh[j]+=U[i][j]*d;}
 }
 for(int j=0;j<D;j++){
   float dpre=dh[j]*(1.f-h[j]*h[j]);gb[j]=dpre;
   for(int k=0;k<D;k++){gWO[j][k]=dpre*ctx[k];dctx[k]+=WO[j][k]*dpre;}
 }
 float weighted=0.f;
 for(int t=0;t<n;t++){for(int j=0;j<D;j++)da[t]+=dctx[j]*vals[t*D+j];weighted+=att[t]*da[t];}
 const float scale=1.f/sqrtf((float)D);
 int last=ids[n-1];
 for(int t=0;t<n;t++){
   ds[t]=att[t]*(da[t]-weighted)*scale;
   int id=ids[t];
   for(int j=0;j<D;j++){
     float dv=att[t]*dctx[j], dk=ds[t]*q[j];
     dq[j]+=ds[t]*keys[t*D+j];
     for(int k=0;k<D;k++){
       gWV[j][k]+=dv*E[id][k];gWK[j][k]+=dk*E[id][k];
       gE[t][k]+=WV[j][k]*dv+WK[j][k]*dk;
     }
   }
 }
 for(int j=0;j<D;j++)for(int k=0;k<D;k++){
   gWQ[j][k]=dq[j]*E[last][k];gE[n-1][k]+=WQ[j][k]*dq[j];
 }
 for(int i=0;i<nv;i++){bo[i]-=LR*gbo[i];for(int j=0;j<D;j++)U[i][j]-=LR*gU[i][j];}
 for(int j=0;j<D;j++){b[j]-=LR*gb[j];for(int k=0;k<D;k++){WO[j][k]-=LR*gWO[j][k];WQ[j][k]-=LR*gWQ[j][k];WK[j][k]-=LR*gWK[j][k];WV[j][k]-=LR*gWV[j][k];}}
 for(int t=0;t<n;t++){int id=ids[t];for(int k=0;k<D;k++)E[id][k]-=LR*gE[t][k];}
 return loss;
}
static int save(const char*path){FILE*f=fopen(path,"wb");if(!f)return 0;int ok=fwrite(MAGIC,8,1,f)==1&&fwrite(&nv,sizeof nv,1,f)==1&&fwrite(vocab,sizeof vocab,1,f)==1&&fwrite(E,sizeof E,1,f)==1&&fwrite(WQ,sizeof WQ,1,f)==1&&fwrite(WK,sizeof WK,1,f)==1&&fwrite(WV,sizeof WV,1,f)==1&&fwrite(WO,sizeof WO,1,f)==1&&fwrite(U,sizeof U,1,f)==1&&fwrite(b,sizeof b,1,f)==1&&fwrite(bo,sizeof bo,1,f)==1;fclose(f);return ok;}
static int load(const char*path){FILE*f=fopen(path,"rb");if(!f)return 0;char m[8];int ok=fread(m,8,1,f)==1&&!memcmp(m,MAGIC,8)&&fread(&nv,sizeof nv,1,f)==1&&nv>=4&&nv<=V&&fread(vocab,sizeof vocab,1,f)==1&&fread(E,sizeof E,1,f)==1&&fread(WQ,sizeof WQ,1,f)==1&&fread(WK,sizeof WK,1,f)==1&&fread(WV,sizeof WV,1,f)==1&&fread(WO,sizeof WO,1,f)==1&&fread(U,sizeof U,1,f)==1&&fread(b,sizeof b,1,f)==1&&fread(bo,sizeof bo,1,f)==1;fclose(f);return ok;}
static int tokenize_line(char*line,int*out,int max){int n=0;char*savep=NULL;for(char*t=strtok_r(line," \t\r\n",&savep);t&&n<max;t=strtok_r(NULL," \t\r\n",&savep))out[n++]=findtok(t);return n;}
static int build_vocab(const char*file){for(int i=0;i<4;i++)snprintf(vocab[i],TOK,"%s",special[i]);nv=4;FILE*f=fopen(file,"rb");if(!f)return 0;char w[TOK];while(next_token(f,w)){if(nv>=V)break;addtok(w);}fclose(f);return 1;}
static int train_epochs(const char*file,int epochs,const char*model,int resume){
 if(resume){if(!load(model)){fprintf(stderr,"Cannot resume: checkpoint %s could not be loaded\\n",model);return 0;}}
 else{if(!build_vocab(file)){perror(file);return 0;}init();}
 for(int ep=1;ep<=epochs;ep++){
   FILE*f=fopen(file,"rb");if(!f){perror(file);return 0;}
   char w[TOK];int hist[C],n=0;double loss=0;long count=0;
   while(next_token(f,w)){
     int id=findtok(w);
     if(n<C)hist[n++]=id;else{memmove(hist,hist+1,(C-1)*sizeof(int));hist[C-1]=id;}
     if(n>=2){loss+=train_one(hist,n-1,id);count++;}
   }
   fclose(f);if(!count){fprintf(stderr,"No training targets found in %s\\n",file);return 0;}
   if(!save(model)){fprintf(stderr,"Could not save checkpoint %s\\n",model);return 0;}
   printf("epoch %d/%d loss %.5f tokens %ld vocab %d checkpoint %s mode=%s\\n",ep,epochs,loss/count,count,nv,model,resume?"resume":"fresh");fflush(stdout);
 }
 return 1;
}
static void report(const int*ids,int n){float p[V],a[C],ctx[D],h[D],keys[C*D],vals[C*D],q[D];forward(ids,n,p,a,ctx,h,keys,vals,q);int best[5]={0};for(int k=0;k<5;k++)for(int i=0;i<nv;i++){int used=0;for(int z=0;z<k;z++)if(best[z]==i)used=1;if(!used&&p[i]>p[best[k]])best[k]=i;}puts("Next-token candidates (model probabilities):");for(int k=0;k<5;k++)printf("  %s  %.2f%%\n",vocab[best[k]],100*p[best[k]]);printf("Top-1 confidence: %.2f%% (not calibrated)\n",100*p[best[0]]);printf("Causal attention over prior tokens:\n");for(int t=0;t<n;t++)printf("  position %d token=%s weight=%.4f\n",t,vocab[ids[t]],a[t]);}
static void chat(const char*model){if(!load(model)){fprintf(stderr,"Cannot load PI15 v3 checkpoint %s\n",model);return;}char line[4096];int ids[C];while(fgets(line,sizeof line,stdin)){int n=tokenize_line(line,ids,C);if(!n)continue;report(ids,n);}}
static int evaluate(const char*corpus,const char*model){if(!load(model)){fprintf(stderr,"Cannot load checkpoint %s\\n",model);return 0;}FILE*f=fopen(corpus,"rb");if(!f){perror(corpus);return 0;}char line[8192];double loss=0;long count=0;while(fgets(line,sizeof line,f)){int ids[C+1];int n=tokenize_line(line,ids,C+1);for(int t=1;t<n;t++){int start=t>C?t-C:0,ctxn=t-start;float p[V],a[C],ctx[D],h[D],keys[C*D],vals[C*D],q[D];forward(ids+start,ctxn,p,a,ctx,h,keys,vals,q);loss-=log(fmax(1e-9f,p[ids[t]]));count++;}}fclose(f);if(!count){puts("No evaluation tokens.");return 0;}double avg=loss/count;printf("score | cross_entropy=%.6f | perplexity=%.4f | tokens=%ld\\n",avg,exp(avg),count);return 1;}
int main(int ac,char**av){if(ac<2){puts("PI15 v3: train CORPUS [epochs] [checkpoint] | resume CORPUS [epochs] CHECKPOINT | chat CHECKPOINT | eval CORPUS CHECKPOINT | stats");return 0;}if(!strcmp(av[1],"stats")){printf("PI15 v3 | vocab<=%d dim=%d context=%d | causal single-head attention | native C\n",V,D,C);return 0;}if(!strcmp(av[1],"train")){if(ac<3)return 2;int ep=ac>3?atoi(av[3]):1;return train_epochs(av[2],ep,ac>4?av[4]:"pi15_v3.bin",0)?0:1;}if(!strcmp(av[1],"resume")){if(ac<4)return 2;int ep=ac>3?atoi(av[3]):1;return train_epochs(av[2],ep,ac>4?av[4]:"pi15_v3.bin",1)?0:1;}if(!strcmp(av[1],"chat")){if(ac<3)return 2;chat(av[2]);return 0;}if(!strcmp(av[1],"eval")){if(ac<4)return 2;return evaluate(av[2],av[3])?0:1;}return 2;}
