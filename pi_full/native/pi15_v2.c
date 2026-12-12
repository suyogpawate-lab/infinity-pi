/* PI15 Language v2
 * Small byte-level recurrent language model.
 * π-seeded deterministic initialization; truncated BPTT; clipped SGD.
 * This is an experimental language-model baseline, not a general assistant.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <unistd.h>

#define V 256
#define H 48
#define SEQ 16
#define LR 0.003f
#define CLIP 1.0f
#define MAX_REPLY 400

static float wx[H][V], wh[H][H], wo[V][H], bh[H], bo[V];
static float gwx[H][V], gwh[H][H], gwo[V][H], gbh[H], gbo[V];
static uint64_t rng = 3141592653589793ULL;

typedef struct {
    char magic[8];
    uint32_t version, vocab, hidden;
} ModelHeader;

static float rnd(void) {
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
    return ((float)(rng % 2000001ULL) / 1000000.0f) - 1.0f;
}

static void init_model(void) {
    const float sx = 0.10f, sh = 0.22f, so = 0.10f;
    memset(bh, 0, sizeof bh); memset(bo, 0, sizeof bo);
    for (int i=0;i<H;i++) {
        for (int j=0;j<V;j++) wx[i][j] = rnd()*sx;
        for (int j=0;j<H;j++) wh[i][j] = rnd()*sh;
    }
    for (int i=0;i<V;i++)
        for (int j=0;j<H;j++) wo[i][j] = rnd()*so;
}

static void step(int c, const float *prev, float *state) {
    for (int i=0;i<H;i++) {
        float x = wx[i][(unsigned char)c] + bh[i];
        for (int j=0;j<H;j++) x += wh[i][j]*prev[j];
        state[i] = tanhf(x);
    }
}

static void get_logits(const float *s, float *z) {
    for (int i=0;i<V;i++) {
        float x=bo[i];
        for (int j=0;j<H;j++) x += wo[i][j]*s[j];
        z[i]=x;
    }
}

static float softmax(float *z) {
    float mx=z[0];
    for (int i=1;i<V;i++) if(z[i]>mx) mx=z[i];
    float sum=0.0f;
    for (int i=0;i<V;i++) { z[i]=expf(z[i]-mx); sum+=z[i]; }
    if (!(sum>0.0f) || !isfinite(sum)) return 0.0f;
    for (int i=0;i<V;i++) z[i]/=sum;
    return sum;
}

static void zero_grads(void) {
    memset(gwx,0,sizeof gwx); memset(gwh,0,sizeof gwh);
    memset(gwo,0,sizeof gwo); memset(gbh,0,sizeof gbh);
    memset(gbo,0,sizeof gbo);
}

static void apply_grads(int count) {
    double norm2=0.0;
    for(int i=0;i<H;i++) {
        for(int j=0;j<V;j++) norm2+=(double)gwx[i][j]*gwx[i][j];
        for(int j=0;j<H;j++) norm2+=(double)gwh[i][j]*gwh[i][j];
        norm2+=(double)gbh[i]*gbh[i];
    }
    for(int i=0;i<V;i++) {
        for(int j=0;j<H;j++) norm2+=(double)gwo[i][j]*gwo[i][j];
        norm2+=(double)gbo[i]*gbo[i];
    }
    float scale=1.0f;
    double norm=sqrt(norm2)/(double)count;
    if(norm>CLIP) scale=(float)(CLIP/norm);
    float rate=LR*scale/(float)count;
    for(int i=0;i<H;i++) {
        for(int j=0;j<V;j++) wx[i][j]-=rate*gwx[i][j];
        for(int j=0;j<H;j++) wh[i][j]-=rate*gwh[i][j];
        bh[i]-=rate*gbh[i];
    }
    for(int i=0;i<V;i++) {
        for(int j=0;j<H;j++) wo[i][j]-=rate*gwo[i][j];
        bo[i]-=rate*gbo[i];
    }
}

/* Train one line in short BPTT windows. Hidden state carries between windows,
   while gradients propagate backward through all SEQ positions in each window. */
static double train_line(const unsigned char *line, size_t len) {
    float carry[H]={0};
    double total=0.0;
    size_t pos=0;
    while(pos+1<len) {
        int n=(int)(len-pos-1);
        if(n>SEQ) n=SEQ;
        unsigned char input[SEQ], target[SEQ];
        float hs[SEQ+1][H], dh[SEQ+1][H];
        memcpy(hs[0],carry,sizeof carry);
        memset(dh,0,sizeof dh);
        for(int t=0;t<n;t++) {
            input[t]=line[pos+(size_t)t];
            target[t]=line[pos+(size_t)t+1];
            step(input[t],hs[t],hs[t+1]);
        }
        zero_grads();
        for(int t=0;t<n;t++) {
            float p[V], z[V];
            get_logits(hs[t+1],z);
            memcpy(p,z,sizeof p);
            if(softmax(p)==0.0f) continue;
            float d[V];
            for(int i=0;i<V;i++) {
                d[i]=p[i]-(i==(int)target[t]);
                if(i==(int)target[t] && p[i]>1e-12f) total-=log((double)p[i]);
                gbo[i]+=d[i];
                for(int j=0;j<H;j++) gwo[i][j]+=d[i]*hs[t+1][j];
            }
            for(int j=0;j<H;j++)
                for(int i=0;i<V;i++) dh[t+1][j]+=d[i]*wo[i][j];
        }
        for(int t=n-1;t>=0;t--) {
            float delta[H];
            for(int j=0;j<H;j++) {
                delta[j]=dh[t+1][j]*(1.0f-hs[t+1][j]*hs[t+1][j]);
                gbh[j]+=delta[j];
                gwx[j][input[t]]+=delta[j];
                for(int k=0;k<H;k++) gwh[j][k]+=delta[j]*hs[t][k];
            }
            for(int k=0;k<H;k++)
                for(int j=0;j<H;j++) dh[t][k]+=wh[j][k]*delta[j];
        }
        apply_grads(n);
        memcpy(carry,hs[n],sizeof carry);
        pos+=(size_t)n;
    }
    return total;
}

static double eval_line(const unsigned char *line, size_t len) {
    float state[H]={0}, next[H];
    double loss=0.0;
    for(size_t t=0;t+1<len;t++) {
        step(line[t],state,next);
        float p[V]; get_logits(next,p);
        if(softmax(p)>0.0f) {
            float q=p[line[t+1]];
            if(q>1e-12f) loss-=log((double)q);
        }
        memcpy(state,next,sizeof state);
    }
    return loss;
}

static int save_model(const char *path) {
    size_t n=strlen(path)+5;
    char *tmp=(char*)malloc(n);
    if(!tmp) return 0;
    snprintf(tmp,n,"%s.tmp",path);
    FILE *f=fopen(tmp,"wb");
    if(!f) { perror(tmp); free(tmp); return 0; }
    ModelHeader h={{'P','I','1','5','V','2','\0','\0'},2,V,H};
    int ok=fwrite(&h,sizeof h,1,f)==1 &&
        fwrite(wx,sizeof wx,1,f)==1 && fwrite(wh,sizeof wh,1,f)==1 &&
        fwrite(wo,sizeof wo,1,f)==1 && fwrite(bh,sizeof bh,1,f)==1 &&
        fwrite(bo,sizeof bo,1,f)==1;
    if(fflush(f)!=0) ok=0;
    if(fclose(f)!=0) ok=0;
    if(ok && rename(tmp,path)!=0) { perror("rename"); ok=0; }
    if(!ok) remove(tmp);
    free(tmp);
    return ok;
}

static int load_model(const char *path) {
    FILE *f=fopen(path,"rb");
    if(!f) return 0;
    ModelHeader h;
    int ok=fread(&h,sizeof h,1,f)==1 &&
        memcmp(h.magic,"PI15V2",6)==0 && h.version==2 &&
        h.vocab==V && h.hidden==H;
    if(ok) ok=fread(wx,sizeof wx,1,f)==1 && fread(wh,sizeof wh,1,f)==1 &&
        fread(wo,sizeof wo,1,f)==1 && fread(bh,sizeof bh,1,f)==1 &&
        fread(bo,sizeof bo,1,f)==1;
    if(ok && fgetc(f)!=EOF) ok=0;
    fclose(f);
    return ok;
}

static int train_file(const char *path, int epochs, const char *model) {
    for(int ep=1;ep<=epochs;ep++) {
        FILE *f=fopen(path,"rb");
        if(!f) { perror(path); return 0; }
        char *line=NULL; size_t cap=0; ssize_t got;
        size_t index=0, train_tokens=0, val_tokens=0;
        double train_loss=0.0, val_loss=0.0;
        while((got=getline(&line,&cap,f))!=-1) {
            if(got<2) { index++; continue; }
            if(index%10==9) {
                val_loss+=eval_line((unsigned char*)line,(size_t)got);
                val_tokens+=(size_t)got-1;
            } else {
                train_loss+=train_line((unsigned char*)line,(size_t)got);
                train_tokens+=(size_t)got-1;
            }
            index++;
        }
        free(line); fclose(f);
        if(train_tokens==0) { fprintf(stderr,"No usable training text.\n"); return 0; }
        if(!save_model(model)) { fprintf(stderr,"Could not save checkpoint.\n"); return 0; }
        printf("epoch %d/%d | train_loss %.4f",ep,epochs,train_loss/(double)train_tokens);
        if(val_tokens) printf(" | validation_loss %.4f",val_loss/(double)val_tokens);
        printf(" | lines %zu | checkpoint %s\n",index,model);
        fflush(stdout);
    }
    return 1;
}

static int sample_char(const float *logits, float temperature) {
    int ids[96], count=0;
    float vals[96], mx=-INFINITY;
    ids[count]=10; vals[count++]=logits[10]/temperature;
    for(int c=32;c<=126;c++) { ids[count]=c; vals[count++]=logits[c]/temperature; }
    for(int i=0;i<count;i++) if(vals[i]>mx) mx=vals[i];
    /* Keep the eight most likely printable characters/newline. */
    int best[8]; float bestv[8];
    for(int k=0;k<8;k++) { best[k]=-1; bestv[k]=-INFINITY; }
    for(int i=0;i<count;i++) for(int k=0;k<8;k++)
        if(vals[i]>bestv[k]) {
            for(int q=7;q>k;q--) { bestv[q]=bestv[q-1]; best[q]=best[q-1]; }
            bestv[k]=vals[i]; best[k]=i; break;
        }
    float probs[8], sum=0.0f;
    for(int k=0;k<8;k++) { probs[k]=expf(bestv[k]-mx); sum+=probs[k]; }
    float r=((float)rand()/(float)RAND_MAX)*sum;
    for(int k=0;k<8;k++) { r-=probs[k]; if(r<=0.0f) return ids[best[k]]; }
    return ids[best[0]];
}

static void generate_reply(const char *prompt) {
    float state[H]={0}, next[H], z[V];
    for(const unsigned char *p=(const unsigned char*)prompt;*p;p++) {
        step(*p,state,next); memcpy(state,next,sizeof state);
    }
    int previous=(unsigned char)prompt[strlen(prompt)-1];
    for(int i=0;i<MAX_REPLY;i++) {
        step(previous,state,next);
        get_logits(next,z);
        int c=sample_char(z,0.82f);
        if(c=='\n') break;
        putchar(c);
        memcpy(state,next,sizeof state);
        previous=c;
    }
    putchar('\n');
}

static void chat(const char *model) {
    if(!load_model(model)) {
        fprintf(stderr,"Cannot load PI15 v2 checkpoint: %s\n",model);
        return;
    }
    srand((unsigned)time(NULL));
    char line[2048], prompt[2304];
    while(fgets(line,sizeof line,stdin)) {
        size_t n=strlen(line);
        while(n && (line[n-1]=='\n' || line[n-1]=='\r')) line[--n]='\0';
        if(!n) continue;
        if(snprintf(prompt,sizeof prompt,"User: %s | Assistant: ",line)>=(int)sizeof prompt) {
            fprintf(stderr,"Input too long; skipped.\n"); continue;
        }
        printf("Assistant: ");
        generate_reply(prompt);
    }
}

int main(int argc,char **argv) {
    if(argc<2) {
        puts("PI15 v2: train FILE [epochs] [model] | chat [model] | eval FILE [model] | stats");
        return 0;
    }
    if(!strcmp(argv[1],"stats")) {
        printf("PI15 v2 | parameters=%d | weights=%zu bytes | hidden=%d | BPTT=%d\n",
            H*V+H*H+V*H+H+V,
            sizeof(wx)+sizeof(wh)+sizeof(wo)+sizeof(bh)+sizeof(bo),H,SEQ);
        return 0;
    }
    if(!strcmp(argv[1],"train")) {
        if(argc<3) { fprintf(stderr,"train requires a corpus path\n"); return 2; }
        int epochs=argc>3?atoi(argv[3]):10;
        const char *model=argc>4?argv[4]:"pi15_v2.bin";
        if(epochs<1 || epochs>10000) { fprintf(stderr,"epochs must be 1..10000\n"); return 2; }
        if(access(model,F_OK)==0) {
            if(!load_model(model)) { fprintf(stderr,"Existing checkpoint is invalid; refusing to overwrite it.\n"); return 1; }
            puts("Resuming existing PI15 v2 checkpoint.");
        } else {
            init_model();
            puts("Initialized π-seeded PI15 v2 weights.");
        }
        return train_file(argv[2],epochs,model)?0:1;
    }
    if(!strcmp(argv[1],"chat")) {
        chat(argc>2?argv[2]:"pi15_v2.bin"); return 0;
    }
    if(!strcmp(argv[1],"eval")) {
        if(argc<3) { fprintf(stderr,"eval requires a corpus path\n"); return 2; }
        const char *model=argc>3?argv[3]:"pi15_v2.bin";
        if(!load_model(model)) { fprintf(stderr,"Cannot load checkpoint: %s\n",model); return 1; }
        FILE *f=fopen(argv[2],"rb"); if(!f) { perror(argv[2]); return 1; }
        char *line=NULL; size_t cap=0; ssize_t got; size_t tokens=0; double loss=0.0;
        while((got=getline(&line,&cap,f))!=-1) if(got>1) {
            loss+=eval_line((unsigned char*)line,(size_t)got); tokens+=(size_t)got-1;
        }
        free(line); fclose(f);
        if(!tokens) { puts("No evaluation text."); return 1; }
        double avg=loss/(double)tokens;
        printf("loss=%.5f perplexity=%.3f tokens=%zu\n",avg,exp(avg),tokens);
        return 0;
    }
    fprintf(stderr,"Unknown command: %s\n",argv[1]);
    return 2;
}
