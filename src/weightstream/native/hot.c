/* Hot CPU cache. Always restore the original 16 bits, including outliers. */
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif
static u64 lut[4][4096];
API void setup(void) {
    for(int m=0;m<4;m++)for (u32 j=0;j<4096;j++){
        u64 w=0;
        for(int i=0;i<4;i++)w|=(u64)(113+m+((j>>(3*i))&7))<<(7+16*i);
        lut[m][j]=w;
    }
}
API int packbf(const u16 *x,u8 *buf,int n,int cap){
    if(n<=0||n>16777216||(n%256)||cap<n+n*3/8+1)return -1;
    int hist[256]={0};
    for(int i=0;i<n;i+=127) hist[(x[i]>>7)&255]++;
    int mode=0,score=0;
    for(int j=0;j<4;j++){
        int s=0;for(int k=0;k<8;k++)s+=hist[113+j+k];
        if(s>score){mode=j;score=s;}
    }
    u8 *e=buf+n;
    u8 *out=buf+n+n*3/8;
    *out++=mode;
    u32 base=113+mode;
    for(int t=0;t<n;t+=256){
        if(out-buf+513>cap)return -2;
        u8 *count=out++;*count=0;
        for(int i=t;i<t+256;i+=8){
            u32 v=0;
            for(int k=0;k<8;k++){
                u32 a=x[i+k], exp=(a>>7)&255;
                buf[i+(k&3)*2+(k>>2)]=(a&127)|((a>>8)&128);
                if(exp-base>=8U){
                    if(*count==255)return -2;
                    *out++=i+k-t;*out++=exp;(*count)++;
                }
                v|=((exp-base)&7U)<<(3*k);
            }
            *e++=v;*e++=v>>8;*e++=v>>16;
        }
    }
    return out-buf;
}
API int unpackbf(const u8 *buf,int size,u16 *y,int n){
    if(n<=0||n>16777216||(n%256)||size<n+n*3/8+1)return -1;
    const u8 *e=buf+n,*a=e+n*3/8,*limit=buf+size;
    if(*a>3)return -1;
    const u64 *table=lut[*a++];
    const u64 *p=(const u64*)buf;
    u64 *z=(u64*)y;
    for(int t=0;t<n;t+=256){
        for(int j=0;j<32;j++){
            u64 w=*p++;
            u32 code=e[0]|((u32)e[1]<<8)|((u32)e[2]<<16);e+=3;
            *z++=table[code&4095]|(w&0x007f007f007f007fULL)|((w&0x0080008000800080ULL)<<8);
            *z++=table[(code>>12)&4095]|((w>>8)&0x007f007f007f007fULL)|(w&0x8000800080008000ULL);
        }
        if(a>=limit)return -3;
        int count=*a++;
        if(limit-a<2*count)return -4;
        for(int j=0;j<count;j++){
            u32 i=t+*a++;
            y[i]=(y[i]&0x807f)|((u32)*a++<<7);
        }
    }
    return a==limit?0:-5;
}
