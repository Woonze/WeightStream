/* Lossless BF16 storage. Each group consists of 8 low/sign bytes and
   8 four-bit exponents. Outlier exponents live in a sparse side array. */
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif
static u64 lut[65536];
API void setup(void) {
    for (u32 j=0;j<65536;j++){
        u64 word=0;
        for(int i=0;i<4;i++)word|=(u64)(108+((j>>(4*i))&15))<<(7+16*i);
        lut[j]=word;
    }
}
API int packbf(const u16 *x,u8 *buf,int n,int cap){
    if(n<=0||n>16777216||(n%8)||cap<n+n/2)return -1;
    u16 *e=(u16*)(buf+n);
    u32 *out=(u32*)(buf+n+n/2);
    u32 used=n+n/2;
    for(int i=0;i<n;i+=8){
        u32 v=0;
        for(int k=0;k<8;k++){
            u32 a=x[i+k], exp=(a>>7)&255;
            buf[i+(k&3)*2+(k>>2)]=(a&127)|((a>>8)&128);
            if(exp-108U>=16U){
                if(used+4>cap)return -2;
                *out++=((u32)(i+k)<<8)|exp;
                used+=4;
            }
            v|=((exp-108U)&15U)<<(4*k);
        }
        *e++=v;*e++=v>>16;
    }
    return used;
}
API int unpackbf(const u8 *buf,int size,u16 *y,int n){
    if(n<=0||n>16777216||(n%8)||size<n+n/2||((size-n-n/2)&3))return -1;
    const u16 *e=(const u16*)(buf+n);
    const u64 *p=(const u64*)buf,*end=p+n/8;
    u64 *z=(u64*)y;
    while(p<end){
        u64 w=*p++;
        *z++=lut[*e++]|(w&0x007f007f007f007fULL)|((w&0x0080008000800080ULL)<<8);
        *z++=lut[*e++]|((w>>8)&0x007f007f007f007fULL)|(w&0x8000800080008000ULL);
    }
    const u32 *a=(const u32*)e;
    for(int j=0;j<(size-n-n/2)/4;j++){
        u32 u=*a++,i=u>>8;
        if(i>=n)return -2;
        y[i]=(y[i]&0x807f)|((u&255)<<7);
    }
    return 0;
}
