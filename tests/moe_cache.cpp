// Standalone integrity test using the production cache header and artificial immutable file ranges.
#include <cstdio>
#include <cassert>
#include <cstdint>
#include <vector>
#include <thread>
#include <atomic>
#include <cstdlib>
#include <cstring>
static size_t free_mib = 1700;
static size_t llama_moe_cache_mem_available(){return free_mib<<20;}
#include "../src/weightstream/native/ws_moe.hpp"
struct Piece {const uint8_t* src; size_t n; size_t skew; uint8_t* buf; size_t size;};
static std::atomic<int> reads{0};
static bool read_bytes(const Piece &p){++reads;std::memcpy(p.buf+p.skew,p.src,p.n);return true;}
int main(){
    #ifdef _WIN32
    _putenv_s("WEIGHTSTREAM_HOST_MIB","32");
    _putenv_s("WEIGHTSTREAM_CHECK","");
    _putenv_s("WEIGHTSTREAM_EVICT","");
#else
    setenv("WEIGHTSTREAM_HOST_MIB", "32", 1);
    unsetenv("WEIGHTSTREAM_CHECK");
    unsetenv("WEIGHTSTREAM_EVICT");
#endif
    ws_tier c;
    std::vector<uint8_t> disk(64*1024*1024);
    for (size_t i=0;i<disk.size();++i) disk[i]=(i*33+(i>>16)*19+(i>>21)*7)%251;
    uint8_t raw[131200]={};
    Piece a{disk.data(),65536,17,raw,sizeof(raw)};
    assert(c.read(a,read_bytes));
    a.skew=8;
    assert(c.read(a,read_bytes));
    assert(!std::memcmp(raw+8,a.src,a.n) && reads==1);
    a.n=131072;assert(c.read(a,read_bytes));assert(reads==2);
    a.src+=4096;
    assert(!c.read(a,[](const Piece&){return false;}));
    assert(c.read(a,read_bytes) && reads==3);
    std::vector<std::thread> pool;
    for(int k=0;k<8;++k)pool.emplace_back([&,k](){
        std::vector<uint8_t> buf(211000);
        for(int i=0;i<3200;i++){
            size_t length=65536*(1+(i+k)%3);
            size_t pos=(size_t(i*1231+k*43)%600)*65536;
            if (i%2==0) pos=(i%39)*65536;
            Piece p{disk.data()+pos,length,size_t(i*7%2048),buf.data(),buf.size()};
            std::memset(p.buf,0x55,p.size);
            assert(c.read(p,read_bytes));assert(!std::memcmp(p.buf+p.skew,p.src,p.n));
            assert(p.buf[p.skew+p.n]==0x55);
            if(p.skew)assert(p.buf[p.skew-1]==0x55);
        }
    });
    for(auto &th:pool)th.join();
    assert(c.used.load()<=32*1024*1024);
    assert(c.hits.load()>500);
    free_mib=512;c.adjust();
    assert(c.used.load()==0 && c.limit.load()==0);
    free_mib=2400;c.adjust();assert(c.limit.load()>0);
    c.verify=true;
    for(int i=0;i<100;i++) assert(c.read(a,read_bytes));
    assert(c.checked.load()==99 && c.errors.load()==0);
    c.exclusive=true;
    for(size_t j=0;j<600;++j){
        a.src=disk.data()+65536*(123+j); a.n=65536;
        c.demote(a.src,a.n,[&](uint8_t *dst){std::memcpy(dst,a.src,a.n);});
        assert(c.read(a,read_bytes));
        assert(std::memcmp(raw+a.skew,a.src,a.n)==0);
        // A second read without another demotion must miss, even when the
        // consumed slot keeps the allocation. Exercise the entire miss scan.
        int before=reads.load();
        assert(c.read(a,read_bytes) && reads.load()==before+1);
        assert(std::memcmp(raw+a.skew,a.src,a.n)==0);
    }
    assert(c.checked.load()==699 && c.errors.load()==0);
    std::printf("PASS 8 threads / 25600 byte comparisons + range lengths, skew, failed read, eviction, low-RAM reset, reference reads. Hits %zu\n",c.hits.load());
}
