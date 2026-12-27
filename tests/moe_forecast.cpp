// Standalone fixture for the actual host policy and async staging code.
#include <cassert>
#include <array>
#include <thread>
#include <algorithm>
#include <vector>
#include <condition_variable>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <cstdint>
static size_t available = 2048;
static size_t llama_moe_cache_mem_available() { return available * 1048576; }
#include "../src/weightstream/native/ws_forecast.hpp"

#define GGML_PAD(v,a) (((v)+(a)-1)&~((a)-1))
struct reader {
    static constexpr size_t slot_size = 2*1048576;
    struct file { const uint8_t *addr; size_t size,align; int fd; };
    struct piece {
        int fd;
        size_t offs,size,n_need,align;
        uint8_t *buf;
        void *dst;
        size_t dst_offs;
        const uint8_t *src;
        size_t skew,n;
    };
    file source;
    ws_forecast ws;
    bool ok=true;
    std::atomic<int> reads{0};
    std::atomic<bool> fail_next{false};
    const file *find(const uint8_t *ptr,size_t n) {
        return ptr>=source.addr && ptr+n<=source.addr+source.size ? &source : nullptr;
    }
    bool read_piece(const piece &p) {
        ++reads;
        if(fail_next.exchange(false)) return false;
        assert(p.offs+p.n_need<=source.size && p.buf);
        std::memcpy(p.buf,source.addr+p.offs,p.n_need);
        return true;
    }
    explicit reader(const std::vector<uint8_t>& data)
        : source{data.data(),data.size(),4096,42} {
        ws.cap=32*1048576;
        ws.adjust();
        ws.verify=false;ws.async_mode=2;ws.predict=true;
    }
    ~reader() {close_ahead();}
#include "../src/weightstream/native/ws_ahead.inc"
};

int main() {
    std::vector<uint8_t> disk(40*1048576);
    for(size_t i=0;i<disk.size();++i) disk[i]=(i*31+i/8192*7)%251;
    reader r(disk);
    auto &cache=r.ws;
    constexpr size_t n=65536;
    auto put=[&](size_t k,double score){
        auto src=disk.data()+k*n;
        cache.demote(src,n,score,[&](uint8_t *buf){std::memcpy(buf,src,n);});
    };
    for(int k=0;k<512;++k) put(k,k+1);
    put(512,0);
    assert(cache.skips==1 && cache.allocated==cache.limit);
    put(512,999);
    assert(!cache.contains(disk.data(),n));
    assert(cache.contains(disk.data()+512*n,n));
    assert(!cache.contains(disk.data()+512*n,n-1));
    std::vector<std::thread> workers;
    for(size_t t=0;t<8;++t)workers.emplace_back([&,t]{
        std::vector<uint8_t> buf(n+8192);
        for(size_t k=t+1;k<=512;k+=8){
            reader::piece p{42,k*n,n,n,4096,buf.data(),nullptr,0,disk.data()+k*n,0,n};
            auto get=[&](const reader::piece &job){return r.read_piece(job);};
            assert(cache.read(p,get) && std::memcmp(buf.data(),p.src,n)==0);
            assert(cache.read(p,get) && std::memcmp(buf.data(),p.src,n)==0);
        }
    });
    for(auto &th:workers)th.join();
    assert(cache.hits==512 && cache.live==0 && r.reads==512);
    assert(cache.pages.empty() && cache.scores.empty());
    available=300;cache.adjust();
    assert(!cache.allocated && !cache.limit);
    available=2048;cache.adjust();
    std::vector<uint8_t> buf(n+8192);
    reader::piece p{42,0,n+4096,n+4096,4096,buf.data(),nullptr,0,disk.data()+17,17,n};
    cache.verify=true;
    for(int k=0;k<300;++k){
        p.offs=size_t(k)*n;p.src=disk.data()+p.offs+17;
        assert(r.submit(p.src,n));
        assert(r.fetch_ahead(p));
        assert(!std::memcmp(buf.data()+17,p.src,n));
    }
    assert(r.verified==300 && r.consumed==300 && !r.bad);
    r.fail_next=true;
    assert(r.submit(p.src,n));
    assert(r.fetch_ahead(p)); // failed speculative read falls back to the file
    assert(!std::memcmp(buf.data()+17,p.src,n) && r.consumed==300);
    put(0,1);
    assert(!r.submit(disk.data(),n)); // host hit takes precedence
    // Close with an outstanding job. The worker must exit before the handle is closed.
    assert(r.submit(p.src,n));
    std::puts("PASS forecast eviction, 8 readers, pressure, aligned read-ahead, fallback and shutdown");
}
