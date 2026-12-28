// Standalone Win32 regression test using only a temporary file of known bytes.
// Exercise the same batch.inc as the GPU build, including teardown with a pending read.
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <memory>
#include <cstdio>
#include <array>
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cassert>
#include <cstring>
#include <cstdint>
#include <thread>
#include <vector>
#define GGML_PAD(x,n) (((x)+(n)-1)&~((n)-1))
struct reader {
    static constexpr size_t unit=65536, length=64*unit;
    struct piece {
        HANDLE fd;size_t offs,size,n_need,align;
        uint8_t* buf;void* dst;size_t d;const uint8_t* src;size_t skew,n;
    };
    struct file { const uint8_t* addr;size_t size,align;HANDLE fd; } mapping;
    struct cache {
        size_t limit=1;
        bool verify=true;
        const uint8_t* hit=nullptr;
        int async_mode=3;size_t calls=1;
        bool contains(const uint8_t* s,size_t){return s==hit;}
    } ws;
    bool ok=true;
    const file* find(const uint8_t* p,size_t n) const {
        return p>=mapping.addr&&p+n<=mapping.addr+mapping.size?&mapping:nullptr;
    }
    static bool read_piece(const piece& p){
        std::memcpy(p.buf+p.skew,p.src,p.n);return true;
    }
    #include "../src/weightstream/native/ws_batch.inc"
};
int main(){
    std::vector<uint8_t> expected(reader::length);
    for(size_t i=0;i<expected.size();++i)expected[i]=uint8_t(i*71+i/65536+i/109);
    wchar_t d[MAX_PATH],name[MAX_PATH];
    assert(GetTempPathW(MAX_PATH,d)>0 && GetTempFileNameW(d,L"wsq",0,name));
    auto h=CreateFileW(name,GENERIC_WRITE,0,nullptr,TRUNCATE_EXISTING,FILE_ATTRIBUTE_NORMAL,nullptr);
    DWORD count=0;
    assert(h!=INVALID_HANDLE_VALUE && WriteFile(h,expected.data(),DWORD(expected.size()),&count,nullptr));
    assert(count==expected.size());CloseHandle(h);
    h=CreateFileW(name,GENERIC_READ|DELETE,0,nullptr,OPEN_EXISTING,
                  FILE_ATTRIBUTE_TEMPORARY|FILE_FLAG_DELETE_ON_CLOSE|FILE_FLAG_OVERLAPPED|FILE_FLAG_NO_BUFFERING,nullptr);
    assert(h!=INVALID_HANDLE_VALUE);
    reader r;
    r.mapping={expected.data(),expected.size(),4096,h};
    r.ws_depth=24;
    auto src=[&](size_t i){return expected.data()+i*reader::unit+19;};
    r.ws.hit=src(1);
    r.submit_multi(src(1),reader::unit);
    r.submit_multi(src(0),16);
    r.submit_multi(src(2),1048577);
    assert(!r.ws_n);
    for(int pass=0;pass<6;pass++){
        for(int i=2;i<32;++i){
            r.submit_multi(src(i),reader::unit);
            r.submit_multi(src(i),reader::unit);
        }
        assert(r.ws_n==24);
        std::vector<std::thread> workers;
        for(int w=0;w<8;w++)workers.emplace_back([&,w](){
            for(int i=w;i<24;i+=8){
                auto p=r.ws_q[i].p;
                std::vector<uint8_t> out(p.size,0);
                p.buf=out.data();
                assert(r.take_multi(p)&&std::memcmp(p.buf+p.skew,p.src,p.n)==0);
                std::memset(p.buf,0,p.size);
                assert(r.take_multi(p)&&std::memcmp(p.buf+p.skew,p.src,p.n)==0);
            }
        });
        for(auto& t:workers)t.join();
        r.finish_multi();
    }
    assert(r.multi_used==144 && r.multi_check==144 && !r.multi_bad && !r.multi_fail);
    r.submit_multi(src(9),reader::unit);
    auto p=r.ws_q[0].p;
    assert(WaitForSingleObject(r.ws_q[0].event,5000)==WAIT_OBJECT_0);
    p.buf[p.skew]^=0xff; // simulate staging corruption, leave the file untouched
    std::vector<uint8_t> recovered(p.size,0);
    p.buf=recovered.data();
    assert(r.take_multi(p) && r.multi_bad==1 && std::memcmp(p.buf+p.skew,p.src,p.n)==0);
    r.finish_multi();
    r.submit_multi(src(8),reader::unit);r.finish_multi();
    assert(!r.ws_n);
    CloseHandle(h);
    std::puts("PASS: 144 read checks, duplicates, capacity, alignment, concurrent consumers, injected corruption recovered, unfinished read drained.");
}
