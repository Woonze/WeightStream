// Temporal reuse predictor for mapped expert slices, scoped to one reader.
#include <map>
#include <unordered_map>
#include <atomic>
#include <mutex>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <cmath>

struct ws_forecast {
    using bytes=std::unique_ptr<uint8_t[]>;
    using queue=std::multimap<double,const uint8_t*>;
    struct page { bytes data; size_t n; queue::iterator rank; };
    static constexpr size_t MiB=1048576;
    size_t cap=0,limit=0,allocated=0,live=0;
    bool verify=false,exclusive=true;
    int async_mode=0;
    bool predict=true;
    std::mutex guard;
    queue scores;
    std::unordered_map<const uint8_t*,page> pages;
    std::map<size_t,std::vector<bytes>> idle;
    std::atomic<size_t> seen{0},hits{0},saved{0},checked{0},errors{0};
    uint64_t calls=0,tick=0,reused=0,skips=0;
    static size_t available_mib(){return llama_moe_cache_mem_available()/MiB;}
    ws_forecast(){
        auto opt=[](const char *name,int val){ const auto *s=std::getenv(name);return s?std::atoi(s):val; };
        cap=size_t(std::clamp(opt("WEIGHTSTREAM_HOST_MIB",0),0,5632))*MiB;
        verify=opt("WEIGHTSTREAM_CHECK",0)>0;
        async_mode=opt("WS_ASYNC",0);
        predict=opt("WS_FORECAST",1)>0;
        pages.reserve(8500);adjust();
    }
    void recycle(size_t n,bytes b){
        auto &v=idle[n];
        if(v.size()<24)v.emplace_back(std::move(b));
        else allocated-=n;
    }
    bool discard_idle(){
        for(auto &node:idle)if(!node.second.empty()){
            node.second.pop_back();allocated-=node.first;return true;
        }
        return false;
    }
    bytes evict(size_t prefer){
        auto it=scores.begin();
        auto obj=pages.find(it->second);
        bytes b=std::move(obj->second.data);
        size_t n=obj->second.n;live-=n;
        scores.erase(it);pages.erase(obj);
        if(n==prefer)return b;
        allocated-=n;return {};
    }
    void adjust(){
        const auto free=available_mib();
        size_t target=allocated;
        if(free>1280)target=std::min(cap,allocated+(free-1280)*MiB);
        else if(free<1152)target-=std::min(allocated,(1152-free)*MiB);
        else target=std::min(cap,limit);
        limit=target/(32*MiB)*(32*MiB);
        while(allocated>limit){
            if(!discard_idle()){if(scores.empty())break;evict(0);}
        }
    }
    bool contains(const uint8_t *src,size_t n)const{
        auto i=pages.find(src);return i!=pages.end()&&i->second.n==n;
    }
    // Called with workers idle. All priorities use the same local time origin.
    template<typename Copy>
    void demote(const uint8_t *src,size_t n,double score,Copy copy){
        if(!limit||n<65536||n>MiB||pages.count(src))return;
        if(!predict)score=double(tick);
        bytes b;
        auto &v=idle[n];
        if(!v.empty()){b=std::move(v.back());v.pop_back();++reused;}
        while(!b&&allocated+n>limit){
            if(discard_idle())continue;
            if(scores.empty()||scores.begin()->first>score){++skips;return;}
            b=evict(n);if(b)++reused;
        }
        if(!b){b.reset(new(std::nothrow) uint8_t[n]);if(!b)return;allocated+=n;}
        copy(b.get());
        pages.emplace(src,page{std::move(b),n,scores.emplace(score,src)});live+=n;
    }
    template<typename Piece,typename Reader>
    bool read(const Piece &p,Reader fetch){
        if(!limit||p.n<65536||p.n>MiB||p.skew+p.n>p.size)return fetch(p);
        ++seen;
        bytes b;
        {
            std::lock_guard<std::mutex> lock(guard);
            auto it=pages.find(p.src);
            if(it!=pages.end()&&it->second.n==p.n){
                b=std::move(it->second.data);
                scores.erase(it->second.rank);pages.erase(it);live-=p.n;
            }
        }
        if(!b)return fetch(p);
        bool ok=true,match=true;
        if(verify){
            ok=fetch(p);
            if(ok){
                match=!std::memcmp(p.buf+p.skew,b.get(),p.n);
                if(match)++checked;
                else {++errors;std::fprintf(stderr,"WS: verification mismatch; keeping original data\n");}
            }
        }
        if(ok&&match){
            std::memcpy(p.buf+p.skew,b.get(),p.n);++hits;saved+=p.n;
        }
        {std::lock_guard<std::mutex> lock(guard);recycle(p.n,std::move(b));}
        return ok;
    }
    void progress(){
        if(!cap)return;
        ++calls;
        if(calls%128==0)adjust();
        if(calls==1||calls%1024==0){
            std::fprintf(stderr,"WS: lookups=%zu hits=%zu saved_MiB=%zu checked=%zu errors=%zu live_MiB=%zu limit_MiB=%zu free_MiB=%zu recycled=%llu skipped=%llu\n",seen.load(),hits.load(),saved.load()/MiB,checked.load(),errors.load(),live/MiB,limit/MiB,available_mib(),(unsigned long long)reused,(unsigned long long)skips);
        }
    }
};
