// WeightStream host cache for llama.cpp b13735. Lives inside a single reader,
// after GPU lookup, only in small decode batches. Model mappings are immutable
// for the reader's lifetime. Each entry is keyed by exact address and payload
// length, with neither lossy compression nor changes to routing or arithmetic.
#pragma once
#include <array>
#include <atomic>
#include <mutex>
#include <memory>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <algorithm>
#include <cstdio>

struct ws_tier {
    static constexpr size_t MiB = 1u << 20;
    static constexpr size_t fan = 8, max_sets = 2048;
    struct entry {
        const uint8_t * src = nullptr;
        size_t n = 0;
        uint64_t count = 0, last = 0;
        std::unique_ptr<uint8_t[]> bytes;
    };
    struct group {
        std::mutex guard;
        std::array<entry,fan> cache;
    };
    std::unique_ptr<group[]> groups;
    size_t sets = 0, cap = 0;
    bool verify = false, exclusive = false;
    std::atomic<size_t> used{0}, limit{0}, seen{0}, hits{0}, saved{0}, checked{0}, errors{0};
    uint64_t calls = 0;
    static size_t available_mib() {
        return llama_moe_cache_mem_available()/MiB;
    }
    ws_tier() {
        const char * setting = std::getenv("WEIGHTSTREAM_HOST_MIB");
        if (!setting) return;
        cap = size_t(std::clamp(std::atoi(setting),0,4096))*MiB;
        verify = std::getenv("WEIGHTSTREAM_CHECK") != nullptr;
        exclusive = std::getenv("WEIGHTSTREAM_EVICT") != nullptr;
        if (!cap) return;
        // An expert tensor slice spans about 0.6 MiB in this model.
        sets = std::min(max_sets, std::max<size_t>(1, cap/(fan*608*1024)));
        groups.reset(new (std::nothrow) group[sets]);
        if (!groups) { sets=0;return; }
        adjust();
    }
    void adjust() {
        if (!sets) return;
        const size_t free = available_mib();
        const size_t live = used.load();
        const size_t floor = 1152;
        size_t target = live;
        if (free>floor+128) target = std::min(cap,live+(free-floor-128)*MiB);
        else if (free<floor) target = live-std::min(live,(floor-free)*MiB);
        target=target/(32*MiB)*(32*MiB);
        limit.store(target);
        // Called with all read workers idle, between upload batches.
        if (live>target) {
            for (size_t j=0;j<fan && used.load()>target;j++) {
                for(size_t i=0;i<sets && used.load()>target;i++) {
                    entry &e=groups[(i+(calls/64)%sets)%sets].cache[j];
                    if (e.n) { used.fetch_sub(e.n); e=entry{}; }
                }
            }
        }
    }
    static uint64_t mix(uint64_t a) {
        a ^= a >> 30; a *= UINT64_C(0xbf58476d1ce4e5b9);
        a ^= a >> 27; a *= UINT64_C(0x94d049bb133111eb);
        return a ^ (a >> 31);
    }
    // Called on the inference thread before the first overwrite of a valid
    // GPU slot. No CPU workers are active while the old slice is copied.
    template<typename Copy>
    void demote(const uint8_t *src, size_t n, Copy copy) {
        if (!exclusive || !sets || !limit.load() || n<65536 || n>MiB) return;
        auto &g=groups[mix((uintptr_t(src)>>5)^n)%sets];
        entry *dst=nullptr;
        for(auto &e:g.cache) {
            if(e.src==src && e.n==n) return;
            if(!dst || e.last<dst->last) dst=&e;
#ifdef WS_REUSE
            // A consumed slot owns its allocation but no longer has a key.
            if(!e.src && e.n==n) dst=&e;
#endif
        }
#ifdef WS_REUSE
        // A full cache may still have a same-size slot in this set.
        if(used.load()+n>limit.load()+dst->n) {
            entry *alt=nullptr;
            for(auto &e:g.cache) if(e.n==n && (!alt || e.last<alt->last)) alt=&e;
            if(alt) dst=alt;
        }
#endif
        if(used.load()+n>limit.load()+dst->n) return;
        if(dst->n!=n) {
            std::unique_ptr<uint8_t[]> bytes(new(std::nothrow) uint8_t[n]);
            if(!bytes) return;
            dst->bytes=std::move(bytes);
            used.fetch_sub(dst->n);used.fetch_add(n);
        }
        copy(dst->bytes.get());
        dst->src=src;dst->n=n;dst->count=1;dst->last=seen.load()+1;
    }
    template<typename Piece,typename Reader>
    bool read(const Piece &p,Reader fetch) {
        if (!sets || !limit.load() || p.n<65536 || p.n>MiB || p.skew+p.n>p.size) return fetch(p);
        const auto key = mix((uintptr_t(p.src)>>5) ^ p.n);
        auto &g=groups[key%sets];
        const uint64_t epoch=seen.fetch_add(1)+1;
        std::unique_lock<std::mutex> lock(g.guard);
        entry *victim=nullptr;
        uint64_t best=0;
        for (auto &e:g.cache) {
            if (e.src==p.src && e.n==p.n) {
                ++e.count;
                e.last=epoch;
                if (verify) {
                    if (!fetch(p)) return false;
                    if (std::memcmp(p.buf+p.skew,e.bytes.get(),p.n)) {
                        ++errors;
                        std::fprintf(stderr,"WS: verification mismatch; using original data\n");
                        if(exclusive) {used.fetch_sub(e.n);e=entry{};}
                        return true;
                    }
                    ++checked;
                }
                std::memcpy(p.buf+p.skew,e.bytes.get(),p.n);
                ++hits; saved.fetch_add(p.n);
#ifdef WS_REUSE
                if(exclusive) {e.src=nullptr;e.last=0;e.count=0;}
#else
                if(exclusive) {used.fetch_sub(e.n);e=entry{};}
#endif
                return true;
            }
#ifdef WS_REUSE
            // A vacant allocation can still have n > 0 and a zero use count.
            // Only demote chooses replacement slots for the exclusive tier.
            if (exclusive) continue;
#endif
            if (!e.src) { victim=&e;best=UINT64_MAX;continue; }
            uint64_t cost=(epoch>e.last?epoch-e.last:0)/std::min<uint64_t>(8,e.count);
            if (!victim || cost>best) { best=cost; victim=&e; }
        }
        // GPU evictions often recur only after hundreds of other reads.
        // Avoid continually replacing entries with first-time misses.
        if (exclusive || (victim->n && best < 16384)) {lock.unlock();return fetch(p);}
        const size_t inc=p.n>victim->n?p.n-victim->n:0;
        if (inc && used.fetch_add(inc)+inc>limit.load()) {
            used.fetch_sub(inc);lock.unlock();return fetch(p);
        }
        if (!fetch(p)) {used.fetch_sub(inc);return false;}
        if (victim->n!=p.n) {
            std::unique_ptr<uint8_t[]> data(new(std::nothrow) uint8_t[p.n]);
            if (!data) {used.fetch_sub(inc);return true;}
            if (victim->n>p.n) used.fetch_sub(victim->n-p.n);
            victim->bytes=std::move(data);
        }
        std::memcpy(victim->bytes.get(),p.buf+p.skew,p.n);
        victim->src=p.src;victim->n=p.n;victim->last=epoch;victim->count=1;
        return true;
    }
    void progress() {
        if (!sets) return;
        ++calls;
        if (calls%128==0) adjust();
        if (calls==1 || calls%1024==0) {
            std::fprintf(stderr,"WS: lookups=%zu hits=%zu saved_MiB=%zu checked=%zu errors=%zu live_MiB=%zu limit_MiB=%zu free_MiB=%zu\n",
              seen.load(),hits.load(),saved.load()/MiB,checked.load(),errors.load(),used.load()/MiB,limit.load()/MiB,available_mib());
        }
    }
};
