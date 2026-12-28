// WeightStream, local Qwen4 branch. Win32 overlapped reads of router-confirmed
// misses. This code runs inside moe_cache_reader. Sources remain read-only.
// Plans are immutable from dispatch to the point all upload workers finish.
#ifdef _WIN32
    struct ws_request {
        std::unique_ptr<uint8_t[]> storage;
        piece p{};
        OVERLAPPED ov{};
        HANDLE event=nullptr;
        std::atomic<bool> claimed{false};
        bool valid=false;
        ~ws_request(){ if(event)CloseHandle(event); }
    };
    static constexpr int ws_max_q=24; // 8 routed experts x 3 matrices
    std::array<ws_request,ws_max_q> ws_q;
    int ws_n=0;
    int ws_depth=[](){
        const char* v=std::getenv("WS_DEPTH");
        return v?std::clamp(std::atoi(v),1,ws_max_q):12;
    }();
    std::atomic<uint64_t> multi_used{0},multi_late{0},multi_check{0},multi_bad{0},multi_fail{0};
    uint64_t multi_sent=0,multi_batches=0;
    void finish_multi(){
        // Called by the inference thread only after all issued uploads returned.
        // No OVERLAPPED structure, buffer or handle may outlive its request.
        for(int i=0;i<ws_n;++i){
            auto &a=ws_q[i];
            if(a.valid && !a.claimed.load()){
                DWORD n=0;
                GetOverlappedResult(a.p.fd,&a.ov,&n,TRUE);
            }
            a.valid=false;
        }
        ws_n=0;
    }
    void submit_multi(const uint8_t* src,size_t n){
        if(!ok||!ws.limit||ws_n>=ws_depth||n>1048576||n<65536||ws.contains(src,n))return;
        const file *f=find(src,n);
        if(!f||!f->align||f->align>65536)return;
        for(int i=0;i<ws_n;++i)if(ws_q[i].p.src==src&&ws_q[i].p.n==n)return;
        auto &a=ws_q[ws_n];
        if(!a.storage)a.storage.reset(new(std::nothrow) uint8_t[1048576+3*65536]);
        if(!a.storage)return;
        if(!a.event)a.event=CreateEventW(nullptr,TRUE,FALSE,nullptr);
        if(!a.event||!ResetEvent(a.event))return;
        const size_t off=size_t(src-f->addr),skew=off&(f->align-1),start=off-skew;
        const size_t amount=GGML_PAD(skew+n,f->align);
        uint8_t* buf=(uint8_t*)GGML_PAD(uintptr_t(a.storage.get()),f->align);
        a.p={f->fd,start,amount,std::min(amount,f->size-start),f->align,buf,nullptr,0,src,skew,n};
        a.ov={};
        a.ov.Offset=DWORD(start); a.ov.OffsetHigh=DWORD(uint64_t(start)>>32);
        a.ov.hEvent=a.event;
        a.claimed.store(false);
        if(!ReadFile(f->fd,buf,DWORD(amount),nullptr,&a.ov)&&GetLastError()!=ERROR_IO_PENDING){
            ++multi_fail;return;
        }
        a.valid=true;
        if(!ws_n)++multi_batches;
        ++ws_n;++multi_sent;
    }
    bool take_multi(const piece& p){
        for(int i=0;i<ws_n;++i){
            auto &a=ws_q[i];
            const piece& q=a.p;
            if(!a.valid||q.src!=p.src||q.n!=p.n||q.fd!=p.fd||q.offs!=p.offs||
               q.size!=p.size||q.skew!=p.skew||p.skew+p.n>p.size||a.claimed.exchange(true))continue;
            DWORD count=0;
            if(WaitForSingleObject(a.event,0)==WAIT_TIMEOUT)++multi_late;
            if(!GetOverlappedResult(q.fd,&a.ov,&count,TRUE)||size_t(count)<q.n_need){
                ++multi_fail;return read_piece(p);
            }
            if(ws.verify){
                if(!read_piece(p))return false;
                if(std::memcmp(p.buf+p.skew,q.buf+q.skew,p.n)){
                    ++multi_bad;
                    std::fprintf(stderr,"WS: verification mismatch in multi read, using file\n");
                    return true;
                }
                ++multi_check;
            }
            std::memcpy(p.buf+p.skew,q.buf+q.skew,p.n);++multi_used;
            return true;
        }
        return read_piece(p);
    }
    void report_multi(){
        if(ws.async_mode==3 && (ws.calls==1||ws.calls%512==0))
            std::fprintf(stderr,"MULTI: sent=%llu used=%llu late=%llu checked=%llu errors=%llu fallbacks=%llu batches=%llu depth=%d\n",
                (unsigned long long)multi_sent,(unsigned long long)multi_used.load(),
                (unsigned long long)multi_late.load(),(unsigned long long)multi_check.load(),
                (unsigned long long)multi_bad.load(),(unsigned long long)multi_fail.load(),
                (unsigned long long)multi_batches,ws_depth);
    }
#endif
