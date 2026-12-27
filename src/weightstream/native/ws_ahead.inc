// One bounded, aligned staging slot. Never change which expert a token uses.
    std::mutex ahead_guard;
    std::condition_variable ahead_change;
    std::thread ahead_thread;
    bool pending=false,in_flight=false,have_data=false,closing=false;
    piece plan{};
    std::unique_ptr<uint8_t[]> backing;
    uint64_t submitted=0,consumed=0,waited=0,verified=0,bad=0;
    using choice=std::array<int32_t,8>;
    std::unordered_map<uint64_t,choice> transitions;
    uint64_t last_pred=0;
    int anticipated=-1;
    void close_ahead(){
        {std::lock_guard<std::mutex> lk(ahead_guard);closing=true;}
        ahead_change.notify_all();
        if(ahead_thread.joinable())ahead_thread.join();
    }
    void worker_ahead(){
        std::unique_lock<std::mutex> lk(ahead_guard);
        for(;;){
            ahead_change.wait(lk,[this]{return closing||pending;});
            if(closing)return;
            pending=false;in_flight=true;
            piece local=plan;lk.unlock();
            bool res=read_piece(local);
            lk.lock();have_data=res;in_flight=false;
            ahead_change.notify_all();
        }
    }
    bool submit(const uint8_t *src,size_t n){
        if(!ok||!ws.limit||n>1048576||ws.contains(src,n))return false;
        const file *f=find(src,n);
        if(!f||!f->align||f->align>65536)return false;
        std::lock_guard<std::mutex> lk(ahead_guard);
        if(pending||in_flight)return false;
        if(!backing){
            backing.reset(new(std::nothrow) uint8_t[slot_size+65536]);
            if(!backing)return false;
            ahead_thread=std::thread([this]{worker_ahead();});
        }
        auto *buf=reinterpret_cast<uint8_t*>((uintptr_t(backing.get())+65535)&~uintptr_t(65535));
        const size_t addr=src-f->addr,skew=addr&(f->align-1),start=addr-skew;
        const size_t amount=GGML_PAD(skew+n,f->align);
        plan={f->fd,start,amount,std::min(amount,f->size-start),f->align,buf,nullptr,0,src,skew,n};
        have_data=false;pending=true;++submitted;ahead_change.notify_all();return true;
    }
    bool fetch_ahead(const piece &p){
        if(!ws.async_mode)return read_piece(p);
        std::unique_lock<std::mutex> lk(ahead_guard);
        if(p.src==plan.src&&p.n==plan.n&&p.fd==plan.fd&&p.offs==plan.offs){
            if(pending||in_flight)++waited;
            ahead_change.wait(lk,[this]{return !pending&&!in_flight;});
            if(have_data){
                have_data=false;
                if(ws.verify){
                    if(!read_piece(p))return false;
                    if(std::memcmp(p.buf+p.skew,plan.buf+plan.skew,p.n)){
                        ++bad;std::fprintf(stderr,"WS: verification mismatch in async read\n");return true;
                    }
                    ++verified;
                }
                std::memcpy(p.buf+p.skew,plan.buf+plan.skew,p.n);++consumed;
                return true;
            }
        }
        lk.unlock();return read_piece(p);
    }
    void ahead_report(){
        if(ws.calls%1024==0)std::fprintf(stderr,"AHEAD: issued=%llu used=%llu waited=%llu verified=%llu errors=%llu mode=%d\n",
          (unsigned long long)submitted,(unsigned long long)consumed,(unsigned long long)waited,(unsigned long long)verified,(unsigned long long)bad,ws.async_mode);
    }
