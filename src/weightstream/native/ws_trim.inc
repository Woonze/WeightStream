bool trimmed=false;
    void trim_gguf(){
#ifdef _WIN32
        if(trimmed||!ok||!std::getenv("WS_TRIM_GGUF"))return;
        trimmed=true;
        const auto before=ws.available_mib();
        SYSTEM_INFO si; GetSystemInfo(&si);
        const size_t page=si.dwPageSize;
        struct Record { void *address; ULONG_PTR flags; };
        using Query=BOOL(WINAPI *)(HANDLE,void*,DWORD);
        auto query=reinterpret_cast<Query>(GetProcAddress(GetModuleHandleW(L"kernel32.dll"),"K32QueryWorkingSetEx"));
        if(!query||!page)return;
        size_t eligible=0,locked=0;
        std::vector<Record> batch(16384);
        for(auto &f:files){
            // Only page-aligned, file-backed, read-only GGUF mappings of this reader.
            MEMORY_BASIC_INFORMATION info{};
            if(!VirtualQuery(f.addr,&info,sizeof(info)) || info.Type!=MEM_MAPPED ||
               info.State!=MEM_COMMIT || info.Protect!=PAGE_READONLY ||
               info.BaseAddress!=f.addr || info.RegionSize<f.size)continue;
            for(size_t start=0;start+page<=f.size;){
                size_t count=std::min(batch.size(),(f.size-start)/page);
                for(size_t i=0;i<count;++i)batch[i]={const_cast<uint8_t*>(f.addr+start+i*page),0};
                if(!query(GetCurrentProcess(),batch.data(),DWORD(count*sizeof(Record))))break;
                size_t first=count;
                for(size_t i=0;i<=count;++i){
                    bool present=i<count && (batch[i].flags&1);
                    bool fixed=present && (batch[i].flags&(ULONG_PTR(1)<<22));
                    if(fixed)++locked;
                    if(present&&!fixed){
                        if(first==count)first=i;
                    }else if(first<count){
                        // Microsoft documents removal of unlocked pages from this process' working set.
                        VirtualUnlock(batch[first].address,(i-first)*page);
                        eligible+=i-first; first=count;
                    }
                }
                start+=count*page;
            }
        }
        ws.adjust();
        std::fprintf(stderr,"TRIM: eligible_MiB=%llu locked_MiB=%llu before_MiB=%llu after_MiB=%llu\n",
            (unsigned long long)(eligible*page/1048576),(unsigned long long)(locked*page/1048576),
            (unsigned long long)before,(unsigned long long)ws.available_mib());
#endif
    }
