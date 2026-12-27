if(reader&&g.host&&pil==il&&n_tokens==1&&ids.size()==8){
            auto &r=*reader;
            if(il==0)++r.ws.tick;
            if(r.ws.async_mode==2){
                bool started=false;
                for(const auto &fill:fills){
                    for(auto *w:l.experts){
                        if(!w||pins.has(w))continue;
                        const size_t n=w->nb[2];auto *s=(const uint8_t*)w->data+fill.expert*n;
                        if(r.submit(s,n)){started=true;break;}
                    }
                    if(started)break;
                }
            }else if(r.ws.async_mode==1){
                if(r.anticipated==il){
                    moe_cache_reader::choice current;
                    std::copy_n(ids.begin(),8,current.begin());
                    if(r.transitions.size()<131072)r.transitions[r.last_pred]=current;
                }
                r.anticipated=il+1;
                auto top=std::array<int32_t,4>{ids[0],ids[1],ids[2],ids[3]};
                std::sort(top.begin(),top.end());
                r.last_pred=uint64_t(il)+1;
                for(auto e:top)r.last_pred=r.last_pred*257+e;
                auto guess=r.transitions.find(r.last_pred);
                if(guess!=r.transitions.end()&&il+1<(int)layers.size()&&il%3==0){
                    auto &future=layers[il+1];
                    if(future.ig>=0&&future.ig<(int)groups.size()&&future.phys_il==il+1){
                        auto &fg=groups[future.ig];
                        if(fg.host&&!fg.dev.dev_newer&&fg.lru.n_expert==256&&fg.lru.slot_map[il+1]&&!future.experts.empty()){
                            const auto *w=future.experts.front();
                            if(w&&!pins.has(w)){
                                for(int e:guess->second){
                                    if(e<0||e>=256||fg.lru.slot_map[il+1][e]<fg.n_slots)continue;
                                    const size_t n=w->nb[2];
                                    if(r.submit((const uint8_t*)w->data+e*n,n))break;
                                }
                            }
                        }
                    }
                }
            }
        }
