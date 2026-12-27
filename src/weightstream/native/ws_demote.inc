        if(reader && reader->ws.exclusive && g.host && n_tokens <= 8 && pil == il) {
            for(const auto &fill : fills) {
                if (fill.evicted<0) continue;
                const int old_il=g.lru.key_layer(fill.evicted);
                const int old_e=g.lru.key_expert(fill.evicted);
                if (old_il<0 || old_il>=(int)layers.size() || layers[old_il].ig!=l.ig) continue;
                const auto &prev=layers[old_il].experts;
                if(prev.size()!=l.experts.size()) continue;
                for(size_t ip=0; ip<prev.size(); ++ip) {
                    if(!prev[ip] || pins.has(prev[ip]) || prev[ip]->nb[2]!=l.experts[ip]->nb[2])continue;
                    const size_t bytes=prev[ip]->nb[2];
                    const auto *src=(const uint8_t *)prev[ip]->data+old_e*bytes;
                    reader->ws.demote(src,bytes,[&](uint8_t *dst){
                        ggml_backend_tensor_get(g.banks[ip],dst,fill.slot*bytes,bytes);
                    });
                }
            }
        }
