"""Opt-in source adapter for the b13735 llama.cpp MoE reader."""

import argparse
import hashlib
from pathlib import Path

NATIVE = Path(__file__).with_name("native")
EXPECTED = "541a29b9bf87777c337d441e816c198e6c114465ec912f4c0fa50d843fe536d7"


def patch(source: str, forecast: bool = False, *, multi: bool = False) -> str:
    """Reject other revisions, partial edits and reapplication before any write."""
    source = source.replace("\r\n", "\n")
    if hashlib.sha256(source.encode()).hexdigest() != EXPECTED:
        raise ValueError("Expected unmodified llama.cpp b13735 src/llama-moe-cache.cpp")

    def change(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError(f"Unexpected b13735 hook {old!r}")
        source = source.replace(old, new)

    def native(file):
        return (NATIVE / file).read_text(encoding="utf-8")

    forecast = forecast or multi
    header = native("ws_forecast.hpp" if forecast else "ws_moe.hpp").replace("#pragma once\n", "")
    demote = (NATIVE / "ws_demote.inc").read_text(encoding="utf-8")
    change(
        "struct moe_cache_reader {",
        header + "\nstruct moe_cache_reader {\n    ws_tier ws;\n    bool ws_decode = false;",
    )
    change(
        "const bool res = read_piece(p);",
        "const bool res = ws_decode ? ws.read(p, read_piece) : read_piece(p);",
    )
    change(
        "reader->upload(backend, uploads);\n            uploads.clear();",
        "reader->ws_decode = ids.size() <= (size_t) 8*n_expert_used;\n"
        "            reader->upload(backend, uploads);\n"
        "            reader->ws_decode = false;\n"
        "            uploads.clear();\n            reader->ws.progress();",
    )
    change(
        "        int32_t slot;\n    };\n\n    // give a slot",
        "        int32_t slot;\n        int32_t evicted=-1;\n    };\n\n    // give a slot",
    )
    key = "            key_of[s] = key;\n            slots[e]  = s;"
    change(key, "            const int32_t old_key = key_of[s];\n" + key)
    change("fills.push_back({ e, s });", "fills.push_back({ e, s, old_key });")
    hook = "        // upload the missing experts, consecutive experts"
    change(hook, demote + hook)
    if forecast:
        change("ws_tier ws;", "ws_forecast ws;")
        worker = "    void worker() {"
        change(worker, native("ws_ahead.inc") + "\n" + native("ws_trim.inc") + "\n" + worker)
        finish = "        // the backends may already be freed"
        change(finish, "        close_ahead();\n" + finish)
        change(
            "ws.read(p, read_piece)", "ws.read(p, [this](const piece &q){return fetch_ahead(q);})"
        )
        guard = "        if(reader && reader->ws.exclusive && g.host"
        change(guard, native("ws_planner.inc") + "\n" + guard)
        change("if(il==0)++r.ws.tick;", "if(il==0){++r.ws.tick;r.trim_gguf();}")
        change(
            "reader->ws.demote(src,bytes,[&]",
            "const auto age=std::max<int64_t>(0,g.lru.clock[old_il]-g.lru.last_use[fill.evicted]);\n"
            "                    const double score=double(reader->ws.tick)-double(age)+32.0*"
            "std::log2(std::max(1.0f,g.lru.crf[fill.evicted]));\n"
            "                    reader->ws.demote(src,bytes,score,[&]",
        )
        change("reader->ws.progress();", "reader->ws.progress();reader->ahead_report();")
    if multi:
        _add_multi(change, native("ws_batch.inc"))
    return source


def _add_multi(change, batch):
    """Keep normal forecast builds unchanged. Enable a Win32 queue on request."""
    close = "    void close_ahead(){"
    change(close, batch + "\n" + close)
    change(
        "        close_ahead();",
        """        close_ahead();
#ifdef _WIN32
        finish_multi();
#endif""",
    )
    change(
        "        if(!ws.async_mode)return read_piece(p);",
        """#ifdef _WIN32
        if(ws.async_mode==3)return take_multi(p);
#endif
        if(!ws.async_mode)return read_piece(p);""",
    )
    change(
        "            if(r.ws.async_mode==2){",
        """#ifdef _WIN32
            if(r.ws.async_mode==3 && g.lru.n_expert==256 && !fills.empty()){
                r.finish_multi();
                // Round-robin across gate, up, down. No speculative next-layer reads.
                for(const auto &fill:fills){
                    for(auto *w:l.experts){
                        if(!w||pins.has(w))continue;
                        const size_t n=w->nb[2];
                        r.submit_multi((const uint8_t*)w->data+fill.expert*n,n);
                    }
                }
            }else
#endif
            if(r.ws.async_mode==2){""",
    )
    # Keep one key per expert when adjacent source and destination slots happen to align.
    change(
        "while (i + n < fills.size() && fills[i + n].expert ==",
        """while (!(use_reader && reader->ws.async_mode==3 && n_tokens==1 && g.lru.n_expert==256) &&
                       i + n < fills.size() && fills[i + n].expert ==""",
    )
    change(
        "reader->ws.progress();reader->ahead_report();",
        """reader->ws.progress();reader->ahead_report();
#ifdef _WIN32
            if(reader->ws.async_mode==3){reader->finish_multi();reader->report_multi();}
#endif""",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path, help="Clean llama.cpp b13735 checkout")
    parser.add_argument("--apply", action="store_true", help="Patch one source file in place")
    parser.add_argument(
        "--forecast",
        action="store_true",
        help="Build the scored cache and optional read-ahead path for Qwen3.6",
    )
    parser.add_argument(
        "--multi",
        action="store_true",
        help="Include --forecast and the Win32 Qwen4 queue. Select it with WS_ASYNC=3.",
    )
    opts = parser.parse_args()
    file = opts.checkout / "src/llama-moe-cache.cpp"
    if file.is_symlink() or not file.is_file():
        parser.error("Provide a checkout with a regular src/llama-moe-cache.cpp file")
    original = file.read_bytes()
    try:
        result = patch(original.decode(), forecast=opts.forecast, multi=opts.multi)
    except ValueError as exc:
        parser.error(str(exc))
    if not opts.apply:
        print("Source verified. Pass --apply on a separate checkout to patch it.")
        return
    temporary = file.with_suffix(".cpp.weightstream")
    with temporary.open("x", encoding="utf-8", newline="\n") as out:
        out.write(result)
    if file.read_bytes() != original:
        parser.error(f"Source changed. Inspect {temporary} before retrying.")
    temporary.replace(file)
    print("Applied WeightStream. Build llama-server from this checkout.")


if __name__ == "__main__":
    main()
