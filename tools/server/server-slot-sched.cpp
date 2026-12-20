#include "server-slot-sched.h"

#include "common.h"
#include "llama.h"
#include "log.h"

#include <algorithm>
#include <cstring>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cerrno>
#include <cstdlib>
#include <future>
#include <limits>
#endif

// Only live, process-private snapshots are eligible. No filenames, persisted
// index, or user-supplied serialized KV data are involved.
struct server_slot_file {
#if defined(__linux__)
    struct checkpoint {
        int64_t n_tokens;
        int id_task;
        llama_pos pos_min, pos_max;
        size_t tgt, dft, spec;
    };

    std::vector<checkpoint> checkpoints;
    size_t main = 0, draft = 0, bytes = 0;
    int fd = -1;
    std::future<bool> pending;
    bool ok = false;

    bool wait() {
        if (pending.valid()) {
            ok = pending.get();
        }
        return ok;
    }

    ~server_slot_file() {
        if (pending.valid()) {
            pending.wait();
        }
        if (fd >= 0) {
            close(fd);
        }
    }

    bool save(server_prompt_cache_state & entry, const std::string & dir) {
        bytes = entry.size();
        main = entry.data.main.size();
        draft = entry.data.drft.size();
        for (const auto & c : entry.prompt.checkpoints) {
            checkpoints.push_back({c->n_tokens, c->id_task, c->pos_min, c->pos_max,
                                   c->data_tgt.size(), c->data_dft.size(), c->data_spec.size()});
        }
        fd = open(dir.c_str(), O_TMPFILE | O_RDWR | O_CLOEXEC, 0600);
        if (fd < 0) {
            return false;
        }
        // The worker owns an immutable snapshot, never a slot or llama_context.
        // Check all writes before mapping, including short writes and ENOSPC.
        pending = std::async(std::launch::async,
                [file = fd, total = bytes, snapshot = std::move(entry.data), saved = std::move(entry.prompt.checkpoints)]() mutable {
            // Release large vectors when I/O completes even if nobody calls get().
            auto data = std::move(snapshot);
            auto list = std::move(saved);
            size_t pos = 0;
            auto append = [&](const auto & v) {
                size_t off = 0;
                while (off < v.size()) {
                    const ssize_t n = pwrite(file, v.data()+off, v.size()-off, pos);
                    if (n < 0 && errno == EINTR) {
                        continue;
                    }
                    if (n <= 0) {
                        return false;
                    }
                    off += n;
                    pos += n;
                }
                return true;
            };
            if (!append(data.main) || !append(data.drft)) {
                return false;
            }
            for (const auto & c : list) {
                if (!append(c->data_tgt) || !append(c->data_dft) || !append(c->data_spec)) {
                    return false;
                }
            }
            if (pos != total || fdatasync(file) != 0) {
                return false;
            }
            // Cold tier: give the kernel a chance to reclaim these pages.
            (void) posix_fadvise(file, 0, 0, POSIX_FADV_DONTNEED);
            return true;
        });
        return true;
    }

    bool read(server_slot_view & view) {
        struct stat st = {};
        if (!wait() || fstat(fd, &st) || st.st_size < 0 || size_t(st.st_size) != bytes) {
            return false;
        }
        void * ptr = mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
        if (ptr == MAP_FAILED) {
            return false;
        }
        view.mapping = std::shared_ptr<void>(ptr, [len = bytes](void * p) { munmap(p, len); });
        madvise(ptr, bytes, MADV_SEQUENTIAL);
        view.main = static_cast<const uint8_t *>(ptr);
        view.main_size = main;
        view.draft = view.main + main;
        view.draft_size = draft;
        const uint8_t * cursor = view.draft + draft;
        for (const auto & c : checkpoints) {
            auto out = std::make_shared<common_prompt_checkpoint>();
            out->n_tokens = c.n_tokens;
            out->id_task = c.id_task;
            out->pos_min = c.pos_min;
            out->pos_max = c.pos_max;
            auto copy = [&](auto & v, size_t n) {
                v.resize(n);
                if (n) {
                    memcpy(v.data(), cursor, n);
                    cursor += n;
                }
            };
            copy(out->data_tgt, c.tgt);
            copy(out->data_dft, c.dft);
            copy(out->data_spec, c.spec);
            view.checkpoints.emplace_back(std::move(out));
        }
        return cursor == view.main + bytes;
    }
#endif
};

server_prompt_cache::server_prompt_cache(int32_t limit_size_mib, size_t tokens) :
        limit_size(1024ull*1024ull*(limit_size_mib < 0 ? 0 : limit_size_mib)), limit_tokens(tokens) {
#if defined(__linux__)
    const char * dir = getenv("LLAMA_SLOT_CACHE_DIR");
    const char * mib = getenv("LLAMA_SLOT_CACHE_MIB");
    if (limit_size && dir && *dir == '/' && mib && *mib >= '1' && *mib <= '9') {
        char * end = nullptr;
        errno = 0;
        const auto n = strtoull(mib, &end, 10);
        if (!errno && !*end && n <= std::numeric_limits<size_t>::max()/(1024*1024)) {
            disk_limit = n*1024*1024;
            disk_dir = dir;
            SRV_INF("inactive slot disk cache enabled, limit %llu MiB\n", n);
        }
    }
#endif
}

bool server_prompt_cache_state::view(server_slot_view & result) const {
#if defined(__linux__)
    if (file) {
        try {
            return file->read(result);
        } catch (const std::exception &) {
            return false;
        }
    }
#endif
    result.main = data.main.data();
    result.main_size = data.main.size();
    result.draft = data.drft.data();
    result.draft_size = data.drft.size();
    return true;
}

void server_prompt_cache::evict_oldest() {
    auto hot = std::find_if(states.begin(), states.end(), [](const auto & e) { return !e.file; });
    if (hot == states.end()) {
        return;
    }
#if defined(__linux__)
    const size_t bytes = hot->size();
    if (bytes && bytes <= disk_limit) {
        // At most one additional in-flight snapshot. Bound the number of open
        // files separately, even for very short prompts.
        try {
            if (auto running = writer.lock()) {
                if (!running->wait()) {
                    SRV_WRN("%s", "inactive slot write failed, dropping the incomplete entry\n");
                    states.remove_if([&](const auto & e) { return e.file == running; });
                }
            }
            size_t used = 0, files = 0;
            for (const auto & e : states) {
                if (e.file) {
                    used += e.file->bytes;
                    ++files;
                }
            }
            while (files >= 256 || used > disk_limit - bytes) {
                auto old = std::find_if(states.begin(), states.end(), [](const auto & e) { return bool(e.file); });
                used -= old->file->bytes;
                --files;
                states.erase(old);
            }
            auto file = std::make_shared<server_slot_file>();
            if (file->save(*hot, disk_dir)) {
                hot->file = file;
                writer = file;
                SRV_TRC("queued inactive slot for disk, %zu bytes\n", bytes);
                return;
            }
        } catch (const std::exception &) {
            // Eviction remains valid if resources for the optional tier run out.
        }
        SRV_WRN("%s", "cannot save inactive slot to disk, evicting\n");
    }
#endif
    SRV_WRN(" - evicting oldest RAM entry (size = %.3f MiB)\n", hot->size() / (1024.0 * 1024.0));
    states.erase(hot);
}



//
// server_prompt
//

server_prompt_reuse server_prompt::get_reuse(int32_t n_prefix, bool has_new_tokens, int32_t n_swa, llama_pos pos_min) const {
    server_prompt_reuse res;
    res.n_past   = n_prefix;
    res.pos_next = tokens.pos_next(n_prefix);

    // the first evaluated token attends to the positions > pos_eval - n_swa, so a SWA state
    // starting at pos_eval - n_swa + 1 is enough, while a state without SWA must end before pos_eval
    const llama_pos pos_eval = res.pos_next - (has_new_tokens ? 0 : 1);

    // a state or a checkpoint is useful when its pos_min is below this threshold
    const auto pos_min_thold = std::max(0, n_swa > 0 ? pos_eval - n_swa + 2 : pos_eval);

    if (pos_min < pos_min_thold) {
        return res;
    }

    // search for a context checkpoint
    const auto it = std::find_if(
        checkpoints.rbegin(),
        checkpoints.rend(),
        [&](const auto & ckpt) {
            const auto & cur = *ckpt;
            // guarantee that a checkpoint will result in at least one token being processed [TAG_PROMPT_LOGITS]
            SRV_TRC("checking checkpoint with [%d, %d] against %d...\n", cur.pos_min, cur.pos_max, pos_min_thold);
            // workaround for [TAG_CHECKPOINTS_FIX_POS_MIN]
            if (cur.pos_max > res.pos_next) {
                return false;
            }
            return cur.pos_min < pos_min_thold || cur.pos_min == 0;
        }
    );

    if (it == checkpoints.rend()) {
        res.n_past   = 0;
        res.pos_next = 0;
        return res;
    }

    const auto & cur = **it;

    res.pos_next = std::min(res.pos_next, std::max(cur.pos_min + 1, cur.pos_max));
    res.n_past   = std::min(tokens.size_up_to_pos(res.pos_next), (size_t) cur.n_tokens);
    res.ckpt     = *it;

    return res;
}

//
// server_prompt_cache
//

size_t server_prompt_cache::size() const {
    size_t res = 0;

    for (const auto & state : states) {
        if (!state.file) { res += state.size(); }
    }

    return res;
}

size_t server_prompt_cache::n_tokens() const {
    size_t res = 0;

    for (const auto & state : states) {
        if (!state.file) { res += state.prompt.n_tokens(); }
    }

    return res;
}

server_prompt_cache_state * server_prompt_cache::alloc(const server_prompt & prompt, size_t state_size_tgt, size_t state_size_dft) {
    // first check if the current state is contained fully in the cache
    for (auto it = states.begin(); it != states.end(); ++it) {
        const int cur_lcp_len = it->prompt.tokens.get_common_prefix(prompt.tokens);

        if (cur_lcp_len == (int) prompt.tokens.size() && are_lora_equal(it->prompt.lora, prompt.lora)) {
            SRV_TRC("%s", " - prompt is already in the cache, skipping\n");
            return nullptr;
        }
    }

    // calculate checkpoints size to see if it will fit with the prompt
    size_t checkpoints_size = 0;
    for (const auto & ckpt : prompt.checkpoints) {
        checkpoints_size += ckpt->size();
    }

    const size_t state_size_new = state_size_tgt + state_size_dft + checkpoints_size;

    // skip over-limit entries to avoid disturbing the cache
    if (limit_size > 0 && state_size_new > limit_size) {
        SRV_WRN(" - prompt state size %.3f MiB exceeds cache size limit %.3f MiB, skipping\n",
                state_size_new / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
        return nullptr;
    }

    // remove any cached prompts that are fully contained in the current prompt
    for (auto it = states.begin(); it != states.end();) {
        const int len = it->prompt.tokens.get_common_prefix(prompt.tokens);

        if (len == (int) it->prompt.tokens.size() && are_lora_equal(it->prompt.lora, prompt.lora)) {
            SRV_TRC(" - removing obsolete cached prompt with length %d\n", len);

            it = states.erase(it);
        } else {
            ++it;
        }
    }

    if (limit_size > 0) {
        // make room before allocating the new vectors to avoid breaching the limit
        while (!states.empty() && size() + state_size_new > limit_size) {
            evict_oldest();
        }
    }

    common_state_data state_data_tgt;
    common_state_data state_data_dft;

    // check if we can allocate enough memory for the new state
    try {
        state_data_tgt.resize(state_size_tgt);
        state_data_dft.resize(state_size_dft);
    } catch (const std::bad_alloc & e) {
        SRV_ERR("failed to allocate memory for prompt cache state: %s\n", e.what());

        limit_size = std::max<size_t>(1, 0.4*size());

        SRV_WRN(" - cache size limit reduced to %.3f MiB\n", limit_size / (1024.0 * 1024.0));

        update();

        return nullptr;
    }

    states.push_back({
        /*.prompt =*/ {
            /*.tokens      =*/ prompt.tokens.clone(),
            /*.checkpoints =*/ prompt.checkpoints,
            /*.lora        =*/ prompt.lora,
        },
        /*.data   =*/ {
            /*.main =*/ std::move(state_data_tgt),
            /*.drft =*/ std::move(state_data_dft),
        },
        /*.file =*/ nullptr,
    });

    return &states.back();
}

std::list<server_prompt_cache_state>::const_iterator server_prompt_cache::find_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int & lcp) const {
    // a prompt made with another lora config is cleared before the new one starts, so it counts as empty
    const bool is_empty = prompt.tokens.empty() || lora_should_clear_cache(prompt.lora, lora_new);

    lcp = is_empty ? 0 : prompt.tokens.get_common_prefix(tokens_new);

    float f_keep_best = is_empty ? -1.0f : float(lcp) / prompt.tokens.size(); // empty slot: any cache entry wins
    float f_sim_best  = float(lcp) / tokens_new.size();

    SRV_TRC(" - looking for better prompt, base f_keep = %.3f, f_sim = %.3f\n", f_keep_best, f_sim_best);

    auto it_best = states.cend();

    // find the most similar cached prompt, that would also preserve the most context
    for (auto it = states.cbegin(); it != states.cend(); ++it) {
        if (lora_should_clear_cache(it->prompt.lora, lora_new)) {
            SRV_TRC("   - prompt with length %7zu, skipping, other lora config\n", it->prompt.tokens.size());
            continue;
        }

        const int lcp_cur = it->prompt.tokens.get_common_prefix(tokens_new);

        const float f_keep_cur = float(lcp_cur) / it->prompt.tokens.size();
        const float f_sim_cur  = float(lcp_cur) / tokens_new.size();

        SRV_TRC("   - prompt with length %7zu, lcp = %7d, f_keep = %.3f, f_sim = %.3f\n", it->prompt.tokens.size(), lcp_cur, f_keep_cur, f_sim_cur);

        // don't trash large prompts
        if (f_keep_cur < 0.25f) {
            continue;
        }

        if (f_keep_best < f_keep_cur && f_sim_best < f_sim_cur) {
            f_keep_best = f_keep_cur;
            f_sim_best  = f_sim_cur;
            lcp         = lcp_cur;

            it_best = it;
        }
    }

    if (it_best != states.cend()) {
        SRV_TRC(" - found better prompt with f_keep = %.3f, f_sim = %.3f\n", f_keep_best, f_sim_best);
    }

    return it_best;
}

bool server_prompt_cache::has_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new) const {
    int lcp = 0;

    return find_better(prompt, tokens_new, lora_new, lcp) != states.cend();
}

bool server_prompt_cache::load(server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot) {
    int lcp_best = 0;

    const auto it_found = find_better(prompt, tokens_new, lora_new, lcp_best);

    // an empty erase gives a mutable iterator to the same entry, its prompt is moved out below
    const auto it_best = states.erase(it_found, it_found);

    if (it_best != states.end()) {
        const int64_t t_start = ggml_time_us();

        server_slot_view view;
        if (!it_best->view(view)) {
            SRV_WRN("%s", "inactive slot file unavailable, discarding entry\n");
            states.erase(it_best);
            return false;
        }
        if (llama_state_seq_set_data_ext(ctx_tgt, view.main, view.main_size, id_slot, 0) != view.main_size) {
            SRV_ERR("failed to restore state with size %zu\n", view.main_size);
            return false;
        }
        if (view.draft_size && (!ctx_dft ||
                llama_state_seq_set_data_ext(ctx_dft, view.draft, view.draft_size, id_slot, 0) != view.draft_size)) {
            SRV_WRN("failed to restore draft state with size %zu\n", view.draft_size);
            return false;
        }
        if (view.mapping) {
            it_best->prompt.checkpoints = std::move(view.checkpoints);
            SRV_TRC("restored inactive slot via mmap, %zu bytes of model state\n", view.main_size + view.draft_size);
        }

        SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_RESTORE__\n");

        // the whole cached prompt is a prefix of the new one
        if (lcp_best == (int) it_best->prompt.tokens.size()) {
            SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_FULL_RESTORE__\n");
        }

        prompt = std::move(it_best->prompt);

        states.erase(it_best);

        SRV_TRC("slot %d: prompt cache restore took %.2f ms\n", id_slot, (ggml_time_us() - t_start) / 1000.0);
    }

    return true;
}

void server_prompt_cache::update() {
    if (limit_size > 0) {
        while (!states.empty() && size() > limit_size) {
            evict_oldest();
        }
    }

    // average size per token
    const float size_per_token = std::max<float>(1.0f, float(size()) / (std::max<size_t>(1, n_tokens())));

    // dynamically increase the token limit if it can fit in the memory limit
    const size_t limit_tokens_cur = limit_size > 0 ? std::max<size_t>(limit_tokens, limit_size/size_per_token) : limit_tokens;

    if (limit_tokens > 0) {
        while (!states.empty() && n_tokens() > limit_tokens_cur) {
            evict_oldest();
        }
    }

    SRV_TRC(" - cache state: %zu prompts, %.3f MiB (limits: %.3f MiB, %zu tokens, %zu est)\n",
            states.size(), size() / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0), limit_tokens, limit_tokens_cur);

    for (const auto & state : states) {
        if (state.file) {
            SRV_TRC("   - disk prompt with %d tokens\n", state.prompt.n_tokens());
            continue;
        }
        SRV_TRC("   - prompt %p: %7d tokens, checkpoints: %2zu, %9.3f MiB\n",
                (const void *)&state, state.prompt.n_tokens(), state.prompt.checkpoints.size(), state.size() / (1024.0 * 1024.0));
    }
}

//
// server_slot_sched
//

static std::vector<const server_slot_info *> get_free_slot_infos(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) {
    std::vector<const server_slot_info *> free_slots;
    for (const auto & slot : slots) {
        if (!slot.is_processing && slot.id != exclude_id_slot) {
            free_slots.push_back(&slot);
        }
    }

    std::stable_sort(free_slots.begin(), free_slots.end(), [](const server_slot_info * a, const server_slot_info * b) {
        if ((a->prompt->n_tokens() == 0) != (b->prompt->n_tokens() == 0)) {
            return a->prompt->n_tokens() == 0;
        }
        return a->t_last_used < b->t_last_used;
    });

    free_slots.resize(std::min(free_slots.size(), n_slots_needed));

    return free_slots;
}

std::vector<int> server_slot_sched::get_free_slots(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) const {
    std::vector<int> res;
    for (const auto * slot : get_free_slot_infos(slots, n_slots_needed, exclude_id_slot)) {
        res.push_back(slot->id);
    }

    return res;
}

server_slot_plan server_slot_sched::select(const std::vector<server_slot_info> & slots, const server_task & task, const std::vector<common_adapter_lora_info> & lora, const server_prompt_cache * prompt_cache) const {
    const server_slot_info * ret = nullptr;

    bool update_cache = false;

    // if a specific slot is requested, use it (still goes through cache update logic below)
    if (task.id_slot != -1 && !slots.empty()) {
        // note: allow id_slot to be out of bounds (wrap around)
        const int id_slot = task.id_slot % slots.size();

        for (const auto & slot : slots) {
            if (slot.id == id_slot) {
                ret = &slot;
                break;
            }
        }

        if (ret) {
            // a busy slot is returned untouched, the caller defers the task
            if (ret->is_processing) {
                return { ret->id, false };
            }

            SLT_INF(*ret, "selected slot by id (%d)\n", task.id_slot);
        }
    }

    // find the slot that has at least n% prompt similarity
    if (slot_prompt_similarity != 0.0f) {
        float f_sim_best = 0;

        for (const auto & slot : slots) {
            if (task.id_slot != -1 && slot.id != task.id_slot) {
                continue;
            }

            // skip the slot if it is not available
            if (slot.is_processing) {
                SLT_TRC(slot, " - skipping, is_processing = %d\n", slot.is_processing);
                continue;
            }

            const auto & tokens = slot.prompt->tokens;

            // skip the slot if it does not contains cached tokens
            if (tokens.empty()) {
                SLT_TRC(slot, "%s", " - skipping, slot is empty\n");
                continue;
            }

            // the task would clear this slot, its state cannot be reused with another lora config
            if (lora_should_clear_cache(slot.prompt->lora, lora)) {
                SLT_TRC(slot, "%s", " - skipping, other lora config\n");
                continue;
            }

            // fraction of the Longest Common Prefix length with respect to the input prompt length
            const size_t lcp_len = tokens.get_common_prefix(task.tokens);
            const float f_sim_cur = float(lcp_len) / task.tokens.size();

            SLT_TRC(slot, " - checking sim = %.3f (%zu/%zu) > %.3f\n", f_sim_cur, lcp_len, task.tokens.size(), slot_prompt_similarity);

            // select the current slot if the criteria match
            if (f_sim_cur > f_sim_best && f_sim_cur > slot_prompt_similarity) {
                f_sim_best = f_sim_cur;

                ret = &slot;
            }
        }

        if (ret != nullptr) {
            // empty slot: nothing to keep, avoid 0/0
            const float f_keep = ret->prompt->tokens.size() > 0 ?
                (f_sim_best*task.tokens.size()) / ret->prompt->tokens.size() : 0.0f;

            if (task.id_slot == -1) {
                SLT_INF(*ret, "selected slot by LCP similarity, f_sim_best = %.3f (> %.3f thold), f_keep = %.3f\n",
                        f_sim_best, slot_prompt_similarity, f_keep);
            }

            // if we are about to lose a large portion of the existing context - save it in the prompt cache
            if (f_keep < 0.5f) {
                update_cache = true;
            }
        }
    }

    // find an empty slot, or the one that has been least recently used
    if (ret == nullptr) {
        const auto free_slots = get_free_slot_infos(slots, 1, -1);

        if (!free_slots.empty()) {
            ret = free_slots[0];

            SLT_INF(*ret, "selected slot by LRU, n_tokens = %d, t_last = %" PRId64 "\n", ret->prompt->n_tokens(), ret->t_last_used);

            update_cache = true;
        }
    }

    if (ret == nullptr) {
        return {};
    }

    // cache prompts only for the tasks that reuse them
    if (prompt_cache == nullptr || task.is_stateless()) {
        return { ret->id, false };
    }

    // the checks above only tell if the outgoing state is worth saving
    // the cache can still hold a better start for this task, so ask it
    update_cache = update_cache || prompt_cache->has_better(*ret->prompt, task.tokens, lora);

    return { ret->id, update_cache };
}
