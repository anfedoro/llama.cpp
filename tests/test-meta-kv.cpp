#include "ggml-cpp.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static ggml_backend_meta_split_state kv_split(const ggml_tensor * t, void *) {
    if (t->ne[0] == 32) {
        return { GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1 };
    }
    const int64_t first = t->ne[0] / 64 * 32;
    return { GGML_BACKEND_SPLIT_AXIS_0, {first, t->ne[0] - first}, {1}, 1 };
}

static void check(ggml_backend_t backend, int width, int rows, size_t count) {
    ggml_context_ptr ctx(ggml_init({ 2*1024*1024, nullptr, true }));
    std::vector<ggml_tensor *> t;
    std::vector<size_t> offsets, sizes, pos;
    size_t bytes = 0;
    for (size_t i = 0; i < count; ++i) {
        auto * base = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_Q8_0, width, rows+3, 2);
        auto * a = ggml_view_2d(ctx.get(), base, width, rows+3, base->nb[1], (i%2)*base->nb[2]);
        t.push_back(a);
        offsets.push_back((1+i%2)*a->nb[1]);
        sizes.push_back((rows-i%2)*a->nb[1]);
        pos.push_back(bytes+13);
        bytes += sizes.back()+29;
    }
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_get_default_buffer_type(backend)));
    GGML_ASSERT(buf);
    std::vector<const ggml_tensor *> ct(t.begin(), t.end());
    std::vector<unsigned char> in(bytes, 77), out(bytes, 77), ref(ggml_nbytes(t[0]));
    for (size_t i = 0; i < count; ++i) {
        for (size_t j = 0; j < sizes[i]; ++j) {
            in[pos[i]+j] = (unsigned char) (i*37 + j*71 + (j >> 9));
        }
        ggml_backend_tensor_memset(t[i], 0, 0, ggml_nbytes(t[i]));
    }
    auto put = [&] { ggml_backend_tensor_set_n(t.data(), in.data(), offsets.data(), sizes.data(), pos.data(), count); };
    auto get = [&] { ggml_backend_tensor_get_n(ct.data(), out.data(), offsets.data(), sizes.data(), pos.data(), count); };
    put();
    for (size_t i = 0; i < count; ++i) {
        ggml_backend_tensor_get(t[i], ref.data(), 0, ref.size());
        GGML_ASSERT(!memcmp(in.data()+pos[i], ref.data()+offsets[i], sizes[i]));
        for (size_t j = 0; j < ref.size(); ++j) {
            if (j < offsets[i] || j >= offsets[i]+sizes[i]) { GGML_ASSERT(ref[j] == 0); }
        }
        in[pos[i]] ^= 0x55;
        ggml_backend_tensor_set(t[i], in.data()+pos[i], offsets[i], sizes[i]);
    }
    get();
    GGML_ASSERT(out == in);
    auto median = [](auto fn) {
        std::vector<double> times;
        for (int j = 0; j < 5; ++j) {
            auto start = std::chrono::steady_clock::now();
            fn();
            times.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-start).count());
        }
        std::sort(times.begin(), times.end());
        return times[2];
    };
    double save = median(get), restore = median(put);
    printf("width=%d rows=%d tensors=%zu MiB=%.2f save=%.3f restore=%.3f ms\n", width, rows, count, bytes/1048576.0, save, restore);
    GGML_ASSERT(out == in);
}

int main(int argc, char ** argv) {
    ggml_backend_load_all();
    auto * cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_dev_t devs[] = { cpu, cpu };
    if (argc == 3) {
        devs[0] = ggml_backend_dev_by_name(argv[1]);
        devs[1] = ggml_backend_dev_by_name(argv[2]);
    }
    GGML_ASSERT(devs[0] && devs[1]);
    ggml_backend_ptr backend(ggml_backend_dev_init(ggml_backend_meta_device(devs, 2, kv_split, nullptr), nullptr));
    GGML_ASSERT(backend);
    check(backend.get(), 32, 7, 3);
    check(backend.get(), 224, 257, 5);
    check(backend.get(), 256, 511, 26);
    if (argc == 3) {
        check(backend.get(), 256, 4096, 26);
        check(backend.get(), 256, 15521, 26);
        check(backend.get(), 1024, 2048, 16);
    }
}
