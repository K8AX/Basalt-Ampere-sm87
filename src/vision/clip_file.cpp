// src/vision/clip_file.cpp - see basalt/vision/clip_file.hpp.
#include "basalt/vision/clip_file.hpp"

#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace basalt::vision {

namespace {

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (uint8_t) ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t) ((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

void dequant_q4_k(const uint8_t* src, size_t n, float* dst) {
    const size_t nb = n / 256;
    for (size_t i = 0; i < nb; ++i) {
        const uint8_t* blk = src + i * 144;
        uint16_t dh, dmh;
        std::memcpy(&dh, blk, 2);
        std::memcpy(&dmh, blk + 2, 2);
        const float d = kernels::f32_from_f16(dh);
        const float dm = kernels::f32_from_f16(dmh);
        const uint8_t* scales = blk + 4;
        const uint8_t* q = blk + 16;
        float* y = dst + i * 256;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc, m;
            get_scale_min_k4(is + 0, scales, &sc, &m);
            const float d1 = d * sc, m1 = dm * m;
            get_scale_min_k4(is + 1, scales, &sc, &m);
            const float d2 = d * sc, m2 = dm * m;
            for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l] >> 4) - m2;
            q += 32;
            is += 2;
        }
    }
}

void dequant_q6_k(const uint8_t* src, size_t n, float* dst) {
    const size_t nb = n / 256;
    for (size_t i = 0; i < nb; ++i) {
        const uint8_t* blk = src + i * 210;
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const int8_t* sc = (const int8_t*) (blk + 192);
        uint16_t dh;
        std::memcpy(&dh, blk + 208, 2);
        const float d = kernels::f32_from_f16(dh);
        float* y = dst + i * 256;
        for (int m = 0; m < 256; m += 128) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int8_t q1 = (int8_t) ((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int8_t q2 = (int8_t) ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int8_t q3 = (int8_t) ((ql[l +  0] >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int8_t q4 = (int8_t) ((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l +  0] = d * sc[is + 0] * q1;
                y[l + 32] = d * sc[is + 2] * q2;
                y[l + 64] = d * sc[is + 4] * q3;
                y[l + 96] = d * sc[is + 6] * q4;
            }
            y += 128; ql += 64; qh += 32; sc += 8;
        }
    }
}

struct Cursor {
    const uint8_t* p;
    const uint8_t* end;
    bool ok = true;
    template <class T>
    T get() {
        T v{};
        if ((size_t) (end - p) < sizeof(T)) { ok = false; return v; }
        std::memcpy(&v, p, sizeof(T));
        p += sizeof(T);
        return v;
    }
    std::string str() {
        const uint64_t n = get<uint64_t>();
        if (!ok || (uint64_t) (end - p) < n) { ok = false; return {}; }
        std::string s((const char*) p, n);
        p += n;
        return s;
    }
};

size_t scalar_size(uint32_t t) {
    switch (t) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return 0;
    }
}

MetaValue read_value(Cursor& c, uint32_t t, int depth = 0) {
    MetaValue v;
    if (depth >= 8) { c.ok = false; return v; }
    if (t == 8) { v.s = c.str(); return v; }
    if (t == 9) {
        const uint32_t et = c.get<uint32_t>();
        const uint64_t n = c.get<uint64_t>();
        if (!c.ok) return v;
        const uint64_t rem = (uint64_t) (c.end - c.p);
        if (et == 8) {
            if (n > rem / 8) { c.ok = false; return v; }
        } else if (et == 9) {
            if (n > rem / 12) { c.ok = false; return v; }
        } else {
            const size_t esz = scalar_size(et);
            if (esz == 0 || n > rem / esz) { c.ok = false; return v; }
            if (n > 4096) { c.p += (size_t) (n * esz); return v; }
        }
        if (et != 8 && et != 9) v.arr.reserve((size_t) n);
        for (uint64_t i = 0; c.ok && i < n; ++i) {
            const MetaValue e = read_value(c, et, depth + 1);
            if (e.num && n <= 4096) v.arr.push_back(e.d);
        }
        return v;
    }
    v.num = true;
    switch (t) {
        case 0: v.d = c.get<uint8_t>(); break;
        case 1: v.d = c.get<int8_t>(); break;
        case 2: v.d = c.get<uint16_t>(); break;
        case 3: v.d = c.get<int16_t>(); break;
        case 4: v.d = c.get<uint32_t>(); break;
        case 5: v.d = c.get<int32_t>(); break;
        case 6: v.d = c.get<float>(); break;
        case 7: v.d = c.get<uint8_t>(); break;
        case 10: v.d = (double) c.get<uint64_t>(); break;
        case 11: v.d = (double) c.get<int64_t>(); break;
        case 12: v.d = c.get<double>(); break;
        default: c.ok = false;
    }
    return v;
}

}  // namespace

void ClipFile::release() {
    if (map_ && !mapped_) basalt::platform::free_aligned(map_);
    mapping_.reset();
    mapped_ = false;
    map_ = nullptr;
    tensors_.clear();
    converted_.clear();
}

bool ClipFile::read(const core::FileRange& range, Metadata& kv, std::string& err, bool map_only) {
    release();
    size_ = 0;
    auto fail = [&](const std::string& msg) {
        release();
        err = msg;
        return false;
    };
    const std::string& path = range.path;
    const uint64_t offset = range.offset, file_bytes = range.size();
    uint64_t whole = 0;
    if (!platform::file_size(path, whole)) return fail("cannot open " + path);
    if (file_bytes < 32 || offset > whole || file_bytes > whole - offset || (uint64_t) (size_t) file_bytes != file_bytes)
        return fail("cannot read " + path);
    size_ = (size_t) file_bytes;
    // read whole with block-aligned unbuffered reads, so the file cache neither copies nor keeps it; a file system that
    // refuses them, and a platform with no unbuffered descriptor, is mapped instead
    if (!map_only) {
        constexpr size_t kAlign = 4096, kChunk = 16u << 20;
        const int dfd = platform::open_unbuffered(path);
        void* mem = nullptr;
        if (dfd >= 0 && offset % kAlign == 0 && size_ <= SIZE_MAX - (kAlign - 1))
            mem = basalt::platform::alloc_aligned((size_ + kAlign - 1) / kAlign * kAlign, kAlign);
        if (mem != nullptr) {
            size_t got = 0;
            while (got < size_) {
                const size_t want = std::min<size_t>(kChunk, (size_ - got + kAlign - 1) / kAlign * kAlign);
                const int64_t r = basalt::platform::pread(dfd, (uint8_t*) mem + got, want, offset + got);
                if (r <= 0) break;
                got += (size_t) r;
            }
            if (got >= size_) { map_ = mem; mapped_ = false; }
            else basalt::platform::free_aligned(mem);
        }
        if (dfd >= 0) platform::close_fd(dfd);
    }
    if (map_ == nullptr) {
        std::string why;
        platform::MapOptions window;   // only the projector's bytes: a section of a pack must not map the whole pack
        window.offset = offset;
        window.bytes = file_bytes;
        auto m = platform::MappedFile::open_ro(path, &why, window);
        if (!m) return fail("cannot map " + path);
        mapping_ = std::move(*m);
        map_ = const_cast<uint8_t*>(mapping_.data());
        mapped_ = true;
    }
    const uint8_t* base = (const uint8_t*) map_;
    Cursor c{base, base + size_};
    if (c.get<uint32_t>() != 0x46554747u) return fail(path + " is not a GGUF file");
    if (c.get<uint32_t>() != 3) return fail("unsupported GGUF version");
    const uint64_t n_tensors = c.get<uint64_t>(), n_kv = c.get<uint64_t>();
    if (!c.ok || n_kv > (uint64_t) (c.end - c.p) / 12) return fail("truncated GGUF metadata");
    uint32_t align = 32;
    for (uint64_t i = 0; c.ok && i < n_kv; ++i) {
        const std::string key = c.str();
        const uint32_t t = c.get<uint32_t>();
        kv[key] = read_value(c, t);
    }
    if (!c.ok) return fail("truncated GGUF metadata");
    if (auto it = kv.find("general.alignment"); it != kv.end()) {
        const double a = it->second.d;
        if (!it->second.num || !std::isfinite(a) || a < 1.0 || a > (double) (1u << 24) || std::floor(a) != a)
            return fail("invalid general.alignment");
        align = (uint32_t) a;
        if ((align & (align - 1u)) != 0) return fail("general.alignment must be a power of two");
    }
    if (n_tensors > (uint64_t) (c.end - c.p) / 24) return fail("truncated GGUF tensor directory");
    struct Info { std::string name; uint32_t type; std::vector<int64_t> ne; uint64_t off; };
    std::vector<Info> infos;
    infos.reserve((size_t) n_tensors);
    for (uint64_t i = 0; c.ok && i < n_tensors; ++i) {
        Info t;
        t.name = c.str();
        const uint32_t nd = c.get<uint32_t>();
        if (nd > 4) return fail("bad tensor rank");
        for (uint32_t d = 0; d < nd; ++d) {
            const uint64_t dim = c.get<uint64_t>();
            if (dim == 0 || dim > (uint64_t) INT64_MAX) return fail("bad tensor dimension");
            t.ne.push_back((int64_t) dim);
        }
        t.type = c.get<uint32_t>();
        t.off = c.get<uint64_t>();
        infos.push_back(std::move(t));
    }
    if (!c.ok) return fail("truncated GGUF tensor directory");
    const size_t hdr = (size_t) (c.p - base);
    if (hdr > size_ || (size_t) (align - 1) > SIZE_MAX - hdr) return fail("GGUF header exceeds file size");
    const size_t data0 = (hdr + align - 1) / align * align;
    if (data0 > size_) return fail("GGUF tensor data starts past the end of the file");
    const uint64_t avail = (uint64_t) (size_ - data0);
    for (auto& t : infos) {
        TensorRef r;
        r.name = t.name;
        r.type = t.type;
        r.ne = t.ne;
        uint64_t elems = 1;
        for (int64_t d : r.ne) {
            if (d <= 0 || (uint64_t) d > UINT64_MAX / elems) return fail("tensor " + t.name + " has invalid dimensions");
            elems *= (uint64_t) d;
        }
        if (t.type == 12 || t.type == 14) {
            if (elems % 256 != 0) return fail("tensor " + t.name + " size is not a multiple of 256");
            const uint64_t bsz = t.type == 12 ? 144u : 210u;
            const uint64_t nb = elems / 256;
            if (nb > avail / bsz) return fail("tensor " + t.name + " runs past the end of the file");
            r.bytes = (size_t) (nb * bsz);
        } else {
            const size_t esz = t.type == 0 ? 4 : (t.type == 1 || t.type == 30) ? 2 : 0;
            if (esz == 0) return fail("tensor " + t.name + " has an unsupported type " + std::to_string(t.type));
            if (elems > avail / esz) return fail("tensor " + t.name + " runs past the end of the file");
            r.bytes = (size_t) (elems * esz);
        }
        if (t.off > avail || (uint64_t) r.bytes > avail - t.off)
            return fail("tensor " + t.name + " runs past the end of the file");
        r.data = base + data0 + (size_t) t.off;
        tensors_[t.name] = std::move(r);
    }
    return true;
}

const TensorRef* ClipFile::find(const std::string& name) const {
    auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}

const TensorRef* ClipFile::need(const std::string& name, uint32_t type, int64_t elems, std::string& err) const {
    const TensorRef* t = find(name);
    if (!t) { err = "the projector has no tensor " + name; return nullptr; }
    if ((t->type == 1 || t->type == 12 || t->type == 14) && (type == 30 || type == 0) && t->elems() == elems) {
        std::lock_guard<std::mutex> lock(conversion_mu_);
        const auto key = std::make_pair(name, type);
        if (auto it = converted_.find(key); it != converted_.end()) return &it->second.ref;
        Converted copy;
        copy.ref = *t;
        copy.ref.type = type;
        const size_t n = (size_t) elems;
        if (t->type == 12 || t->type == 14) {
            std::vector<float> tmp;
            float* dst = nullptr;
            if (type == 0) {
                copy.f32.resize(n);
                dst = copy.f32.data();
            } else {
                tmp.resize(n);
                dst = tmp.data();
            }
            if (t->type == 12) dequant_q4_k((const uint8_t*) t->data, n, dst);
            else               dequant_q6_k((const uint8_t*) t->data, n, dst);
            if (type == 30) {
                copy.bf16.resize(n);
                for (size_t i = 0; i < n; ++i) copy.bf16[i] = kernels::bf16_from_f32(tmp[i]);
                copy.ref.data = copy.bf16.data();
                copy.ref.bytes = n * sizeof(uint16_t);
            } else {
                copy.ref.data = copy.f32.data();
                copy.ref.bytes = n * sizeof(float);
            }
        } else {
            auto read = [&](size_t i) {
                uint16_t h;
                std::memcpy(&h, (const uint8_t*) t->data + 2 * i, sizeof h);
                return kernels::f32_from_f16(h);
            };
            if (type == 30) {
                copy.bf16.resize(n);
                for (size_t i = 0; i < n; ++i) copy.bf16[i] = kernels::bf16_from_f32(read(i));
                copy.ref.data = copy.bf16.data();
            } else {
                copy.f32.resize(n);
                for (size_t i = 0; i < n; ++i) copy.f32[i] = read(i);
                copy.ref.data = copy.f32.data();
                copy.ref.bytes = n * sizeof(float);
            }
        }
        return &converted_.emplace(key, std::move(copy)).first->second.ref;
    }
    if (t->type != type || t->elems() != elems) {
        err = "tensor " + name + " has an unexpected type or size";
        return nullptr;
    }
    return t;
}

}  // namespace basalt::vision
