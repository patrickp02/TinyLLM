#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#ifdef __linux__
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

using Tokens = std::vector<int>;
constexpr int vocab = 16384;
constexpr int context = 1024;

struct File {
    const char* data;
    size_t size;
#ifdef __linux__
    explicit File(const char* path) {
        int fd = open(path, O_RDONLY);
        if (fd < 0) throw std::runtime_error(std::string("Cannot open ") + path);
        struct stat st{};
        if (fstat(fd, &st) || st.st_size <= 0) {
            close(fd);
            throw std::runtime_error("Invalid model file");
        }
        size = st.st_size;
        data = static_cast<const char*>(mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0));
        close(fd);
        if (data == MAP_FAILED) throw std::runtime_error("Cannot map model");
    }
    ~File() { munmap(const_cast<char*>(data), size); }
#else
    std::vector<char> bytes;
    explicit File(const char* path) {
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        if (!in) throw std::runtime_error(std::string("Cannot open ") + path);
        size = static_cast<size_t>(in.tellg());
        bytes.resize(size);
        data = bytes.data();
        in.seekg(0);
        if (!in.read(bytes.data(), size)) throw std::runtime_error("Model read failed");
    }
#endif
    File(const File&) = delete;
    File& operator=(const File&) = delete;
};

struct Reader {
    const File& file;
    size_t offset = 0;
    template<class T> const T* take(size_t count) {
        if (count > (file.size - offset) / sizeof(T)) throw std::runtime_error("Truncated export");
        auto ptr = reinterpret_cast<const T*>(file.data + offset);
        offset += count * sizeof(T);
        return ptr;
    }
    uint32_t number() {
        uint32_t n;
        std::memcpy(&n, take<char>(4), 4);
        return n;
    }
};

class Tokenizer {
    struct Merge { unsigned rank; int id; };
    std::unordered_map<unsigned, Merge> merges;
    std::array<int, 256> alphabet{};
    std::vector<std::pair<unsigned, unsigned>> ranges;

    unsigned kind(unsigned cp) const {
        auto it = std::upper_bound(ranges.begin(), ranges.end(), cp,
            [](unsigned v, const auto& item) { return v < item.first; });
        return std::prev(it)->second;
    }

    void encode_piece(const std::string& s, size_t begin, size_t end, Tokens& result) const {
        Tokens ids;
        for (size_t i = begin; i < end; ++i) ids.push_back(alphabet[(unsigned char)s[i]]);
        while (ids.size() > 1) {
            Merge best{UINT32_MAX, 0};
            size_t index = 0;
            for (size_t i = 1; i < ids.size(); ++i) {
                auto it = merges.find(ids[i-1] * vocab + ids[i]);
                if (it != merges.end() && it->second.rank < best.rank) {
                    best = it->second;
                    index = i;
                }
            }
            if (best.rank == UINT32_MAX) break;
            ids[index-1] = best.id;
            ids.erase(ids.begin() + index);
        }
        result.insert(result.end(), ids.begin(), ids.end());
    }

public:
    std::array<std::string, vocab> pieces;
    explicit Tokenizer(Reader& reader) {
        for (int i = 0; i < vocab; ++i) {
            auto len = reader.number();
            pieces[i].assign(reader.take<char>(len), len);
            if (len == 1) alphabet[(unsigned char)pieces[i][0]] = i;
        }
        if (std::find(alphabet.begin(), alphabet.end(), 0) != alphabet.end())
            throw std::runtime_error("Byte vocabulary incomplete");
        unsigned count = reader.number();
        for (unsigned i = 0; i < count; ++i) {
            auto a = reader.number(), b = reader.number(), id = reader.number();
            if (a >= vocab || b >= vocab || id >= vocab) throw std::runtime_error("Bad BPE merge");
            merges.emplace(a * vocab + b, Merge{i, static_cast<int>(id)});
        }
        count = reader.number();
        for (unsigned i = 0; i < count; ++i) {
            auto cp = reader.number();
            ranges.emplace_back(cp, reader.number());
        }
        if (ranges.empty() || ranges.front().first != 0 || !std::is_sorted(ranges.begin(), ranges.end()))
            throw std::runtime_error("Bad Unicode table");
    }

    Tokens encode(const std::string& s) const {
        if (s.size() > 32768) throw std::runtime_error("Input too long");
        std::vector<size_t> pos;
        std::vector<unsigned> types;
        for (size_t i = 0; i < s.size();) {
            pos.push_back(i);
            unsigned cp = (unsigned char)s[i++];
            if (cp >= 128) {
                int extra = cp >= 240 ? 3 : cp >= 224 ? 2 : 1;
                cp &= 63 >> extra;
                while (extra-- && i < s.size() && (s[i] & 192) == 128)
                    cp = (cp << 6) | (s[i++] & 63);
            }
            types.push_back(kind(cp));
        }
        pos.push_back(s.size());
        Tokens result;
        for (size_t i = 0; i < types.size();) {
            size_t start = i;
            if (s[pos[i]] == '\'') {
                for (auto suffix : {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"}) {
                    size_t n = std::strlen(suffix);
                    if (s.compare(pos[i], n, suffix) == 0) { i += n; break; }
                }
            }
            if (start == i) {
                if (s[pos[i]] == ' ' && i+1 < types.size() && types[i+1]) ++i;
                unsigned group = types[i++];
                while (i < types.size() && types[i] == group) ++i;
                if (!group && i < types.size() && i > start + 1) --i;
            }
            encode_piece(s, pos[start], pos[i], result);
        }
        return result;
    }

    void message(Tokens& ids, int role, const std::string& s) const {
        auto body = encode(s);
        ids.push_back(role);
        ids.insert(ids.end(), body.begin(), body.end());
        ids.push_back(6);
    }
};
