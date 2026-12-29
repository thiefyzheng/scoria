// .scoria pack: mmap the file, parse the JSON header, upload the gpu-resident parts. See FORMAT.md.
#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace scoria {

struct GgufState;

struct Part {
    uint64_t off = 0, bytes = 0;     // relative to the data start
    const uint8_t* host = nullptr;   // into the mmap
    void* dev = nullptr;             // device copy (gpu-resident tensors, after upload)
};

struct Tensor {
    std::string name, enc, res;
    std::vector<int64_t> shape;
    std::map<std::string, Part> parts;
    double rel_err = -1;
    const Part& part(const std::string& p) const;
};

class Pack {
public:
    explicit Pack(const std::string& path);
    ~Pack();
    Pack(const Pack&) = delete;
    Pack& operator=(const Pack&) = delete;

    const Tensor& t(const std::string& name) const;
    bool has(const std::string& name) const { return tensors_.count(name) != 0; }
    const std::map<std::string, Tensor>& tensors() const { return tensors_; }
    const std::string& config_json() const { return config_; }
    uint64_t bytes(const std::string& res) const;   // total part bytes with this residency

    // Copy every gpu-resident part into one device allocation (through pinned staging buffers).
    // Returns seconds taken. Part::dev is set for each part.
    // fuse: groups of tensor names whose parts are placed back-to-back (part by part: all codes, then all scales),
    // so a group reads as one concatenated matrix. Every part but the last of a group must be 256-byte sized.
    double upload(const std::function<bool(const Tensor&)>& want = nullptr,
                  const std::vector<std::vector<std::string>>& fuse = {});
    void* device_base() const { return dev_base_; }
    bool is_gguf() const { return gguf_ != nullptr; }
    size_t pageout_gpu_files() const;

private:
    int fd_ = -1;
    uint8_t* map_ = nullptr;
    size_t map_len_ = 0;
    uint64_t data_start_ = 0;
    std::string config_;
    std::map<std::string, Tensor> tensors_;
    void* dev_base_ = nullptr;
    std::unique_ptr<GgufState> gguf_;
};

}  // namespace scoria
