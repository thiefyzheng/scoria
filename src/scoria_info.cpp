// scoria-info: print a pack's contents; with --upload, copy the gpu-resident parts to the device, read back a
// sample of parts and compare them with the file.
#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstring>
#include <map>
#include <vector>

#include "pack.h"

static void print_usage(FILE* f) {
    fprintf(f, "usage: scoria-info PACK [--upload] [-h|--help]\n");
}

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) {
            print_usage(stdout);
            return 0;
        }
    }
    const char* pack = nullptr;
    bool upload = false;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--upload")) {
            upload = true;
        } else if (argv[i][0] == '-') {
            fprintf(stderr, "scoria-info: unknown option '%s'\n", argv[i]);
            print_usage(stderr);
            return 2;
        } else if (!pack) {
            pack = argv[i];
        } else {
            fprintf(stderr, "scoria-info: unexpected argument '%s'\n", argv[i]);
            print_usage(stderr);
            return 2;
        }
    }
    if (!pack) {
        print_usage(stderr);
        return 2;
    }
    scoria::Pack pk(pack);
    std::map<std::string, std::pair<int, uint64_t>> by_enc;
    for (auto& [_, t] : pk.tensors()) {
        uint64_t b = 0;
        for (auto& [__, p] : t.parts) b += p.bytes;
        auto& e = by_enc[t.res + " " + t.enc];
        e.first++;
        e.second += b;
    }
    printf("%zu tensors; gpu %.2f GiB, host %.2f GiB\n", pk.tensors().size(), pk.bytes("gpu") / 1073741824.0,
           pk.bytes("host") / 1073741824.0);
    for (auto& [k, v] : by_enc) printf("  %-16s %5d tensors %9.2f MiB\n", k.c_str(), v.first, v.second / 1048576.0);

    if (upload) {
        double s = pk.upload();
        printf("upload %.2f GiB in %.2f s (%.2f GB/s, disk + PCIe)\n", pk.bytes("gpu") / 1073741824.0, s,
               pk.bytes("gpu") / s / 1e9);
        int checked = 0, bad = 0;
        std::vector<uint8_t> buf;
        int i = 0;
        for (auto& [_, t] : pk.tensors()) {
            if (t.res != "gpu" || (i++ % 37)) continue;
            for (auto& [pn, p] : t.parts) {
                buf.resize(p.bytes);
                if (hipMemcpy(buf.data(), p.dev, p.bytes, hipMemcpyDeviceToHost) != hipSuccess) { ++bad; continue; }
                bad += memcmp(buf.data(), p.host, p.bytes) != 0;
                ++checked;
            }
        }
        printf("read-back check: %d parts, %d mismatches\n", checked, bad);
        return bad ? 1 : 0;
    }
    return 0;
}
