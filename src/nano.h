#pragma once
#include <vector>

namespace scoria {
int serve_nano(const char* path, int ctx, bool (*cancel)(), bool lookup=false, const char* adapter="", bool kv_stream=false);
int run_nano(const char* path, const std::vector<int>& ids, int gen, const char* dump, bool quiet);
}
