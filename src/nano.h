#pragma once
#include <vector>

namespace scoria {
int serve_nano(const char* path, int ctx, bool (*cancel)());
int run_nano(const char* path, const std::vector<int>& ids, int gen, const char* dump, bool quiet);
}
