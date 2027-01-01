// Device math regression independent of a model download.
#include "kernels/nano.h"
#include "nano_cpu.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <numeric>
#include <stdexcept>
#include <vector>

using Vec = std::vector<float>;

void check(hipError_t err) {
    if (err != hipSuccess) throw std::runtime_error(hipGetErrorString(err));
}

struct Device {
    float* p = nullptr;
    explicit Device(const Vec& x) {
        check(hipMalloc(&p, x.size()*sizeof(float)));
        check(hipMemcpy(p, x.data(), x.size()*sizeof(float), hipMemcpyHostToDevice));
    }
    Device(const Device&) = delete;
    ~Device() { (void)hipFree(p); }

    void compare(const Vec& expected) {
        Vec actual(expected.size());
        check(hipMemcpy(actual.data(), p, actual.size()*sizeof(float), hipMemcpyDeviceToHost));
        float worst = 0;
        for (size_t i = 0; i < actual.size(); ++i) {
            float err = std::abs(actual[i] - expected[i]);
            if (!std::isfinite(err) || err > 2e-5f) throw std::runtime_error("Nano kernel mismatch");
            worst = std::max(worst, err);
        }
        printf("max error %.8g\n", worst);
    }
};

Vec random_data(int count) {
    static std::mt19937 gen(51);
    Vec x(count);
    for (float& v : x) v = std::uniform_real_distribution<float>(-1, 1)(gen);
    return x;
}

void attention_test() {
    Vec q = random_data(4096), k = random_data(2048*256), v = random_data(2048*256), y(4096);
    Device dq(q), dk(k), dv(v), dy(y);
    for (int n : {1, 7, 9, 257, 2048}) {
        scoria::nano::attention<<<16,256>>>(dq.p, dk.p, dv.p, n, dy.p);
        check(hipGetLastError());
        for (int h = 0; h < 16; ++h) {
            std::vector<double> scores(n);
            for (int j = 0; j < n; ++j)
                for (int d = 0; d < 256; ++d)
                    scores[j] += q[h*256+d]*k[j*256+d]/16.;
            double peak = *std::max_element(scores.begin(), scores.end()), sum = 0;
            for (double& s : scores) sum += (s = std::exp(s-peak));
            for (int d = 0; d < 256; ++d) {
                double acc = 0;
                for (int j = 0; j < n; ++j) acc += scores[j]*v[256*j+d];
                y[h*256+d] = acc/sum;
            }
        }
        printf("attention %d: ", n);
        dy.compare(y);
    }
}

void recurrent_test() {
    Vec x = random_data(16896), state = random_data(24*64*128), gate = random_data(1536);
    Vec alpha = random_data(24), beta = random_data(72), dt = random_data(24), a(24, -.25f);
    Device dx(x), ds(state), dg(gate), da(alpha), db(beta), dt_gpu(dt), decay(a);
    scoria::nano::delta<<<384,128>>>(dx.p, ds.p, dg.p, da.p, db.p, dt_gpu.p, decay.p);
    check(hipGetLastError());
    auto logistic = [](float t) { return 1./(1.+std::exp(-double(t))); };
    for (int row = 0; row < 1536; ++row) {
        int h = row/64;
        double g = std::pow(1.+std::exp(double(alpha[h]+dt[h])), a[h]);
        float* s = state.data()+128*row;
        for (int d = 0; d < 128; ++d) s[d] *= g;
        for (int r = 0; r <= 3; ++r) {
            int j = 24*r+h;
            const float* p = x.data() + (r == 3 ? h : 24+j)*128;
            double dot = 0, ss = 0;
            for (int d = 0; d < 128; ++d) {
                dot += p[d]*s[d];
                ss += p[d]*p[d];
            }
            dot /= std::sqrt(ss);
            if (r == 3) gate[row] *= logistic(gate[row])*dot/std::sqrt(128.);
            else {
                double diff = logistic(beta[j])*(x[12288+j*64+row%64]-dot);
                for (int d = 0; d < 128; ++d) s[d] += p[d]*diff/std::sqrt(ss);
            }
        }
    }
    printf("recurrent state: ");
    ds.compare(state);
    printf("recurrent gate: ");
    dg.compare(gate);
}

void index_test() {
    using namespace scoria::nano;
    Device scratch(Vec(128*256+2)), out(Vec(2048));
    std::mt19937 rng(31);
    for (int n : {2049, 4097, 262144, 524288}) {
        std::vector<unsigned> keys(n);
        std::vector<int> expected(n), actual(2048);
        std::iota(expected.begin(),expected.end(),0);
        for (auto& key : keys) key = n==2049 ? 7 : n==262144 ? rng()%32 : rng();
        Device dk(Vec(n,0));
        check(hipMemcpy(dk.p,keys.data(),n*sizeof(unsigned),hipMemcpyHostToDevice));
        select_positions((unsigned*)dk.p,n,(unsigned*)scratch.p,(int*)out.p,nullptr);
        check(hipMemcpy(actual.data(),out.p,2048*sizeof(int),hipMemcpyDeviceToHost));
        std::partial_sort(expected.begin(),expected.begin()+2048,expected.end(),[&](int a,int b){
            return keys[a]==keys[b] ? a<b : keys[a]>keys[b];
        });
        expected.resize(2048);
        std::sort(expected.begin(),expected.end());
        if (actual!=expected) throw std::runtime_error("wrong sparse positions");
        printf("top 2048 of %d matched CPU sort\n",n);
    }
}

// Full-length key scan and sparse gather. The largest scores are at the
// very end of the sequence, so truncation or wrapping cannot pass this test.
__global__ void init_sparse(float* keys, float* values, int n) {
    int pos=blockIdx.x, d=threadIdx.x;
    if (d<128) keys[pos*128+d] = d==0 ? float(pos) : 0.f;
    values[pos*256+d] = pos >= n-2048 ? 0.5f : -0.5f;
}

void sparse_test(int n) {
    using namespace scoria::nano;
    Vec query(512), weights(4,0.f);
    query[0]=1; weights[0]=1;
    Device q(query), w(weights), out(Vec(4096)), zero(Vec(4096)), scores(Vec(n,0.f));
    Device work(Vec(128*256+2)), ids(Vec(2048));
    float *keys, *values;
    check(hipMalloc(&keys,(size_t)n*128*sizeof(float)));
    check(hipMalloc(&values,(size_t)n*256*sizeof(float)));
    init_sparse<<<n,256>>>(keys,values,n);
    index_score<<<(n+7)/8,256>>>(q.p,keys,w.p,n,(unsigned*)scores.p);
    select_positions((unsigned*)scores.p,n,(unsigned*)work.p,(int*)ids.p,nullptr);
    attention<<<16,256>>>(zero.p,values,values,2048,out.p,(int*)ids.p);
    printf("sparse attention at %d: ",n);
    out.compare(Vec(4096,0.5f));

    // Rewind one token, as on a rejected guess. The previous last score
    // stays in scratch and beats every valid score after reversing the sign.
    // The final wave is partial, and signed ranking must now choose the start.
    weights[0] = -1.f;
    check(hipMemcpy(w.p, weights.data(), weights.size()*sizeof(float), hipMemcpyHostToDevice));
    const int prefix = n - 1;
    index_score<<<(prefix+7)/8,256>>>(q.p,keys,w.p,prefix,(unsigned*)scores.p);
    select_positions((unsigned*)scores.p,prefix,(unsigned*)work.p,(int*)ids.p,nullptr);
    attention<<<16,256>>>(zero.p,values,values,2048,out.p,(int*)ids.p);
    check(hipGetLastError());
    printf("sparse attention after rewind to %d: ",prefix);
    out.compare(Vec(4096,-0.5f));
    std::vector<int> selected(2048);
    check(hipMemcpy(selected.data(), ids.p, selected.size()*sizeof(int), hipMemcpyDeviceToHost));
    for (int i=0; i<2048; ++i)
        if (selected[i]!=i) throw std::runtime_error("wrong sparse positions after rewind");
    check(hipFree(keys));
    check(hipFree(values));
}

// Compare multi-row launches with serial causal execution including the
// state carried into the next tile. Use a nonzero prefix and odd row count.
void tile_test() {
    using namespace scoria::nano;
    constexpr int n = 17;
    Device q(random_data(n*4096)), k(random_data(2048*256)), v(random_data(2048*256));
    Device y(Vec(n*4096)), expected(Vec(n*4096));
    Vec x = random_data(n*16896), history = random_data(3*16896);
    Vec state = random_data(24*64*128), gates = random_data(n*1536);
    Device dx(x), sx(x), dh(history), sh(history), ds(state), ss(state), dg(gates), sg(gates);
    Device filter(random_data(4*16896)), norm(random_data(1536)), alpha(random_data(n*24));
    Device beta(random_data(n*72)), dt(random_data(24)), decay(Vec(24,-.25f));
    // Every partial speculative acceptance must restore the same state
    // as stopping the scalar target at that exact prefix.
    Device prefixes_h(Vec((n-1)*history.size())), prefixes_s(Vec((n-1)*state.size()));
    Vec serial_h((n-1)*history.size()), serial_s((n-1)*state.size());
    for (int i = 0; i < n; ++i) {
        conv<<<132,128>>>(sx.p+i*16896, sh.p, filter.p);
        delta<<<384,128>>>(sx.p+i*16896, ss.p, sg.p+i*1536, alpha.p+i*24, beta.p+i*72, dt.p, decay.p);
        if (i < n-1) {
            check(hipMemcpy(serial_h.data()+i*history.size(), sh.p, history.size()*sizeof(float), hipMemcpyDeviceToHost));
            check(hipMemcpy(serial_s.data()+i*state.size(), ss.p, state.size()*sizeof(float), hipMemcpyDeviceToHost));
        }
        gate_norm<<<24,32>>>(sg.p+i*1536, norm.p);
        attention<<<16,256>>>(q.p+i*4096, k.p, v.p, 2049-n+i, expected.p+i*4096);
    }
    conv<<<132,128>>>(dx.p, dh.p, filter.p, nullptr, n, prefixes_h.p, history.size());
    delta<<<384,128>>>(dx.p, ds.p, dg.p, alpha.p, beta.p, dt.p, decay.p, nullptr, n, prefixes_s.p, state.size());
    gate_norm<<<dim3(24,n),32>>>(dg.p, norm.p);
    attention<<<dim3(16,n),256>>>(q.p, k.p, v.p, 2049-n, y.p);
    check(hipGetLastError());
    auto compare = [](Device& actual, Device& serial, size_t count) {
        Vec ref(count);
        check(hipMemcpy(ref.data(), serial.p, count*sizeof(float), hipMemcpyDeviceToHost));
        actual.compare(ref);
    };
    prefixes_h.compare(serial_h);
    prefixes_s.compare(serial_s);
    compare(dx,sx,x.size());
    compare(dh,sh,history.size());
    compare(ds,ss,state.size());
    compare(dg,sg,gates.size());
    compare(y,expected,n*4096);
}

// Exercise singleton, pair, four-row and uneven expert groups, including
// a token with no CPU work. Inputs are in token order, jobs in expert order.
void grouped_expert_test() {
    constexpr int n = 9, topk = 3, width = n*topk, hidden = 768, inter = 4096;
    constexpr int bytes = hidden*inter/32*17;
    std::vector<uint8_t> bank(3*bytes);
    std::mt19937 gen(111);
    for (size_t i = 0; i < bank.size(); ++i)
        bank[i] = i%17 ? gen() : 120 + gen()%3;
    Vec latent = random_data(n*hidden), weights = random_data(width);
    Vec scratch(width*(inter+hidden)), reference(n*hidden), actual(n*hidden,-1);
    std::vector<int> ids(width), routes;
    for (int i = 0; i < n; ++i) {
        const int count = i == 0 ? 0 : i == 1 ? 3 : i <= 3 ? 2 : 1;
        for (int j = 0; j < count; ++j) {
            ids[i*topk+j] = count-1-j;
            routes.push_back(i*topk+j);
        }
        scoria::nano_cpu_moe_avx2(bank.data(),bank.data(),latent.data()+i*hidden,
            ids.data()+i*topk,weights.data()+i*topk,count,4,scratch.data(),reference.data()+i*hidden);
    }
    std::sort(routes.begin(),routes.end(),[&](int a, int b){ return ids[a] < ids[b]; });
    scoria::nano_cpu_prefill(bank.data(),bank.data(),latent.data(),ids.data(),weights.data(),
        routes.data(),routes.size(),n,topk,4,scratch.data(),actual.data());
    for (size_t i = 0; i < actual.size(); ++i) {
        if (!std::isfinite(actual[i]) ||
            std::abs(actual[i]-reference[i]) > 1e-5f*(1+std::abs(reference[i])))
            throw std::runtime_error("grouped CPU expert mismatch");
    }
    printf("grouped CPU experts matched scalar routing\n");
}

int main() {
    grouped_expert_test();
    tile_test();
    sparse_test(262144);
    sparse_test(524288);
    index_test();
    attention_test();
    recurrent_test();
}
