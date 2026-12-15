#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

#if defined(_WIN32)
#define AM_EXPORT extern "C" __declspec(dllexport)
#else
#define AM_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {
constexpr int max_modules = 8, max_nodes = 32, max_slots = 8;
constexpr int max_bus = 2 + 2 * max_modules + max_slots;
double clip(double x) noexcept { return std::max(-1.0, std::min(1.0, x)); }
bool bounded(double x, double limit) noexcept {
    return std::isfinite(x) && std::abs(x) <= limit;
}
struct Module {
    int count, offset, out0, out1, route0, route1;
};
}

AM_EXPORT int am_abi_version() noexcept { return 1; }

// Flat arrays avoid compiler-dependent struct layout. All lengths are explicit.
// Caller owns valid, disjoint buffers of the indicated lengths.
AM_EXPORT int am_trace(
    int modules, int slots, int cycles, int total,
    const int* specs, const int* genes, const double* coeff,
    const int* writes, const int* outputs,
    std::size_t steps, const double* inputs, double* trace) noexcept {
    if (modules < 1 || modules > max_modules || slots < 0 || slots > max_slots ||
        cycles < 1 || cycles > 8 || total < modules || total > modules * max_nodes ||
        steps < 1 || steps > 1048576 || !specs || !genes || !coeff ||
        !writes || !outputs || !inputs || !trace) return 1;
    const int signals = 2 * modules, bus_count = 2 + signals + slots;
    std::array<Module, max_modules> layout{};
    int offset = 0;
    for (int i = 0; i < modules; ++i) {
        const int* s = specs + 5*i;
        const int n = s[0];
        if (n < 1 || n > max_nodes || offset+n > total ||
            s[1] < 2 || s[1] >= n+2 || s[2] < 2 || s[2] >= n+2 ||
            s[3] < 0 || s[3] >= bus_count || s[4] < 0 || s[4] >= bus_count) return 2;
        layout[i] = {n, offset, s[1]-2, s[2]-2, s[3], s[4]};
        for (int j = offset; j < offset+n; ++j) {
            const int* g = genes + 3*j;
            if (g[0] < 0 || g[0] >= 10 || g[1] < 0 || g[1] >= n+2 ||
                g[2] < 0 || g[2] >= n+2) return 3;
            for (int k = 0; k < 3; ++k)
                if (!bounded(coeff[3*j+k],4.0)) return 3;
        }
        offset += n;
    }
    if (offset != total) return 2;
    for (int i = 0; i < 2*slots; ++i)
        if (writes[i] < 0 || writes[i] >= signals) return 4;
    for (int i = 0; i < 2; ++i)
        if (outputs[i] < 0 || outputs[i] >= signals) return 4;
    std::array<double, max_modules*max_nodes> state{}, next{};
    std::array<double, max_bus> bus{};
    std::array<double, 2*max_modules> current{};
    std::array<double, max_slots> memory{};
    for (std::size_t t = 0; t < steps; ++t) {
        if (!bounded(inputs[2*t],1.0) || !bounded(inputs[2*t+1],1.0)) return 5;
        bus[0] = inputs[2*t]; bus[1] = inputs[2*t+1];
        for (int k = 0; k < slots; ++k) bus[2+signals+k] = memory[k];
        for (int cycle = 0; cycle < cycles; ++cycle) {
            for (int k = 0; k < signals; ++k) bus[2+k] = current[k];
            for (int i = 0; i < modules; ++i) {
                const auto m = layout[i];
                const double x = bus[m.route0], y = bus[m.route1];
                auto read = [&](int idx) noexcept {
                    return idx == 0 ? x : idx == 1 ? y : state[m.offset+idx-2];
                };
                for (int k = 0; k < m.count; ++k) {
                    const int j = m.offset+k;
                    const int* g = genes+3*j; const double* w = coeff+3*j;
                    const double a = read(g[1])*w[0], b = read(g[2])*w[1];
                    const double z = a+b+w[2];
                    double v = 0.0, p;
                    switch (g[0]) {
                    case 0: v=std::tanh(z); break;
                    case 1: v=z; break;
                    case 2: v=a*b+w[2]; break;
                    case 3: v=std::tanh(a)*(1+std::tanh(b+w[2]))/2; break;
                    case 4: p=(1+std::tanh(w[2]))/2; v=p*state[j]+(1-p)*std::tanh(a+b); break;
                    case 5: v=std::sin(z); break;
                    case 6: p=(1+std::tanh(state[j]+w[2]))/2; v=p*std::tanh(a)+(1-p)*std::tanh(b); break;
                    case 7: v=state[j]+std::tanh(a+w[2])*(1+std::tanh(b))/2; break;
                    case 8: v=std::tanh(w[0]*state[m.offset+m.out0]+w[1]*state[m.offset+m.out1]+w[2]); break;
                    case 9: v=std::tanh(z-state[j]); break;
                    default: return 3;
                    }
                    next[j]=clip(v);
                }
                current[2*i]=next[m.offset+m.out0];
                current[2*i+1]=next[m.offset+m.out1];
            }
            std::copy_n(next.begin(), total, state.begin());
        }
        for (int k=0;k<slots;++k) {
            const double p=std::max(0.0,current[writes[2*k+1]]);
            memory[k]=clip((1-p)*memory[k]+p*current[writes[2*k]]);
        }
        trace[2*t]=current[outputs[0]];
        trace[2*t+1]=current[outputs[1]];
    }
    return 0;
}

// ABI 1 extension: padded candidate descriptors and shared episode inputs.
// Each candidate owns 40 spec ints, 768 gene ints/coefficients, 16 write
// ints and two output ints. Each episode starts from a zero state.
// The explicit lengths are checked before any buffer indexing.
AM_EXPORT int am_trace_batch(
    std::size_t candidates, std::size_t episodes,
    const int* headers, std::size_t headers_len,
    const int* specs, std::size_t specs_len,
    const int* genes, std::size_t genes_len,
    const double* coeff, std::size_t coeff_len,
    const int* writes, std::size_t writes_len,
    const int* outputs, std::size_t outputs_len,
    const int* lengths, std::size_t lengths_len,
    const double* inputs, std::size_t inputs_len,
    double* trace, std::size_t trace_len) noexcept {
    if (candidates < 1 || candidates > 32 || episodes < 1 || episodes > 512 ||
        !headers || !specs || !genes || !coeff || !writes || !outputs ||
        !lengths || !inputs || !trace ||
        headers_len != 4*candidates || specs_len != 40*candidates ||
        genes_len != 768*candidates || coeff_len != 768*candidates ||
        writes_len != 16*candidates || outputs_len != 2*candidates ||
        lengths_len != episodes) return 10;
    std::size_t steps = 0;
    for (std::size_t e=0; e<episodes; ++e) {
        if (lengths[e]<1 || lengths[e]>1048576) return 11;
        steps += static_cast<std::size_t>(lengths[e]);
        if (steps>1048576) return 11;
    }
    if (inputs_len != 2*steps || candidates*steps>1048576 ||
        trace_len != 2*candidates*steps) return 12;
    for (std::size_t c=0; c<candidates; ++c) {
        const int* h=headers+4*c;
        std::size_t offset=0;
        for (std::size_t e=0; e<episodes; ++e) {
            const auto n=static_cast<std::size_t>(lengths[e]);
            const int status=am_trace(h[0],h[1],h[2],h[3],
                specs+40*c,genes+768*c,coeff+768*c,writes+16*c,outputs+2*c,
                n,inputs+2*offset,trace+2*(c*steps+offset));
            if (status) return status;
            offset+=n;
        }
    }
    return 0;
}
