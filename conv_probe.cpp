// Compare the two Whisper tiny convolution shapes using fixed synthetic inputs.
#include <dnnl.hpp>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace dnnl;
using tag = memory::format_tag;
constexpr auto f32 = memory::data_type::f32;

void probe(int ic, int stride) {
    engine eng(engine::kind::cpu, 0);
    stream s(eng);
    const memory::dims src_dims{1, ic, 3000}, wei_dims{1, 384, ic, 3};
    const memory::dims dst_dims{1, 384, 3000 / stride};
    const memory::desc bias_md({384}, f32, tag::a);
    convolution_forward::primitive_desc pd(eng, prop_kind::forward_inference,
            algorithm::convolution_direct, {src_dims, f32, tag::any},
            {wei_dims, f32, tag::any}, bias_md, {dst_dims, f32, tag::any},
            {stride}, {0}, {1}, {1});
    std::mt19937 gen(42);
    auto input = [&](const memory::desc &plain, const memory::desc &packed) {
        memory a(plain, eng), b(packed, eng);
        auto *p = static_cast<float *>(a.get_data_handle());
        for (size_t i = 0; i < plain.get_size() / sizeof(float); ++i)
            p[i] = (int(gen() >> 8) - 8388608) / 8388608.0f;
        reorder(a, b).execute(s, a, b);
        s.wait();
        return b;
    };
    auto src = input({src_dims, f32, tag::ncw}, pd.src_desc());
    auto wei = input({wei_dims, f32, tag::goiw}, pd.weights_desc());
    auto bias = input(bias_md, pd.bias_desc());
    memory dst(pd.dst_desc(), eng), out({dst_dims, f32, tag::ncw}, eng);
    convolution_forward(pd).execute(s, {{DNNL_ARG_SRC, src},
            {DNNL_ARG_WEIGHTS, wei}, {DNNL_ARG_BIAS, bias}, {DNNL_ARG_DST, dst}});
    reorder(dst, out).execute(s, dst, out);
    s.wait();
    std::cout << ic << " channels, " << pd.impl_info_str() << '\n';
    std::ofstream file("conv-" + std::to_string(ic) + ".bin", std::ios::binary);
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file.write(static_cast<const char *>(out.get_data_handle()), out.get_desc().get_size());
}

int main() {
    probe(80, 1);
    probe(384, 2);
}
