#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <cstddef>
extern "C" int am_abi_version() noexcept;
extern "C" int am_trace_batch(
    std::size_t,std::size_t,const int*,std::size_t,const int*,std::size_t,
    const int*,std::size_t,const double*,std::size_t,const int*,std::size_t,
    const int*,std::size_t,const int*,std::size_t,const double*,std::size_t,
    double*,std::size_t) noexcept;

void require(bool ok,const char* why) {
    if (!ok) { std::cerr<<why<<"\n"; std::exit(1); }
}
struct Case {
    std::array<int,4> h{1,0,1,1};
    std::array<int,40> s{};
    std::array<int,768> g{};
    std::array<double,768> w{};
    std::array<int,16> wr{};
    std::array<int,2> out{0,1},lens{2,2};
    std::array<double,8> in{.25,0.,.5,0.,-.25,0.,-.5,0.},trace{};
    Case() { s[0]=1;s[1]=2;s[2]=2;s[3]=0;s[4]=1;g[0]=1;w[0]=1.; }
    int call(std::size_t output_len=8,std::size_t header_len=4) {
        return am_trace_batch(1,2,h.data(),header_len,s.data(),s.size(),
            g.data(),g.size(),w.data(),w.size(),wr.data(),wr.size(),
            out.data(),out.size(),lens.data(),lens.size(),in.data(),in.size(),
            trace.data(),output_len);
    }
};
int main() {
    require(am_abi_version()==2,"ABI mismatch");
    Case good;
    require(good.call()==0,"valid batch rejected");
    for (std::size_t i=0;i<8;i+=2)
        require(good.trace[i]==good.in[i] && good.trace[i+1]==good.in[i],"sum trace incorrect");
    require(good.call(7)==12,"short trace not rejected");
    require(good.call(8,3)==10,"short header not rejected");
    Case bad;
    bad.h[0]=9;require(bad.call()!=0,"module limit");
    bad=Case{};bad.h[1]=9;require(bad.call()!=0,"slot limit");
    bad=Case{};bad.h[2]=0;require(bad.call()!=0,"cycle limit");
    bad=Case{};bad.s[3]=999;require(bad.call()!=0,"route limit");
    bad=Case{};bad.g[0]=99;require(bad.call()!=0,"operator limit");
    bad=Case{};bad.g[1]=999;require(bad.call()!=0,"gene route");
    bad=Case{};bad.w[0]=std::numeric_limits<double>::quiet_NaN();require(bad.call()!=0,"NaN coefficient");
    bad=Case{};bad.in[0]=std::numeric_limits<double>::infinity();require(bad.call()!=0,"infinite sensor");
    bad=Case{};bad.lens[0]=-1;require(bad.call()!=0,"negative length");
    bad=Case{};bad.out[0]=-1;require(bad.call()!=0,"negative output");
    // Recurrent sum reads previous node + sensor, resets independently per episode.
    good=Case{};good.g[2]=2;good.w[1]=1.;
    require(good.call()==0,"recurrent graph");
    require(good.trace[0]==.25 && good.trace[2]==.75 &&
            good.trace[4]==-.25 && good.trace[6]==-.75,"episode state leaked");
    std::mt19937 rng(8013);
    std::uniform_int_distribution<int> value(-20,80);
    for (int i=0;i<4000;++i) {
        Case c;
        switch (i%7) {
            case 0:c.h[rng()%4]=value(rng);break;
            case 1:c.s[rng()%5]=value(rng);break;
            case 2:c.g[rng()%3]=value(rng);break;
            case 3:c.w[rng()%3]=value(rng)/10.;break;
            case 4:c.out[rng()%2]=value(rng);break;
            case 5:c.in[rng()%8]=value(rng)/10.;break;
            case 6:c.lens[rng()%2]=value(rng);break;
        }
        const int status=c.call();
        require(status>=0 && status<=12,"invalid status");
        if (!status) for (double x:c.trace)
            require(std::isfinite(x) && std::abs(x)<=1.,"unbounded output");
    }
    std::cout<<"Native contract checks and 4000 descriptor mutations passed\n";
}
