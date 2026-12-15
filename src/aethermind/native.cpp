// Optional native execution; reference semantics are defined in flexible.py/genome.py.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <array>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {
struct Bad {};
void fail(const char* msg) { if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError,msg); throw Bad{}; }
struct Ref {
    PyObject* p;
    explicit Ref(PyObject* v):p(v) { if (!p) throw Bad{}; }
    ~Ref(){ Py_DECREF(p); }
    Ref(const Ref&)=delete; Ref& operator=(const Ref&)=delete;
};
struct Seq {
    Ref ref;
    static PyObject* checked(PyObject* p) {
        if(!PyList_CheckExact(p) && !PyTuple_CheckExact(p)) fail("expected list or tuple");
        return PySequence_Fast(p,"expected sequence");
    }
    explicit Seq(PyObject* p):ref(checked(p)) {}
    Py_ssize_t size() const { return PySequence_Fast_GET_SIZE(ref.p); }
    PyObject* operator[](Py_ssize_t i) const { return PySequence_Fast_GET_ITEM(ref.p,i); }
};
PyObject* field(PyObject* d,const char* k) {
    if (!PyDict_Check(d)) fail("expected genome dictionary");
    PyObject* v=PyDict_GetItemString(d,k); if(!v) fail("missing genome field"); return v;
}
int integer(PyObject* p,int lo,int hi) {
    if(!PyLong_CheckExact(p)) fail("expected integer");
    long v=PyLong_AsLong(p); if(PyErr_Occurred() || v<lo || v>hi) fail("integer outside bounds");
    return static_cast<int>(v);
}
double number(PyObject* p,double bound) {
    if (!PyFloat_CheckExact(p) && !PyLong_CheckExact(p)) fail("expected number");
    double v=PyFloat_AsDouble(p);
    if(PyErr_Occurred() || !std::isfinite(v) || std::abs(v)>bound) fail("invalid numeric coefficient");
    return v;
}
using Pair=std::array<int,2>;
Pair pair(PyObject* p,int lo,int hi) {
    Seq s(p); if(s.size()!=2) fail("expected pair");
    return {integer(s[0],lo,hi),integer(s[1],lo,hi)};
}
struct Gene { int op,a,b; double wa,wb,bias; };
struct Graph { std::vector<Gene> genes; Pair out; };
Graph graph(PyObject* obj) {
    Seq ns(field(obj,"nodes")); if(ns.size()<1 || ns.size()>32) fail("invalid node count");
    Graph g; int n=static_cast<int>(ns.size());
    const char* names[]={"tanh","sum","product","gate","leak","oscillator","attention","accumulate","selfread","delta"};
    for(int i=0;i<n;++i) {
        Seq row(ns[i]); if(row.size()!=6 || !PyUnicode_Check(row[0])) fail("invalid gene");
        Py_ssize_t length=0;
        const char* name=PyUnicode_AsUTF8AndSize(row[0],&length); if(!name) throw Bad{};
        if(static_cast<Py_ssize_t>(std::strlen(name))!=length) fail("invalid operation name");
        int op=0; while(op<10 && std::strcmp(name,names[op])) ++op;
        if(op==10) fail("unknown operation");
        g.genes.push_back({op,integer(row[1],0,n+1),integer(row[2],0,n+1),
                          number(row[3],4),number(row[4],4),number(row[5],4)});
    }
    g.out=pair(field(obj,"outputs"),2,n+1);
    return g;
}
double clip(double x) { return std::max(-1.0,std::min(1.0,x)); }
using State=std::array<double,32>;
using DPair=std::array<double,2>;
DPair step(const Graph& g, State& state, DPair x) {
    State next{};
    auto read=[&](int i){return i<2?x[i]:state[i-2];};
    for(size_t i=0;i<g.genes.size();++i) {
        const auto& k=g.genes[i]; const double a=read(k.a)*k.wa,b=read(k.b)*k.wb,z=a+b+k.bias;
        double v=0,p;
        switch(k.op) {
          case 0:v=std::tanh(z);break;
          case 1:v=z;break;
          case 2:v=a*b+k.bias;break;
          case 3:v=std::tanh(a)*(1+std::tanh(b+k.bias))/2;break;
          case 4:p=(1+std::tanh(k.bias))/2;v=p*state[i]+(1-p)*std::tanh(a+b);break;
          case 5:v=std::sin(z);break;
          case 6:p=(1+std::tanh(state[i]+k.bias))/2;v=p*std::tanh(a)+(1-p)*std::tanh(b);break;
          case 7:v=state[i]+std::tanh(a+k.bias)*(1+std::tanh(b))/2;break;
          case 8:v=std::tanh(k.wa*state[g.out[0]-2]+k.wb*state[g.out[1]-2]+k.bias);break;
          case 9:v=std::tanh(z-state[i]);break;
        }
        next[i]=clip(v);
    }
    state=next; return {state[g.out[0]-2],state[g.out[1]-2]};
}
PyObject* simulate(PyObject*,PyObject* args) {
    PyObject *record,*input;
    if(!PyArg_ParseTuple(args,"OO",&record,&input)) return nullptr;
    try {
        Seq modules(field(record,"modules")), routes(field(record,"routes")),
            writes(field(record,"writes")), xs(input);
        if(modules.size()<1 || modules.size()>8 || routes.size()!=modules.size() ||
           writes.size()>8 || xs.size()>4096) fail("architecture or sequence outside bounds");
        int n=static_cast<int>(modules.size()),s=static_cast<int>(writes.size());
        int cycles=integer(field(record,"cycles"),1,8);
        Pair outputs=pair(field(record,"outputs"),0,2*n-1);
        std::vector<Graph> gs; std::vector<Pair> rs,ws;
        for(int i=0;i<n;++i) {gs.push_back(graph(modules[i]));rs.push_back(pair(routes[i],0,1+2*n+s));}
        for(int i=0;i<s;++i) ws.push_back(pair(writes[i],0,2*n-1));
        std::array<State,8> states{}; std::array<double,16> signals{};
        std::array<double,8> memory{};
        Ref result(PyList_New(xs.size()));
        for(Py_ssize_t t=0;t<xs.size();++t) {
            Seq row(xs[t]); if(row.size()!=2) fail("invalid sensory pair");
            double x=number(row[0],1),y=number(row[1],1);
            for(int c=0;c<cycles;++c) {
                std::array<double,26> bus{};bus[0]=x;bus[1]=y;
                std::copy_n(signals.begin(),2*n,bus.begin()+2);
                std::copy_n(memory.begin(),s,bus.begin()+2+2*n);
                for(int i=0;i<n;++i) {
                    auto z=step(gs[i],states[i],{bus[rs[i][0]],bus[rs[i][1]]});
                    signals[2*i]=z[0];signals[2*i+1]=z[1];
                }
            }
            for(int i=0;i<s;++i) {
                double p=std::max(0.,signals[ws[i][1]]);
                memory[i]=clip((1-p)*memory[i]+p*signals[ws[i][0]]);
            }
            PyObject* out=Py_BuildValue("(dd)",signals[outputs[0]],signals[outputs[1]]);
            if(!out) throw Bad{};
            PyList_SET_ITEM(result.p,t,out);
        }
        Py_INCREF(result.p);return result.p;
    } catch(const Bad&) { return nullptr; }
      catch(const std::bad_alloc&) { return PyErr_NoMemory(); }
      catch(...) { PyErr_SetString(PyExc_RuntimeError,"native simulation failed");return nullptr; }
}
PyMethodDef methods[]={{"simulate",simulate,METH_VARARGS,"Simulate a bounded episode from reset."},
                       {nullptr,nullptr,0,nullptr}};
PyModuleDef module={PyModuleDef_HEAD_INIT,"_native",nullptr,-1,methods};
}
PyMODINIT_FUNC PyInit__native(){return PyModule_Create(&module);}
