#define PY_SSIZE_T_CLEAN
#define NPY_NO_DEPRECATED_API NPY_1_7_API_VERSION
#include <Python.h>
#include <numpy/arrayobject.h>
#include <stdint.h>
#include <math.h>
#include <complex.h>
#include "dawsn_api.h"
/* ABI v1.  Output is a caller-owned row-major complex128[3][3]. */
#define Q0 1.60217662e-19
#define DA 1.66053906660e-27
#define ME 9.1093837100818e-31
#define CGS_Q 4.80320427e-10
#define CLIGHT 2.99792458e10

double ive(int order, double x);
static void put(double *o,int r,int c,double complex z) {
    o[2*(r*3+c)]=creal(z);
    o[2*(r*3+c)+1]=cimag(z);
}
static double complex get(const double *o,int r,int c) {
    return o[2*(r*3+c)]+I*o[2*(r*3+c)+1];
}
static double complex zfunc(double complex x) {
    struct zfunc_term {
        double complex coefficient;
        double complex pole;
    };
    static const struct zfunc_term terms[] = {
        {1.5286514261986445e-05 + 0.0001338198102574673 * I,
         1.716400180773478 + 1.4077210296411122 * I},
        {-0.04535121664037525 + 0.21770596727006358 * I,
         1.716400180773478 - 1.4077210296411122 * I},
        {8.868862346159413e-05 + 9.518447335868001e-05 * I,
         -1.6671994586793688 + 1.390541660571995 * I},
        {-0.009161315175716632 - 0.2474253047433214 * I,
         -1.6671994586793688 - 1.390541660571995 * I},
        {0.00031896829654753906 - 0.00012225173013488797 * I,
         0.8085401388105352 + 1.4737003544066358 * I},
        {1.625988208680783 - 1.3818455149161408 * I,
         0.8085401388105352 - 1.4737003544066358 * I},
        {-0.0002441894449757977 + 0.0001708062926842305 * I,
         -0.7742194394628614 + 1.4722571763175376 * I},
        {1.5404561025083063 + 1.5857586800922299 * I,
         -0.7742194394628614 - 1.4722571763175376 * I},
        {-0.00020828998612896403 - 0.0003401290008802969 * I,
         0.014033476202404027 + 1.496503032385095 * I},
        {-4.112237248224732 - 0.17403327041934671 * I,
         0.014033476202404027 - 1.496503032385095 * I},
    };
    double complex value;

    if (cabs(x) > 10.0) {
        value = -1.0 / x - 1.0 / (2.0 * cpow(x, 3)) -
                3.0 / (4.0 * cpow(x, 5)) - 15.0 / (8.0 * cpow(x, 7)) -
                105.0 / (16.0 * cpow(x, 9));
    } else {
        value = -1.8545998915445172e-05 - 1.5661929389884643e-05 * I;
        for (int k = 0; k < 10; ++k) {
            value += terms[k].coefficient / (x - terms[k].pole);
        }
    }
    return creal(value) + I * sqrt(M_PI) * exp(-creal(x) * creal(x));
}
/* Real-argument evaluator; retain zfunc above as the original approximation. */
static double complex zfunc_dawsn(double x) {
    return -2.0 * dawsn(x) + I * sqrt(M_PI) * exp(-x*x);
}
static double om(double f) {
    return 2.*M_PI*f;
}
static double wce(double b,double f) {
    return -CGS_Q*b*1e4/(ME*1000.*CLIGHT)/om(f);
}
static double wci(double b,double f,double a,double z) {
    return CGS_Q*z*b*1e4/(a*DA*1000.*CLIGHT)/om(f);
}
static double wpesq(double ne,double f) {
    return 4.*M_PI*ne*1e-6*CGS_Q*CGS_Q/(ME*1000.)/(om(f)*om(f));
}
static double wpisq(double ni,double a,double z,double f) {
    return 4.*M_PI*ni*1e-6*(CGS_Q*z)*(CGS_Q*z)/(a*DA*1000.)/(om(f)*om(f));
}
static double vte(double t) {
    return sqrt(2.*Q0*1e10*t/(ME*1000.))/CLIGHT;
}
static double vti(double t,double a) {
    return sqrt(2.*Q0*1e10*t/(a*DA*1000.))/CLIGHT;
}
static void chi_el(double np,double nz,double ne,double te,double b,double f,int h,double complex *q) {
    double wc=wce(b,f),lam=np*np*vte(te)*vte(te)/(2*wc*wc), im=ive(h,lam)-(ive(h-1,lam)+ive(h+1,lam))/2., nin=(ive(h-1,lam)-ive(h+1,lam))/2., vt=vte(te), ze=(1.-h*wc)/(nz*vt);
    double complex zz=zfunc_dawsn(ze);
    if(nz<0)zz=creal(zz)-I*cimag(zz);
    double complex A=zz/(om(f)*nz*vt)*wpesq(ne,f)*om(f),B=CLIGHT/(om(f)*nz)*(1.+ze*zz)*wpesq(ne,f)*om(f);
    q[0]=h*nin*A;
    q[1]=-I*h*im*A;
    q[2]=q[0]+2*lam*im*A;
    q[3]=np/wc/CLIGHT*nin*B;
    q[4]=I*np/wc/CLIGHT*im*B;
    q[5]=2./CLIGHT/nz/(vt*vt)*(1.-h*wc)*ive(h,lam)*B;
}
static void chi_i(double np,double nz,double ni,double a,double zc,double ti,double b,double f,int h,double complex *q) {
    double wc=wci(b,f,a,zc),vt=vti(ti,a),lam=np*np*vt*vt/(2*wc*wc),im=ive(h,lam)-(ive(h-1,lam)+ive(h+1,lam))/2.,nin=(ive(h-1,lam)-ive(h+1,lam))/2.,ze=(1.-h*wc)/(nz*vt);
    double complex z=zfunc_dawsn(ze);
    if(nz<0)z=creal(z)-I*cimag(z);
    double complex A=z/(om(f)*nz*vt)*wpisq(ni,a,zc,f)*om(f),B=CLIGHT/(om(f)*nz)*(1.+ze*z)*wpisq(ni,a,zc,f)*om(f);
    q[0]=h*nin*A;
    q[1]=-I*h*im*A;
    q[2]=q[0]+2*lam*im*A;
    q[3]=np/wc/CLIGHT*nin*B;
    q[4]=I*np/wc/CLIGHT*im*B;
    q[5]=2./CLIGHT/nz/(vt*vt)*(1.-h*wc)*ive(h,lam)*B;
}
static void add(double *o,double complex *q,const int32_t*t,double nuc,double w) {
    double complex r[6]= {
        0
    }
    ,a[9],m[9];
    if(t[0])r[0]=q[0];
    if(t[1])r[1]=q[1];
    if(t[2])r[5]=q[5];
    if(t[3]&&t[0])r[2]=q[2];
    else if(!t[3]&&t[0])r[2]=q[0];
    else if(t[3])r[2]=q[2]-q[0];
    if(t[4])r[3]=q[3];
    if(t[5])r[4]=q[4];
    /* XY and YZ are antisymmetric: their imaginary parts are Hermitian. */
    for(int i=0;i<6;i++) {
        const int antisymmetric = (i == 1 || i == 4);
        const double complex hermitian = antisymmetric ? I*cimag(r[i]) : creal(r[i]);
        const double complex antihermitian = antisymmetric ? creal(r[i]) : I*cimag(r[i]);
        r[i] = (t[6] ? hermitian : 0.) + (t[7] ? antihermitian : 0.);
    }
    m[0]=r[0];
    m[1]=r[1];
    m[2]=r[3];
    m[3]=-r[1];
    m[4]=r[2];
    m[5]=r[4];
    m[6]=r[3];
    m[7]=-r[4];
    m[8]=r[5];
    for(int i=0;i<9;i++) {
        a[i]=I*(m[i]+conj(m[(i%3)*3+i/3]))*.5*nuc/w;
        put(o,i/3,i%3,get(o,i/3,i%3)+m[i]+a[i]);
    }
}
int petram_hot_std_v1(double w,const double*b,const double*temps,const double*dens,const double*masses,const int32_t*z,double te,double ne,double npara,double nperp,int32_t nh,const int32_t*terms,int32_t rows,int32_t eye,const double*nuc,int32_t n,double*out) {
    if(n<0||rows<n+1)return 1;
    for(int i=0;i<18;i++)out[i]=0.;
    if(eye) {
        put(out,0,0,1);
        put(out,1,1,1);
        put(out,2,2,1);
    }
    double bn=sqrt(b[0]*b[0]+b[1]*b[1]+b[2]*b[2]),f=w/(2*M_PI);
    double complex q[6];
    if(ne>0) {
        for(int j=0;j<6;j++)q[j]=0.;
        for(int h=-nh;h<=nh;h++) {
            double complex t[6];
            chi_el(nperp,npara,ne,te/1000.,bn,f,h,t);
            for(int j=0;j<6;j++)q[j]+=t[j];
        }
        add(out,q,terms,nuc[0],w);
    }
    for(int k=0;k<n;k++) {
        if(dens[k]<=0)continue;
        for(int j=0;j<6;j++)q[j]=0.;
        for(int h=-nh;h<=nh;h++) {
            double complex t[6];
            /* chi_i takes atomic mass units (Da); the public API takes kg. */
            chi_i(nperp,npara,dens[k],masses[k]/DA,z[k],temps[k]/1000.,bn,f,h,t);
            for(int j=0;j<6;j++)q[j]+=t[j];
        }
        add(out,q,terms+8*(k+1),nuc[k+1],w);
    }
    return 0;
}
static PyObject* hot_py(PyObject*s,PyObject*args) {
    double w,te,ne,np,nper;
    int nh,eye;
    PyObject *bo,*to,*do_,*mo,*zo,*tro,*no;
    if(!PyArg_ParseTuple(args,"dOOOOOddddiOiO",&w,&bo,&to,&do_,&mo,&zo,&te,&ne,&np,&nper,&nh,&tro,&eye,&no))return NULL;
    PyArrayObject*b=(PyArrayObject*)PyArray_FROM_OTF(bo,NPY_DOUBLE,NPY_ARRAY_CARRAY_RO),*t=(PyArrayObject*)PyArray_FROM_OTF(to,NPY_DOUBLE,NPY_ARRAY_CARRAY_RO),*d=(PyArrayObject*)PyArray_FROM_OTF(do_,NPY_DOUBLE,NPY_ARRAY_CARRAY_RO),*m=(PyArrayObject*)PyArray_FROM_OTF(mo,NPY_DOUBLE,NPY_ARRAY_CARRAY_RO),*z=(PyArrayObject*)PyArray_FROM_OTF(zo,NPY_INT32,NPY_ARRAY_CARRAY_RO),*tr=(PyArrayObject*)PyArray_FROM_OTF(tro,NPY_INT32,NPY_ARRAY_CARRAY_RO),*nu=(PyArrayObject*)PyArray_FROM_OTF(no,NPY_DOUBLE,NPY_ARRAY_CARRAY_RO);
    if(!b||!t||!d||!m||!z||!tr||!nu)goto fail;
    int n=PyArray_SIZE(d);
    if(PyArray_SIZE(b)!=3||PyArray_SIZE(t)!=n||PyArray_SIZE(m)!=n||PyArray_SIZE(z)!=n||PyArray_NDIM(tr)!=2||PyArray_DIM(tr,0)<n+1||PyArray_DIM(tr,1)!=8||PyArray_SIZE(nu)<n+1) {
        PyErr_SetString(PyExc_ValueError,"invalid hot-plasma array shapes");
        goto fail;
    }
    npy_intp sh[2]= {
        3,3
    }
    ;
    PyArrayObject*o=(PyArrayObject*)PyArray_ZEROS(2,sh,NPY_COMPLEX128,0);
    int rc=petram_hot_std_v1(w,PyArray_DATA(b),PyArray_DATA(t),PyArray_DATA(d),PyArray_DATA(m),PyArray_DATA(z),te,ne,np,nper,nh,PyArray_DATA(tr),PyArray_DIM(tr,0),eye,PyArray_DATA(nu),n,PyArray_DATA(o));
    Py_DECREF(b);
    Py_DECREF(t);
    Py_DECREF(d);
    Py_DECREF(m);
    Py_DECREF(z);
    Py_DECREF(tr);
    Py_DECREF(nu);
    if(rc) {
        Py_DECREF(o);
        PyErr_SetString(PyExc_ValueError,"hot native ABI failure");
        return NULL;
    }
    return(PyObject*)o;
    fail:Py_XDECREF(b);
    Py_XDECREF(t);
    Py_XDECREF(d);
    Py_XDECREF(m);
    Py_XDECREF(z);
    Py_XDECREF(tr);
    Py_XDECREF(nu);
    return NULL;
}
static PyObject*address(PyObject*s,PyObject*a) {
    return PyLong_FromVoidPtr((void*)petram_hot_std_v1);
}
static PyObject *zfunc_py(PyObject *self, PyObject *args) {
    Py_complex input;
    double complex output;

    if (!PyArg_ParseTuple(args, "D", &input)) {
        return NULL;
    }
    output = zfunc(input.real + I * input.imag);
    return PyComplex_FromDoubles(creal(output), cimag(output));
}
static PyObject *ive_py(PyObject *self, PyObject *args) {
    int order;
    double x;

    if (!PyArg_ParseTuple(args, "id", &order, &x)) {
        return NULL;
    }
    return PyFloat_FromDouble(ive(order, x));
}
static PyObject *zfunc_dawsn_py(PyObject *self, PyObject *arg) {
    double x = PyFloat_AsDouble(arg);
    if (PyErr_Occurred()) return NULL;
    double complex value = zfunc_dawsn(x);
    return PyComplex_FromDoubles(creal(value), cimag(value));
}
/* Rodrigues rotation, matching the two-stage Numba coordinate convention. */
static double dot3(const double *a, const double *b) {
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}
static void cross3(const double *a, const double *b, double *out) {
    out[0] = a[1]*b[2] - a[2]*b[1];
    out[1] = a[2]*b[0] - a[0]*b[2];
    out[2] = a[0]*b[1] - a[1]*b[0];
}
static void normalize3(double *a) {
    double norm = sqrt(dot3(a, a));
    for (int i = 0; i < 3; ++i) a[i] /= norm;
}
static void rotation_matrix(const double *a, double theta, double r[3][3]) {
    double c = cos(theta), s = sin(theta), t = 1. - c;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            r[i][j] = a[i]*a[j]*t + (i == j ? c : 0.);
    r[0][1] -= a[2]*s; r[1][0] += a[2]*s;
    r[0][2] += a[1]*s; r[2][0] -= a[1]*s;
    r[1][2] -= a[0]*s; r[2][1] += a[0]*s;
}
/* M <- R M R^T. All products are staged so input/output may alias. */
static void rotate_tensor(const double r[3][3], double *m) {
    double complex tmp[3][3] = {{0}};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < 3; ++k)
                tmp[i][j] += r[i][k]*get(m, k, j);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            double complex value = 0.;
            for (int k = 0; k < 3; ++k) value += tmp[i][k]*r[j][k];
            put(m, i, j, value);
        }
}
static void hot_rotate_v1(const double *b, const double *k, const double *m, double *out) {
    double bn[3] = {b[0], b[1], b[2]}, ez[3] = {0., 0., 1.};
    double ex[3] = {1., 0., 0.}, ax[3], ay[3], r[3][3];
    normalize3(bn);
    cross3(bn, ez, ax);
    double norm = sqrt(dot3(ax, ax));
    for (int i = 0; i < 18; ++i) out[i] = m[i];
    if (!(norm < 1e-16 && bn[2] > 0.)) {
        if (norm < 1e-16) {
            ax[0] = 1.; ax[1] = 0.; ax[2] = 0.;
            ay[0] = 0.; ay[1] = 1.; ay[2] = 0.;
        } else {
            normalize3(ax);
            cross3(ax, bn, ay);
        }
        double theta = atan2(ay[2], bn[2]);
        rotation_matrix(ax, -theta, r);
        rotate_tensor(r, out);
        for (int i = 0; i < 3; ++i) ex[i] = r[i][0];
    }
    normalize3(ex);
    /* Project K onto the plane perpendicular to the unit magnetic field. */
    const double kparallel = dot3(k, bn);
    double ka[3] = {k[0]-kparallel*bn[0], k[1]-kparallel*bn[1],
                    k[2]-kparallel*bn[2]}, kb[3];
    normalize3(ka);
    cross3(bn, ka, kb);
    double theta = atan2(dot3(ex, kb), dot3(ex, ka));
    rotation_matrix(bn, -theta, r);
    rotate_tensor(r, out);
}
static PyObject *rotation_address(PyObject *s, PyObject *a) {
    return PyLong_FromVoidPtr((void*)hot_rotate_v1);
}

static PyMethodDef methods[]= {
    {"_zfunc_dawsn", zfunc_dawsn_py, METH_O,
     "Evaluate the real-argument plasma dispersion function using Dawson's integral."},
    {"_hot_rotate_address", rotation_address, METH_NOARGS, "Return hot rotation address."},
    {
        "epsilonr_pl_hot_std",hot_py,METH_VARARGS,"Evaluate hot dielectric tensor."
    }
    , {
        "_hot_std_address",address,METH_NOARGS,"Return v1 C ABI address."
    }
    , {
        "_zfunc", zfunc_py, METH_VARARGS,
        "Evaluate the native plasma-dispersion approximation."
    }
    , {
        "_ive", ive_py, METH_VARARGS,
        "Evaluate the native exponentially scaled modified Bessel I."
    }
    , {
        NULL,NULL,0,NULL
    }
}
;
static struct PyModuleDef module= {
    PyModuleDef_HEAD_INIT,"_rf_dispersion_lkplasma_ext",NULL,-1,methods
}
;
PyMODINIT_FUNC PyInit__rf_dispersion_lkplasma_ext(void) {
    import_array();
    if (import_petram__ext__rfp__dawsn() < 0) return NULL;
    return PyModule_Create(&module);
}
