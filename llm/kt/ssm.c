// Standalone check of ggml-cuda's ssm_conv_long_token_f32<false,128,2,32> through Telluda's driver API.
// usage: ./ssm <ptx>  (env TELLUDA_* selects route/device)
#include <cuda.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#define CK(x) do { CUresult r = (x); if (r) { printf("%s -> %d\n", #x, r); exit(1); } } while (0)
int main(int argc, char **argv) {
    FILE *f = fopen(argv[1], "rb"); fseek(f, 0, 2); long n = ftell(f); rewind(f);
    char *ptx = malloc(n + 1); fread(ptx, 1, n, f); ptx[n] = 0; fclose(f);
    CK(cuInit(0)); CUdevice d; CK(cuDeviceGet(&d, 0)); CUcontext c; CK(cuCtxCreate(&c, 0, d));
    CUmodule m; CK(cuModuleLoadData(&m, ptx)); CUfunction k;
    CK(cuModuleGetFunction(&k, m, "_ZL23ssm_conv_long_token_f32ILb0ELm128ELm2ELx32EEvPKfS1_S1_iiiiPfiiix"));
    const int nc = 2, nt = 64, nr = 1024, ns = 1, ncols = nc - 1 + nt;   // src0 [ncols, nr, ns], src1 [nc, nr], dst [nr, nt, ns]
    size_t n0 = (size_t)ncols * nr * ns, n1 = nc * nr, nd = (size_t)nr * nt * ns;
    float *x = malloc(n0 * 4), *w = malloc(n1 * 4), *y = malloc(nd * 4), *ref = malloc(nd * 4);
    srand(1); for (size_t i = 0; i < n0; i++) x[i] = rand() / (float)RAND_MAX - 0.5f;
    for (size_t i = 0; i < n1; i++) w[i] = rand() / (float)RAND_MAX - 0.5f;
    for (int s = 0; s < ns; s++) for (int t = 0; t < nt; t++) for (int r = 0; r < nr; r++) {
        float a = 0; for (int j = 0; j < nc; j++) a += x[(size_t)s * ncols * nr + (size_t)r * ncols + t + j] * w[r * nc + j];
        ref[(size_t)s * nt * nr + (size_t)t * nr + r] = a; }
    CUdeviceptr dx, dw, dy; CK(cuMemAlloc(&dx, n0 * 4)); CK(cuMemAlloc(&dw, n1 * 4)); CK(cuMemAlloc(&dy, nd * 4));
    CK(cuMemcpyHtoD(dx, x, n0 * 4)); CK(cuMemcpyHtoD(dw, w, n1 * 4));
    float *nanbuf = malloc(nd * 4); for (size_t i = 0; i < nd; i++) nanbuf[i] = NAN; CK(cuMemcpyHtoD(dy, nanbuf, nd * 4));
    CUdeviceptr bias = 0;
    int nb0 = 4, nb1 = ncols * 4, nb2 = ncols * nr * 4, s1nb1 = nc * 4, dnb0 = 4, dnb1 = nr * 4, dnb2 = nr * nt * 4; long long nT = nt;
    void *args[] = { &dx, &dw, &bias, &nb0, &nb1, &nb2, &s1nb1, &dy, &dnb0, &dnb1, &dnb2, &nT };
    unsigned smem = 128 * (nc - 1 + 32) * 4;
    CK(cuLaunchKernel(k, ns, (nr + 127) / 128, (nt + 31) / 32, 128, 1, 1, smem, 0, args, 0));
    CK(cuCtxSynchronize()); CK(cuMemcpyDtoH(y, dy, nd * 4));
    if (getenv("RAWOUT")) { FILE *o = fopen(getenv("RAWOUT"), "wb"); fwrite(y, 4, nd, o); fclose(o); return 0; }
    if (getenv("DBG")) { int m = getenv("DBG")[0]; int bw = 0, tot = 0;
      for (int t = 0; t < nt; t++) for (int r = 0; r < nr; r++) { float want = m == 'w' ? w[r * nc] : m == 'a' ? x[(size_t)r * ncols + t] : x[(size_t)r * ncols + t + 1];
        float got = y[(size_t)t * nr + r]; tot++; if (!(got == want)) { if (bw < 4) printf("dbg %c t=%d r=%d got %g want %g\n", m, t, r, got, want); bw++; } }
      printf("dbg %c wrong %d of %d\n", m, bw, tot); return 0; }
    int bad = 0, nanc = 0; double maxe = 0;
    for (size_t i = 0; i < nd; i++) { if (isnan(y[i])) { if (nanc < 8) printf("nan at t=%zu r=%zu\n", i / nr, i % nr); nanc++; continue; }
        double e = fabs(y[i] - ref[i]); if (e > maxe) maxe = e; if (e > 1e-4) { if (bad < 8) printf("bad t=%zu r=%zu got %g want %g\n", i / nr, i % nr, y[i], ref[i]); bad++; } }
    printf("nan %d bad %d of %zu, max err %g\n", nanc, bad, nd, maxe);
    { int h[64][8] = {0}; for (size_t i = 0; i < nd; i++) { int t = i / nr, r = i % nr; double e = fabs(y[i] - ref[i]); if (isnan(y[i]) || e > 1e-4) h[t][r / 128]++; }
      printf("badtid:"); for (int r = 0; r < 128; r++) { double e = fabs(y[r] - ref[r]); printf("%c", (isnan(y[r]) || e > 1e-4) ? 'X' : '.'); } printf("\n"); for (int t = 0; t < 0; t += 1) { printf("t%2d:", t); for (int b = 0; b < 8; b++) printf(" %3d", h[t][b]); printf("\n"); } }
    return 0;
}
