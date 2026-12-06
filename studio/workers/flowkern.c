/* The material flow's per-step inner loops in C (studio/workers/ckernel.py compiles this with the system's C compiler
 * on first use and loads it with ctypes; without a compiler the numpy code in flow.py runs instead and gives the same
 * results, tests/test_flow.py compares them).
 *
 * traction(): MuJoCo's contacts grouped by (parcel, conveyor), the parcels a machine pushes, the conveyor each parcel
 * touches most; then for the parcels whose main conveyor is kinematic (and not pushed) the kinematic traction of
 * flow.Flow._kinematic_many: the surface velocity of its conveyors weighted by their shares of its contacts, eased in
 * over their catch-up time, turned with a curve, upright. The (parcel, conveyor, contacts) pairs, sorted by parcel then
 * conveyor, and the parcels left to the friction traction go back to Python.
 *
 * Conveyor kinds: 0 straight (velocity speed * dir, world x y), 1 curved (turn rate w = speed * coef about its centre
 * t, R its frame: v = R [-w ly, w lx, 0] at the local point l = R^T (x - t)), 2 other (a wheel sorter: per wheel,
 * Python's). A kinematic parcel on a kind-2 conveyor: nothing is changed, the return value 1 asks for the numpy path.
 */
#include <stdint.h>
#include <string.h>

#define SLOTS 8 /* conveyors a parcel touches at once, at most (more are left out: its share goes to the others) */

typedef struct {
    int32_t n;
    int32_t u[SLOTS];
    int32_t c[SLOTS];
} Touch;

static void sort_ints(int32_t* a, int n) { /* insertion sort: the lists are short or nearly sorted */
    for (int i = 1; i < n; ++i) {
        int32_t v = a[i];
        int j = i - 1;
        while (j >= 0 && a[j] > v) { a[j + 1] = a[j]; --j; }
        a[j + 1] = v;
    }
}

static void add(Touch* t, int32_t u) {
    for (int k = 0; k < t->n; ++k)
        if (t->u[k] == u) { t->c[k]++; return; }
    if (t->n < SLOTS) { t->u[t->n] = u; t->c[t->n] = 1; t->n++; }
}

/* work: np Touch structs, all n == 0 on entry (left so); touched: np ints of scratch; pushed: np bytes, zero on entry
 * (left set for the pushed parcels: the caller clears them). Returns 0, 1 (a kinematic parcel on a kind-2 conveyor:
 * nothing changed), or -1 (more pairs than cap). */
int traction(int ncon, const int32_t* geom, int geom_stride,
             const int32_t* parcel_of, const int32_t* surface_unit, const uint8_t* machine,
             const int32_t* ukind, const uint8_t* ukin, const double* speed, const double* udir, const double* ucoef,
             const double* ucatch, const double* uR, const double* ut,
             const int32_t* p_v, const int32_t* p_body,
             double* qvel, const double* xmat, const double* xipos, double dt,
             Touch* work, int32_t* touched, uint8_t* pushed,
             int32_t cap, int32_t* out_pp, int32_t* out_uu, int32_t* out_cnt, int32_t* out_npairs,
             int32_t* out_fri, int32_t* out_nfri, int32_t* out_npushed) {
    int nt = 0, npushed = 0;
    for (int c = 0; c < ncon; ++c) {
        const int32_t g1 = geom[c * geom_stride], g2 = geom[c * geom_stride + 1];
        for (int side = 0; side < 2; ++side) {
            const int32_t gp = side ? g2 : g1, go = side ? g1 : g2;
            const int32_t p = parcel_of[gp];
            if (p < 0) continue;
            if (machine[go] && !pushed[p]) { pushed[p] = 1; npushed++; }
            const int32_t u = surface_unit[go];
            if (u < 0) continue;
            if (work[p].n == 0) touched[nt++] = p;
            add(&work[p], u);
        }
    }
    sort_ints(touched, nt);
    int ret = 0, npairs = 0, nfri = 0;
    /* pass 1: the pairs out, each parcel's main conveyor, a kind-2 conveyor under a kinematic parcel */
    for (int i = 0; i < nt; ++i) {
        Touch* t = &work[touched[i]];
        for (int a = 1; a < t->n; ++a) { /* by conveyor */
            int32_t u = t->u[a], cc = t->c[a];
            int b = a - 1;
            while (b >= 0 && t->u[b] > u) { t->u[b + 1] = t->u[b]; t->c[b + 1] = t->c[b]; --b; }
            t->u[b + 1] = u; t->c[b + 1] = cc;
        }
        int main = 0;
        for (int a = 1; a < t->n; ++a)
            if (t->c[a] > t->c[main]) main = a; /* ties: the lower conveyor index (numpy's lexsort) */
        for (int a = 0; a < t->n; ++a) {
            if (npairs >= cap) { ret = -1; break; }
            out_pp[npairs] = touched[i]; out_uu[npairs] = t->u[a]; out_cnt[npairs] = t->c[a]; npairs++;
        }
        if (!ukin[t->u[main]]) {
            out_fri[nfri++] = touched[i];
        } else if (!pushed[touched[i]]) {
            for (int a = 0; a < t->n; ++a)
                if (ukind[t->u[a]] == 2) ret = ret ? ret : 1;
        }
    }
    /* pass 2: the kinematic traction */
    if (ret == 0) {
        for (int i = 0; i < nt; ++i) {
            const int32_t p = touched[i];
            Touch* t = &work[p];
            int main = 0;
            for (int a = 1; a < t->n; ++a)
                if (t->c[a] > t->c[main]) main = a;
            if (!ukin[t->u[main]] || pushed[p]) continue;
            int total = 0;
            for (int a = 0; a < t->n; ++a) total += t->c[a];
            const double* x = xipos + 3 * p_body[p];
            double vsx = 0, vsy = 0, ws = 0, catch_ = 0;
            for (int a = 0; a < t->n; ++a) {
                const int32_t u = t->u[a];
                const double share = (double)t->c[a] / total;
                double vx, vy, w = 0.0;
                if (ukind[u] == 1) {
                    const double* R = uR + 9 * u;
                    const double* o = ut + 3 * u;
                    const double d0 = x[0] - o[0], d1 = x[1] - o[1], d2 = x[2] - o[2];
                    const double lx = R[0] * d0 + R[3] * d1 + R[6] * d2; /* R^T d */
                    const double ly = R[1] * d0 + R[4] * d1 + R[7] * d2;
                    w = speed[u] * ucoef[u];
                    const double a0 = -w * ly, a1 = w * lx; /* R [a0, a1, 0] */
                    vx = R[0] * a0 + R[1] * a1;
                    vy = R[3] * a0 + R[4] * a1;
                } else {
                    vx = speed[u] * udir[2 * u];
                    vy = speed[u] * udir[2 * u + 1];
                }
                vsx += share * vx; vsy += share * vy; ws += share * w; catch_ += share * ucatch[u];
            }
            double k = dt / catch_;
            if (k > 1.0) k = 1.0;
            double* v = qvel + p_v[p];
            const double cw = __builtin_cos(ws * dt), sw = __builtin_sin(ws * dt);
            double vx = cw * v[0] - sw * v[1], vy = sw * v[0] + cw * v[1];
            v[0] = vx + (vsx - vx) * k;
            v[1] = vy + (vsy - vy) * k;
            const double* R = xmat + 9 * p_body[p];
            const double w0 = v[3], w1 = v[4], w2 = v[5];
            /* in the world, upright, turning with the surface: ww = (0, 0, z eased to ws); back to the body frame */
            double wz = R[6] * w0 + R[7] * w1 + R[8] * w2;
            wz += (ws - wz) * k;
            v[3] = R[6] * wz; v[4] = R[7] * wz; v[5] = R[8] * wz;
        }
    }
    for (int i = 0; i < nt; ++i) work[touched[i]].n = 0;
    *out_npairs = npairs;
    *out_nfri = nfri;
    *out_npushed = npushed;
    return ret;
}

/* rows x cols doubles as JSON ([[a,b],[c,d]], or [a,b] with cols 0), each rounded to `digits` decimals, trailing
 * zeros dropped ("1.5", "2.0", "-0.25"). Returns the length written, or -1 if it does not fit in cap. */
#include <stdio.h>
#include <math.h>
static const double POW10[10] = {1, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9};

static int fmt_num(char* o, int cap, double x, int digits) {
    if (!isfinite(x)) return snprintf(o, cap, "null");
    /* fixed point by integers: snprintf's %f takes about 0.25 us a number. x scaled and rounded to the nearest
     * integer (half away from zero): the same as round(x, digits) but where x * 10^digits lands within an ulp of a
     * half, off by one in the last digit then */
    if (digits >= 1 && digits <= 9 && fabs(x) < 1e9 && cap >= 32) {
        long long v = llround(x * POW10[digits]);
        int n = 0;
        if (v < 0) { o[n++] = '-'; v = -v; }
        const long long scale = (long long)POW10[digits];
        long long ip = v / scale, fp = v % scale;
        char tmp[24];
        int k = 0;
        do { tmp[k++] = (char)('0' + ip % 10); ip /= 10; } while (ip);
        while (k) o[n++] = tmp[--k];
        o[n++] = '.';
        char f[10];
        for (int i = digits - 1; i >= 0; --i) { f[i] = (char)('0' + fp % 10); fp /= 10; }
        int last = digits - 1;
        while (last > 0 && f[last] == '0') last--;
        for (int i = 0; i <= last; ++i) o[n++] = f[i];
        if (n == 4 && o[0] == '-' && o[1] == '0' && o[3] == '0') { memcpy(o, "0.0", 3); n = 3; }  /* -0.0 */
        return n;
    }
    if (x == 0.0) x = 0.0; /* -0.0 */
    int n = snprintf(o, cap, "%.*f", digits, x);
    if (n < 0 || n >= cap) return -1;
    if (digits > 0) {
        while (n > 2 && o[n - 1] == '0' && o[n - 2] != '.') n--;
        if (n == 2 && o[0] == '-' && o[1] == '0') { o[0] = '0'; n = 1; }
    }
    if (n == 4 && strncmp(o, "-0.0", 4) == 0) { memcpy(o, "0.0", 3); n = 3; }
    return n;
}

int json_rows(const double* a, int rows, int cols, int digits, char* out, int cap) {
    int n = 0;
#define PUT(ch) do { if (n >= cap) return -1; out[n++] = (ch); } while (0)
    PUT('[');
    for (int r = 0; r < rows; ++r) {
        if (r) PUT(',');
        if (cols > 0) PUT('[');
        const int m = cols > 0 ? cols : 1;
        for (int c = 0; c < m; ++c) {
            if (c) PUT(',');
            const int w = fmt_num(out + n, cap - n, a[r * m + c], digits);
            if (w < 0) return -1;
            n += w;
        }
        if (cols > 0) PUT(']');
    }
    PUT(']');
#undef PUT
    return n;
}

/* The parcels on each of `nconv` conveyors (unit indices conv[]) in its frame, l = R^T (x - t), from the traction's
 * (parcel, conveyor) pairs: each conveyor's list as JSON ([[x,y,z],...]) one after the other in out, offsets[k] its
 * start, offsets[nconv] the end. Returns the length written, or -1 if it does not fit in cap. */
int parcels_on_json(const int32_t* pp, const int32_t* uu, int npairs, const int32_t* conv, int nconv,
                    const double* uR, const double* ut, const double* xipos, const int32_t* p_body, int digits,
                    char* out, int cap, int32_t* offsets) {
    int n = 0;
    for (int k = 0; k < nconv; ++k) {
        const int32_t ui = conv[k];
        const double* R = uR + 9 * ui;
        const double* o = ut + 3 * ui;
        offsets[k] = n;
        if (n >= cap) return -1;
        out[n++] = '[';
        int first = 1;
        for (int i = 0; i < npairs; ++i) {
            if (uu[i] != ui) continue;
            const double* x = xipos + 3 * p_body[pp[i]];
            const double d0 = x[0] - o[0], d1 = x[1] - o[1], d2 = x[2] - o[2];
            const double l[3] = {R[0] * d0 + R[3] * d1 + R[6] * d2, R[1] * d0 + R[4] * d1 + R[7] * d2,
                                 R[2] * d0 + R[5] * d1 + R[8] * d2};
            if (cap - n < 4) return -1;
            if (!first) out[n++] = ',';
            first = 0;
            out[n++] = '[';
            for (int c = 0; c < 3; ++c) {
                if (c) { if (n >= cap) return -1; out[n++] = ','; }
                const int w = fmt_num(out + n, cap - n, l[c], digits);
                if (w < 0) return -1;
                n += w;
            }
            if (n >= cap) return -1;
            out[n++] = ']';
        }
        if (n >= cap) return -1;
        out[n++] = ']';
    }
    offsets[nconv] = n;
    return n;
}

/* The same parcels as numbers (the IO bridge's binary format): counts[k] rows of 3 doubles per conveyor, in order.
   Returns the number of rows, or -1 when they do not fit in cap rows. */
int parcels_on_rows(const int32_t* pp, const int32_t* uu, int npairs, const int32_t* conv, int nconv,
                    const double* uR, const double* ut, const double* xipos, const int32_t* p_body,
                    double* out, int cap, int32_t* counts) {
    int n = 0;
    for (int k = 0; k < nconv; ++k) {
        const int32_t ui = conv[k];
        const double* R = uR + 9 * ui;
        const double* o = ut + 3 * ui;
        int c = 0;
        for (int i = 0; i < npairs; ++i) {
            if (uu[i] != ui) continue;
            if (n >= cap) return -1;
            const double* x = xipos + 3 * p_body[pp[i]];
            const double d0 = x[0] - o[0], d1 = x[1] - o[1], d2 = x[2] - o[2];
            double* r = out + 3 * n;
            r[0] = R[0] * d0 + R[3] * d1 + R[6] * d2;
            r[1] = R[1] * d0 + R[4] * d1 + R[7] * d2;
            r[2] = R[2] * d0 + R[5] * d1 + R[8] * d2;
            ++n;
            ++c;
        }
        counts[k] = c;
    }
    return n;
}
