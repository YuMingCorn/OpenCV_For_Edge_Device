// Property tests for bugs fixed on main. Each test names the commit that fixed
// the bug and checks the fixed behaviour over many random inputs (fixed seeds)
// against a reference written here, instead of one hand-picked case. Each
// failure prints the case so it can be replayed. Bugs whose fixes are not on
// main, and fixes that cannot be turned into a library property, are listed
// in docs/bug-ledger.md.

#include <float.h>
#include <limits.h>
#include <math.h>
#include <setjmp.h>
#include <stdint.h>
#include <stdlib.h>

#include "improc.h"
#include "improc_internal.h"
#include "test_mat_util.h"

// ---- Random source ---------------------------------------------------------

static uint64_t rng_state;

static void rng_seed(uint64_t seed) {
    rng_state = seed * 0x9E3779B97F4A7C15u + 1u;
}

static uint64_t rng_u64(void) { // xorshift64*
    rng_state ^= rng_state >> 12;
    rng_state ^= rng_state << 25;
    rng_state ^= rng_state >> 27;
    return rng_state * 0x2545F4914F6CDD1Du;
}

// Uniform in [lo, hi], hi - lo < 2^63.
static int64_t rng_range(int64_t lo, int64_t hi) {
    uint64_t span = (uint64_t)(hi - lo) + 1u;
    return lo + (int64_t)(rng_u64() % span);
}

// A size_t biased towards the edges where wrapping happens: small values,
// values near sqrt(SIZE_MAX), values near SIZE_MAX, and uniform ones.
static size_t rng_size_edge(void) {
    size_t root = (size_t)1 << (sizeof(size_t) * CHAR_BIT / 2);
    switch (rng_u64() % 4u) {
    case 0:
        return (size_t)(rng_u64() % 1024u);
    case 1:
        return root - 64u + (size_t)(rng_u64() % 128u);
    case 2:
        return SIZE_MAX - (size_t)(rng_u64() % 4096u);
    default:
        return (size_t)rng_u64();
    }
}

// An int biased towards 0, INT_MAX and small negatives.
static int rng_int_edge(void) {
    switch (rng_u64() % 5u) {
    case 0:
        return (int)rng_range(0, 64);
    case 1:
        return INT_MAX - (int)rng_range(0, 64);
    case 2:
        return (int)rng_range(-3, -1);
    case 3:
        return (int)rng_range(0, 70000);
    default:
        return (int)rng_range(0, INT_MAX);
    }
}

// round(num / den) half to even, den > 0, any sign of num.
static int64_t round_half_even(int64_t num, int64_t den) {
    int64_t q = num / den, r = num % den;
    if (r < 0) { // floor division
        q -= 1;
        r += den;
    }
    if (2 * r > den || (2 * r == den && (q & 1))) {
        q += 1;
    }
    return q;
}

static uchar sat_u8(int64_t v) {
    return (uchar)(v < 0 ? 0 : v > 255 ? 255 : v);
}

// ---- ASSERT catching and a failing allocator -------------------------------

static jmp_buf assert_jump;
static int     caught_count;

static void jump_handler(const char *expr, const char *file, int line) {
    (void)expr;
    (void)file;
    (void)line;
    caught_count++;
    longjmp(assert_jump, 1);
}

static long alloc_calls;
static long fail_at; // 1-based; 0 = never fail
static long live_blocks;

static void *nth_alloc(size_t size) {
    alloc_calls++;
    if (fail_at != 0 && alloc_calls == fail_at) {
        return NULL;
    }
    live_blocks++;
    return malloc(size);
}

static void nth_free(void *ptr) {
    live_blocks--;
    free(ptr);
}

// ---- c03d6a3: fast_malloc wrapped size + header ----------------------------
// Before the fix, fast_malloc(size) asked malloc for size + header bytes with
// no overflow check, so a size near SIZE_MAX wrapped to a tiny block and the
// caller got a non-NULL pointer to it.

static void test_c03d6a3_fast_malloc_never_wraps(void) {
    rng_seed(0xC03D6A3u);
    for (int t = 0; t < 512; t++) {
        // Odd cases land where size + header wraps (SIZE_MAX - size < 23).
        size_t size = SIZE_MAX - (size_t)rng_range(0, t % 2 ? 31 : 4096);
        void  *p    = fast_malloc(size);
        if (p != NULL) {
            TEST_FAIL_("case %d: fast_malloc(SIZE_MAX - %zu) != NULL", t,
                       SIZE_MAX - size);
            fast_free(p);
            return;
        }
    }
    for (int t = 0; t < 512; t++) {
        size_t size = (size_t)rng_range(0, 5000);
        uchar *p    = (uchar *)fast_malloc(size);
        if (p == NULL || (uintptr_t)p % 16u != 0) {
            TEST_FAIL_("case %d: fast_malloc(%zu) = %p", t, size, (void *)p);
            fast_free(p);
            return;
        }
        memset(p, 0xA5, size); // ASan/valgrind catch a short block here
        fast_free(p);
    }
}

// ---- c03d6a3, 2174249: Mat size overflow ------------------------------------
// mat_init and mat_create accept a size exactly when rows, cols >= 0,
// cols * channels <= INT_MAX and rows * cols * pixel_size fits size_t. The
// reference below decides that with division, independent of
// improc_mul_size.

static int ref_mat_size(int rows, int cols, int type, size_t *total) {
    if (rows < 0 || cols < 0) {
        return 0;
    }
    size_t cn = (size_t)CV_MAT_CN(type);
    size_t ps = (size_t)CV_PIXEL_SIZE(type);
    if ((size_t)cols > (size_t)INT_MAX / cn) {
        return 0;
    }
    if (cols != 0 && ps > SIZE_MAX / (size_t)cols) {
        return 0;
    }
    size_t row = ps * (size_t)cols;
    if (rows != 0 && row > SIZE_MAX / (size_t)rows) {
        return 0;
    }
    *total = row * (size_t)rows;
    return 1;
}

static void test_2174249_mat_init_accepts_exactly_fitting_sizes(void) {
    // Pixels up to 32 bytes (CV_64FC4): only these let rows * row_bytes
    // overflow a 64-bit size_t.
    static const int types[] = {CV_8UC1,  CV_8UC2,  CV_8UC3,  CV_8UC4,
                                CV_16SC1, CV_16SC2, CV_16SC3, CV_16SC4,
                                CV_32FC1, CV_32FC2, CV_32FC3, CV_32FC4,
                                CV_64FC1, CV_64FC2, CV_64FC3, CV_64FC4};
    static uint64_t  buf[16]; // aligned for every depth
    rng_seed(0x2174249u);
    for (int t = 0; t < 20000; t++) {
        int    rows  = rng_int_edge();
        int    cols  = rng_int_edge();
        int    type  = types[rng_u64() % (sizeof types / sizeof types[0])];
        size_t total = 0;
        int    ok    = ref_mat_size(rows, cols, type, &total);
        // Enough bytes when total fits; buf is never read or written.
        size_t     have = rng_u64() % 2u ? SIZE_MAX : total;
        struct Mat m;
        int        got = mat_init(&m, rows, cols, type, buf, have);
        if ((got == 0) != ok) {
            TEST_FAIL_("case %d: mat_init(%d, %d, type %d) = %d, expected %s",
                       t, rows, cols, type, got, ok ? "ok" : "reject");
            return;
        }
        if (ok && (m.step[0] * (size_t)rows != total ||
                   m.step[1] != (size_t)CV_PIXEL_SIZE(type))) {
            TEST_FAIL_("case %d: %d x %d type %d has step %zu", t, rows, cols,
                       type, m.step[0]);
            return;
        }
        if (ok && total > 0 &&
            mat_init(&m, rows, cols, type, buf, total - 1) == 0) {
            TEST_FAIL_("case %d: accepted %zu bytes for %zu", t, total - 1,
                       total);
            return;
        }
#ifndef IMPROC_NO_MALLOC
        // mat_create only on sizes it must reject or can cheaply allocate.
        if (!ok || total <= 4096) {
            struct Mat *c = mat_create(rows, cols, type);
            if ((c != NULL) != ok) {
                TEST_FAIL_("case %d: mat_create(%d, %d, type %d) = %p", t, rows,
                           cols, type, (void *)c);
                free_mat(&c);
                return;
            }
            free_mat(&c);
        }
#endif
    }
}

// ---- 2174249: synthetic pattern int32 overflow -----------------------------
// j * 255 overflowed int32 for j > 8,421,504. Properties for any size: the
// pattern starts at 0, ends at 255, and each channel never decreases along its
// axis.

static void test_2174249_synthetic_pixel_monotone(void) {
    rng_seed(0x5E7u);
    for (int t = 0; t < 5000; t++) {
        int rows = (int)rng_range(1, INT_MAX),
            cols = (int)rng_range(1, INT_MAX);
        int i    = (int)rng_range(0, rows - 1);
        int j1 = (int)rng_range(0, cols - 1), j2 = (int)rng_range(j1, cols - 1);
        uchar a[3], b[3], first[3], last[3];
        mat_synthetic_pixel(rows, cols, i, j1, a);
        mat_synthetic_pixel(rows, cols, i, j2, b);
        mat_synthetic_pixel(rows, cols, 0, 0, first);
        mat_synthetic_pixel(rows, cols, rows - 1, cols - 1, last);
        // Exact floor(j * 255 / (cols - 1)) in 64 bits.
        uint64_t w   = cols > 1 ? (uint64_t)cols - 1 : 1;
        uchar    ref = (uchar)((uint64_t)j1 * 255u / w);
        if (a[0] > b[0] || a[0] != ref || first[0] != 0 || first[1] != 0 ||
            first[2] != 0 || (cols > 1 && last[0] != 255) ||
            (rows > 1 && last[1] != 255) ||
            (rows + (int64_t)cols > 2 && last[2] != 255)) {
            TEST_FAIL_("case %d: %d x %d at (%d, %d..%d): %d..%d, ref %d, "
                       "last %d %d %d",
                       t, rows, cols, i, j1, j2, a[0], b[0], ref, last[0],
                       last[1], last[2]);
            return;
        }
    }
}

// ---- 038e17a, fd28dce: convert_scale -------------------------------------
// 038e17a: int intermediates overflowed where int is 16 bits. fd28dce: ties
// rounded half up instead of half to even as in OpenCV. Property: for random
// alpha and beta over the documented ranges, every input byte maps to the
// exact rational value rounded half to even and saturated.

static void test_fd28dce_convert_scale_exact(void) {
    static const int types[] = {CV_8UC1, CV_8UC3, CV_8UC4};
    rng_seed(0xFD28DCEu);
    struct Mat *src = alloc_mat(1, 256, CV_8UC1);
    for (int v = 0; v < 256; v++) {
        src->data[v] = (uchar)v;
    }
    for (int t = 0; t < 2000; t++) {
        int32_t alpha = (int32_t)rng_range(-32768, 32767);
        int32_t beta  = (int32_t)rng_range(-65536, 65535);
        if (t % 4 == 0) { // small values make ties and in-range outputs common
            alpha = (int32_t)rng_range(-600, 600);
            beta  = (int32_t)rng_range(-300, 300);
        }
        int         type = types[t % 3];
        int         cn   = CV_MAT_CN(type);
        struct Mat *s    = alloc_mat(1, 256 / cn + 1, type);
        struct Mat *d    = alloc_mat(1, 256 / cn + 1, type);
        size_t      n    = (size_t)s->cols * (size_t)cn;
        for (size_t k = 0; k < n; k++) {
            s->data[k] = (uchar)(k * 167u + (unsigned)t); // all 256 values
        }
        convert_scale(d, s, alpha, beta);
        for (size_t k = 0; k < n; k++) {
            int64_t num = (int64_t)s->data[k] * alpha + (int64_t)beta * 256;
            uchar   ref = sat_u8(round_half_even(num, 256));
            if (d->data[k] != ref) {
                TEST_FAIL_("case %d: alpha %ld beta %ld src %d -> %d, ref %d",
                           t, (long)alpha, (long)beta, s->data[k], d->data[k],
                           ref);
                free_mat(&s);
                free_mat(&d);
                free_mat(&src);
                return;
            }
        }
        free_mat(&s);
        free_mat(&d);
    }
    free_mat(&src);
}

static void test_fd28dce_convert_scale_abs_exact(void) {
    static const int types[] = {CV_16SC1, CV_16SC3, CV_16SC4};
    static const int out[]   = {CV_8UC1, CV_8UC3, CV_8UC4};
    rng_seed(0xAB5u);
    for (int t = 0; t < 1500; t++) {
        int32_t alpha = (int32_t)rng_range(-32768, 32767);
        int32_t beta  = (int32_t)rng_range(-65536, 65535);
        if (t % 3 == 0) {
            alpha = (int32_t)rng_range(-600, 600);
            beta  = (int32_t)rng_range(-300, 300);
        }
        int         ti   = t % 3;
        int         cols = (int)rng_range(1, 40);
        struct Mat *s    = alloc_mat(2, cols, types[ti]);
        struct Mat *d    = alloc_mat(2, cols, out[ti]);
        size_t      n    = 2u * (size_t)cols * (size_t)CV_MAT_CN(types[ti]);
        int16_t    *sv   = (int16_t *)s->data;
        for (size_t k = 0; k < n; k++) {
            sv[k] = (int16_t)(t % 2 ? rng_range(-32768, 32767)
                                    : rng_range(-1100, 1100));
        }
        convert_scale_abs(d, s, alpha, beta);
        for (size_t k = 0; k < n; k++) {
            int64_t num = (int64_t)sv[k] * alpha + (int64_t)beta * 256;
            uchar   ref = sat_u8(round_half_even(num < 0 ? -num : num, 256));
            if (d->data[k] != ref) {
                TEST_FAIL_("case %d: alpha %ld beta %ld src %d -> %d, ref %d",
                           t, (long)alpha, (long)beta, sv[k], d->data[k], ref);
                free_mat(&s);
                free_mat(&d);
                return;
            }
        }
        free_mat(&s);
        free_mat(&d);
    }
}

// ---- 29b028d: checked scratch sizes ---------------------------------------
// Scratch sizes were plain products and could wrap into an undersized buffer.
// Property: the checked helpers succeed exactly when the exact result fits.

static void test_29b028d_checked_size_helpers(void) {
    rng_seed(0x29B028Du);
    for (int t = 0; t < 200000; t++) {
        size_t a = rng_size_edge(), b = rng_size_edge();
        size_t out = 12345;
        int    fit = b == 0 || a <= SIZE_MAX / b;
        int    got = improc_mul_size(a, b, &out);
        if (got != fit || (fit && out != a * b) || (!fit && out != 12345)) {
            TEST_FAIL_("case %d: mul %zu * %zu -> %d (%zu)", t, a, b, got, out);
            return;
        }
        out = 12345;
        fit = a <= SIZE_MAX - b;
        got = improc_add_size(a, b, &out);
        if (got != fit || (fit && out != a + b) || (!fit && out != 12345)) {
            TEST_FAIL_("case %d: add %zu + %zu -> %d (%zu)", t, a, b, got, out);
            return;
        }
    }
}

// ---- 29b028d: no leak when the k-th scratch allocation fails ---------------
// Before the fix an op that failed one allocation ASSERTed without freeing the
// others, so an assert handler that returns (longjmp) leaked them. Property:
// for random sizes, kernels and ops, failing any one allocation ASSERTs once
// and leaves no live block.

enum {
    OP_BOX,
    OP_GAUSS,
    OP_MEDIAN,
    OP_ERODE,
    OP_OPEN,
    OP_LINEAR,
    OP_AREA,
    OP_EQUALIZE,
    OP_SOBEL,
    OP_COUNT
};

static void run_op(int op, struct Mat *dst, struct Mat *tmp,
                   const struct Mat *src, struct Mat *s16, int ksize) {
    switch (op) {
    case OP_BOX:
        box_filter(dst, src, ksize);
        break;
    case OP_GAUSS:
        gaussian_blur(dst, src, ksize > 7 ? 7 : ksize);
        break;
    case OP_MEDIAN:
        median_blur(dst, src, ksize > 5 ? 5 : ksize < 3 ? 3 : ksize);
        break;
    case OP_ERODE:
        erode(dst, src, ksize);
        break;
    case OP_OPEN:
        morph_open(dst, tmp, src, ksize);
        break;
    case OP_LINEAR:
        resize(tmp, src, INTER_LINEAR);
        break;
    case OP_AREA:
        resize(tmp, src, INTER_AREA);
        break;
    case OP_EQUALIZE:
        equalize_hist(dst, src);
        break;
    default:
        sobel(s16, src, 1, 0);
        break;
    }
}

static void test_29b028d_alloc_failure_never_leaks(void) {
    rng_seed(0xF1u);
    for (int t = 0; t < 300; t++) {
        int op   = t % OP_COUNT;
        int gray = op == OP_EQUALIZE || op == OP_SOBEL;
        int type = gray ? CV_8UC1 : (int[]){CV_8UC1, CV_8UC3, CV_8UC4}[t % 3];
        int rows = (int)rng_range(1, 24), cols = (int)rng_range(1, 70);
        int ksize           = 2 * (int)rng_range(0, 4) + 1;
        struct Mat *src     = alloc_mat(rows, cols, type);
        struct Mat *dst     = alloc_mat(rows, cols, type);
        int         resized = op == OP_LINEAR || op == OP_AREA;
        struct Mat *tmp     = resized ? alloc_mat((int)rng_range(1, 30),
                                                  (int)rng_range(1, 80), type)
                                      : alloc_mat(rows, cols, type);
        struct Mat *s16     = alloc_mat(rows, cols, CV_16SC1);
        fill_xorshift(src, (uint32_t)t);

        alloc_calls = 0;
        fail_at     = 0;
        live_blocks = 0;
        improc_set_allocator(nth_alloc, nth_free);
        run_op(op, dst, tmp, src, s16, ksize);
        long total = alloc_calls;
        int  bad   = live_blocks != 0;
        for (long k = 1; k <= total && !bad; k++) {
            alloc_calls  = 0;
            fail_at      = k;
            live_blocks  = 0;
            caught_count = 0;
            improc_set_assert_handler(jump_handler);
            if (setjmp(assert_jump) == 0) {
                run_op(op, dst, tmp, src, s16, ksize);
            }
            improc_set_assert_handler(NULL);
            bad = caught_count != 1 || live_blocks != 0;
            if (bad) {
                TEST_FAIL_("case %d: op %d %dx%d type %d ksize %d, failing "
                           "allocation %ld of %ld: %d asserts, %ld live",
                           t, op, rows, cols, type, ksize, k, total,
                           caught_count, live_blocks);
            }
        }
        improc_set_allocator(NULL, NULL);
        free_mat(&s16);
        free_mat(&tmp);
        free_mat(&dst);
        free_mat(&src);
        if (bad) {
            return;
        }
    }
}

// ---- 038e17a: box area and window sums on large kernels --------------------
// ksize * ksize overflowed a 16-bit int for ksize > 181. Every host that runs
// these tests has a 32-bit int, so this cannot catch that bug; it is a sanity
// property only: a filter of a constant image is that constant.

static void test_038e17a_constant_image_is_fixed(void) {
    rng_seed(0x38E17Au);
    for (int t = 0; t < 120; t++) {
        int         type = (int[]){CV_8UC1, CV_8UC3, CV_8UC4}[t % 3];
        int         rows = (int)rng_range(1, 12), cols = (int)rng_range(1, 40);
        int         ksize = t % 4 == 0 ? 2 * (int)rng_range(90, 127) + 1
                                       : 2 * (int)rng_range(0, 6) + 1;
        uchar       c     = (uchar)rng_range(0, 255);
        struct Mat *src   = alloc_mat(rows, cols, type);
        struct Mat *dst   = alloc_mat(rows, cols, type);
        memset(src->data, c, (size_t)rows * src->step[0]);
        for (int op = 0; op < 3; op++) {
            memset(dst->data, (uchar)(c ^ 0x5A), (size_t)rows * dst->step[0]);
            if (op == 0) {
                box_filter(dst, src, ksize);
            } else if (op == 1) {
                erode(dst, src, ksize);
            } else {
                dilate(dst, src, ksize);
            }
            for (size_t k = 0; k < (size_t)rows * dst->step[0]; k++) {
                if (dst->data[k] != c) {
                    TEST_FAIL_("case %d: op %d %dx%d ksize %d const %d -> %d",
                               t, op, rows, cols, ksize, c, dst->data[k]);
                    free_mat(&dst);
                    free_mat(&src);
                    return;
                }
            }
        }
        free_mat(&dst);
        free_mat(&src);
    }
}

// ---- fd28dce: INTER_AREA downscale rounding --------------------------------
// The area mean rounded half up; OpenCV rounds half to even, except an exact
// 2x2 reduction, which rounds half up. Property: for random sizes where
// neither axis grows and random content, every output equals the exact area
// mean with that rounding.

// Overlap of [d*s, (d+1)*s) with [k*dl, (k+1)*dl), in units of 1/dl.
static uint64_t overlap(uint64_t d, uint64_t k, uint64_t s, uint64_t dl) {
    uint64_t lo = d * s > k * dl ? d * s : k * dl;
    uint64_t hi = (d + 1) * s < (k + 1) * dl ? (d + 1) * s : (k + 1) * dl;
    return hi > lo ? hi - lo : 0;
}

static void test_fd28dce_area_downscale_exact(void) {
    rng_seed(0xA4EAu);
    for (int t = 0; t < 400; t++) {
        int type = (int[]){CV_8UC1, CV_8UC3, CV_8UC4}[t % 3];
        int sw = (int)rng_range(1, 48), sh = (int)rng_range(1, 32);
        int dw = (int)rng_range(1, sw), dh = (int)rng_range(1, sh);
        if (t % 5 == 0) { // exact 2x2 reductions take the half-up branch
            dw = (sw + 1) / 2;
            dh = (sh + 1) / 2;
            sw = 2 * dw;
            sh = 2 * dh;
        }
        struct Mat *src = alloc_mat(sh, sw, type);
        struct Mat *dst = alloc_mat(dh, dw, type);
        if (t % 2) {
            fill_xorshift(src, (uint32_t)t);
        } else { // two levels make exact ties frequent
            fill_xorshift(src, (uint32_t)t);
            for (size_t k = 0; k < (size_t)sh * src->step[0]; k++) {
                src->data[k] = src->data[k] & 1u ? 255 : 0;
            }
        }
        resize(dst, src, INTER_AREA);
        int      cn      = CV_MAT_CN(type);
        uint64_t den     = (uint64_t)sw * (uint64_t)sh;
        int      half_up = sw == 2 * dw && sh == 2 * dh;
        for (int y = 0; y < dh; y++) {
            for (int x = 0; x < dw; x++) {
                for (int c = 0; c < cn; c++) {
                    uint64_t acc = 0;
                    for (int sy = 0; sy < sh; sy++) {
                        uint64_t wy = overlap((uint64_t)y, (uint64_t)sy,
                                              (uint64_t)sh, (uint64_t)dh);
                        for (int sx = 0; wy != 0 && sx < sw; sx++) {
                            uint64_t wx = overlap((uint64_t)x, (uint64_t)sx,
                                                  (uint64_t)sw, (uint64_t)dw);
                            acc += wy * wx *
                                   ((const uchar *)mat_at(src, sy, sx))[c];
                        }
                    }
                    uint64_t q = acc / den, r = acc % den;
                    q += half_up ? 2 * r >= den
                                 : (2 * r > den || (2 * r == den && (q & 1)));
                    uchar got = ((const uchar *)mat_at(dst, y, x))[c];
                    if (got != (uchar)q) {
                        TEST_FAIL_(
                            "case %d: %dx%d -> %dx%d type %d at (%d, %d, "
                            "%d): %d, ref %d",
                            t, sw, sh, dw, dh, type, x, y, c, got, (int)q);
                        free_mat(&dst);
                        free_mat(&src);
                        return;
                    }
                }
            }
        }
        free_mat(&dst);
        free_mat(&src);
    }
}

// ---- fd28dce: INTER_LINEAR source coordinates ------------------------------
// The source position was computed in exact rationals; OpenCV rounds it to
// float32 first and rounds each Q11 weight separately. Property: for random
// source and destination lengths up to 5000, every coordinate matches that
// float32 computation, and the weights are a valid Q11 pair.

#if FLT_EVAL_METHOD != 0
#error "the INTER_LINEAR reference needs float arithmetic evaluated in float"
#endif

static void test_fd28dce_linear_coords_match_float32(void) {
    rng_seed(0x11EAu);
    for (int t = 0; t < 3000; t++) {
        int      s  = (int)rng_range(1, 5000);
        int      dl = t % 2 ? (int)rng_range(1, 5000) : (int)rng_range(1, 64);
        int      dx = (int)rng_range(0, dl - 1);
        int      clamp = (int)(rng_u64() % 2u);
        int      i;
        uint16_t w0, w1;
        improc_resize_coord(dx, s, dl, 0, clamp, &i, &w0, &w1);

        double scale = 1.0 / ((double)dl / (double)s);
        // volatile keeps p - 0.5 from fusing with the product into an FMA,
        // as in 639f29a.
        volatile double p  = ((double)dx + 0.5) * scale;
        float           fx = (float)(p - 0.5);
        float           fl = floorf(fx);
        fx -= fl;
        long ri = (long)fl, r1 = lrintf(fx * 2048.0f),
             r0 = lrintf((1.0f - fx) * 2048.0f);
        if (clamp && (ri < 0 || ri >= s - 1)) {
            ri = ri < 0 ? 0 : s - 1;
            r0 = 2048;
            r1 = 0;
        }
        if (i != ri || w0 != r0 || w1 != r1 || w0 + w1 < 2047 ||
            w0 + w1 > 2049) {
            TEST_FAIL_("case %d: s %d dl %d dx %d clamp %d: (%d, %d, %d), ref "
                       "(%ld, %ld, %ld)",
                       t, s, dl, dx, clamp, i, w0, w1, ri, r0, r1);
            return;
        }
    }
}

int main(void) {
    RUN_TEST(test_c03d6a3_fast_malloc_never_wraps);
    RUN_TEST(test_2174249_mat_init_accepts_exactly_fitting_sizes);
    RUN_TEST(test_2174249_synthetic_pixel_monotone);
    RUN_TEST(test_fd28dce_convert_scale_exact);
    RUN_TEST(test_fd28dce_convert_scale_abs_exact);
    RUN_TEST(test_29b028d_checked_size_helpers);
    RUN_TEST(test_29b028d_alloc_failure_never_leaks);
    RUN_TEST(test_038e17a_constant_image_is_fixed);
    RUN_TEST(test_fd28dce_area_downscale_exact);
    RUN_TEST(test_fd28dce_linear_coords_match_float32);
    return test_finish();
}
