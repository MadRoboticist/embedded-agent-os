/* The inner loops of working out how he moves and where he is, which numpy does in hundreds of small steps. Built by quick.py on the robot, and called without Python's
   lock. Each says in quick.py where the same in numpy is, which is used where this can't be built: both must come to the same. */
#define _GNU_SOURCE             /* M_PI */
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* How well b lies on a for each of the ways (gx, gy) between: for every point the nearest one of the other turn, as in along.curve().
   Places are x and y apart from each other. near: room for na numbers. */
void quick_curve(const float *ax, const float *ay, int na, const float *bx, const float *by, int nb,
                 const float *gx, const float *gy, int ways, float k, float *near, double *out) {
    for (int w = 0; w < ways; w++) {
        double sum = 0.0;
        for (int j = 0; j < na; j++) near[j] = 1e30f;
        for (int i = 0; i < nb; i++) {
            const float x = bx[i] + gx[w], y = by[i] + gy[w];
            float least = 1e30f;
            for (int j = 0; j < na; j++) {
                const float dx = x - ax[j], dy = y - ay[j], d = dx * dx + dy * dy;
                least = d < least ? d : least;
                near[j] = d < near[j] ? d : near[j];
            }
            sum += expf(k * least);
        }
        for (int j = 0; j < na; j++) sum += expf(k * near[j]);
        out[w] = sum / (na + nb);
    }
}

/* c: [pairs][n] how well each way fits. part: [pairs][m] how long he had each speed. lo: the first way of each pair. */
static double good(const double *c, int pairs, int n, const double *part, int m, const double *lo, double step, double steady, const double *v) {
    double sum = 0.0, rough = 0.0;
    for (int i = 0; i < pairs; i++) {
        double x = 0.0;
        for (int j = 0; j < m; j++) x += part[i * m + j] * v[j];
        x = (x - lo[i]) / step;
        x = x < 0.0 ? 0.0 : x > n - 1.001 ? n - 1.001 : x;
        const int f = (int)x;
        const double w = x - f;
        sum += c[i * n + f] * (1 - w) + c[i * n + f + 1] * w;
    }
    for (int j = 1; j < m; j++) rough += (v[j] - v[j - 1]) * (v[j] - v[j - 1]);
    return sum / pairs - steady * rough;
}

/* The speeds v that fit best from where they begin, in smaller and smaller steps, as in along.Along._climb(). Gives how well. */
double quick_climb(const double *c, int pairs, int n, const double *part, int m, const double *lo, double step, double steady, double *v) {
    static const double steps[] = {0.16, 0.08, 0.04, 0.02, 0.01};
    double g = good(c, pairs, n, part, m, lo, step, steady, v);
    for (int s = 0; s < 5; s++)
        for (int again = 0; again < 2; again++)
            for (int i = 0; i < m; i++)
                for (int way = 1; way >= -1; way -= 2) {
                    const double was = v[i];
                    v[i] = was + way * steps[s];
                    const double h = good(c, pairs, n, part, m, lo, step, steady, v);
                    if (h > g) g = h;
                    else v[i] = was;
                }
    return g;
}

/* The cell that x is in, of n with 0 in the middle one, or -1. cell: how wide each is. */
static int in_cell(double x, double cell, double from, int n) {
    const double i = trunc(x / cell + from + 0.5);
    return i >= 0 && i < n ? (int)i : -1;
}

/* Puts what was seen on the whole map, as walls._draw() does. hit, high: n x n cells, the middle one at 0. rows: [count][5] place, height and where the
   scanner was, as from pose. low: room for n x n numbers, all 999, and near: the same in bytes, all 0. Both are left like that. */
void quick_draw(unsigned char *hit, unsigned char *high, int n, double cell, const float *rows, int count, const double *pose, double tall,
                double through, int cap, float *low, unsigned char *near) {
    const double c = cos(pose[2]), s = sin(pose[2]);
    int x0 = n, y0 = n, x1 = -1, y1 = -1;
    for (int r = 0; r < count; r++) {
        const float *p = rows + 5 * r;
        const double x = p[0] * c + p[1] * s + pose[0], y = p[1] * c - p[0] * s + pose[1];
        const double ex = p[3] * c + p[4] * s + pose[0], ey = p[4] * c - p[3] * s + pose[1], far = hypot(x - ex, y - ey);
        for (int k = 0;; k++) {                     /* what it saw through, and how high it looked there at least */
            const double at = 0.3 + k * cell, part = at / far;
            if (at >= far - through || at >= 7.0) break;
            const int i = in_cell(ex + part * (x - ex), cell, n / 2, n), j = in_cell(ey + part * (y - ey), cell, n / 2, n);
            if (i < 0 || j < 0) continue;
            const float up = (float)(100 * (tall + part * (p[2] - tall)));
            if (up < low[j * n + i]) low[j * n + i] = up;
            x0 = i < x0 ? i : x0, x1 = i > x1 ? i : x1, y0 = j < y0 ? j : y0, y1 = j > y1 ? j : y1;
        }
        const int i = in_cell(x, cell, n / 2, n), j = in_cell(y, cell, n / 2, n);
        if (i < 0 || j < 0) continue;
        for (int b = j > 3 ? j - 3 : 0; b <= j + 3 && b < n; b++)
            for (int a = i > 3 ? i - 3 : 0; a <= i + 3 && a < n; a++) near[b * n + a] |= 1;
        near[j * n + i] |= 2;
    }
    for (int j = y0; j <= y1; j++)
        for (int i = x0; i <= x1; i++) {
            const int q = j * n + i;
            if (low[q] < 999.0f && hit[q] && low[q] <= high[q] + 5.0f && !near[q] && !--hit[q]) high[q] = 0;
            low[q] = 999.0f;
        }
    for (int wipe = 0; wipe < 2; wipe++)
        for (int r = 0; r < count; r++) {
            const float *p = rows + 5 * r;
            const int i = in_cell(p[0] * c + p[1] * s + pose[0], cell, n / 2, n), j = in_cell(p[1] * c - p[0] * s + pose[1], cell, n / 2, n), q = j * n + i;
            if (i < 0 || j < 0) continue;
            if (wipe) {
                for (int b = j > 3 ? j - 3 : 0; b <= j + 3 && b < n; b++) memset(near + b * n + (i > 3 ? i - 3 : 0), 0, (i + 4 < n ? i + 4 : n) - (i > 3 ? i - 3 : 0));
                continue;
            }
            if (near[q] & 2) hit[q] = (hit[q] < cap - 1 ? hit[q] : cap - 1) + 1;            /* once, however often it was seen in this look */
            near[q] &= 1;
            const double up = 100.0 * p[2];
            const unsigned char u = up < 0 ? 0 : up > 250 ? 250 : (unsigned char)up;
            if (u > high[q]) high[q] = u;
        }
}

/* Where he is best, as the loop in walls.here(): points: [count][2] as from him; shift: the ways he may be off in x and in y; turns: where he may look.
   score, near: n x n cells from (cx, cy) on. hold: how much it counts against a place that it isn't guess. best: room for x, y, heading, the share there.
   Gives how good it is. idx: room for 2 * count * ways. */
double quick_fit(const float *score, const float *near, int n, double cell, double from, int cx, int cy, const double *points, int count,
                 const double *at, const double *guess, const double *shift, int ways, const double *turns, int looks, double hold, int *idx, double *best) {
    double most = -1e30;
    for (int t = 0; t < looks; t++) {
        const double h = turns[t], c = cos(h), s = sin(h), off = (h - guess[2]) * 180.0 / M_PI;
        int *ix = idx, *iy = idx + count * ways;
        for (int w = 0; w < ways; w++)
            for (int p = 0; p < count; p++) {
                const double x = points[2 * p] * c + points[2 * p + 1] * s + at[0], y = points[2 * p + 1] * c - points[2 * p] * s + at[1];
                const int i = (int)((x + shift[w]) / cell + from - cx + 0.5), j = (int)((y + shift[w]) / cell + from - cy + 0.5);
                ix[w * count + p] = i < 0 ? 0 : i > n - 1 ? n - 1 : i;
                iy[w * count + p] = (j < 0 ? 0 : j > n - 1 ? n - 1 : j) * n;
            }
        for (int b = 0; b < ways; b++)
            for (int a = 0; a < ways; a++) {
                const int *i = ix + a * count, *j = iy + b * count;
                const double dx = at[0] + shift[a] - guess[0], dy = at[1] + shift[b] - guess[1];
                double sum = 0.0;
                for (int p = 0; p < count; p++) sum += score[j[p] + i[p]];
                const double is = sum / count - hold * (1.3 * (dx * dx + dy * dy) + 0.003 * off * off);
                if (is <= most) continue;
                most = is;
                sum = 0.0;
                for (int p = 0; p < count; p++) sum += near[j[p] + i[p]];
                best[0] = at[0] + shift[a], best[1] = at[1] + shift[b], best[2] = h, best[3] = sum / count;
            }
    }
    return most;
}
