/* The inner loops of working out how he moves, which numpy does in hundreds of small steps. Built by quick.py on the robot, and called without Python's
   lock. Each says in quick.py where the same in numpy is, which is used where this can't be built: both must come to the same. */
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
