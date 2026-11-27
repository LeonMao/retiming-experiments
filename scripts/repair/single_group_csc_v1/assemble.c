#include <limits.h>
#include <stddef.h>

/* Each row is arrival[dst] - arrival[src] >= lag.
   start, cursor and lower bounds are initialized to zero by the caller. */
int assemble(const int *edges, int rows, const int *offset, int agents,
             int *start, int *cursor, int *indices, double *values, double *lower)
{
    if (rows > INT_MAX / 2) return -1;
    for (int r = 0; r < rows; ++r) {
        const int *edge = edges + (size_t)5 * r;
        int i = edge[0], k = edge[1], j = edge[2], l = edge[3];
        if (i < 0 || i >= agents || j < 0 || j >= agents ||
            k < 0 || k >= offset[i+1] - offset[i] ||
            l < 0 || l >= offset[j+1] - offset[j]) return -1;
        ++start[offset[i] + k + 1];
        ++start[offset[j] + l + 1];
        lower[r] = edge[4];
    }
    for (int col = 0; col < offset[agents]; ++col) {
        start[col+1] += start[col];
        cursor[col] = start[col];
    }
    for (int r = 0; r < rows; ++r) {
        const int *edge = edges + (size_t)5 * r;
        int left = cursor[offset[edge[0]] + edge[1]]++;
        int right = cursor[offset[edge[2]] + edge[3]]++;
        indices[left] = r;
        indices[right] = r;
        values[left] = -1;
        values[right] = 1;
    }
    return 0;
}
