__kernel void add_vector(__global const FloatType* a, __global const FloatType* b, __global FloatType* c, const ulong n) {
    size_t gid = get_global_id(0);
    if (gid < n) {
        c[gid] = a[gid] + b[gid];
    }
}
