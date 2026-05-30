#ifndef MY_SIMD_H
#define MY_SIMD_H

#include <arm_neon.h>
#include <queue>
#include <cstdint>
#include <vector>
#include <functional>
#include <algorithm>
#include <fstream>
#include <iostream>
#include <string>

// 加载二进制数据文件（格式：前4字节 n，4字节 d，然后 n*d 个元素）
template<typename T>
T* LoadData(const std::string& data_path, size_t& n, size_t& d) {
    std::ifstream fin(data_path, std::ios::in | std::ios::binary);
    if (!fin) {
        std::cerr << "Failed to open file: " << data_path << std::endl;
        exit(1);
    }
    fin.read((char*)&n, 4);
    fin.read((char*)&d, 4);
    T* data = new T[n * d];
    size_t sz = sizeof(T);
    for (size_t i = 0; i < n; ++i) {
        fin.read((char*)data + i * d * sz, d * sz);
    }
    fin.close();
    std::cerr << "load data " << data_path << "\n";
    std::cerr << "dimension: " << d << "  number:" << n << "  size_per_element:" << sz << "\n";
    return data;
}


// 基础 NEON 内积（朴素 SIMD）
// 每次处理 4 个 float（128 位），使用单个累加器
inline float inner_product_neon(const float* a, const float* b, size_t d) {
    float32x4_t sum_vec = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 4 <= d; i += 4) {
        float32x4_t va = vld1q_f32(a + i);
        float32x4_t vb = vld1q_f32(b + i);
        sum_vec = vmlaq_f32(sum_vec, va, vb);
    }
    float sum = vaddvq_f32(sum_vec);
    for (; i < d; ++i) sum += a[i] * b[i];
    return 1.0f - sum;
}

// 循环展开 2 倍 
// 一次处理 8 个 float，使用两个累加器以减少依赖
inline float inner_product_neon_unroll2(const float* a, const float* b, size_t d) {
    float32x4_t sum1 = vdupq_n_f32(0.0f);
    float32x4_t sum2 = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 8 <= d; i += 8) {
        float32x4_t va1 = vld1q_f32(a + i);
        float32x4_t vb1 = vld1q_f32(b + i);
        float32x4_t va2 = vld1q_f32(a + i + 4);
        float32x4_t vb2 = vld1q_f32(b + i + 4);
        sum1 = vmlaq_f32(sum1, va1, vb1);
        sum2 = vmlaq_f32(sum2, va2, vb2);
    }
    float32x4_t sum = vaddq_f32(sum1, sum2);
    float total = vaddvq_f32(sum);
    for (; i < d; ++i) total += a[i] * b[i];
    return 1.0f - total;
}

// 循环展开 4 倍 
// 一次处理 16 个 float，使用四个累加器，最大化指令级并行
inline float inner_product_neon_unroll4(const float* a, const float* b, size_t d) {
    float32x4_t sum1 = vdupq_n_f32(0.0f);
    float32x4_t sum2 = vdupq_n_f32(0.0f);
    float32x4_t sum3 = vdupq_n_f32(0.0f);
    float32x4_t sum4 = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 16 <= d; i += 16) {
        float32x4_t va1 = vld1q_f32(a + i);
        float32x4_t vb1 = vld1q_f32(b + i);
        float32x4_t va2 = vld1q_f32(a + i + 4);
        float32x4_t vb2 = vld1q_f32(b + i + 4);
        float32x4_t va3 = vld1q_f32(a + i + 8);
        float32x4_t vb3 = vld1q_f32(b + i + 8);
        float32x4_t va4 = vld1q_f32(a + i + 12);
        float32x4_t vb4 = vld1q_f32(b + i + 12);
        sum1 = vmlaq_f32(sum1, va1, vb1);
        sum2 = vmlaq_f32(sum2, va2, vb2);
        sum3 = vmlaq_f32(sum3, va3, vb3);
        sum4 = vmlaq_f32(sum4, va4, vb4);
    }
    float32x4_t sum12 = vaddq_f32(sum1, sum2);
    float32x4_t sum34 = vaddq_f32(sum3, sum4);
    float32x4_t sum = vaddq_f32(sum12, sum34);
    float total = vaddvq_f32(sum);
    for (; i < d; ++i) total += a[i] * b[i];
    return 1.0f - total;
}

// 优化 A：双累加器 + 批量加载 8 float 
// 使用 vld1q_f32_x2 一次加载 8 个 float，减少加载指令条数
inline float inner_product_neon_optA(const float* a, const float* b, size_t d) {
    float32x4_t sum1 = vdupq_n_f32(0.0f);
    float32x4_t sum2 = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 8 <= d; i += 8) {
        float32x4x2_t va = vld1q_f32_x2(a + i);
        float32x4x2_t vb = vld1q_f32_x2(b + i);
        sum1 = vmlaq_f32(sum1, va.val[0], vb.val[0]);
        sum2 = vmlaq_f32(sum2, va.val[1], vb.val[1]);
    }
    float32x4_t sum = vaddq_f32(sum1, sum2);
    float total = vaddvq_f32(sum);
    for (; i < d; ++i) total += a[i] * b[i];
    return 1.0f - total;
}

// 优化 B：四累加器 + 批量加载 16 float 
// 使用 vld1q_f32_x4 一次加载 16 个 float，四个累加器并行，达到最佳性能
inline float inner_product_neon_optB(const float* a, const float* b, size_t d) {
    float32x4_t sum1 = vdupq_n_f32(0.0f);
    float32x4_t sum2 = vdupq_n_f32(0.0f);
    float32x4_t sum3 = vdupq_n_f32(0.0f);
    float32x4_t sum4 = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 16 <= d; i += 16) {
        float32x4x4_t va = vld1q_f32_x4(a + i);
        float32x4x4_t vb = vld1q_f32_x4(b + i);
        sum1 = vmlaq_f32(sum1, va.val[0], vb.val[0]);
        sum2 = vmlaq_f32(sum2, va.val[1], vb.val[1]);
        sum3 = vmlaq_f32(sum3, va.val[2], vb.val[2]);
        sum4 = vmlaq_f32(sum4, va.val[3], vb.val[3]);
    }
    float32x4_t sum12 = vaddq_f32(sum1, sum2);
    float32x4_t sum34 = vaddq_f32(sum3, sum4);
    float32x4_t sum = vaddq_f32(sum12, sum34);
    float total = vaddvq_f32(sum);
    for (; i < d; ++i) total += a[i] * b[i];
    return 1.0f - total;
}

// 优化 C：双累加器 + 批量加载 8 float + 软件预取
// 在优化 A 基础上加入预取指令，尝试隐藏访存延迟
inline float inner_product_neon_optC(const float* a, const float* b, size_t d) {
    float32x4_t sum1 = vdupq_n_f32(0.0f);
    float32x4_t sum2 = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 8 <= d; i += 8) {
        __builtin_prefetch(a + i + 16, 0, 3);
        __builtin_prefetch(b + i + 16, 0, 3);
        float32x4x2_t va = vld1q_f32_x2(a + i);
        float32x4x2_t vb = vld1q_f32_x2(b + i);
        sum1 = vmlaq_f32(sum1, va.val[0], vb.val[0]);
        sum2 = vmlaq_f32(sum2, va.val[1], vb.val[1]);
    }
    float32x4_t sum = vaddq_f32(sum1, sum2);
    float total = vaddvq_f32(sum);
    for (; i < d; ++i) total += a[i] * b[i];
    return 1.0f - total;
}

//Flat-SIMD 搜索函数包装 
// 以下函数均调用上述内积实现，返回 top‑k 索引（最小距离优先的优先队列）

std::priority_queue<std::pair<float, uint32_t>> flat_search_simd(
    float* base, float* query, size_t base_number, size_t vecdim, size_t k) {
    std::priority_queue<std::pair<float, uint32_t>> q;
    for (size_t i = 0; i < base_number; ++i) {
        float dis = inner_product_neon(base + i * vecdim, query, vecdim);
        if (q.size() < k) q.push({dis, i});
        else if (dis < q.top().first) { q.push({dis, i}); q.pop(); }
    }
    return q;
}

std::priority_queue<std::pair<float, uint32_t>> flat_search_simd_unroll2(
    float* base, float* query, size_t base_number, size_t vecdim, size_t k) {
    std::priority_queue<std::pair<float, uint32_t>> q;
    for (size_t i = 0; i < base_number; ++i) {
        float dis = inner_product_neon_unroll2(base + i * vecdim, query, vecdim);
        if (q.size() < k) q.push({dis, i});
        else if (dis < q.top().first) { q.push({dis, i}); q.pop(); }
    }
    return q;
}

std::priority_queue<std::pair<float, uint32_t>> flat_search_simd_unroll4(
    float* base, float* query, size_t base_number, size_t vecdim, size_t k) {
    std::priority_queue<std::pair<float, uint32_t>> q;
    for (size_t i = 0; i < base_number; ++i) {
        float dis = inner_product_neon_unroll4(base + i * vecdim, query, vecdim);
        if (q.size() < k) q.push({dis, i});
        else if (dis < q.top().first) { q.push({dis, i}); q.pop(); }
    }
    return q;
}

std::priority_queue<std::pair<float, uint32_t>> flat_search_simd_optA(
    float* base, float* query, size_t base_number, size_t vecdim, size_t k) {
    std::priority_queue<std::pair<float, uint32_t>> q;
    for (size_t i = 0; i < base_number; ++i) {
        float dis = inner_product_neon_optA(base + i * vecdim, query, vecdim);
        if (q.size() < k) q.push({dis, i});
        else if (dis < q.top().first) { q.push({dis, i}); q.pop(); }
    }
    return q;
}

std::priority_queue<std::pair<float, uint32_t>> flat_search_simd_optB(
    float* base, float* query, size_t base_number, size_t vecdim, size_t k) {
    std::priority_queue<std::pair<float, uint32_t>> q;
    for (size_t i = 0; i < base_number; ++i) {
        float dis = inner_product_neon_optB(base + i * vecdim, query, vecdim);
        if (q.size() < k) q.push({dis, i});
        else if (dis < q.top().first) { q.push({dis, i}); q.pop(); }
    }
    return q;
}

std::priority_queue<std::pair<float, uint32_t>> flat_search_simd_optC(
    float* base, float* query, size_t base_number, size_t vecdim, size_t k) {
    std::priority_queue<std::pair<float, uint32_t>> q;
    for (size_t i = 0; i < base_number; ++i) {
        float dis = inner_product_neon_optC(base + i * vecdim, query, vecdim);
        if (q.size() < k) q.push({dis, i});
        else if (dis < q.top().first) { q.push({dis, i}); q.pop(); }
    }
    return q;
}

//SQ（标量量化）相关函数
// 计算两个 int8 向量的点积，一次处理 16 个元素
inline int32_t dot_int8_neon(const int8_t* a, const int8_t* b, size_t d) {
    int32x4_t sum = vdupq_n_s32(0);
    size_t i = 0;
    for (; i + 16 <= d; i += 16) {
        int8x16_t va = vld1q_s8(a + i);
        int8x16_t vb = vld1q_s8(b + i);
        int16x8_t prod_low = vmull_s8(vget_low_s8(va), vget_low_s8(vb));
        int16x8_t prod_high = vmull_s8(vget_high_s8(va), vget_high_s8(vb));
        sum = vpadalq_s16(sum, prod_low);
        sum = vpadalq_s16(sum, prod_high);
    }
    int32_t total = vaddvq_s32(sum);
    for (; i < d; ++i) total += a[i] * b[i];
    return total;
}

// SQ 两阶段检索：粗排使用 int8 点积，精排使用精确浮点内积
std::priority_queue<std::pair<float, uint32_t>> sq_search(
    float* base,
    const int8_t* base_quant,
    float* query,
    const float* dim_min,
    const float* dim_max,
    size_t base_number,
    size_t vecdim,
    size_t k,
    size_t p)
{
    // 量化查询向量
    std::vector<int8_t> query_quant(vecdim);
    for (size_t d = 0; d < vecdim; ++d) {
        float t = (query[d] - dim_min[d]) / (dim_max[d] - dim_min[d]);
        if (t < 0.0f) t = 0.0f;
        if (t > 1.0f) t = 1.0f;
        query_quant[d] = static_cast<int8_t>(t * 255.0f - 128.0f);
    }

    // 粗排：计算所有 base 向量的近似距离
    std::vector<std::pair<int32_t, uint32_t>> approx(base_number);
    for (size_t i = 0; i < base_number; ++i) {
        int32_t dot = dot_int8_neon(base_quant + i * vecdim, query_quant.data(), vecdim);
        approx[i] = {dot, i};
    }
    std::partial_sort(approx.begin(), approx.begin() + p, approx.end(),
                      std::greater<std::pair<int32_t, uint32_t>>());

    // 精排：对前 p 个候选使用精确浮点距离
    std::priority_queue<std::pair<float, uint32_t>> q;
    for (size_t j = 0; j < p; ++j) {
        uint32_t idx = approx[j].second;
        float dis = inner_product_neon_optB(base + idx * vecdim, query, vecdim);
        if (q.size() < k) q.push({dis, idx});
        else if (dis < q.top().first) { q.push({dis, idx}); q.pop(); }
    }
    return q;
}

// PQ（乘积量化）相关函数
// 加载码本：m 个子空间，每个子空间 256 个中心，每个中心 sub_dim 维 float
std::vector<std::vector<float>> load_codebook(const std::string& path, int m, int sub_dim) {
    std::ifstream fin(path, std::ios::binary);
    if (!fin) {
        std::cerr << "Failed to open codebook file: " << path << std::endl;
        exit(1);
    }
    std::vector<std::vector<float>> codebook(m);
    for (int s = 0; s < m; ++s) {
        codebook[s].resize(256 * sub_dim);
        fin.read((char*)codebook[s].data(), 256 * sub_dim * sizeof(float));
        if (!fin) {
            std::cerr << "Error reading codebook for subspace " << s << std::endl;
            exit(1);
        }
    }
    fin.close();
    return codebook;
}

// 加载编码：m 个子空间，每个子空间 base_num 个 uint8
std::vector<std::vector<uint8_t>> load_codes(const std::string& path, int m, size_t base_num) {
    std::ifstream fin(path, std::ios::binary);
    if (!fin) {
        std::cerr << "Failed to open codes file: " << path << std::endl;
        exit(1);
    }
    std::vector<std::vector<uint8_t>> codes(m);
    for (int s = 0; s < m; ++s) {
        codes[s].resize(base_num);
        fin.read((char*)codes[s].data(), base_num);
        if (!fin) {
            std::cerr << "Error reading codes for subspace " << s << std::endl;
            exit(1);
        }
    }
    fin.close();
    return codes;
}
// 为单个子空间构建查找表（LUT），256 个中心，利用 SIMD 内积
inline void build_lut_subspace(const float* sub_q, const float* codebook_sub, float* lut_sub, int sub_dim) {
    for (int c = 0; c < 256; ++c) {
        const float* center = codebook_sub + c * sub_dim;
        float dist = inner_product_neon_optB(center, sub_q, sub_dim);
        lut_sub[c] = dist;
    }
}

// PQ 基础版：全量扫描，标量查表累加
std::priority_queue<std::pair<float, uint32_t>> pq_search(
    float* base,
    float* query,
    const std::vector<std::vector<float>>& codebook,
    const std::vector<std::vector<uint8_t>>& codes,
    size_t base_num,
    size_t vecdim,
    size_t k,
    size_t p)
{
    int m = codebook.size();
    int sub_dim = vecdim / m;

    // LUT 构建
    std::vector<std::vector<float>> lut(m, std::vector<float>(256));
    for (int s = 0; s < m; ++s) {
        const float* sub_q = query + s * sub_dim;
        const float* codebook_s = codebook[s].data();
        float* lut_s = lut[s].data();
        build_lut_subspace(sub_q, codebook_s, lut_s, sub_dim);
    }

    // 粗排：全量查表累加
    std::vector<std::pair<float, uint32_t>> approx(base_num);
    for (size_t i = 0; i < base_num; ++i) {
        float dist = 0.0f;
        for (int s = 0; s < m; ++s) {
            dist += lut[s][codes[s][i]];
        }
        approx[i] = {dist, i};
    }
    std::partial_sort(approx.begin(), approx.begin() + p, approx.end());

    // 精排
    std::priority_queue<std::pair<float, uint32_t>> q;
    for (size_t j = 0; j < p; ++j) {
        uint32_t idx = approx[j].second;
        float dis = inner_product_neon_optB(base + idx * vecdim, query, vecdim);
        if (q.size() < k) q.push({dis, idx});
        else if (dis < q.top().first) { q.push({dis, idx}); q.pop(); }
    }
    return q;
}

// PQ 优化版：批量处理（8 个向量）、手工展开、软件预取
inline std::priority_queue<std::pair<float, uint32_t>> pq_search_optimized(
    float* base,
    const float* query,               // 增加 const
    const std::vector<std::vector<float>>& codebook,
    const std::vector<std::vector<uint8_t>>& codes,
    size_t base_num,
    size_t vecdim,
    size_t k,
    size_t p)
{
    int m = codebook.size();
    int sub_dim = vecdim / m;
    const size_t BLOCK = 8;

    // LUT 构建（同基础版）
    std::vector<std::vector<float>> lut(m, std::vector<float>(256));
    #pragma omp parallel for
    for (int s = 0; s < m; ++s) {
        const float* sub_q = query + s * sub_dim;
        const float* cb_aos = codebook[s].data();
        float* lut_s = lut[s].data();
        build_lut_subspace(sub_q, cb_aos, lut_s, sub_dim);
    }

    // 粗排：批量处理，手工展开，预取
    std::vector<std::pair<float, uint32_t>> approx(base_num);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < base_num; i += BLOCK) {
        float dist[BLOCK] = {0};
        size_t valid = std::min(BLOCK, base_num - i);

        for (int s = 0; s < m; ++s) {
            const uint8_t* code_ptr = codes[s].data() + i;
            const float* lut_s = lut[s].data();

            __builtin_prefetch(code_ptr + 16, 0, 1);
            __builtin_prefetch(lut_s, 0, 3);

            if (valid == BLOCK) {
                dist[0] += lut_s[code_ptr[0]];
                dist[1] += lut_s[code_ptr[1]];
                dist[2] += lut_s[code_ptr[2]];
                dist[3] += lut_s[code_ptr[3]];
                dist[4] += lut_s[code_ptr[4]];
                dist[5] += lut_s[code_ptr[5]];
                dist[6] += lut_s[code_ptr[6]];
                dist[7] += lut_s[code_ptr[7]];
            } else {
                for (size_t j = 0; j < valid; ++j) {
                    dist[j] += lut_s[code_ptr[j]];
                }
            }
        }

        for (size_t j = 0; j < valid; ++j) {
            approx[i + j] = {dist[j], static_cast<uint32_t>(i + j)};
        }
    }

    std::partial_sort(approx.begin(), approx.begin() + p, approx.end());

    // 精排
    std::priority_queue<std::pair<float, uint32_t>> q;
    for (size_t j = 0; j < p; ++j) {
        uint32_t idx = approx[j].second;
        float dis = inner_product_neon_optB(base + idx * vecdim, query, vecdim);
        if (q.size() < k) q.push({dis, idx});
        else if (dis < q.top().first) { q.push({dis, idx}); q.pop(); }
    }
    return q;
}
// IVF + PQ 高级索引（附录里面提到的AI辅助进阶优化）

struct IVFIndex {
    std::vector<std::vector<uint32_t>> lists;
    int n_centroids;
};

// 加载 IVF 中心点
inline std::vector<float> load_ivf_centroids(const std::string& path, int& n_centroids, int vecdim) {
    std::ifstream fin(path, std::ios::binary);
    if (!fin) {
        std::cerr << "Failed to open " << path << std::endl;
        exit(1);
    }
    fin.seekg(0, std::ios::end);
    size_t file_size = fin.tellg();
    fin.seekg(0, std::ios::beg);
    n_centroids = file_size / (vecdim * sizeof(float));
    std::vector<float> centroids(n_centroids * vecdim);
    fin.read((char*)centroids.data(), file_size);
    fin.close();
    return centroids;
}

// 加载倒排列表
inline IVFIndex load_ivf_inverted(const std::string& path) {
    std::ifstream fin(path, std::ios::binary);
    if (!fin) {
        std::cerr << "Failed to open " << path << std::endl;
        exit(1);
    }
    IVFIndex idx;
    while (true) {
        uint32_t len;
        fin.read((char*)&len, 4);
        if (!fin) break;
        std::vector<uint32_t> lst(len);
        if (len > 0) {
            fin.read((char*)lst.data(), len * sizeof(uint32_t));
        }
        idx.lists.push_back(std::move(lst));
    }
    idx.n_centroids = idx.lists.size();
    fin.close();
    return idx;
}

// IVF + PQ 优化版搜索
inline std::priority_queue<std::pair<float, uint32_t>> ivf_pq_search_optimized(
    float* base, float* query,
    const std::vector<std::vector<float>>& pq_codebook,
    const std::vector<std::vector<uint8_t>>& pq_codes,
    const std::vector<float>& ivf_centroids,
    const IVFIndex& ivf_index,
    size_t base_num, size_t vecdim, size_t k, size_t p, int nprobe)
{
    int m = pq_codebook.size();
    int sub_dim = vecdim / m;

    // 1. 选择最近的 nprobe 个中心
    std::vector<std::pair<float, int>> cent_dist(ivf_index.n_centroids);
    for (int c = 0; c < ivf_index.n_centroids; ++c) {
        float dist = inner_product_neon_optB(query, &ivf_centroids[c * vecdim], vecdim);
        cent_dist[c] = {dist, c};
    }
    std::partial_sort(cent_dist.begin(), cent_dist.begin() + nprobe, cent_dist.end());
    std::vector<int> selected;
    for (int i = 0; i < nprobe; ++i) selected.push_back(cent_dist[i].second);

    // 2. 收集所有选中中心对应的 base 索引
    std::vector<uint32_t> cand_indices;
    for (int c : selected) {
        cand_indices.insert(cand_indices.end(), ivf_index.lists[c].begin(), ivf_index.lists[c].end());
    }
    if (cand_indices.empty()) return {};

    // 3. 构建 LUT
    std::vector<std::vector<float>> lut(m, std::vector<float>(256));
    for (int s = 0; s < m; ++s) {
        const float* sub_q = query + s * sub_dim;
        const float* cb = pq_codebook[s].data();
        float* lut_s = lut[s].data();
        for (int c = 0; c < 256; ++c) {
            lut_s[c] = inner_product_neon_optB(cb + c * sub_dim, sub_q, sub_dim);
        }
    }

    // 4. 对候选索引执行查表累加
    const size_t BLOCK = 8;
    std::vector<std::pair<float, uint32_t>> approx;
    size_t num_cand = cand_indices.size();
    for (size_t idx = 0; idx < num_cand; idx += BLOCK) {
        size_t valid = std::min(BLOCK, num_cand - idx);
        float dist[BLOCK] = {0};
        for (int s = 0; s < m; ++s) {
            const uint8_t* code_ptr = pq_codes[s].data();
            const float* lut_s = lut[s].data();
            for (size_t j = 0; j < valid; ++j) {
                uint32_t base_idx = cand_indices[idx + j];
                uint8_t id = code_ptr[base_idx];
                dist[j] += lut_s[id];
            }
        }
        for (size_t j = 0; j < valid; ++j) {
            approx.emplace_back(dist[j], cand_indices[idx + j]);
        }
    }

    // 5. 取前 p 个候选并精排
    if (approx.size() > p) {
        std::partial_sort(approx.begin(), approx.begin() + p, approx.end());
        approx.resize(p);
    } else {
        std::sort(approx.begin(), approx.end());
    }

    std::priority_queue<std::pair<float, uint32_t>> q;
    for (auto& item : approx) {
        float dis = inner_product_neon_optB(base + item.second * vecdim, query, vecdim);
        if (q.size() < k) q.push({dis, item.second});
        else if (dis < q.top().first) { q.push({dis, item.second}); q.pop(); }
    }
    return q;
}
#endif // MY_SIMD_H