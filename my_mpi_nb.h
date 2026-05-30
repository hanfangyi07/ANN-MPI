// my_mpi_nb.h
#ifndef MY_MPI_NB_H
#define MY_MPI_NB_H

#include <mpi.h>
#include <vector>
#include <queue>
#include "my_multithread.h"

// 纯本地搜索，输出全局索引的距离和编号数组
inline void local_ivf_pq_search(
    float* local_base,
    int local_n,
    int start_global,
    const float* query,
    const std::vector<std::vector<float>>& codebook,
    const std::vector<std::vector<uint8_t>>& local_codes,
    const std::vector<float>& centroids,
    const std::vector<std::vector<uint32_t>>& local_lists,
    int vecdim, int k, int p_pq, int nprobe,
    std::vector<float>& out_dists,
    std::vector<uint32_t>& out_indices)
{
    auto local_pq = ivf_pq_search_singlethread(local_base, query, codebook, local_codes,
                                               centroids, local_lists,
                                               vecdim, k, p_pq, nprobe);
    // 转为全局索引
    std::priority_queue<std::pair<float, uint32_t>> pq_global;
    while (!local_pq.empty()) {
        auto item = local_pq.top();
        local_pq.pop();
        pq_global.push({item.first, static_cast<uint32_t>(start_global + item.second)});
    }
    out_dists.clear();
    out_indices.clear();
    while (!pq_global.empty()) {
        auto item = pq_global.top();
        out_dists.push_back(item.first);
        out_indices.push_back(item.second);
        pq_global.pop();
    }
    // 在 out_indices 填充完毕后，确保至少 k 个元素
if (out_dists.size() < k) {
    out_dists.resize(k, std::numeric_limits<float>::max());
    out_indices.resize(k, 0);
}
}

#endif