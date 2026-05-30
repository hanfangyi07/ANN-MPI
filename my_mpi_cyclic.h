// my_mpi_cyclic.h
#ifndef MY_MPI_CYCLIC_H
#define MY_MPI_CYCLIC_H

#include <mpi.h>
#include <vector>
#include <queue>
#include <algorithm>
#include <cstdint>
#include "my_multithread.h"   // 包含 ivf_pq_search_singlethread

extern double g_total_gather;
extern double g_total_merge;
extern int g_query_count;

// ------------------------------------------------------------
// 辅助函数：计算本地实际访问的候选数（与 my_mpi.h 中相同）
// ------------------------------------------------------------
inline size_t count_local_visits(
    const float* query,
    const std::vector<float>& centroids,
    const std::vector<std::vector<uint32_t>>& local_lists,
    int n_centroids, int vecdim, int nprobe)
{
    std::vector<std::pair<float, int>> cent_dist(n_centroids);
    for (int c = 0; c < n_centroids; ++c) {
        float dist = 0.0f;
        const float* cent = &centroids[c * vecdim];
        for (int d = 0; d < vecdim; ++d) {
            float diff = query[d] - cent[d];
            dist += diff * diff;
        }
        cent_dist[c] = {dist, c};
    }
    std::partial_sort(cent_dist.begin(),
                      cent_dist.begin() + std::min(nprobe, n_centroids),
                      cent_dist.end());
    size_t visited = 0;
    for (int i = 0; i < nprobe && i < n_centroids; ++i) {
        int cid = cent_dist[i].second;
        visited += local_lists[cid].size();
    }
    return visited;
}

// ------------------------------------------------------------
// 循环划分：计算每个进程的向量数和偏移
// ------------------------------------------------------------
inline void compute_cyclic_partition(
    int base_number, int nprocs,
    std::vector<int>& sendcounts,
    std::vector<int>& displs)
{
    sendcounts.assign(nprocs, 0);
    displs.assign(nprocs, 0);
    for (int i = 0; i < base_number; ++i)
        sendcounts[i % nprocs]++;
    int offset = 0;
    for (int i = 0; i < nprocs; ++i) {
        displs[i] = offset;
        offset += sendcounts[i];
    }
}

// ------------------------------------------------------------
// 构建循环划分的 Scatterv 参数
// ------------------------------------------------------------
inline void build_cyclic_scatterv_params(
    int base_number, int nprocs, int vecdim,
    std::vector<int>& sendcounts,
    std::vector<int>& displs,
    std::vector<int>& sendcounts_elem,
    std::vector<int>& displs_elem)
{
    compute_cyclic_partition(base_number, nprocs, sendcounts, displs);
    sendcounts_elem.resize(nprocs);
    displs_elem.resize(nprocs);
    for (int i = 0; i < nprocs; ++i) {
        sendcounts_elem[i] = sendcounts[i] * vecdim;
        displs_elem[i]   = displs[i]   * vecdim;
    }
}

// ------------------------------------------------------------
// 为循环划分构建局部倒排列表（存储局部索引）
// ------------------------------------------------------------
inline void build_local_inverted_lists_cyclic(
    const std::vector<std::vector<uint32_t>>& global_lists,
    int rank, int nprocs,
    std::vector<std::vector<uint32_t>>& local_lists)
{
    int n_centroids = global_lists.size();
    local_lists.assign(n_centroids, std::vector<uint32_t>());
    for (int c = 0; c < n_centroids; ++c) {
        for (uint32_t gid : global_lists[c]) {
            if (static_cast<int>(gid % nprocs) != rank) continue;
            // 局部索引 = (全局索引 - rank) / nprocs
            uint32_t local_idx = (gid - rank) / nprocs;
            local_lists[c].push_back(local_idx);
        }
    }
}

// ------------------------------------------------------------
// 循环划分版本的 MPI 并行搜索函数
// ------------------------------------------------------------
inline std::priority_queue<std::pair<float, uint32_t>>
mpi_ivf_pq_search_cyclic(
    float* local_base,
    int local_n,
    int rank,                // 本进程 rank（用于索引转换）
    int nprocs_for_cyclic,   // 进程总数（用于索引转换）
    const float* query,
    const std::vector<std::vector<float>>& codebook,
    const std::vector<std::vector<uint8_t>>& local_codes,
    const std::vector<float>& centroids,
    const std::vector<std::vector<uint32_t>>& local_lists,
    int vecdim, int k, int p_pq, int nprobe,
    int rank_comm,           // MPI 通信域中的 rank（通常等于 rank）
    int nprocs_comm,
    size_t &local_visited,
    double &local_elapsed_out)
{
    double t1, t2;
    int n_centroids = centroids.size() / vecdim;
    local_visited = count_local_visits(query, centroids, local_lists,
                                       n_centroids, vecdim, nprobe);

    // 1. 本地搜索
    t1 = MPI_Wtime();
    auto local_pq = ivf_pq_search_singlethread(local_base, query, codebook, local_codes,
                                               centroids, local_lists,
                                               vecdim, k, p_pq, nprobe);
    t2 = MPI_Wtime();
    double local_elapsed = t2 - t1;

    // 2. 将局部索引转为全局索引（循环划分公式）
    std::priority_queue<std::pair<float, uint32_t>> local_pq_global;
    while (!local_pq.empty()) {
        auto item = local_pq.top();
        local_pq.pop();
        // 循环划分：global_idx = rank + local_idx * nprocs
        uint32_t global_idx = rank + item.second * nprocs_for_cyclic;
        local_pq_global.push({item.first, global_idx});
    }

    // 3. 转换为数组准备发送
    std::vector<float> local_dist;
    std::vector<uint32_t> local_idx;
    while (!local_pq_global.empty()) {
        auto item = local_pq_global.top();
        local_dist.push_back(item.first);
        local_idx.push_back(item.second);
        local_pq_global.pop();
    }
    int local_cnt = local_dist.size();

    // 4. 收集各进程候选数量
    t1 = MPI_Wtime();
    std::vector<int> recv_counts(nprocs_comm);
    MPI_Gather(&local_cnt, 1, MPI_INT, recv_counts.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);

    std::vector<float> all_dist;
    std::vector<uint32_t> all_idx;
    std::vector<int> displs_gather(nprocs_comm, 0);
    if (rank_comm == 0) {
        for (int i = 1; i < nprocs_comm; ++i)
            displs_gather[i] = displs_gather[i-1] + recv_counts[i-1];
        int total = displs_gather[nprocs_comm-1] + recv_counts[nprocs_comm-1];
        all_dist.resize(total);
        all_idx.resize(total);
    }

    // 5. Gatherv
    MPI_Gatherv(local_dist.data(), local_cnt, MPI_FLOAT,
                all_dist.data(), recv_counts.data(), displs_gather.data(), MPI_FLOAT,
                0, MPI_COMM_WORLD);
    MPI_Gatherv(local_idx.data(), local_cnt, MPI_UINT32_T,
                all_idx.data(), recv_counts.data(), displs_gather.data(), MPI_UINT32_T,
                0, MPI_COMM_WORLD);
    t2 = MPI_Wtime();
    double gather_elapsed = t2 - t1;

    // 6. rank 0 归并
    std::priority_queue<std::pair<float, uint32_t>> global_heap;
    if (rank_comm == 0) {
        t1 = MPI_Wtime();
        for (size_t i = 0; i < all_dist.size(); ++i) {
            float d = all_dist[i];
            uint32_t idx = all_idx[i];
            if (global_heap.size() < k) {
                global_heap.push({d, idx});
            } else if (d < global_heap.top().first) {
                global_heap.push({d, idx});
                global_heap.pop();
            }
        }
        t2 = MPI_Wtime();
        double merge_elapsed = t2 - t1;
        g_total_gather += gather_elapsed;
        g_total_merge += merge_elapsed;
        g_query_count++;
    }

    local_elapsed_out = local_elapsed;
    return global_heap;
}

#endif