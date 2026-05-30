// my_mpi_hnsw.h
#ifndef MY_MPI_HNSW_H
#define MY_MPI_HNSW_H

#include <mpi.h>
#include <vector>
#include <queue>
#include <algorithm>
#include "hnswlib/hnswlib/hnswlib.h" 
#include <cstdint>

extern double g_total_gather;
extern double g_total_merge;
extern int g_query_count;

// 数据划分 HNSW 并行搜索函数
inline std::priority_queue<std::pair<float, uint32_t>>
mpi_partitioned_hnsw_search(
    hnswlib::HierarchicalNSW<float>* local_hnsw,
    const float* query,
    size_t k,
    int start_global,           // 本进程 base 子集在全局中的起始索引
    int rank,
    int nprocs,
    double &local_elapsed_out)  // 传出本地搜索耗时
{
    double t1, t2;

    // 1. 局部 HNSW 搜索
    t1 = MPI_Wtime();
    auto local_pq = local_hnsw->searchKnn(query, k);
    t2 = MPI_Wtime();
    double local_elapsed = t2 - t1;

    // 2. 将 HNSW 返回的标签（局部索引）转为全局索引
    std::priority_queue<std::pair<float, uint32_t>> local_pq_global;
    while (!local_pq.empty()) {
        auto item = local_pq.top();
        local_pq.pop();
        // item.second 是局部索引 (0..local_n-1)
        local_pq_global.push({item.first, static_cast<uint32_t>(item.second + start_global)});
    }

    // 3. 转换为数组，准备 MPI 通信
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
    std::vector<int> recv_counts(nprocs);
    MPI_Gather(&local_cnt, 1, MPI_INT, recv_counts.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);

    std::vector<float> all_dist;
    std::vector<uint32_t> all_idx;
    std::vector<int> displs_gather(nprocs, 0);
    if (rank == 0) {
        for (int i = 1; i < nprocs; ++i)
            displs_gather[i] = displs_gather[i-1] + recv_counts[i-1];
        int total = displs_gather[nprocs-1] + recv_counts[nprocs-1];
        all_dist.resize(total);
        all_idx.resize(total);
    }

    // 5. 收集距离和索引 (Gatherv)
    MPI_Gatherv(local_dist.data(), local_cnt, MPI_FLOAT,
                all_dist.data(), recv_counts.data(), displs_gather.data(), MPI_FLOAT,
                0, MPI_COMM_WORLD);
    MPI_Gatherv(local_idx.data(), local_cnt, MPI_UINT32_T,
                all_idx.data(), recv_counts.data(), displs_gather.data(), MPI_UINT32_T,
                0, MPI_COMM_WORLD);
    t2 = MPI_Wtime();
    double gather_elapsed = t2 - t1;

    // 6. rank 0 归并全局 top‑k
    std::priority_queue<std::pair<float, uint32_t>> global_heap;
    if (rank == 0) {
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