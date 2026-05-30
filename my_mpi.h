#ifndef MY_MPI_H
#define MY_MPI_H

#include <mpi.h>
#include <vector>
#include <queue>
#include <algorithm>
#include "my_multithread.h"   // 包含 ivf_pq_search_omp
#include <cstdlib>   // std::getenv, std::atoi

extern double g_total_local;
extern double g_total_gather;
extern double g_total_merge;
extern int g_query_count;
// 辅助函数：计算本地倒排列表中会被实际访问的向量总数
inline size_t count_local_visits(
    const float* query,
    const std::vector<float>& centroids,
    const std::vector<std::vector<uint32_t>>& local_lists,
    int n_centroids, int vecdim, int nprobe)
{
    // 1. 计算 query 到所有聚类中心的 L2 距离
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

    // 2. 选出最近的 nprobe 个中心
    std::partial_sort(cent_dist.begin(),
                      cent_dist.begin() + std::min(nprobe, n_centroids),
                      cent_dist.end());

    // 3. 累加这些中心在本地的向量数
    size_t visited = 0;
    for (int i = 0; i < nprobe && i < n_centroids; ++i) {
        int cid = cent_dist[i].second;
        visited += local_lists[cid].size();
    }
    return visited;
}
// 计算每个进程的起始行和本地行数（一维连续划分）
inline void compute_partition(int base_number, int nprocs,
                              std::vector<int>& sendcounts,
                              std::vector<int>& displs) {
    sendcounts.resize(nprocs);
    displs.resize(nprocs);
    int local_n = base_number / nprocs;
    int remainder = base_number % nprocs;
    int offset = 0;
    for (int i = 0; i < nprocs; ++i) {
        sendcounts[i] = local_n + (i < remainder ? 1 : 0);
        displs[i] = offset;
        offset += sendcounts[i];
    }
}

// 构建局部倒排列表：将全局索引转换为局部索引（相对于本进程 base 起始）
inline void build_local_inverted_lists(
    const std::vector<std::vector<uint32_t>>& global_lists,
    int start, int end,
    std::vector<std::vector<uint32_t>>& local_lists) {
    int n_centroids = global_lists.size();
    local_lists.assign(n_centroids, std::vector<uint32_t>());
    for (int c = 0; c < n_centroids; ++c) {
        for (uint32_t gid : global_lists[c]) {
            if (gid >= start && gid < end) {
                local_lists[c].push_back(gid - start);   // 转为局部索引
            }
        }
    }
}

// MPI 并行 IVF‑PQ 搜索（每个进程调用，内部自动通信归并）
inline std::priority_queue<std::pair<float, uint32_t>>
mpi_ivf_pq_search(
    float* local_base,          // 本进程的 base 子集
    int local_n,                // 本进程的 base 数量
    int start_global,           // 本进程 base 子集在全局中的起始索引
    const float* query,
    const std::vector<std::vector<float>>& codebook,
    const std::vector<std::vector<uint8_t>>& local_codes,   // 局部 codes
    const std::vector<float>& centroids,
    const std::vector<std::vector<uint32_t>>& local_lists,
    int vecdim, int k, int p_pq, int nprobe,
    int rank, int nprocs,size_t &local_visited, double &local_elapsed_out)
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

    // 2. 将局部索引转为全局索引
    std::priority_queue<std::pair<float, uint32_t>> local_pq_global;
    while (!local_pq.empty()) {
        auto item = local_pq.top();
        local_pq.pop();
        local_pq_global.push({item.first, start_global + item.second});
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

    // 4. 收集每个进程的候选数量（Gather 到 rank 0）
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

    // 5. 收集距离和索引（Gatherv）
    MPI_Gatherv(local_dist.data(), local_cnt, MPI_FLOAT,
                all_dist.data(), recv_counts.data(), displs_gather.data(), MPI_FLOAT,
                0, MPI_COMM_WORLD);
    MPI_Gatherv(local_idx.data(), local_cnt, MPI_UINT32_T,
                all_idx.data(), recv_counts.data(), displs_gather.data(), MPI_UINT32_T,
                0, MPI_COMM_WORLD);
    t2 = MPI_Wtime();
  double gather_elapsed = t2 - t1;


    // 6. rank 0 归并得到全局 top‑k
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

#ifdef USE_MIXED

// MPI + OpenMP 混合并行版本（每个进程内部使用多线程）
inline std::priority_queue<std::pair<float, uint32_t>>
mpi_ivf_pq_search_mixed(
    float* local_base,          // 本进程的 base 子集
    int local_n,                // 本进程的 base 数量
    int start_global,           // 本进程 base 子集在全局中的起始索引
    const float* query,
    const std::vector<std::vector<float>>& codebook,
    const std::vector<std::vector<uint8_t>>& local_codes,
    const std::vector<float>& centroids,
    const std::vector<std::vector<uint32_t>>& local_lists,
    int vecdim, int k, int p_pq, int nprobe,
    int rank, int nprocs, size_t &local_visited,
    double &local_elapsed_out)
{
    // 统计本地实际访问的向量数
    int n_centroids = centroids.size() / vecdim;
    local_visited = count_local_visits(query, centroids, local_lists,
                                       n_centroids, vecdim, nprobe);
       double t1 = MPI_Wtime();
    // 1. 本地搜索（使用 OpenMP 多线程版本）
    auto local_pq = ivf_pq_search_omp(local_base, query, codebook, local_codes,
                                      centroids, local_lists,
                                      local_n, vecdim, k, p_pq, nprobe);
   double t2 = MPI_Wtime();
    local_elapsed_out = t2 - t1;                                    
                                      
    // 2. 将局部索引转为全局索引
    std::priority_queue<std::pair<float, uint32_t>> local_pq_global;
    while (!local_pq.empty()) {
        auto item = local_pq.top();
        local_pq.pop();
        local_pq_global.push({item.first, start_global + item.second});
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

    // 4. 收集每个进程的候选数量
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

    // 5. 收集距离和索引
    MPI_Gatherv(local_dist.data(), local_cnt, MPI_FLOAT,
                all_dist.data(), recv_counts.data(), displs_gather.data(), MPI_FLOAT,
                0, MPI_COMM_WORLD);
    MPI_Gatherv(local_idx.data(), local_cnt, MPI_UINT32_T,
                all_idx.data(), recv_counts.data(), displs_gather.data(), MPI_UINT32_T,
                0, MPI_COMM_WORLD);

    // 6. rank 0 归并得到全局 top‑k
    std::priority_queue<std::pair<float, uint32_t>> global_heap;
    if (rank == 0) {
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
    }
    return global_heap;
}
#endif
#ifdef USE_PTHREAD


// MPI + Pthread 混合并行版本（内部使用 Pthread 多线程，线程数由 PTHREAD_NUM_THREADS 环境变量控制）
inline std::priority_queue<std::pair<float, uint32_t>>
mpi_ivf_pq_search_pthread(
    float* local_base,
    int local_n,
    int start_global,
    const float* query,
    const std::vector<std::vector<float>>& codebook,
    const std::vector<std::vector<uint8_t>>& local_codes,
    const std::vector<float>& centroids,
    const std::vector<std::vector<uint32_t>>& local_lists,
    int vecdim, int k, int p_pq, int nprobe,
    int rank, int nprocs,size_t &local_visited,
    double &local_elapsed_out)
{
    // 从环境变量 PTHREAD_NUM_THREADS 读取线程数
    int num_threads = 1;
    const char* env = std::getenv("PTHREAD_NUM_THREADS");
    if (env) {
        num_threads = std::atoi(env);
        if (num_threads <= 0) num_threads = 1;
    }

    // 1. 本地搜索（调用 Pthread 多线程版 IVF-PQ 搜索函数）
    int n_centroids = centroids.size() / vecdim;
    local_visited = count_local_visits(query, centroids, local_lists,
                                       n_centroids, vecdim, nprobe);
    double t1 = MPI_Wtime();
    auto local_pq = ivf_pq_search_pthread(
        local_base, query, codebook, local_codes,
        centroids, local_lists,
        local_n, vecdim, k, p_pq, nprobe, num_threads);
    double t2 = MPI_Wtime();
    local_elapsed_out = t2 - t1;

    // 2. 将局部索引转换为全局索引
    std::priority_queue<std::pair<float, uint32_t>> local_pq_global;
    while (!local_pq.empty()) {
        auto item = local_pq.top();
        local_pq.pop();
        local_pq_global.push({item.first, start_global + item.second});
    }

    // 3. 转换为数组准备 MPI 通信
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

    // 5. 收集距离和索引
    MPI_Gatherv(local_dist.data(), local_cnt, MPI_FLOAT,
                all_dist.data(), recv_counts.data(), displs_gather.data(), MPI_FLOAT,
                0, MPI_COMM_WORLD);
    MPI_Gatherv(local_idx.data(), local_cnt, MPI_UINT32_T,
                all_idx.data(), recv_counts.data(), displs_gather.data(), MPI_UINT32_T,
                0, MPI_COMM_WORLD);

    // 6. rank 0 归并全局 top‑k
    std::priority_queue<std::pair<float, uint32_t>> global_heap;
    if (rank == 0) {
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
    }
    return global_heap;
}
#endif
#endif // MY_MPI_H