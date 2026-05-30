// ivf_hnsw_mpi.h
#ifndef IVF_HNSW_MPI_H
#define IVF_HNSW_MPI_H

#include <mpi.h>
#include <vector>
#include <queue>
#include <algorithm>
#include <cstdint>
#include <omp.h>
#include "hnswlib/hnswlib/hnswlib.h"
#include "my_simd.h"            

extern double g_total_gather;
extern double g_total_merge;
extern int g_query_count;

// 为每个 IVF 簇构建独立的 HNSW 索引，同时分配对应的空间对象
inline void build_all_cluster_hnsw(
    float* base,                                    // 完整 base 数组
    const std::vector<std::vector<uint32_t>>& global_lists, // 倒排列表
    size_t vecdim,
    int n_centroids,
    std::vector<hnswlib::InnerProductSpace*>& spaces,       // 输出：与索引一一对应
    std::vector<hnswlib::HierarchicalNSW<float>*>& indices, // 输出：每个簇的 HNSW 指针
    int M = 16,
    int efConstruction = 150)
{
    spaces.resize(n_centroids, nullptr);
    indices.resize(n_centroids, nullptr);

    #pragma omp parallel for schedule(dynamic)
    for (int c = 0; c < n_centroids; ++c) {
        const auto& list = global_lists[c];
        if (list.empty()) continue;

        // 每个簇拥有独立的距离空间和索引
        hnswlib::InnerProductSpace* space = new hnswlib::InnerProductSpace(vecdim);
        hnswlib::HierarchicalNSW<float>* idx =
            new hnswlib::HierarchicalNSW<float>(space, list.size(), M, efConstruction);

        // 添加簇内向量，label 使用局部索引（0,1,2,...）
        for (size_t i = 0; i < list.size(); ++i) {
            uint32_t global_idx = list[i];
            idx->addPoint(base + global_idx * vecdim, static_cast<hnswlib::labeltype>(i));
        }

        spaces[c] = space;
        indices[c] = idx;
    }
}

// MPI IVF+HNSW 搜索主函数
inline std::priority_queue<std::pair<float, uint32_t>>
mpi_ivf_hnsw_search(
    const std::vector<hnswlib::HierarchicalNSW<float>*>& cluster_indices,
    const std::vector<float>& centroids,
    const std::vector<std::vector<uint32_t>>& global_lists,
    int n_centroids,
    const float* query,
    size_t vecdim,
    size_t k,
    int nprobe,
     int ef,  
    int rank,
    int nprocs,
    double &local_elapsed_out)
{
    double t1, t2;

    // 1. 粗排：所有进程独立完成
    std::vector<std::pair<float, int>> cent_dist(n_centroids);
    for (int c = 0; c < n_centroids; ++c) {
        const float* center = &centroids[c * vecdim];
        cent_dist[c] = { inner_product_neon_optB(center, query, vecdim), c };
    }
    std::partial_sort(cent_dist.begin(), cent_dist.begin() + nprobe, cent_dist.end());
    std::vector<int> selected_clusters(nprobe);
    for (int i = 0; i < nprobe; ++i) {
        selected_clusters[i] = cent_dist[i].second;
    }

    // 2. 轮询划分簇给各个进程
    std::vector<int> my_clusters;
    for (int i = rank; i < nprobe; i += nprocs) {
        my_clusters.push_back(selected_clusters[i]);
    }

    // 3. 进程内多线程 HNSW 搜索（每个簇的索引独立，可并行）
    t1 = MPI_Wtime();
    std::priority_queue<std::pair<float, uint32_t>> local_heap;

    #pragma omp parallel
    {
        std::priority_queue<std::pair<float, uint32_t>> thread_heap;
        #pragma omp for schedule(dynamic)
        for (size_t idx = 0; idx < my_clusters.size(); ++idx) {
            int cid = my_clusters[idx];
            auto* idx_ptr = cluster_indices[cid];
            if (!idx_ptr) continue;
           idx_ptr->setEf(ef);
            auto res = idx_ptr->searchKnn(query, k);
            const auto& clist = global_lists[cid];
            while (!res.empty()) {
                auto item = res.top();
                res.pop();
                uint32_t global_idx = clist[item.second];
                float dist = item.first;
                if (thread_heap.size() < k) {
                    thread_heap.push({dist, global_idx});
                } else if (dist < thread_heap.top().first) {
                    thread_heap.push({dist, global_idx});
                    thread_heap.pop();
                }
            }
        }
        // 归并线程局部堆到进程局部堆
        #pragma omp critical
        {
            while (!thread_heap.empty()) {
                auto item = thread_heap.top();
                thread_heap.pop();
                if (local_heap.size() < k) {
                    local_heap.push(item);
                } else if (item.first < local_heap.top().first) {
                    local_heap.push(item);
                    local_heap.pop();
                }
            }
        }
    }
    t2 = MPI_Wtime();
    double local_elapsed = t2 - t1;

    // 4. 准备 MPI 通信
    std::vector<float> local_dist;
    std::vector<uint32_t> local_idx;
    while (!local_heap.empty()) {
        auto item = local_heap.top();
        local_dist.push_back(item.first);
        local_idx.push_back(item.second);
        local_heap.pop();
    }
    int local_cnt = local_dist.size();

    // 5. 收集各进程候选数量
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

    // 6. Gatherv
    MPI_Gatherv(local_dist.data(), local_cnt, MPI_FLOAT,
                all_dist.data(), recv_counts.data(), displs_gather.data(), MPI_FLOAT,
                0, MPI_COMM_WORLD);
    MPI_Gatherv(local_idx.data(), local_cnt, MPI_UINT32_T,
                all_idx.data(), recv_counts.data(), displs_gather.data(), MPI_UINT32_T,
                0, MPI_COMM_WORLD);
    t2 = MPI_Wtime();
    double gather_elapsed = t2 - t1;

    // 7. rank 0 归并全局 top‑k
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

#endif // IVF_HNSW_MPI_H