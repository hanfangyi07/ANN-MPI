// hnsw_hnsw_mpi.h
#ifndef HNSW_HNSW_MPI_H
#define HNSW_HNSW_MPI_H

#include <mpi.h>
#include <vector>
#include <queue>
#include <algorithm>
#include <cstdint>
#include <omp.h>
#include <cmath>
#include <limits>
#include "hnswlib/hnswlib/hnswlib.h"      
#include "my_simd.h"

extern double g_total_gather;
extern double g_total_merge;
extern int g_query_count;

// L2 归一化
inline void normalize_vector(float* vec, size_t dim) {
    float norm = 0.0f;
    for (size_t i = 0; i < dim; ++i) norm += vec[i] * vec[i];
    if (norm == 0.0f) return;
    float inv = 1.0f / std::sqrt(norm);
    for (size_t i = 0; i < dim; ++i) vec[i] *= inv;
}

struct TwoLevelHNSW {
    int n_groups;
    size_t vecdim;
    hnswlib::InnerProductSpace* top_space = nullptr;
    hnswlib::HierarchicalNSW<float>* top_hnsw = nullptr;
    std::vector<hnswlib::InnerProductSpace*> sub_spaces;
    std::vector<hnswlib::HierarchicalNSW<float>*> sub_hnsw;
    std::vector<std::vector<uint32_t>> group_global_ids;
};

// ------------------------------------------------------------
// 构建两层 HNSW（带重分配，形成准聚类）
// ------------------------------------------------------------
inline void build_two_level_hnsw(
    float* base,
    size_t base_number,
    size_t vecdim,
    int n_groups,
    TwoLevelHNSW& tidx,
    int M = 16,
    int efConstruction = 150)
{
    tidx.n_groups = n_groups;
    tidx.vecdim = vecdim;

    // ----- 1. 归一化所有 base 向量 -----
    #pragma omp parallel for
    for (size_t i = 0; i < base_number; ++i) {
        normalize_vector(base + i * vecdim, vecdim);
    }

    // ----- 2. 初始连续分块，计算初始质心 -----
    std::vector<float> centroids(n_groups * vecdim, 0.0f);
    std::vector<size_t> init_sizes(n_groups, 0);
    size_t chunk = base_number / n_groups;
    size_t rem = base_number % n_groups;
    size_t start = 0;
    for (int g = 0; g < n_groups; ++g) {
        size_t sz = chunk + (g < rem ? 1 : 0);
        init_sizes[g] = sz;
        for (size_t i = start; i < start + sz; ++i) {
            const float* vec = base + i * vecdim;
            for (int d = 0; d < vecdim; ++d)
                centroids[g * vecdim + d] += vec[d];
        }
        for (int d = 0; d < vecdim; ++d)
            centroids[g * vecdim + d] /= sz;
        normalize_vector(&centroids[g * vecdim], vecdim);  // 归一化质心
        start += sz;
    }

    // ----- 3. 重分配：将每个向量分配给距离最近的质心 -----
    std::vector<std::vector<uint32_t>> new_groups(n_groups);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < base_number; ++i) {
        const float* vec = base + i * vecdim;
        float best_dist = std::numeric_limits<float>::max();
        int best_g = 0;
        for (int g = 0; g < n_groups; ++g) {
            const float* cent = &centroids[g * vecdim];
            float dist = 0.0f;
            // 归一化后 L2 距离等价于 2-2*cos，单调关系不变，可用 L2
            for (int d = 0; d < vecdim; ++d) {
                float diff = vec[d] - cent[d];
                dist += diff * diff;
            }
            if (dist < best_dist) {
                best_dist = dist;
                best_g = g;
            }
        }
        new_groups[best_g].push_back(i);
    }
    tidx.group_global_ids = std::move(new_groups);

    // ----- 4. 重新计算每个组的质心（基于新分组） -----
    std::vector<float> new_centroids(n_groups * vecdim, 0.0f);
    for (int g = 0; g < n_groups; ++g) {
        const auto& group = tidx.group_global_ids[g];
        if (group.empty()) continue;
        float* cent = &new_centroids[g * vecdim];
        for (uint32_t idx : group) {
            const float* vec = base + idx * vecdim;
            for (int d = 0; d < vecdim; ++d) cent[d] += vec[d];
        }
        for (int d = 0; d < vecdim; ++d) cent[d] /= group.size();
        normalize_vector(cent, vecdim);
    }
    centroids = std::move(new_centroids);  // 更新质心

    // ----- 5. 构建顶层 HNSW（使用新质心） -----
    tidx.top_space = new hnswlib::InnerProductSpace(vecdim);
    tidx.top_hnsw = new hnswlib::HierarchicalNSW<float>(
        tidx.top_space, n_groups, M, efConstruction);
    for (int g = 0; g < n_groups; ++g) {
        if (tidx.group_global_ids[g].empty()) continue;
        tidx.top_hnsw->addPoint(&centroids[g * vecdim], g);
    }
    tidx.top_hnsw->setEf(32);  // 可调

    // ----- 6. 并行构建子 HNSW -----
    tidx.sub_spaces.resize(n_groups, nullptr);
    tidx.sub_hnsw.resize(n_groups, nullptr);

    #pragma omp parallel for schedule(dynamic)
    for (int g = 0; g < n_groups; ++g) {
        const auto& group = tidx.group_global_ids[g];
        if (group.empty()) continue;

        hnswlib::InnerProductSpace* space = new hnswlib::InnerProductSpace(vecdim);
        hnswlib::HierarchicalNSW<float>* sub = new hnswlib::HierarchicalNSW<float>(
            space, group.size(), M, efConstruction);

        for (size_t i = 0; i < group.size(); ++i) {
            uint32_t global_idx = group[i];
            sub->addPoint(base + global_idx * vecdim, i);  // label = local id
        }
        tidx.sub_spaces[g] = space;
        tidx.sub_hnsw[g] = sub;
    }
}

// 搜索函数
inline std::priority_queue<std::pair<float, uint32_t>>
mpi_hnsw_hnsw_search(
    const TwoLevelHNSW& tidx,
    const float* query,
    size_t k,
    int n_probe_groups,
    int sub_ef,
    int rank,
    int nprocs,
    double &local_elapsed_out)
{
    double t1, t2;

    // 1. 顶层搜索
    tidx.top_hnsw->setEf(std::max(32, n_probe_groups * 2));
    auto top_res = tidx.top_hnsw->searchKnn(query, n_probe_groups);
    std::vector<int> selected_groups;
    while (!top_res.empty()) {
        selected_groups.push_back(top_res.top().second);
        top_res.pop();
    }

    // 2. 轮询分配组
    std::vector<int> my_groups;
    for (int i = rank; i < n_probe_groups; i += nprocs) {
        my_groups.push_back(selected_groups[i]);
    }

    // 3. 进程内多线程搜索子 HNSW
    t1 = MPI_Wtime();
    std::priority_queue<std::pair<float, uint32_t>> local_heap;

    #pragma omp parallel
    {
        std::priority_queue<std::pair<float, uint32_t>> thread_heap;
        #pragma omp for schedule(dynamic)
        for (size_t idx = 0; idx < my_groups.size(); ++idx) {
            int gid = my_groups[idx];
            auto* sub = tidx.sub_hnsw[gid];
            if (!sub) continue;
            sub->setEf(sub_ef);
            auto res = sub->searchKnn(query, k);
            const auto& globals = tidx.group_global_ids[gid];
            while (!res.empty()) {
                auto item = res.top();
                res.pop();
                uint32_t global_idx = globals[item.second];
                float dist = item.first;
                if (thread_heap.size() < k) {
                    thread_heap.push({dist, global_idx});
                } else if (dist < thread_heap.top().first) {
                    thread_heap.push({dist, global_idx});
                    thread_heap.pop();
                }
            }
        }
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

    // 4. MPI 通信
    std::vector<float> local_dist;
    std::vector<uint32_t> local_idx;
    while (!local_heap.empty()) {
        auto item = local_heap.top();
        local_dist.push_back(item.first);
        local_idx.push_back(item.second);
        local_heap.pop();
    }
    int local_cnt = local_dist.size();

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

    MPI_Gatherv(local_dist.data(), local_cnt, MPI_FLOAT,
                all_dist.data(), recv_counts.data(), displs_gather.data(), MPI_FLOAT,
                0, MPI_COMM_WORLD);
    MPI_Gatherv(local_idx.data(), local_cnt, MPI_UINT32_T,
                all_idx.data(), recv_counts.data(), displs_gather.data(), MPI_UINT32_T,
                0, MPI_COMM_WORLD);
    t2 = MPI_Wtime();
    double gather_elapsed = t2 - t1;

    // 5. rank 0 归并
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