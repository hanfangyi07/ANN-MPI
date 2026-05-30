#include <iostream>
#include <vector>
#include <set>
#include <cstring>
#include <string>
#include "mpi.h"
#include "my_simd.h"
#include "my_mpi_cyclic.h"     // 循环划分头文件

// 全局计时变量（与 my_mpi.h 共享）
double g_total_gather = 0.0;
double g_total_merge  = 0.0;
int    g_query_count  = 0;

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);
    int rank, nprocs;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    std::cout << "Rank " << rank << ": Cyclic partition MPI IVF-PQ" << std::endl;

    const size_t k      = 10;
    const int    nprobe = 32;
    const size_t p_pq   = 1000;
    std::string data_path = "/anndata/";

    // ---------- 数据加载 ----------
    size_t base_number = 0, vecdim = 0;
    float* base = nullptr;
    std::vector<float> centroids;
    std::vector<std::vector<uint32_t>> global_lists;
    std::vector<std::vector<float>> codebook;
    std::vector<std::vector<uint8_t>> codes;
    int n_centroids, m, sub_dim;
    size_t test_number = 0;
    float* queries = nullptr;
    int* ground_truth = nullptr;
    size_t test_gt_d = 0;

    if (rank == 0) {
        base = LoadData<float>(data_path + "DEEP100K.base.100k.fbin", base_number, vecdim);
        auto test_query = LoadData<float>(data_path + "DEEP100K.query.fbin", test_number, vecdim);
        queries = test_query;
        auto gt_data = LoadData<int>(data_path + "DEEP100K.gt.query.100k.top100.bin", test_number, test_gt_d);
        ground_truth = gt_data;

        centroids = load_ivf_centroids("files/ivf_centroids.bin", n_centroids, vecdim);
        auto ivf_index = load_ivf_inverted("files/ivf_inverted.bin");
        global_lists = ivf_index.lists;

        m = 8;
        sub_dim = vecdim / m;
        codebook = load_codebook("files/codebook.bin", m, sub_dim);
        codes    = load_codes("files/codes.bin", m, base_number);
    }

    MPI_Bcast(&base_number, 1, MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
    MPI_Bcast(&vecdim, 1, MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
    MPI_Bcast(&n_centroids, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&m, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&sub_dim, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&test_number, 1, MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
    MPI_Bcast(&test_gt_d, 1, MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);

    if (rank != 0) centroids.resize(n_centroids * vecdim);
    MPI_Bcast(centroids.data(), n_centroids * vecdim, MPI_FLOAT, 0, MPI_COMM_WORLD);

    if (rank != 0) codebook.resize(m, std::vector<float>(256 * sub_dim));
    for (int s = 0; s < m; ++s) {
        if (rank != 0) codebook[s].resize(256 * sub_dim);
        MPI_Bcast(codebook[s].data(), 256 * sub_dim, MPI_FLOAT, 0, MPI_COMM_WORLD);
    }

    std::vector<int> list_sizes(n_centroids);
    if (rank == 0) {
        for (int c = 0; c < n_centroids; ++c)
            list_sizes[c] = global_lists[c].size();
    }
    MPI_Bcast(list_sizes.data(), n_centroids, MPI_INT, 0, MPI_COMM_WORLD);
    if (rank != 0) global_lists.resize(n_centroids);
    for (int c = 0; c < n_centroids; ++c) {
        if (rank != 0) global_lists[c].resize(list_sizes[c]);
        MPI_Bcast(global_lists[c].data(), list_sizes[c], MPI_UINT32_T, 0, MPI_COMM_WORLD);
    }

    if (rank != 0) {
        queries = new float[test_number * vecdim];
        ground_truth = new int[test_number * test_gt_d];
    }
    MPI_Bcast(queries, test_number * vecdim, MPI_FLOAT, 0, MPI_COMM_WORLD);
    MPI_Bcast(ground_truth, test_number * test_gt_d, MPI_INT, 0, MPI_COMM_WORLD);

        // ---------- 循环划分 ----------
    // 计算每个进程的本地向量数（循环划分下与块划分相同）
    std::vector<int> sendcounts, displs;
    compute_cyclic_partition(base_number, nprocs, sendcounts, displs);
    int local_n = sendcounts[rank];

    // 1. 广播整个 base 数组（所有进程都能拿到完整数据）
    if (rank != 0) base = new float[base_number * vecdim];
    MPI_Bcast(base, base_number * vecdim, MPI_FLOAT, 0, MPI_COMM_WORLD);

    // 2. 每个进程按循环规则提取自己的向量（global_index = rank + local_index * nprocs）
    float* local_base = new float[local_n * vecdim];
    for (int i = 0; i < local_n; ++i) {
        uint32_t gid = rank + i * nprocs;               // 全局索引
        std::copy(base + gid * vecdim,                   // 源
                  base + (gid + 1) * vecdim,
                  local_base + i * vecdim);              // 目标
    }

      // 构建局部倒排列表（循环划分专用）
    std::vector<std::vector<uint32_t>> local_lists;
    build_local_inverted_lists_cyclic(global_lists, rank, nprocs, local_lists);

    // 构建局部 codes（循环划分：先广播全局 codes，再本地挑选）
    // 1. 确保所有进程都已分配 codes 空间
    if (rank != 0) {
        codes.resize(m);
        for (int s = 0; s < m; ++s) {
            codes[s].resize(base_number);
        }
    }
    // 2. 广播每个子空间的 codes
    for (int s = 0; s < m; ++s) {
        MPI_Bcast(codes[s].data(), base_number, MPI_UINT8_T, 0, MPI_COMM_WORLD);
    }
    // 3. 本地挑选属于本进程的元素
    std::vector<std::vector<uint8_t>> local_codes(m, std::vector<uint8_t>(local_n));
    for (int s = 0; s < m; ++s) {
        for (int i = 0; i < local_n; ++i) {
            uint32_t gid = rank + i * nprocs;
            local_codes[s][i] = codes[s][gid];
        }
    }

    // 用于搜索的起始索引参数不再需要，传入 rank 和 nprocs 即可
    int start = 0;  // 占位，实际不使用

    MPI_Barrier(MPI_COMM_WORLD);

    // ---------- 查询循环 ----------
    double total_latency = 0.0;
    double total_recall  = 0.0;
    double total_max_local = 0.0;
    const int warmup = 10;
    int valid = 0;

    for (size_t qid = 0; qid < test_number; ++qid) {
        double t_start = MPI_Wtime();
        const float* query = queries + qid * vecdim;

        size_t local_visited = 0;
        double local_elapsed = 0.0;
        auto global_heap = mpi_ivf_pq_search_cyclic(
            local_base, local_n, rank, nprocs,
            query, codebook, local_codes, centroids, local_lists,
            vecdim, k, p_pq, nprobe,
            rank, nprocs,
            local_visited, local_elapsed);

        double max_local = 0.0;
        MPI_Reduce(&local_elapsed, &max_local, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        if (rank == 0 && qid >= warmup) total_max_local += max_local;

        double t_end = MPI_Wtime();

        // 负载均衡统计
        std::vector<size_t> all_visited(nprocs);
        MPI_Gather(&local_visited, 1, MPI_UNSIGNED_LONG_LONG,
                   all_visited.data(), 1, MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
        if (rank == 0) {
            size_t max_vis = *std::max_element(all_visited.begin(), all_visited.end());
            size_t min_vis = *std::min_element(all_visited.begin(), all_visited.end());
            double ratio = (min_vis > 0) ? (double)max_vis / min_vis : 0.0;
            static int report_cnt = 0;
            if (++report_cnt % 100 == 0 || qid < 10 || qid == test_number - 1) {
                std::cout << "Query " << qid
                          << " Load imbalance ratio = " << ratio
                          << " (max=" << max_vis << ", min=" << min_vis << ")"
                          << std::endl;
            }
        }

        if (rank == 0) {
            double latency_us = (t_end - t_start) * 1e6;
            if (qid >= warmup) total_latency += latency_us;

            std::set<uint32_t> gtset;
            for (int j = 0; j < k; ++j)
                gtset.insert(ground_truth[qid * test_gt_d + j]);
            size_t hit = 0;
            auto heap_copy = global_heap;
            while (!heap_copy.empty()) {
                uint32_t idx = heap_copy.top().second;
                if (gtset.find(idx) != gtset.end()) ++hit;
                heap_copy.pop();
            }
            float recall = (float)hit / k;
            if (qid >= warmup) total_recall += recall;
        }
    }

    // 输出结果
    if (rank == 0) {
        valid = test_number - warmup;
        std::cout << "MPI processes: " << nprocs << std::endl;
        std::cout << "Average latency (us): " << total_latency / valid << std::endl;
        std::cout << "Average recall@10: " << total_recall / valid << std::endl;

        if (valid > 0) {
            double avg_max_local = total_max_local / valid;
            double avg_gather = (g_query_count > 0) ? g_total_gather / g_query_count : 0.0;
            double avg_merge  = (g_query_count > 0) ? g_total_merge  / g_query_count : 0.0;
            std::cout << "\n=== Timing breakdown ===" << std::endl;
            std::cout << "Max local search (avg): " << avg_max_local * 1e6 << " us" << std::endl;
            std::cout << "MPI_Gatherv:            " << avg_gather * 1e6 << " us" << std::endl;
            std::cout << "Merge (rank 0):         " << avg_merge  * 1e6 << " us" << std::endl;
        }
    }

    // 清理
     delete[] base;           // 所有进程都释放
    delete[] local_base;
    if (rank == 0) {
        delete[] queries;
        delete[] ground_truth;
    } else {
        delete[] queries;
        delete[] ground_truth;
    }

    MPI_Finalize();
    return 0;
}