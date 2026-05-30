// main_ivf_hnsw_mpi.cc
#include <iostream>
#include <vector>
#include <set>
#include <cstring>
#include <string>
#include <algorithm>
#include "mpi.h"
#include "my_simd.h"          
#include "ivf_hnsw_mpi.h"     

// 全局计时变量（在 ivf_hnsw_mpi.h 中声明为 extern）
double g_total_gather = 0.0;
double g_total_merge  = 0.0;
int    g_query_count  = 0;

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);
    int rank, nprocs;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    // 固定基本参数
    const size_t k      = 10;
    std::string data_path = "/anndata/";

    // ------------------------------------------------------------
    // 1. 数据加载（仅 rank 0 读取，然后广播）
    // ------------------------------------------------------------
    size_t base_number = 0, vecdim = 0;
    float* base = nullptr;
    std::vector<float> centroids;
    std::vector<std::vector<uint32_t>> global_lists;
    int n_centroids;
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
    }

    // 广播参数
    MPI_Bcast(&base_number, 1, MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
    MPI_Bcast(&vecdim, 1, MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
    MPI_Bcast(&n_centroids, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&test_number, 1, MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
    MPI_Bcast(&test_gt_d, 1, MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);

    // centroids
    if (rank != 0) centroids.resize(n_centroids * vecdim);
    MPI_Bcast(centroids.data(), n_centroids * vecdim, MPI_FLOAT, 0, MPI_COMM_WORLD);

    // 倒排列表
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

    // base 数据广播
    if (rank != 0) base = new float[base_number * vecdim];
    MPI_Bcast(base, base_number * vecdim, MPI_FLOAT, 0, MPI_COMM_WORLD);

    // queries & ground truth
    if (rank != 0) {
        queries = new float[test_number * vecdim];
        ground_truth = new int[test_number * test_gt_d];
    }
    MPI_Bcast(queries, test_number * vecdim, MPI_FLOAT, 0, MPI_COMM_WORLD);
    MPI_Bcast(ground_truth, test_number * test_gt_d, MPI_INT, 0, MPI_COMM_WORLD);

    // ------------------------------------------------------------
    // 2. 构建所有簇的 HNSW 索引（所有进程都做，利用 OpenMP 加速）
    // ------------------------------------------------------------
    if (rank == 0) std::cout << "Building HNSW indices for all IVF clusters..." << std::endl;
    double t_build = MPI_Wtime();

    std::vector<hnswlib::InnerProductSpace*> spaces;
    std::vector<hnswlib::HierarchicalNSW<float>*> cluster_indices;
    build_all_cluster_hnsw(base, global_lists, vecdim, n_centroids,
                           spaces, cluster_indices, 16, 150);

    MPI_Barrier(MPI_COMM_WORLD);
    if (rank == 0) std::cout << "Indices built in "
                             << (MPI_Wtime() - t_build) << " seconds." << std::endl;

    // ------------------------------------------------------------
    // 3. 参数网格批量测试
    // ------------------------------------------------------------
    std::vector<int> nprobe_list = {8, 16, 24, 32, 48};
    std::vector<int> ef_list      = {32, 64, 128};

    // 使用前 500 条查询来评估（可调整）
    int test_num = 2000;
    if (test_num > test_number) test_num = test_number;

    if (rank == 0) {
        std::cout << "\n=== IVF+HNSW Parameter Sweep ===" << std::endl;
        std::cout << "nprobe\tef\tLatency(us)\tRecall@10" << std::endl;
    }

    for (int nprobe : nprobe_list) {
        for (int ef : ef_list) {
            // 重置统计变量
            double total_latency = 0.0;
            double total_recall = 0.0;
            double total_max_local = 0.0;
            g_total_gather = 0.0;
            g_total_merge = 0.0;
            g_query_count = 0;
            const int warmup = 10;
            int valid = 0;

            for (size_t qid = 0; qid < test_num; ++qid) {
                const float* query = queries + qid * vecdim;
                double t_start = MPI_Wtime();

                double local_elapsed = 0.0;
                auto global_heap = mpi_ivf_hnsw_search(
                    cluster_indices, centroids, global_lists, n_centroids,
                    query, vecdim, k, nprobe, ef, rank, nprocs, local_elapsed);

                double max_local = 0.0;
                MPI_Reduce(&local_elapsed, &max_local, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
                if (rank == 0 && qid >= warmup) total_max_local += max_local;

                double t_end = MPI_Wtime();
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
            } // end query loop

            if (rank == 0) {
                valid = test_num - warmup;
                double avg_lat = total_latency / valid;
                double avg_rec = total_recall / valid;
                std::cout << nprobe << "\t" << ef << "\t"
                          << avg_lat << "\t" << avg_rec << std::endl;
            }
        } // end ef loop
    } // end nprobe loop

    // ------------------------------------------------------------
    // 4. 清理
    // ------------------------------------------------------------
    for (auto idx : cluster_indices) delete idx;
    for (auto sp : spaces) delete sp;
    delete[] base;
    delete[] queries;
    delete[] ground_truth;

    MPI_Finalize();
    return 0;
}