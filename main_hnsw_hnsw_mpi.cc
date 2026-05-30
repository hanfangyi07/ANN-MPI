// main_hnsw_hnsw_mpi.cc
#include <iostream>
#include <vector>
#include <set>
#include <cstring>
#include <string>
#include <algorithm>
#include "mpi.h"
#include "my_simd.h"           
#include "hnsw_hnsw_mpi.h"     

double g_total_gather = 0.0;
double g_total_merge  = 0.0;
int    g_query_count  = 0;

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);
    int rank, nprocs;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    const size_t k      = 10;
    const int n_groups  = 256;
    std::string data_path = "/anndata/";

    // --------------------- 数据加载 -------------------------------
    size_t base_number = 0, vecdim = 0;
    float* base = nullptr;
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
    }

    MPI_Bcast(&base_number, 1, MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
    MPI_Bcast(&vecdim, 1, MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
    MPI_Bcast(&test_number, 1, MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
    MPI_Bcast(&test_gt_d, 1, MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);

    if (rank != 0) base = new float[base_number * vecdim];
    MPI_Bcast(base, base_number * vecdim, MPI_FLOAT, 0, MPI_COMM_WORLD);

    if (rank != 0) {
        queries = new float[test_number * vecdim];
        ground_truth = new int[test_number * test_gt_d];
    }
    MPI_Bcast(queries, test_number * vecdim, MPI_FLOAT, 0, MPI_COMM_WORLD);
    MPI_Bcast(ground_truth, test_number * test_gt_d, MPI_INT, 0, MPI_COMM_WORLD);

    // 对查询向量进行 L2 归一化（与 base 匹配）
    for (size_t i = 0; i < test_number; ++i) {
        normalize_vector(queries + i * vecdim, vecdim);
    }

    // --------------------- 构建两层索引 ----------------------------
    if (rank == 0) std::cout << "Building two-level HNSW index (" << n_groups << " groups)..." << std::endl;
    double t_build = MPI_Wtime();
    TwoLevelHNSW tidx;                     
    build_two_level_hnsw(base, base_number, vecdim, n_groups, tidx, 16, 150);
    MPI_Barrier(MPI_COMM_WORLD);
    if (rank == 0) std::cout << "Index built in " << (MPI_Wtime() - t_build) << " seconds." << std::endl;

    // --------------------- 参数扫描 --------------------------------
    std::vector<int> nprobe_list = {8, 16, 24, 32, 48};
    std::vector<int> ef_list     = {16, 32, 64, 128};
    int test_num = 500;   // 可调整
    if (test_num > test_number) test_num = test_number;

    if (rank == 0) {
        std::cout << "\n=== HNSW-on-HNSW Parameter Sweep ===" << std::endl;
        std::cout << "nprobe\tef\tLatency(us)\tRecall@10" << std::endl;
    }

    for (int nprobe : nprobe_list) {
        for (int ef : ef_list) {
            double total_latency = 0.0, total_recall = 0.0;
            g_total_gather = g_total_merge = 0.0;
            g_query_count = 0;
            const int warmup = 10;
            int valid = 0;

            for (size_t qid = 0; qid < test_num; ++qid) {
                const float* query = queries + qid * vecdim;
                double t_start = MPI_Wtime();

                double local_elapsed = 0.0;
                auto global_heap = mpi_hnsw_hnsw_search(
                    tidx, query, k, nprobe, ef, rank, nprocs, local_elapsed);

                double max_local = 0.0;
                MPI_Reduce(&local_elapsed, &max_local, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
                // 不再使用 total_max_local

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
            }

            if (rank == 0) {
                valid = test_num - warmup;
                std::cout << nprobe << "\t" << ef << "\t"
                          << total_latency / valid << "\t"
                          << total_recall / valid << std::endl;
            }
        }
    }

    // --------------------- 清理 ------------------------------------
    for (auto sub : tidx.sub_hnsw) delete sub;
    for (auto sp : tidx.sub_spaces) delete sp;
    delete tidx.top_hnsw;
    delete tidx.top_space;
    delete[] base;
    delete[] queries;
    delete[] ground_truth;

    MPI_Finalize();
    return 0;
}