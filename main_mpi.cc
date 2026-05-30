#include <iostream>
#include <vector>
#include <set>
#include <cstring>
#include <string>
#include <limits>
#include "mpi.h"
#include "my_mpi.h"
#include "my_mpi_nb.h"
#include "my_simd.h"
#include "my_mpi_hnsw.h"

double g_total_local = 0.0;
double g_total_gather = 0.0;
double g_total_merge = 0.0;
int g_query_count = 0;

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);
    int rank, nprocs;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    #if defined(USE_MIXED)
        std::cout << "Rank " << rank << ": Compiled with OpenMP (mixed parallel)" << std::endl;
    #elif defined(USE_PTHREAD)
        std::cout << "Rank " << rank << ": Compiled with Pthread (mixed parallel)" << std::endl;
    #else
        std::cout << "Rank " << rank << ": Compiled with single-thread (pure MPI)" << std::endl;
    #endif

    const size_t k = 10;
    const int nprobe = 32;
    const size_t p_pq = 500;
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

    // ---------- 划分 base ----------
    std::vector<int> sendcounts, displs;
    compute_partition(base_number, nprocs, sendcounts, displs);
    int local_n = sendcounts[rank];
    float* local_base = new float[local_n * vecdim];
    std::vector<int> sendcounts_elem(nprocs), displs_elem(nprocs);
    for (int i = 0; i < nprocs; ++i) {
        sendcounts_elem[i] = sendcounts[i] * vecdim;
        displs_elem[i]   = displs[i]   * vecdim;
    }
    MPI_Scatterv(rank == 0 ? base : nullptr,
                 sendcounts_elem.data(), displs_elem.data(), MPI_FLOAT,
                 local_base, local_n * vecdim, MPI_FLOAT, 0, MPI_COMM_WORLD);

    int start = displs[rank];

    #ifdef USE_HNSW_PARTITION
        hnswlib::InnerProductSpace* hnsw_space = new hnswlib::InnerProductSpace(vecdim);
        hnswlib::HierarchicalNSW<float>* local_hnsw = new hnswlib::HierarchicalNSW<float>(hnsw_space, local_n, 16, 150);
        for (int i = 0; i < local_n; ++i)
            local_hnsw->addPoint(local_base + i * vecdim, i);
        local_hnsw->setEf(32);
        if (rank == 0) std::cout << "Local HNSW indices built." << std::endl;
    #else
        int end = start + local_n;
        std::vector<std::vector<uint32_t>> local_lists;
        build_local_inverted_lists(global_lists, start, end, local_lists);

        std::vector<std::vector<uint8_t>> local_codes(m, std::vector<uint8_t>(local_n));
        for (int s = 0; s < m; ++s) {
            MPI_Scatterv(rank == 0 ? codes[s].data() : nullptr,
                         sendcounts.data(), displs.data(), MPI_UINT8_T,
                         local_codes[s].data(), local_n, MPI_UINT8_T,
                         0, MPI_COMM_WORLD);
        }
    #endif

    MPI_Barrier(MPI_COMM_WORLD);

    // ---------- 查询循环及通信 ----------
    double total_latency = 0.0;
    double total_recall = 0.0;
    double total_max_local = 0.0;
    const int warmup = 10;
    int valid = 0;

#ifdef USE_NONBLOCKING
{
    #ifdef USE_HNSW_PARTITION
        #error "USE_NONBLOCKING only for IVF-PQ, not HNSW"
    #endif
    const int sendcnt = k;
    const int NB_SLOTS = 2;
    // 双缓冲区
    std::vector<std::vector<float>> loc_dists(NB_SLOTS, std::vector<float>(sendcnt));
    std::vector<std::vector<uint32_t>> loc_indices(NB_SLOTS, std::vector<uint32_t>(sendcnt));
    std::vector<std::vector<float>> recv_d(NB_SLOTS);
    std::vector<std::vector<uint32_t>> recv_i(NB_SLOTS);
    std::vector<MPI_Request> dist_req(NB_SLOTS);
    std::vector<MPI_Request> idx_req(NB_SLOTS);
    std::vector<int> recv_counts(nprocs, sendcnt);
    std::vector<int> recv_displs(nprocs);
    for (int i = 0; i < nprocs; ++i) recv_displs[i] = i * sendcnt;
    double t_loop_start = MPI_Wtime();   // 总起始时间
    double total_recall_sum = 0.0;
    int current = 0;   // 当前槽位
    // 辅助：归并一个查询的结果并计算召回率（仅 rank 0 调用）
    auto process_one = [&](const std::vector<float>& dvec, const std::vector<uint32_t>& ivec,
                           const int* gt_begin) -> float {
        std::priority_queue<std::pair<float, uint32_t>> heap;
        for (size_t j = 0; j < dvec.size(); ++j) {
            float d = dvec[j];
            uint32_t idx = ivec[j];
            if (heap.size() < k) heap.push({d, idx});
            else if (d < heap.top().first) { heap.push({d, idx}); heap.pop(); }
        }
        std::set<uint32_t> gtset(gt_begin, gt_begin + k);
        size_t hit = 0;
        while (!heap.empty()) {
            if (gtset.find(heap.top().second) != gtset.end()) ++hit;
            heap.pop();
        }
        return (float)hit / k;
    };
    // 处理第一个查询（qid = 0）
    {
        const float* query = queries + 0 * vecdim;
        local_ivf_pq_search(local_base, local_n, start, query,
                            codebook, local_codes, centroids, local_lists,
                            vecdim, k, p_pq, nprobe,
                            loc_dists[current], loc_indices[current]);
        if (rank == 0) {
            recv_d[current].resize(sendcnt * nprocs);
            recv_i[current].resize(sendcnt * nprocs);
        }
        MPI_Igatherv(loc_dists[current].data(), sendcnt, MPI_FLOAT,
                     rank == 0 ? recv_d[current].data() : nullptr,
                     recv_counts.data(), recv_displs.data(), MPI_FLOAT,
                     0, MPI_COMM_WORLD, &dist_req[current]);
        MPI_Igatherv(loc_indices[current].data(), sendcnt, MPI_UINT32_T,
                     rank == 0 ? recv_i[current].data() : nullptr,
                     recv_counts.data(), recv_displs.data(), MPI_UINT32_T,
                     0, MPI_COMM_WORLD, &idx_req[current]);
        current = 1 - current;   // 切换槽位
    }
    // 流水线剩余查询
    for (size_t qid = 1; qid < test_number; ++qid) {
        const float* query = queries + qid * vecdim;
        // 在当前槽位执行本地搜索（与上一个通信重叠）
        local_ivf_pq_search(local_base, local_n, start, query,
                            codebook, local_codes, centroids, local_lists,
                            vecdim, k, p_pq, nprobe,
                            loc_dists[current], loc_indices[current]);
        // 等待上一个通信完成（对侧槽位）
        MPI_Wait(&dist_req[1 - current], MPI_STATUS_IGNORE);
        MPI_Wait(&idx_req[1 - current], MPI_STATUS_IGNORE);
        // 处理上一个查询的结果（rank 0）
        if (rank == 0 && qid - 1 >= warmup) {
            total_recall_sum += process_one(recv_d[1 - current], recv_i[1 - current],
                                           &ground_truth[(qid - 1) * test_gt_d]);
        }
        // 发起当前查询的通信
        if (rank == 0) {
            recv_d[current].resize(sendcnt * nprocs);
            recv_i[current].resize(sendcnt * nprocs);
        }
        MPI_Igatherv(loc_dists[current].data(), sendcnt, MPI_FLOAT,
                     rank == 0 ? recv_d[current].data() : nullptr,
                     recv_counts.data(), recv_displs.data(), MPI_FLOAT,
                     0, MPI_COMM_WORLD, &dist_req[current]);
        MPI_Igatherv(loc_indices[current].data(), sendcnt, MPI_UINT32_T,
                     rank == 0 ? recv_i[current].data() : nullptr,
                     recv_counts.data(), recv_displs.data(), MPI_UINT32_T,
                     0, MPI_COMM_WORLD, &idx_req[current]);
        current = 1 - current;   // 切换
    }
    // 处理最后一个查询（它的通信还在对侧槽中，未等待）
    MPI_Wait(&dist_req[1 - current], MPI_STATUS_IGNORE);
    MPI_Wait(&idx_req[1 - current], MPI_STATUS_IGNORE);
    if (rank == 0 && (test_number - 1) >= warmup) {
        total_recall_sum += process_one(recv_d[1 - current], recv_i[1 - current],
                                       &ground_truth[(test_number - 1) * test_gt_d]);
    }
    double t_loop_end = MPI_Wtime();
    double wall_time_us = (t_loop_end - t_loop_start) * 1e6;
    if (rank == 0) {
        valid = test_number - warmup;
        // 每个查询的平均延迟 = 总墙钟时间 / 查询数（因为流水线重叠了通信，这个值应小于阻塞版本的总延迟/查询数）
        total_latency = wall_time_us / test_number * valid;   // 使得最后 total_latency / valid = wall_time_us / test_number
        total_recall = total_recall_sum;
    }
}
    #else
    {
        // ---------- 阻塞通信版本 ----------
        #ifdef USE_HNSW_PARTITION
        for (size_t qid = 0; qid < test_number; ++qid) {
            double t_start = MPI_Wtime();
            const float* query = queries + qid * vecdim;
            double local_elapsed = 0.0;
            auto global_heap = mpi_partitioned_hnsw_search(local_hnsw, query, k, start, rank, nprocs, local_elapsed);
            double max_local = 0.0;
            MPI_Reduce(&local_elapsed, &max_local, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
            if (rank == 0 && qid >= warmup) total_max_local += max_local;
            double t_end = MPI_Wtime();
            if (rank == 0) {
                double latency_us = (t_end - t_start) * 1e6;
                if (qid >= warmup) total_latency += latency_us;
                std::set<uint32_t> gtset;
                for (int j = 0; j < k; ++j) gtset.insert(ground_truth[qid * test_gt_d + j]);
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
        #else
        // IVF-PQ 阻塞搜索
        for (size_t qid = 0; qid < test_number; ++qid) {
            double t_start = MPI_Wtime();
            const float* query = queries + qid * vecdim;

            #if defined(USE_MIXED)
            size_t local_visited = 0;
            double local_elapsed = 0.0;
            auto global_heap = mpi_ivf_pq_search_mixed(local_base, local_n, start,
                                                       query, codebook, local_codes, centroids,
                                                       local_lists, vecdim, k, p_pq, nprobe,
                                                       rank, nprocs, local_visited, local_elapsed);
            #elif defined(USE_PTHREAD)
            size_t local_visited = 0;
            double local_elapsed = 0.0;
            auto global_heap = mpi_ivf_pq_search_pthread(local_base, local_n, start,
                                                         query, codebook, local_codes, centroids,
                                                         local_lists, vecdim, k, p_pq, nprobe,
                                                         rank, nprocs, local_visited, local_elapsed);
            #else
            size_t local_visited = 0;
            double local_elapsed = 0.0;
            auto global_heap = mpi_ivf_pq_search(local_base, local_n, start,
                                                 query, codebook, local_codes, centroids,
                                                 local_lists, vecdim, k, p_pq, nprobe,
                                                 rank, nprocs, local_visited, local_elapsed);
            #endif

            double t_end = MPI_Wtime();

            double max_local = 0.0;
            MPI_Reduce(&local_elapsed, &max_local, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
            if (rank == 0 && qid >= warmup) total_max_local += max_local;

            std::vector<size_t> all_visited(nprocs);
            MPI_Gather(&local_visited, 1, MPI_UNSIGNED_LONG_LONG,
                       all_visited.data(), 1, MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
            if (rank == 0) {
                size_t max_vis = *std::max_element(all_visited.begin(), all_visited.end());
                size_t min_vis = *std::min_element(all_visited.begin(), all_visited.end());
                double ratio = (min_vis > 0) ? (double)max_vis / min_vis : 0.0;
                static int report_cnt = 0;
                if (++report_cnt % 100 == 0 || qid < 10 || qid == test_number - 1) {
                    std::cout << "Query " << qid << " Load imbalance ratio = " << ratio
                              << " (max=" << max_vis << ", min=" << min_vis << ")" << std::endl;
                }
            }

            if (rank == 0) {
                double latency_us = (t_end - t_start) * 1e6;
                if (qid >= warmup) total_latency += latency_us;

                std::set<uint32_t> gtset;
                for (int j = 0; j < k; ++j) gtset.insert(ground_truth[qid * test_gt_d + j]);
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
        #endif // end USE_HNSW_PARTITION
    }
    #endif // end USE_NONBLOCKING

    // ---------- 统一输出结果 ----------
    if (rank == 0) {
        if (valid == 0) valid = test_number - warmup;   // 阻塞分支可能未设置 valid
        std::cout << "MPI processes: " << nprocs << std::endl;
        std::cout << "Average latency (us): " << total_latency / valid << std::endl;
        std::cout << "Average recall@10: " << total_recall / valid << std::endl;

        // 只有阻塞版本才输出时间分解（因为只有它统计了各个阶段的计时）
        if (g_query_count > 0) {
            double avg_max_local = total_max_local / valid;
            double avg_gather = g_total_gather / g_query_count;
            double avg_merge  = g_total_merge  / g_query_count;
            std::cout << "\n=== Timing breakdown ===" << std::endl;
            std::cout << "Max local search (avg): " << avg_max_local * 1e6 << " us" << std::endl;
            std::cout << "MPI_Gatherv:            " << avg_gather * 1e6 << " us" << std::endl;
            std::cout << "Merge (rank 0):         " << avg_merge  * 1e6 << " us" << std::endl;
        }
    }

    // 清理
    delete[] local_base;
    if (rank == 0) {
        delete[] base;
        delete[] queries;
        delete[] ground_truth;
    } else {
        delete[] queries;
        delete[] ground_truth;
    }
    #ifdef USE_HNSW_PARTITION
    delete local_hnsw;
    delete hnsw_space;
    #endif

    MPI_Finalize();
    return 0;
}