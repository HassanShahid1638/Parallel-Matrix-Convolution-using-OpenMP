#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#include <mpi.h>
#include <omp.h>
#include <iostream>
#include <vector>
#include <string>
#include <algorithm>
#include <cmath>

inline uint8_t clamp_pixel(float val) {
    return static_cast<uint8_t>(std::max(0.0f, std::min(255.0f, std::round(val))));
}

void convolve_mpi_slab(
    const std::vector<uint8_t>& local_padded,
    std::vector<uint8_t>& local_out,
    int width, int local_rows, int pad, int channels,
    const std::vector<float>& kernel, int k_size
) {
    #pragma omp parallel for schedule(static)
    for (int ly = 0; ly < local_rows; ++ly) {
        int py = ly + pad;
        for (int x = 0; x < width; ++x) {
            for (int c = 0; c < channels; ++c) {
                float sum = 0.0f;
                for (int ky = -pad; ky <= pad; ++ky) {
                    int iy = py + ky;
                    for (int kx = -pad; kx <= pad; ++kx) {
                        int ix = std::max(0, std::min(width - 1, x + kx));
                        float px = static_cast<float>(local_padded[(iy * width + ix) * channels + c]);
                        sum += px * kernel[(ky + pad) * k_size + (kx + pad)];
                    }
                }
                local_out[(ly * width + x) * channels + c] = clamp_pixel(sum);
            }
        }
    }
}

int main(int argc, char* argv[]) {
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (argc < 5) {
        if (rank == 0)
            std::cerr << "Usage: mpirun -np <NP> ./hybrid_conv <in.png> <out.png> <filter> <omp_threads> [runs]\n";
        MPI_Finalize();
        return 1;
    }

    std::string in_path = argv[1], out_path = argv[2], flt = argv[3];
    int omp_threads = std::stoi(argv[4]);
    omp_set_num_threads(omp_threads);
    int runs = (argc >= 6) ? std::stoi(argv[5]) : 5;

    std::vector<float> kernel;
    int k_size = 3;
    if (flt == "blur") { k_size = 3; kernel.assign(9, 1.0f / 9.0f); }
    else if (flt == "sharpen") { k_size = 3; kernel = {0.f,-1.f,0.f,-1.f,5.f,-1.f,0.f,-1.f,0.f}; }
    else if (flt == "edge") { k_size = 3; kernel = {-1.f,-1.f,-1.f,-1.f,8.f,-1.f,-1.f,-1.f,-1.f}; }
    else if (flt == "emboss") { k_size = 3; kernel = {-2.f,-1.f,0.f,-1.f,1.f,1.f,0.f,1.f,2.f}; }
    else if (flt == "blur5") { k_size = 5; kernel.assign(25, 1.0f / 25.0f); }
    else if (flt == "blur9") { k_size = 9; kernel.assign(81, 1.0f / 81.0f); }
    else { if (rank == 0) std::cerr << "Unknown filter\n"; MPI_Finalize(); return 1; }

    int width = 0, height = 0, channels = 3;
    std::vector<uint8_t> full_in;
    if (rank == 0) {
        uint8_t* raw = stbi_load(in_path.c_str(), &width, &height, &channels, 3);
        if (!raw) { std::cerr << "Failed to load " << in_path << "\n"; MPI_Abort(MPI_COMM_WORLD, 1); }
        channels = 3;
        full_in.assign(raw, raw + (size_t)width * height * channels);
        stbi_image_free(raw);
    }

    MPI_Bcast(&width, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&height, 1, MPI_INT, 0, MPI_COMM_WORLD);

    int pad = k_size / 2;
    int row_bytes = width * channels;
    std::vector<int> sendcounts(size), displs(size), row_counts(size), row_offsets(size);
    int off = 0;
    for (int r = 0; r < size; ++r) {
        int r_cnt = (height / size) + (r < (height % size) ? 1 : 0);
        row_counts[r] = r_cnt;
        row_offsets[r] = off;
        sendcounts[r] = r_cnt * row_bytes;
        displs[r] = off * row_bytes;
        off += r_cnt;
    }

    int local_rows = row_counts[rank];
    std::vector<uint8_t> local_in(std::max(1, local_rows * row_bytes), 0);
    std::vector<uint8_t> local_out(std::max(1, local_rows * row_bytes), 0);
    std::vector<uint8_t> local_padded((local_rows + 2 * pad) * row_bytes, 0);
    std::vector<uint8_t> full_out;
    if (rank == 0) full_out.resize((size_t)height * row_bytes, 0);

    auto run_step = [&](double& comm_ms, double& comp_ms) {
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();

        MPI_Scatterv(rank == 0 ? full_in.data() : nullptr, sendcounts.data(), displs.data(), MPI_UNSIGNED_CHAR,
                     local_in.data(), local_rows * row_bytes, MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);

        if (local_rows > 0) {
            std::copy(local_in.begin(), local_in.begin() + local_rows * row_bytes,
                      local_padded.begin() + pad * row_bytes);

            // Exact point-to-point halo exchange supporting arbitrary local_rows < pad
            auto owner_of = [&](int gy) {
                for (int r = 0; r < size; ++r)
                    if (row_counts[r] > 0 && gy >= row_offsets[r] && gy < row_offsets[r] + row_counts[r])
                        return r;
                return 0;
            };
            std::vector<MPI_Request> reqs;
            // Post non-blocking receives for needed halo rows
            for (int py = 0; py < local_rows + 2 * pad; ++py) {
                if (py >= pad && py < pad + local_rows) continue;
                int gy = std::max(0, std::min(height - 1, row_offsets[rank] + (py - pad)));
                int src_r = owner_of(gy);
                uint8_t* dst = local_padded.data() + py * row_bytes;
                if (src_r == rank) {
                    std::copy(local_in.begin() + (gy - row_offsets[rank]) * row_bytes,
                              local_in.begin() + (gy - row_offsets[rank] + 1) * row_bytes, dst);
                } else {
                    reqs.emplace_back();
                    MPI_Irecv(dst, row_bytes, MPI_UNSIGNED_CHAR, src_r, py, MPI_COMM_WORLD, &reqs.back());
                }
            }
            // Post non-blocking sends for any remote rank whose halo needs one of our rows
            for (int dst_r = 0; dst_r < size; ++dst_r) {
                if (dst_r == rank || row_counts[dst_r] == 0) continue;
                for (int py = 0; py < row_counts[dst_r] + 2 * pad; ++py) {
                    if (py >= pad && py < pad + row_counts[dst_r]) continue;
                    int gy = std::max(0, std::min(height - 1, row_offsets[dst_r] + (py - pad)));
                    if (gy >= row_offsets[rank] && gy < row_offsets[rank] + local_rows) {
                        reqs.emplace_back();
                        MPI_Isend(local_in.data() + (gy - row_offsets[rank]) * row_bytes, row_bytes,
                                  MPI_UNSIGNED_CHAR, dst_r, py, MPI_COMM_WORLD, &reqs.back());
                    }
                }
            }
            if (!reqs.empty()) MPI_Waitall((int)reqs.size(), reqs.data(), MPI_STATUSES_IGNORE);
        }
        double t1 = MPI_Wtime();
        if (local_rows > 0)
            convolve_mpi_slab(local_padded, local_out, width, local_rows, pad, channels, kernel, k_size);
        double t2 = MPI_Wtime();

        MPI_Gatherv(local_out.data(), local_rows * row_bytes, MPI_UNSIGNED_CHAR,
                    rank == 0 ? full_out.data() : nullptr, sendcounts.data(), displs.data(), MPI_UNSIGNED_CHAR,
                    0, MPI_COMM_WORLD);
        double t3 = MPI_Wtime();
        comm_ms = ((t1 - t0) + (t3 - t2)) * 1000.0;
        comp_ms = (t2 - t1) * 1000.0;
    };

    double c_ms = 0, p_ms = 0;
    run_step(c_ms, p_ms); // 1 untimed warm-up

    std::vector<double> tot_times, comm_times, comp_times;
    for (int r = 0; r < runs; ++r) {
        run_step(c_ms, p_ms);
        double local_tot = c_ms + p_ms;
        double max_tot = 0, max_comm = 0, max_comp = 0;
        MPI_Reduce(&local_tot, &max_tot, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        MPI_Reduce(&c_ms, &max_comm, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        MPI_Reduce(&p_ms, &max_comp, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        if (rank == 0) {
            tot_times.push_back(max_tot);
            comm_times.push_back(max_comm);
            comp_times.push_back(max_comp);
        }
    }

    if (rank == 0) {
        std::vector<size_t> idx(runs);
        for (int i = 0; i < runs; ++i) idx[i] = i;
        std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return tot_times[a] < tot_times[b]; });
        size_t m = idx[runs / 2];
        double mp_s = ((width * height) / 1e6) / (tot_times[m] / 1000.0);
        std::cout << "HYBRID | Image: " << width << "x" << height << " | Filter: " << flt
                  << " | NP=" << size << "xT=" << omp_threads << " (Total=" << (size * omp_threads) << ") | Median Total: " << tot_times[m]
                  << " ms (Comp: " << comp_times[m] << " ms, Comm: " << comm_times[m]
                  << " ms) | Throughput: " << mp_s << " MP/s\n";
        stbi_write_png(out_path.c_str(), width, height, channels, full_out.data(), row_bytes);
    }

    MPI_Finalize();
    return 0;
}
