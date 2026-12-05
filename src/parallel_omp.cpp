#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#include <iostream>
#include <vector>
#include <string>
#include <chrono>
#include <algorithm>
#include <cmath>
#include <omp.h>

inline uint8_t clamp_pixel(float val) {
    return static_cast<uint8_t>(std::max(0.0f, std::min(255.0f, std::round(val))));
}

// Variant 1: Row-wise decomposition with runtime scheduling (static, dynamic, guided via OMP_SCHEDULE)
void convolve_omp_rows(
    const std::vector<uint8_t>& input,
    std::vector<uint8_t>& output,
    int width, int height, int channels,
    const std::vector<float>& kernel, int k_size,
    int num_threads, int& actual_threads
) {
    int pad = k_size / 2;

    #pragma omp parallel num_threads(num_threads)
    {
        #pragma omp single
        actual_threads = omp_get_num_threads();

        #pragma omp for schedule(runtime)
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                for (int c = 0; c < channels; ++c) {
                    float sum = 0.0f;
                    for (int ky = -pad; ky <= pad; ++ky) {
                        int iy = std::max(0, std::min(height - 1, y + ky));
                        for (int kx = -pad; kx <= pad; ++kx) {
                            int ix = std::max(0, std::min(width - 1, x + kx));
                            float pixel = static_cast<float>(input[(iy * width + ix) * channels + c]);
                            float weight = kernel[(ky + pad) * k_size + (kx + pad)];
                            sum += pixel * weight;
                        }
                    }
                    output[(y * width + x) * channels + c] = clamp_pixel(sum);
                }
            }
        }
    }
}

// Variant 2: Collapsed 2D iteration space (H * W work units)
void convolve_omp_collapse(
    const std::vector<uint8_t>& input,
    std::vector<uint8_t>& output,
    int width, int height, int channels,
    const std::vector<float>& kernel, int k_size,
    int num_threads, int& actual_threads
) {
    int pad = k_size / 2;

    #pragma omp parallel num_threads(num_threads)
    {
        #pragma omp single
        actual_threads = omp_get_num_threads();

        #pragma omp for collapse(2) schedule(static)
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                for (int c = 0; c < channels; ++c) {
                    float sum = 0.0f;
                    for (int ky = -pad; ky <= pad; ++ky) {
                        int iy = std::max(0, std::min(height - 1, y + ky));
                        for (int kx = -pad; kx <= pad; ++kx) {
                            int ix = std::max(0, std::min(width - 1, x + kx));
                            float pixel = static_cast<float>(input[(iy * width + ix) * channels + c]);
                            float weight = kernel[(ky + pad) * k_size + (kx + pad)];
                            sum += pixel * weight;
                        }
                    }
                    output[(y * width + x) * channels + c] = clamp_pixel(sum);
                }
            }
        }
    }
}

// Variant 3: 2D Cache-blocked Tiling (default 64x64 tiles to fit L1 data cache)
void convolve_omp_tiles(
    const std::vector<uint8_t>& input,
    std::vector<uint8_t>& output,
    int width, int height, int channels,
    const std::vector<float>& kernel, int k_size,
    int num_threads, int tile_size, int& actual_threads
) {
    int pad = k_size / 2;
    int num_tiles_y = (height + tile_size - 1) / tile_size;
    int num_tiles_x = (width + tile_size - 1) / tile_size;

    #pragma omp parallel num_threads(num_threads)
    {
        #pragma omp single
        actual_threads = omp_get_num_threads();

        #pragma omp for collapse(2) schedule(static)
        for (int ty = 0; ty < num_tiles_y; ++ty) {
            for (int tx = 0; tx < num_tiles_x; ++tx) {
                int y_start = ty * tile_size;
                int y_end = std::min(height, y_start + tile_size);
                int x_start = tx * tile_size;
                int x_end = std::min(width, x_start + tile_size);

                for (int y = y_start; y < y_end; ++y) {
                    for (int x = x_start; x < x_end; ++x) {
                        for (int c = 0; c < channels; ++c) {
                            float sum = 0.0f;
                            for (int ky = -pad; ky <= pad; ++ky) {
                                int iy = std::max(0, std::min(height - 1, y + ky));
                                for (int kx = -pad; kx <= pad; ++kx) {
                                    int ix = std::max(0, std::min(width - 1, x + kx));
                                    float pixel = static_cast<float>(input[(iy * width + ix) * channels + c]);
                                    float weight = kernel[(ky + pad) * k_size + (kx + pad)];
                                    sum += pixel * weight;
                                }
                            }
                            output[(y * width + x) * channels + c] = clamp_pixel(sum);
                        }
                    }
                }
            }
        }
    }
}

int main(int argc, char* argv[]) {
    if (argc < 5) {
        std::cout << "Usage:\n"
                  << "  ./omp_conv <input.png> <output.png> <blur|sharpen|edge|blur5|blur9|emboss> <threads> [runs] [variant] [tile_size]\n"
                  << "  variants: rows (default) | collapse | tiles\n";
        return 1;
    }

    std::string input_path = argv[1];
    std::string output_path = argv[2];
    std::string filter_name = argv[3];
    int num_threads = std::stoi(argv[4]);
    int runs = (argc >= 6) ? std::stoi(argv[5]) : 5;
    std::string variant = (argc >= 7) ? argv[6] : "rows";
    int tile_size = (argc >= 8) ? std::stoi(argv[7]) : 64;

    std::vector<float> kernel;
    int k_size = 3;

    if (filter_name == "blur") {
        k_size = 3;
        kernel.assign(9, 1.0f / 9.0f);
    } else if (filter_name == "sharpen") {
        k_size = 3;
        kernel = { 0.f, -1.f,  0.f,
                  -1.f,  5.f, -1.f,
                   0.f, -1.f,  0.f};
    } else if (filter_name == "edge") {
        k_size = 3;
        kernel = {-1.f, -1.f, -1.f,
                  -1.f,  8.f, -1.f,
                  -1.f, -1.f, -1.f};
    } else if (filter_name == "emboss") {
        k_size = 3;
        kernel = {-2.f, -1.f,  0.f,
                  -1.f,  1.f,  1.f,
                   0.f,  1.f,  2.f};
    } else if (filter_name == "blur5") {
        k_size = 5;
        kernel.assign(25, 1.0f / 25.0f);
    } else if (filter_name == "blur9") {
        k_size = 9;
        kernel.assign(81, 1.0f / 81.0f);
    } else {
        std::cerr << "Unknown filter: " << filter_name << "\n";
        return 1;
    }

    int width, height, channels;
    uint8_t* raw_data = stbi_load(input_path.c_str(), &width, &height, &channels, 3);
    if (!raw_data) {
        std::cerr << "Failed to load image: " << input_path << "\n";
        return 1;
    }
    channels = 3;

    std::vector<uint8_t> input(raw_data, raw_data + (width * height * channels));
    stbi_image_free(raw_data);
    std::vector<uint8_t> output(width * height * channels, 0);

    int actual_threads = 1;

    // 1 Untimed warm-up run (initializes OpenMP thread pool and first-touch pages)
    if (variant == "rows") {
        convolve_omp_rows(input, output, width, height, channels, kernel, k_size, num_threads, actual_threads);
    } else if (variant == "collapse") {
        convolve_omp_collapse(input, output, width, height, channels, kernel, k_size, num_threads, actual_threads);
    } else if (variant == "tiles") {
        convolve_omp_tiles(input, output, width, height, channels, kernel, k_size, num_threads, tile_size, actual_threads);
    } else {
        std::cerr << "Unknown variant: " << variant << "\n";
        return 1;
    }

    std::vector<double> times_ms;
    std::cout << "Image: " << input_path << " (" << width << "x" << height << ", "
              << (width * height) / 1e6 << " MP) | Filter: " << filter_name
              << " (" << k_size << "x" << k_size << ") | Variant: " << variant
              << " | Requested P=" << num_threads << " (Active=" << actual_threads << ")\n";

    for (int r = 1; r <= runs; ++r) {
        auto start = std::chrono::steady_clock::now();
        if (variant == "rows") {
            convolve_omp_rows(input, output, width, height, channels, kernel, k_size, num_threads, actual_threads);
        } else if (variant == "collapse") {
            convolve_omp_collapse(input, output, width, height, channels, kernel, k_size, num_threads, actual_threads);
        } else {
            convolve_omp_tiles(input, output, width, height, channels, kernel, k_size, num_threads, tile_size, actual_threads);
        }
        auto end = std::chrono::steady_clock::now();

        double ms = std::chrono::duration<double, std::milli>(end - start).count();
        times_ms.push_back(ms);
        std::cout << "  Run " << r << ": " << ms << " ms\n";
    }

    std::sort(times_ms.begin(), times_ms.end());
    double median_ms = times_ms[runs / 2];
    double mp_per_sec = ((width * height) / 1e6) / (median_ms / 1000.0);

    std::cout << "--> Median Time: " << median_ms << " ms | Throughput: " << mp_per_sec << " MP/s\n\n";

    stbi_write_png(output_path.c_str(), width, height, channels, output.data(), width * channels);
    return 0;
}
