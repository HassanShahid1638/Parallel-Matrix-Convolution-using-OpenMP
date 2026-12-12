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

inline uint8_t clamp_pixel(float val) {
    return static_cast<uint8_t>(std::max(0.0f, std::min(255.0f, std::round(val))));
}

void convolve_sequential(
    const std::vector<uint8_t>& input,
    std::vector<uint8_t>& output,
    int width, int height, int channels,
    const std::vector<float>& kernel, int k_size
) {
    int pad = k_size / 2;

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

void generate_test_image(const std::string& filename, int width, int height) {
    std::vector<uint8_t> img(width * height * 3);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            int idx = (y * width + x) * 3;
            img[idx + 0] = static_cast<uint8_t>((x * 255) / width);
            img[idx + 1] = static_cast<uint8_t>((y * 255) / height);
            img[idx + 2] = static_cast<uint8_t>(((x + y) % 256));
        }
    }
    stbi_write_png(filename.c_str(), width, height, 3, img.data(), width * 3);
}

int main(int argc, char* argv[]) {
    if (argc < 4) {
        std::cout << "Usage:\n"
                  << "  ./seq_conv --gen-tests dummy dummy\n"
                  << "  ./seq_conv <input.png> <output.png> <blur|sharpen|edge|blur5> [runs]\n";
        return 1;
    }

    if (std::string(argv[1]) == "--gen-tests") {
        std::cout << "Generating 3 benchmark images in tests/...\n";
        generate_test_image("tests/small_0.25mp.png", 512, 512);
        generate_test_image("tests/medium_2mp.png", 1600, 1250);
        generate_test_image("tests/large_12mp.png", 4000, 3000);
        std::cout << "Done!\n";
        return 0;
    }

    std::string input_path = argv[1];
    std::string output_path = argv[2];
    std::string filter_name = argv[3];
    int runs = (argc >= 5) ? std::stoi(argv[4]) : 5;

    std::vector<float> kernel;
    int k_size = 3;

    if (filter_name == "blur") {
        k_size = 3;
        kernel = {1/9.f, 1/9.f, 1/9.f,
                  1/9.f, 1/9.f, 1/9.f,
                  1/9.f, 1/9.f, 1/9.f};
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
        kernel = {-2.f, -1.f, 0.f, -1.f, 1.f, 1.f, 0.f, 1.f, 2.f};
    } else if (filter_name == "blur9") {
        k_size = 9;
        kernel.assign(81, 1.0f / 81.0f);
    } else if (filter_name == "blur5") {
        k_size = 5;
        kernel.assign(25, 1.0f / 25.0f);
    } else {
        std::cerr << "Unknown filter. Use: blur, sharpen, edge, or blur5\n";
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

    std::vector<double> times_ms;
    std::cout << "Image: " << input_path << " (" << width << "x" << height << ", "
              << (width * height) / 1e6 << " MP) | Filter: " << filter_name
              << " (" << k_size << "x" << k_size << ")\n";

    for (int r = 1; r <= runs; ++r) {
        auto start = std::chrono::high_resolution_clock::now();
        convolve_sequential(input, output, width, height, channels, kernel, k_size);
        auto end = std::chrono::high_resolution_clock::now();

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
