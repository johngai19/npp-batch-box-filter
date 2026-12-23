// Batch image filtering with the NVIDIA Performance Primitives (NPP) library.
//
// The program reads every grayscale PGM (P5) image from an input directory,
// applies an NPP box filter on the GPU, and writes the filtered images to
// an output directory. It reports timing statistics and verifies the first
// image against a CPU reference implementation of the same filter.
#include <cuda_runtime.h>
#include <npp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <string>
#include <vector>

namespace {

struct Options {
  std::string input_dir = "data";
  std::string output_dir = "output";
  int radius = 2;
  int repeat = 1;
  bool verify = true;
};

struct Image {
  int width = 0;
  int height = 0;
  std::vector<std::uint8_t> pixels;
};

void PrintUsage(const char* program_name) {
  std::printf("Usage: %s [options]\n", program_name);
  std::printf("Options:\n");
  std::printf("  --input-dir <dir>   Directory with input PGM images (default: data)\n");
  std::printf("  --output-dir <dir>  Directory for filtered images (default: output)\n");
  std::printf("  --radius <int>      Box filter radius, mask is (2*radius+1)^2 (default: 2)\n");
  std::printf("  --repeat <int>      Extra timed batch passes for benchmarking (default: 1)\n");
  std::printf("  --no-verify         Skip the CPU reference verification\n");
  std::printf("  --help              Show this help message\n");
}

bool ParseOptions(int argc, char** argv, Options* options) {
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto next_value = [&]() -> std::string {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "Missing value for option %s\n", arg.c_str());
        std::exit(1);
      }
      return argv[++i];
    };
    if (arg == "--help") {
      PrintUsage(argv[0]);
      std::exit(0);
    } else if (arg == "--input-dir") {
      options->input_dir = next_value();
    } else if (arg == "--output-dir") {
      options->output_dir = next_value();
    } else if (arg == "--radius") {
      options->radius = std::atoi(next_value().c_str());
    } else if (arg == "--repeat") {
      options->repeat = std::atoi(next_value().c_str());
    } else if (arg == "--no-verify") {
      options->verify = false;
    } else {
      std::fprintf(stderr, "Unknown option: %s\n", arg.c_str());
      return false;
    }
  }
  if (options->radius < 0 || options->repeat < 1) {
    std::fprintf(stderr, "radius must be >= 0 and repeat must be >= 1\n");
    return false;
  }
  return true;
}

// Reads a binary (P5) grayscale PGM file with max value 255.
bool ReadPgm(const std::string& path, Image* image) {
  std::FILE* file = std::fopen(path.c_str(), "rb");
  if (file == nullptr) {
    std::fprintf(stderr, "Cannot open %s\n", path.c_str());
    return false;
  }
  char magic[3] = {0};
  if (std::fscanf(file, "%2s", magic) != 1 || std::strcmp(magic, "P5") != 0) {
    std::fprintf(stderr, "%s is not a binary PGM (P5) file\n", path.c_str());
    std::fclose(file);
    return false;
  }
  int value = 0;
  int tokens = 0;
  int width = 0;
  int height = 0;
  int max_value = 0;
  int c = 0;
  while (tokens < 3 && (c = std::fgetc(file)) != EOF) {
    if (c == '#') {
      while ((c = std::fgetc(file)) != EOF && c != '\n') {
      }
    } else if (c >= '0' && c <= '9') {
      value = value * 10 + (c - '0');
      const int next = std::fgetc(file);
      if (next < '0' || next > '9') {
        if (tokens == 0) width = value;
        if (tokens == 1) height = value;
        if (tokens == 2) max_value = value;
        ++tokens;
        value = 0;
        if (next != EOF) std::ungetc(next, file);
      } else {
        std::ungetc(next, file);
      }
    }
  }
  if (tokens < 3 || max_value != 255 || width <= 0 || height <= 0) {
    std::fprintf(stderr, "%s has an unsupported PGM header\n", path.c_str());
    std::fclose(file);
    return false;
  }
  image->width = width;
  image->height = height;
  image->pixels.resize(static_cast<std::size_t>(width) * height);
  const std::size_t read = std::fread(image->pixels.data(), 1, image->pixels.size(), file);
  std::fclose(file);
  if (read != image->pixels.size()) {
    std::fprintf(stderr, "%s is truncated\n", path.c_str());
    return false;
  }
  return true;
}

bool WritePgm(const std::string& path, const Image& image) {
  std::FILE* file = std::fopen(path.c_str(), "wb");
  if (file == nullptr) {
    std::fprintf(stderr, "Cannot create %s\n", path.c_str());
    return false;
  }
  std::fprintf(file, "P5\n%d %d\n255\n", image.width, image.height);
  const std::size_t written =
      std::fwrite(image.pixels.data(), 1, image.pixels.size(), file);
  std::fclose(file);
  return written == image.pixels.size();
}

// CPU reference box filter with replicated borders, used to verify the GPU
// result. The mean is rounded to the nearest integer.
void CpuBoxFilter(const Image& input, int radius, Image* output) {
  const int mask = 2 * radius + 1;
  const int area = mask * mask;
  output->width = input.width;
  output->height = input.height;
  output->pixels.resize(input.pixels.size());
  for (int y = 0; y < input.height; ++y) {
    for (int x = 0; x < input.width; ++x) {
      int sum = 0;
      for (int dy = -radius; dy <= radius; ++dy) {
        const int yy = std::min(std::max(y + dy, 0), input.height - 1);
        for (int dx = -radius; dx <= radius; ++dx) {
          const int xx = std::min(std::max(x + dx, 0), input.width - 1);
          sum += input.pixels[static_cast<std::size_t>(yy) * input.width + xx];
        }
      }
      output->pixels[static_cast<std::size_t>(y) * input.width + x] =
          static_cast<std::uint8_t>((sum + area / 2) / area);
    }
  }
}

// Applies the NPP box filter to one image already on the host. Device
// buffers are allocated by the caller and reused across images.
bool GpuBoxFilter(const Image& input, Image* output, int radius,
                  std::uint8_t* device_src, std::uint8_t* device_dst) {
  const std::size_t bytes = input.pixels.size();
  cudaError_t error = cudaMemcpy(device_src, input.pixels.data(), bytes,
                                 cudaMemcpyHostToDevice);
  if (error != cudaSuccess) {
    std::fprintf(stderr, "cudaMemcpy H2D failed: %s\n", cudaGetErrorString(error));
    return false;
  }
  const NppiSize src_size = {input.width, input.height};
  const NppiPoint src_offset = {0, 0};
  const NppiSize roi = {input.width, input.height};
  const NppiSize mask = {2 * radius + 1, 2 * radius + 1};
  const NppiPoint anchor = {radius, radius};
  const NppStatus status = nppiFilterBoxBorder_8u_C1R(
      device_src, input.width, src_size, src_offset, device_dst, input.width,
      roi, mask, anchor, NPP_BORDER_REPLICATE);
  if (status != NPP_SUCCESS) {
    std::fprintf(stderr, "nppiFilterBoxBorder_8u_C1R failed: %d\n", status);
    return false;
  }
  error = cudaMemcpy(output->pixels.data(), device_dst, bytes,
                     cudaMemcpyDeviceToHost);
  if (error != cudaSuccess) {
    std::fprintf(stderr, "cudaMemcpy D2H failed: %s\n", cudaGetErrorString(error));
    return false;
  }
  output->width = input.width;
  output->height = input.height;
  return true;
}

double ImageMean(const Image& image) {
  double sum = 0.0;
  for (const std::uint8_t value : image.pixels) sum += value;
  return sum / static_cast<double>(image.pixels.size());
}

std::vector<std::string> ListPgmFiles(const std::string& directory) {
  std::vector<std::string> files;
  DIR* dir = opendir(directory.c_str());
  if (dir == nullptr) return files;
  dirent* entry = nullptr;
  while ((entry = readdir(dir)) != nullptr) {
    const std::string name = entry->d_name;
    if (name.size() > 4 && name.substr(name.size() - 4) == ".pgm") {
      files.push_back(directory + "/" + name);
    }
  }
  closedir(dir);
  std::sort(files.begin(), files.end());
  return files;
}

}  // namespace

int main(int argc, char** argv) {
  Options options;
  if (!ParseOptions(argc, argv, &options)) {
    PrintUsage(argv[0]);
    return 1;
  }
  const std::vector<std::string> files = ListPgmFiles(options.input_dir);
  if (files.empty()) {
    std::fprintf(stderr, "No .pgm files found in %s\n", options.input_dir.c_str());
    return 1;
  }
  std::printf("Input directory : %s\n", options.input_dir.c_str());
  std::printf("Output directory: %s\n", options.output_dir.c_str());
  std::printf("Box filter mask : %dx%d (radius %d)\n", 2 * options.radius + 1,
              2 * options.radius + 1, options.radius);
  std::printf("Images found    : %zu\n", files.size());
  const std::string mkdir_command = "mkdir -p " + options.output_dir;
  if (std::system(mkdir_command.c_str()) != 0) {
    std::fprintf(stderr, "Cannot create output directory %s\n", options.output_dir.c_str());
    return 1;
  }
  int device = 0;
  cudaError_t error = cudaGetDevice(&device);
  if (error != cudaSuccess) {
    std::fprintf(stderr, "No CUDA device: %s\n", cudaGetErrorString(error));
    return 1;
  }
  cudaDeviceProp properties;
  cudaGetDeviceProperties(&properties, device);
  std::printf("CUDA device     : %s\n", properties.name);
  std::size_t max_pixels = 0;
  std::vector<Image> inputs(files.size());
  for (std::size_t i = 0; i < files.size(); ++i) {
    if (!ReadPgm(files[i], &inputs[i])) return 1;
    max_pixels = std::max(max_pixels, inputs[i].pixels.size());
  }
  std::uint8_t* device_src = nullptr;
  std::uint8_t* device_dst = nullptr;
  error = cudaMalloc(&device_src, max_pixels);
  if (error != cudaSuccess) {
    std::fprintf(stderr, "cudaMalloc failed: %s\n", cudaGetErrorString(error));
    return 1;
  }
  error = cudaMalloc(&device_dst, max_pixels);
  if (error != cudaSuccess) {
    std::fprintf(stderr, "cudaMalloc failed: %s\n", cudaGetErrorString(error));
    cudaFree(device_src);
    return 1;
  }
  std::vector<Image> outputs(files.size());
  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);
  double total_pixels = 0.0;
  for (int pass = 0; pass < options.repeat; ++pass) {
    cudaEventRecord(start);
    for (std::size_t i = 0; i < files.size(); ++i) {
      outputs[i].pixels.resize(inputs[i].pixels.size());
      if (!GpuBoxFilter(inputs[i], &outputs[i], options.radius, device_src, device_dst)) {
        cudaFree(device_src);
        cudaFree(device_dst);
        return 1;
      }
      total_pixels += static_cast<double>(inputs[i].pixels.size());
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float milliseconds = 0.0f;
    cudaEventElapsedTime(&milliseconds, start, stop);
    std::printf("Pass %d: filtered %zu images (%.1f MPixels) in %.3f ms\n", pass + 1,
                files.size(), total_pixels / (pass + 1) / 1.0e6, milliseconds);
  }
  std::printf("First image mean before: %.2f, after: %.2f\n", ImageMean(inputs[0]),
              ImageMean(outputs[0]));
  if (options.verify) {
    Image reference;
    CpuBoxFilter(inputs[0], options.radius, &reference);
    int max_diff = 0;
    int bad_pixels = 0;
    for (std::size_t i = 0; i < reference.pixels.size(); ++i) {
      const int diff = std::abs(static_cast<int>(reference.pixels[i]) -
                                static_cast<int>(outputs[0].pixels[i]));
      max_diff = std::max(max_diff, diff);
      if (diff > 1) ++bad_pixels;
    }
    std::printf("Verification vs CPU reference (first image): max abs diff = %d, "
                "pixels with diff > 1 = %d\n", max_diff, bad_pixels);
    if (bad_pixels != 0) {
      std::fprintf(stderr, "Verification FAILED\n");
      cudaFree(device_src);
      cudaFree(device_dst);
      return 1;
    }
    std::printf("Verification PASSED\n");
  }
  for (std::size_t i = 0; i < files.size(); ++i) {
    const std::string name = files[i].substr(files[i].find_last_of('/') + 1);
    if (!WritePgm(options.output_dir + "/" + name, outputs[i])) {
      cudaFree(device_src);
      cudaFree(device_dst);
      return 1;
    }
  }
  std::printf("Wrote %zu filtered images to %s\n", files.size(), options.output_dir.c_str());
  cudaFree(device_src);
  cudaFree(device_dst);
  return 0;
}
