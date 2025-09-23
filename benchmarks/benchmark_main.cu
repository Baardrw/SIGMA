#include <Eigen/Dense>
#include <cassert>
#include <chrono>
#include <clocale>
#include <cmath>
#include <cuda_runtime.h>
#include <iomanip>
#include <iostream>
#include <map>
#include <math.h>
#include <numeric>
#include <string>
#include <vector>
#include <fstream>

#include "config.h"
#include "data_structures.h"
#include "muon_segment.h"

// Test utils - include the CSV loading functions from the test file
#include "../tests/common/test_common_includes.h"
#include "../tests/common/test_data_utils.h"

// Forward declaration of the kernel we want to test
__global__ void seed_lines(struct Data *data, int num_buckets);
__global__ void fit_lines(struct Data *data, int num_buckets);

// Helper function to check CUDA errors
#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    cudaError_t error = call;                                                  \
    if (error != cudaSuccess) {                                                \
      std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__ << " - "    \
                << cudaGetErrorString(error) << std::endl;                     \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

struct BenchmarkResult {
    int num_buckets;
    int total_measurements;
    double avg_kernel_time_ms;
    double std_dev_ms;
    double h2d_time_ms;
    double d2h_time_ms;
    double total_data_transfer_ms;
    double measurements_per_second;
    double buckets_per_second;
    double memory_bandwidth_gb_s;
    int num_runs;
};

// Function to create round-robin duplications of loaded data
void create_round_robin_data(
    Data &h_data, const std::vector<long> &original_bucket_ids,
    const std::map<long, std::vector<MDTHit>> &mdt_bucket,
    const std::map<long, std::vector<RPCHit>> &rpc_bucket,
    const std::vector<BucketGroundTruth> &bucket_ground_truths,
    int desired_buckets) {

  int original_buckets = original_bucket_ids.size();
  if (original_buckets == 0) {
    std::cerr << "Error: No original buckets to duplicate" << std::endl;
    return;
  }

  // Calculate total measurements needed for round-robin duplication
  int total_measurements = 0;
  for (int i = 0; i < desired_buckets; i++) {
    uint64_t original_bucket_id = original_bucket_ids[i % original_buckets];

    int mdt_count = 0;
    int rpc_count = 0;

    auto mdt_it = mdt_bucket.find(original_bucket_id);
    if (mdt_it != mdt_bucket.end()) {
      mdt_count = mdt_it->second.size();
    }

    auto rpc_it = rpc_bucket.find(original_bucket_id);
    if (rpc_it != rpc_bucket.end()) {
      rpc_count = rpc_it->second.size();
    }

    total_measurements += mdt_count + rpc_count;
  }

  // Allocate host memory
  h_data.sensor_pos_x = new real_t[total_measurements];
  h_data.sensor_pos_y = new real_t[total_measurements];
  h_data.sensor_pos_z = new real_t[total_measurements];
  h_data.drift_radius = new real_t[total_measurements];
  h_data.sigma_x = new real_t[total_measurements];
  h_data.sigma_y = new real_t[total_measurements];
  h_data.sigma_z = new real_t[total_measurements];
  h_data.buckets = new int[desired_buckets * 3];
  h_data.theta = new real_t[desired_buckets];
  h_data.phi = new real_t[desired_buckets];
  h_data.x0 = new real_t[desired_buckets];
  h_data.y0 = new real_t[desired_buckets];
  h_data.plane_normal_x = new real_t[total_measurements];
  h_data.plane_normal_y = new real_t[total_measurements];
  h_data.plane_normal_z = new real_t[total_measurements];
  h_data.sensor_dir_x = new real_t[total_measurements];
  h_data.sensor_dir_y = new real_t[total_measurements];
  h_data.sensor_dir_z = new real_t[total_measurements];

  int measurement_idx = 0;
  int running_total = 0;

  // Fill data for each bucket using round-robin pattern
  for (int bucket_idx = 0; bucket_idx < desired_buckets; bucket_idx++) {
    uint64_t original_bucket_id =
        original_bucket_ids[bucket_idx % original_buckets];

    // Get the original bucket data
    std::vector<MDTHit> mdt_hits;
    std::vector<RPCHit> rpc_hits;

    auto mdt_it = mdt_bucket.find(original_bucket_id);
    if (mdt_it != mdt_bucket.end()) {
      mdt_hits = mdt_it->second;
    }

    auto rpc_it = rpc_bucket.find(original_bucket_id);
    if (rpc_it != rpc_bucket.end()) {
      rpc_hits = rpc_it->second;
    }

    // Set bucket boundaries
    h_data.buckets[bucket_idx * 3 + 0] = running_total; // bucket_start
    h_data.buckets[bucket_idx * 3 + 1] =
        running_total + mdt_hits.size(); // rpc_start
    h_data.buckets[bucket_idx * 3 + 2] =
        running_total + mdt_hits.size() + rpc_hits.size(); // bucket_end

    // Initialize output arrays
    h_data.theta[bucket_idx] = 0.0f;
    h_data.phi[bucket_idx] = 0.0f;
    h_data.x0[bucket_idx] = 0.0f;
    h_data.y0[bucket_idx] = 0.0f;

    // Fill MDT data
    for (const auto &hit : mdt_hits) {
      h_data.sensor_pos_x[measurement_idx] = hit.surface_pos_x;
      h_data.sensor_pos_y[measurement_idx] = hit.surface_pos_y;
      h_data.sensor_pos_z[measurement_idx] = hit.surface_pos_z;

      // Calculate drift radius as distance between tube position and hit position
      real_t dy = hit.surface_pos_y - hit.poca_y;
      real_t dz = hit.surface_pos_z - hit.poca_z;
      h_data.drift_radius[measurement_idx] = std::sqrt(dy * dy + dz * dz);

      h_data.sigma_x[measurement_idx] =
          1 / (EPSILON + h_data.drift_radius[measurement_idx]);
      h_data.sigma_y[measurement_idx] = 1.0f;
      h_data.sigma_z[measurement_idx] = 1.0f;
      measurement_idx++;
    }

    // Fill RPC data
    for (const auto &hit : rpc_hits) {
      h_data.sensor_pos_x[measurement_idx] = hit.poca_x;
      h_data.sensor_pos_y[measurement_idx] = hit.poca_y;
      h_data.sensor_pos_z[measurement_idx] = hit.poca_z;

      h_data.drift_radius[measurement_idx] =
          0.0f; // RPC doesn't have drift radius
      h_data.sigma_x[measurement_idx] = 1 / sqrt(12);
      h_data.sigma_y[measurement_idx] = 1 / sqrt(12);
      h_data.sigma_z[measurement_idx] = 1.0f;

      // Generate plane normal and strip direction
      Vector3 plane_normal(0, 0, 1);
      Vector3 sensor_dir(0, 0, 0);
      h_data.sensor_dir_x[measurement_idx] = sensor_dir.x();
      h_data.sensor_dir_y[measurement_idx] = sensor_dir.y();
      h_data.sensor_dir_z[measurement_idx] = sensor_dir.z();
      h_data.plane_normal_x[measurement_idx] = plane_normal.x();
      h_data.plane_normal_y[measurement_idx] = plane_normal.y();
      h_data.plane_normal_z[measurement_idx] = plane_normal.z();

      measurement_idx++;
    }

    running_total += mdt_hits.size() + rpc_hits.size();
  }
}

BenchmarkResult run_benchmark_for_bucket_count(
    int desired_buckets,
    const std::vector<long> &original_bucket_ids,
    const std::map<long, std::vector<MDTHit>> &mdt_bucket,
    const std::map<long, std::vector<RPCHit>> &rpc_bucket,
    const std::vector<BucketGroundTruth> &bucket_ground_truths,
    int num_runs = 10) {
    
    BenchmarkResult result;
    result.num_buckets = desired_buckets;
    result.num_runs = num_runs;
    
    std::cout << "Running benchmark for " << desired_buckets << " buckets..." << std::endl;

    Data h_data;
    
    // Create duplicated data structures
    std::vector<long> duplicated_bucket_ids;
    std::map<long, std::vector<MDTHit>> duplicated_mdt_bucket;
    std::map<long, std::vector<RPCHit>> duplicated_rpc_bucket;
    std::vector<BucketGroundTruth> duplicated_ground_truths;

    int original_buckets = original_bucket_ids.size();
    
    // Round-robin duplicate the loaded data
    for (int i = 0; i < desired_buckets; i++) {
        int original_idx = i % original_buckets;
        long original_bucket_id = original_bucket_ids[original_idx];

        // Create unique bucket ID
        long new_bucket_id = original_bucket_id + ((long)(i / original_buckets) << 40);
        duplicated_bucket_ids.push_back(new_bucket_id);

        // Copy original data with new bucket ID
        duplicated_mdt_bucket[new_bucket_id] = mdt_bucket.at(original_bucket_id);
        duplicated_rpc_bucket[new_bucket_id] = rpc_bucket.at(original_bucket_id);
    }

    // Setup data structures
    setup_h_data_buckets(h_data, duplicated_bucket_ids, duplicated_mdt_bucket, duplicated_rpc_bucket);
    populate_h_data(h_data, duplicated_mdt_bucket, duplicated_rpc_bucket, duplicated_bucket_ids, duplicated_ground_truths);

    // Calculate total measurements
    int total_measurements = h_data.buckets[(desired_buckets - 1) * 3 + 2];
    result.total_measurements = total_measurements;

    // Time Host to Device copy
    auto start_h2d = std::chrono::high_resolution_clock::now();
    Data d_data;
    Data *device_data_ptr = copy_to_device(h_data, d_data, total_measurements, desired_buckets);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto end_h2d = std::chrono::high_resolution_clock::now();
    
    result.h2d_time_ms = std::chrono::duration<double, std::milli>(end_h2d - start_h2d).count();

    // Set up kernel parameters
    const int warpSize = 32;
    const int cg_group_size = 16;
    const int warps_per_block = 6;
    const int block_x = warpSize * warps_per_block;
    const int num_blocks = desired_buckets / (warps_per_block * (warpSize / cg_group_size)) +
                          (desired_buckets % (warps_per_block * (warpSize / cg_group_size)) == 0 ? 0 : 1);

    const dim3 block_size(block_x, 1, 1);
    const dim3 grid_size(num_blocks, 1, 1);

    // Create CUDA events for precise kernel timing
    cudaEvent_t kernel_start, kernel_end;
    CUDA_CHECK(cudaEventCreate(&kernel_start));
    CUDA_CHECK(cudaEventCreate(&kernel_end));

    // Warm up run
    seed_lines<<<grid_size, block_size>>>(device_data_ptr, desired_buckets);
    fit_lines<<<grid_size, block_size>>>(device_data_ptr, desired_buckets);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaGetLastError());

    // Timed runs
    std::vector<float> kernel_times;
    
    for (int run = 0; run < num_runs; run++) {
        CUDA_CHECK(cudaEventRecord(kernel_start, 0));
        seed_lines<<<grid_size, block_size>>>(device_data_ptr, desired_buckets);
        fit_lines<<<grid_size, block_size>>>(device_data_ptr, desired_buckets);
        CUDA_CHECK(cudaEventRecord(kernel_end, 0));
        CUDA_CHECK(cudaEventSynchronize(kernel_end));

        float kernel_time_ms;
        CUDA_CHECK(cudaEventElapsedTime(&kernel_time_ms, kernel_start, kernel_end));
        std::cout << "  Run " << (run + 1) << ": " << kernel_time_ms << " ms" << std::endl;
        kernel_times.push_back(kernel_time_ms);
    }

    // Time Device to Host copy
    auto start_d2h = std::chrono::high_resolution_clock::now();
    copy_results_to_host(h_data, d_data, desired_buckets);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto end_d2h = std::chrono::high_resolution_clock::now();
    
    result.d2h_time_ms = std::chrono::duration<double, std::milli>(end_d2h - start_d2h).count();
    result.total_data_transfer_ms = result.h2d_time_ms + result.d2h_time_ms;

    // Calculate kernel timing statistics
    result.avg_kernel_time_ms = std::accumulate(kernel_times.begin(), kernel_times.end(), 0.0f) / kernel_times.size();
    std::cout << "  Average kernel time over " << num_runs << " runs: " 
              << result.avg_kernel_time_ms << " ms" << std::endl;
    
    float variance = 0.0f;
    for (float time : kernel_times) {
        variance += (time - result.avg_kernel_time_ms) * (time - result.avg_kernel_time_ms);
    }
    result.std_dev_ms = std::sqrt(variance / kernel_times.size());

    // Performance metrics
    result.measurements_per_second = (total_measurements * num_runs) / (result.avg_kernel_time_ms * num_runs / 1000.0);
    result.buckets_per_second = (desired_buckets * num_runs) / (result.avg_kernel_time_ms * num_runs / 1000.0);

    // Memory bandwidth estimation
    size_t estimated_bytes_transferred = 
        total_measurements * (sizeof(float) * 6 + sizeof(int)) + // Input data per measurement
        desired_buckets * sizeof(float) * 4; // Output data per bucket
    result.memory_bandwidth_gb_s = (estimated_bytes_transferred * num_runs) / 
                                  (result.avg_kernel_time_ms * num_runs / 1000.0) / 
                                  (1024 * 1024 * 1024);

    // Cleanup
    CUDA_CHECK(cudaEventDestroy(kernel_start));
    CUDA_CHECK(cudaEventDestroy(kernel_end));
    cleanup_host(h_data);
    cleanup_device(d_data);

    return result;
}

void print_results_header() {
    std::cout << std::setw(12) << "Buckets" 
              << std::setw(15) << "Measurements"
              << std::setw(12) << "Avg Time(ms)"
              << std::setw(12) << "Std Dev(ms)"
              << std::setw(12) << "H2D Time(ms)"
              << std::setw(12) << "D2H Time(ms)"
              << std::setw(15) << "Transfer(ms)"
              << std::setw(15) << "Meas/sec"
              << std::setw(12) << "Buck/sec"
              << std::setw(12) << "BW(GB/s)"
              << std::endl;
    std::cout << std::string(140, '-') << std::endl;
}

void print_result(const BenchmarkResult &result) {
    std::cout << std::fixed << std::setprecision(3);
    std::cout << std::setw(12) << result.num_buckets
              << std::setw(15) << result.total_measurements
              << std::setw(12) << result.avg_kernel_time_ms
              << std::setw(12) << result.std_dev_ms
              << std::setw(12) << result.h2d_time_ms
              << std::setw(12) << result.d2h_time_ms
              << std::setw(15) << result.total_data_transfer_ms
              << std::setw(15) << std::scientific << result.measurements_per_second
              << std::setw(12) << result.buckets_per_second
              << std::setw(12) << std::fixed << result.memory_bandwidth_gb_s
              << std::endl;
}

void save_results_to_csv(const std::vector<BenchmarkResult> &results, const std::string &filename) {
    std::ofstream file(filename);
    
    // Write header
    file << "num_buckets,total_measurements,avg_kernel_time_ms,std_dev_ms,h2d_time_ms,d2h_time_ms,"
         << "total_data_transfer_ms,measurements_per_second,buckets_per_second,memory_bandwidth_gb_s,num_runs\n";
    
    

    // Write data
    for (const auto &result : results) {
        file << result.num_buckets << ","
             << result.total_measurements << ","
             << result.avg_kernel_time_ms << ","
             << result.std_dev_ms << ","
             << result.h2d_time_ms << ","
             << result.d2h_time_ms << ","
             << result.total_data_transfer_ms << ","
             << result.measurements_per_second << ","
             << result.buckets_per_second << ","
             << result.memory_bandwidth_gb_s << ","
             << result.num_runs << "\n";
    }
    
    file.close();
    std::cout << "Results saved to " << filename << std::endl;
}

bool run_performance_benchmark() {
    std::cout << "Running GPU performance benchmark across exponential bucket counts..." << std::endl;

    // File paths - update these to your actual file paths
    std::string mdt_filename = "mdt_hits.csv";
    std::string rpc_filename = "rpc_hits.csv";

    // Load ALL available data first (events 0-100)
    int start_event = 0;
    int end_event = 100;

    auto start_load = std::chrono::high_resolution_clock::now();
    auto [bucket_ids, mdt_bucket, rpc_bucket, bucket_ground_truths] = 
        load_and_organize_data(mdt_filename, rpc_filename, start_event, end_event);
    auto end_load = std::chrono::high_resolution_clock::now();

    int original_buckets = bucket_ids.size();
    if (original_buckets == 0) {
        std::cerr << "Error: No buckets found in CSV data" << std::endl;
        return false;
    }

    auto load_time = std::chrono::duration<double, std::milli>(end_load - start_load).count();
    std::cout << "Loaded " << original_buckets << " original buckets in " << load_time << " ms" << std::endl;

    // Define bucket counts on exponential scale: 10, 100, 1000, 10000, 100000, 1000000
    std::vector<int> bucket_counts;
    for (int exp = 1; exp <= 6; exp++) {
        int base = std::pow(10, exp);
        bucket_counts.push_back(base);            // 10^exp
    }
    
    // Remove duplicates and sort
    std::sort(bucket_counts.begin(), bucket_counts.end());
    bucket_counts.erase(std::unique(bucket_counts.begin(), bucket_counts.end()), bucket_counts.end());
    
    // Start from 10 buckets
    auto it = std::lower_bound(bucket_counts.begin(), bucket_counts.end(), 10);
    bucket_counts.erase(bucket_counts.begin(), it);

    std::cout << "Will test the following bucket counts: ";
    for (int count : bucket_counts) {
        std::cout << count << " ";
    }
    std::cout << std::endl << std::endl;

    // Run benchmarks
    std::vector<BenchmarkResult> results;
    print_results_header();

    for (int bucket_count : bucket_counts) {
        try {
            BenchmarkResult result = run_benchmark_for_bucket_count(
                bucket_count, bucket_ids, mdt_bucket, rpc_bucket, bucket_ground_truths, 10);
            results.push_back(result);
            print_result(result);
            
            // Flush output to see progress in real-time
            std::cout.flush();
            
        } catch (const std::exception& e) {
            std::cerr << "Error running benchmark for " << bucket_count << " buckets: " << e.what() << std::endl;
            continue;
        }
    }

    // Save results to CSV for plotting
    save_results_to_csv(results, "gpu_benchmark_results.csv");

    // Print summary
    std::cout << "\n=== BENCHMARK SUMMARY ===" << std::endl;
    std::cout << "Total benchmark configurations: " << results.size() << std::endl;
    if (!results.empty()) {
        std::cout << "Bucket range: " << results.front().num_buckets 
                  << " to " << results.back().num_buckets << std::endl;
        std::cout << "Best performance: " << std::max_element(results.begin(), results.end(),
                     [](const BenchmarkResult &a, const BenchmarkResult &b) {
                         return a.buckets_per_second < b.buckets_per_second;
                     })->buckets_per_second << " buckets/sec" << std::endl;
    }

    return true;
}

int main() {
    std::cout << "Starting GPU kernel performance benchmark..." << std::endl;

    // Initialize CUDA
    CUDA_CHECK(cudaSetDevice(0));
    
    // Print GPU info
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::cout << "GPU: " << prop.name << std::endl;
    std::cout << "Compute Capability: " << prop.major << "." << prop.minor << std::endl;
    std::cout << "Global Memory: " << prop.totalGlobalMem / (1024*1024*1024) << " GB" << std::endl;
    std::cout << "Multiprocessors: " << prop.multiProcessorCount << std::endl << std::endl;

    bool success = run_performance_benchmark();

    if (success) {
        std::cout << "\nBenchmark completed successfully!" << std::endl;
        std::cout << "Results saved to 'gpu_benchmark_results.csv'" << std::endl;
        std::cout << "You can now use this data to create performance plots." << std::endl;
        return 0;
    } else {
        std::cout << "\nBenchmark failed!" << std::endl;
        return 1;
    }
}