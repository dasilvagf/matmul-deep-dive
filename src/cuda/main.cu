#include <algorithm>
#include <array>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>

#include "cpu_utils.hpp"
#include "cuda/kernels.cuh"

// Define Test Cases
enum TestCasesEnum
{
    SmokeTest = 0u,
    BenchmarkTest,
    StressTest,
    MassiveTest
};

// Kernel Metadata
using KernelFunction = void(*)(const float*, const float*, float*, int);
struct KernelEntry
{
    const char*     name;
    KernelFunction  func;
    uint32_t        tileSize;
    dim3            threadsPerBlock;
};

// Size of the matrices for this test
constexpr uint32_t MatrixSizeSmokeTest_k   = 2048u;
constexpr uint32_t MatrixSizeBenchmark_k   = 8192u;
constexpr uint32_t MatrixSizeStressTest_k  = 16384u;
constexpr uint32_t MatrixSizeMassiveTest_k = 24576u;

// Fixed seed, so every run uses the same input matrices and validates the same elements
constexpr uint32_t MatrixSeed_k = 42u;

// Matrix size in linear addresses
constexpr size_t MatrixBytesSmoke_k   = MatrixSizeSmokeTest_k   * MatrixSizeSmokeTest_k   * sizeof(float); // 16   Mib
constexpr size_t MatrixBytesBench_k   = MatrixSizeBenchmark_k   * MatrixSizeBenchmark_k   * sizeof(float); // 256  Mib
constexpr size_t MatrixBytesStress_k  = MatrixSizeStressTest_k  * MatrixSizeStressTest_k  * sizeof(float); // 1    Gib
constexpr size_t MatrixBytesMassive_k = MatrixSizeMassiveTest_k * MatrixSizeMassiveTest_k * sizeof(float); // 2.25 Gib

constexpr std::array<uint32_t, 4> MatrixSizesArray = { MatrixSizeSmokeTest_k, MatrixSizeBenchmark_k, MatrixSizeStressTest_k, MatrixSizeMassiveTest_k };
constexpr std::array<size_t,   4> MatrixBytesArray = { MatrixBytesSmoke_k,    MatrixBytesBench_k,    MatrixBytesStress_k,    MatrixBytesMassive_k };

int main(int argc, char** argv)
{
    // Define Kernel Types
    const KernelEntry kernelEntries[] =
    {
        { "naive",  naive_mul,  16u, dim3(16u, 16u) },
        { "tiled",  tiled_mul,  16u, dim3(16u, 16u) },
        { "tensor", tensor_mul, 32u, dim3(128u, 1u) }
    };

    // Select runtime configuration
    std::string kernelName = "naive";
    uint32_t    testType   = TestCasesEnum::BenchmarkTest;

    const auto printUsage = []() { std::cerr << "Usage: matmul_cuda <naive|tiled|tensor> <0-3>\n"; };
    try
    {
        if (argc >= 2)
            kernelName = argv[1];

        if (argc >= 3)
        {
            const std::string testArg = argv[2];

            // stoul stops at the first non-digit, so check that it consumed the whole argument ("2abc")
            size_t parsedChars = 0u;
            const unsigned long value = std::stoul(testArg, &parsedChars);

            if (parsedChars != testArg.size() || value >= MatrixSizesArray.size())
                throw std::out_of_range("test type");

            testType = static_cast<uint32_t>(value);
        }
    }
    catch (const std::logic_error&) // std::invalid_argument and std::out_of_range
    {
        std::cerr << "ERROR: Invalid test type '" << argv[2] << "'\n";
        printUsage();
        return 1;
    }

    // Select Kernel Type
    const auto kernel = std::find_if(std::begin(kernelEntries), std::end(kernelEntries), 
        [&](const KernelEntry& e) { return kernelName == e.name; });

    if (kernel == std::end(kernelEntries))
    {
        std::cerr << "ERROR: Unknown kernel '" << kernelName << "'\n";
        printUsage();
        return 1;
    }

    // Select Matrix Size
    uint32_t matrixSize  = MatrixSizesArray[testType];
    size_t   matrixBytes = MatrixBytesArray[testType];

    /*
                                        Host
    */
    float* hostA = nullptr;
    float* hostB = nullptr;
    float* hostC = nullptr;

    // 
    //  Allocation of the data in the Host RAM is made in a Pinned Page. 
    //  This way the OS dont swap our pages into Disk/RAM.
    //
    cudaMallocHost(&hostA, matrixBytes);
    cudaMallocHost(&hostB, matrixBytes);
    cudaMallocHost(&hostC, matrixBytes);

    //
    //  Input data
    //
    GenerateUniformDistributedElements(hostA, hostB, matrixSize, 0.0f, 1.0f, MatrixSeed_k);

    /*
                                        Device
    */
    float* deviceA = nullptr;
    float* deviceB = nullptr;
    float* deviceC = nullptr;
    
    // Allocation into the GPU VRAM (GDDR/HBM)
    cudaMalloc(&deviceA, matrixBytes);
    cudaMalloc(&deviceB, matrixBytes);
    cudaMalloc(&deviceC, matrixBytes);

    /*
                                        PCI Bus In
    */

    // Copy input matrices
    cudaMemcpy(deviceA, hostA, matrixBytes, cudaMemcpyHostToDevice);
    cudaMemcpy(deviceB, hostB, matrixBytes, cudaMemcpyHostToDevice);

    /*
                                        GPU Computation
    */
    
    // 
    // Profilling using GPU Counters
    //
    cudaEvent_t startTick;
    cudaEvent_t stopTick;

    cudaEventCreate(&startTick);
    cudaEventCreate(&stopTick);

    //
    // Execute GPU Kernel
    //
    cudaEventRecord(startTick);

    const uint32_t tiles = (matrixSize + kernel->tileSize - 1u) / kernel->tileSize;
    kernel->func<<<dim3(tiles, tiles), kernel->threadsPerBlock>>>(deviceA, deviceB, deviceC, matrixSize);

    // No need to sync, this call gets added to the GPU Command Circular Queue right after Kernel execution.
    cudaEventRecord(stopTick);

    /*
                                        Validation
    */

    // Barrier for CPU-GPU sync
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        std::cout << "CUDA Error: " << cudaGetErrorString(err);
    }

    // Get result back from the GPU
    cudaMemcpy(hostC, deviceC, matrixBytes, cudaMemcpyDeviceToHost);

    // Use Stratified Sampling to verify the result (Jittering)
    if (ValidateMatrixUniform(hostA, hostB, hostC, matrixSize, matrixSize, MatrixSeed_k))
    {
        std::cout << "VALIDATION: Success! No errors were produced during the computation." << std::endl;
    }
    else
    {
        std::cerr << "VALIDATION: Failuire! The resulted computation do not match the reference." << std::endl;
    }

    /*
                                        Profilling
    */

    // Measure the time elapsed by the use the GPU clock cycles
    float msElapsed = 0.0f;
    cudaEventElapsedTime(&msElapsed, startTick, stopTick);

    std::cout << "=================================================================="   << std::endl;
    std::cout << "============================= PROFILING =========================="   << std::endl;
    std::cout << "Matrix Size: " << matrixSize << ", Seed: " << MatrixSeed_k << std::endl;
    std::cout << "GPU Elapsed Time (" << kernel->name << " kernel) : " << msElapsed << " (ms)" << std::endl;
    std::cout << "=================================================================="   << std::endl;

    /*  
                                        Clean
    */
    if (deviceA)
        cudaFree(deviceA);
    if (deviceB)
        cudaFree(deviceB);
    if (deviceC)
        cudaFree(deviceC);

    if (hostA)
        cudaFreeHost(hostA);
    if (hostB)
        cudaFreeHost(hostB);
    if (hostC)
        cudaFreeHost(hostC);

    return 0x0;
}