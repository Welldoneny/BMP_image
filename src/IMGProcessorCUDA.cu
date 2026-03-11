#include "IMGProcessorCUDA.cuh"
#include <cuda_runtime.h>
#include <iostream>
#include <algorithm>
#include <cstdint>

using namespace std;

bool checkGPUMemory(size_t required) {
    size_t free_mem, total_mem;
    cudaMemGetInfo(&free_mem, &total_mem);
    
    cout << "GPU память: " << free_mem / (1024*1024) << " MB свободно из " 
         << total_mem / (1024*1024) << " MB" << endl;
    
    if (required > free_mem * 0.8) {
        cerr << "Предупреждение: может не хватить памяти GPU!" << endl;
        cerr << "Требуется: ~" << required / (1024*1024) << " MB" << endl;
        return false;
    }
    return true;
}

// Только ОДИН макрос CUDA_CHECK!
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            cerr << "CUDA error in " << __FILE__ << ":" << __LINE__ << ": " \
                 << cudaGetErrorString(err) << endl; \
            exit(EXIT_FAILURE); \
        } \
    } while(0)

// ========== EMBOSS FILTER ==========

__global__ void embossFilterKernel(
    const uint8_t *input_r,
    const uint8_t *input_g,
    const uint8_t *input_b,
    uint8_t *output_r,
    uint8_t *output_g,
    uint8_t *output_b,
    int width,
    int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height)
        return;

    int kernel[3][3] = {
        {-2, -1, 0},
        {-1, 1, 1},
        {0, 1, 2}};

    int sumR = 0, sumG = 0, sumB = 0;

    for (int ky = -1; ky <= 1; ky++)
    {
        for (int kx = -1; kx <= 1; kx++)
        {
            int nx = x + kx;
            int ny = y + ky;

            if (nx >= 0 && nx < width && ny >= 0 && ny < height)
            {
                int idx = ny * width + nx;
                int k = kernel[ky + 1][kx + 1];

                sumR += input_r[idx] * k;
                sumG += input_g[idx] * k;
                sumB += input_b[idx] * k;
            }
        }
    }

    sumR += 128;
    sumG += 128;
    sumB += 128;

    sumR = max(0, min(255, sumR));
    sumG = max(0, min(255, sumG));
    sumB = max(0, min(255, sumB));

    int idx = y * width + x;
    output_r[idx] = static_cast<uint8_t>(sumR);
    output_g[idx] = static_cast<uint8_t>(sumG);
    output_b[idx] = static_cast<uint8_t>(sumB);
}


BMPImage IMGProcessorCUDA::applyEmbossFilterCUDA(const BMPImage &input)
{
    int width = input.getWidth();
    int height = input.getHeight();
    int size = width * height;

    cout << "Применение фильтра рельефа (CUDA)..." << endl;

    // Разделение на каналы на CPU
    vector<uint8_t> h_r(size), h_g(size), h_b(size);
    const vector<Pixel> &pixels = input.getPixels();

    for (int i = 0; i < size; i++)
    {
        h_r[i] = pixels[i].r;
        h_g[i] = pixels[i].g;
        h_b[i] = pixels[i].b;
    }

    // Выделение памяти на GPU
    uint8_t *d_input_r, *d_input_g, *d_input_b;
    uint8_t *d_output_r, *d_output_g, *d_output_b;

    CUDA_CHECK(cudaMalloc(&d_input_r, size));
    CUDA_CHECK(cudaMalloc(&d_input_g, size));
    CUDA_CHECK(cudaMalloc(&d_input_b, size));
    CUDA_CHECK(cudaMalloc(&d_output_r, size));
    CUDA_CHECK(cudaMalloc(&d_output_g, size));
    CUDA_CHECK(cudaMalloc(&d_output_b, size));

    // Копирование данных на GPU
    CUDA_CHECK(cudaMemcpy(d_input_r, h_r.data(), size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_input_g, h_g.data(), size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_input_b, h_b.data(), size, cudaMemcpyHostToDevice));

    // Настройка размеров блоков и сетки
    dim3 blockSize(16, 16); // 16x16 потоков в блоке
    dim3 gridSize((width + blockSize.x - 1) / blockSize.x,
                  (height + blockSize.y - 1) / blockSize.y);

    // Запуск kernel
    embossFilterKernel<<<gridSize, blockSize>>>(
        d_input_r, d_input_g, d_input_b,
        d_output_r, d_output_g, d_output_b,
        width, height);

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // Копирование результата обратно на CPU
    CUDA_CHECK(cudaMemcpy(h_r.data(), d_output_r, size, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_g.data(), d_output_g, size, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_b.data(), d_output_b, size, cudaMemcpyDeviceToHost));

    // Освобождение памяти GPU
    cudaFree(d_input_r);
    cudaFree(d_input_g);
    cudaFree(d_input_b);
    cudaFree(d_output_r);
    cudaFree(d_output_g);
    cudaFree(d_output_b);

    // Создание результирующего изображения
    BMPImage result;
    result.resizeImg(width, height);
    vector<Pixel> &outPixels = result.getPixels();

    for (int i = 0; i < size; i++)
    {
        outPixels[i] = Pixel(h_b[i], h_g[i], h_r[i]);
    }

    cout << "Фильтр рельефа применен (CUDA)!" << endl;
    return result;
}

// ========== DOWNSAMPLE ==========

__global__ void downsampleKernel(
    const uint8_t *input_r,
    const uint8_t *input_g,
    const uint8_t *input_b,
    uint8_t *output_r,
    uint8_t *output_g,
    uint8_t *output_b,
    int inputWidth,
    int inputHeight,
    int outputWidth,
    int outputHeight)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= outputWidth || y >= outputHeight)
        return;

    // Индексы в исходном изображении
    int sx = x * 2;
    int sy = y * 2;

    // Получаем 4 пикселя из блока 2x2
    int idx1 = sy * inputWidth + sx;
    int idx2 = sy * inputWidth + sx + 1;
    int idx3 = (sy + 1) * inputWidth + sx;
    int idx4 = (sy + 1) * inputWidth + sx + 1;

    // Усредняем
    uint8_t avgR = (input_r[idx1] + input_r[idx2] + input_r[idx3] + input_r[idx4]) / 4;
    uint8_t avgG = (input_g[idx1] + input_g[idx2] + input_g[idx3] + input_g[idx4]) / 4;
    uint8_t avgB = (input_b[idx1] + input_b[idx2] + input_b[idx3] + input_b[idx4]) / 4;

    int outIdx = y * outputWidth + x;
    output_r[outIdx] = avgR;
    output_g[outIdx] = avgG;
    output_b[outIdx] = avgB;
}

BMPImage IMGProcessorCUDA::downsampleCUDA(const BMPImage &input)
{
    int inputWidth = input.getWidth();
    int inputHeight = input.getHeight();
    int outputWidth = inputWidth / 2;
    int outputHeight = inputHeight / 2;

    int inputSize = inputWidth * inputHeight;
    int outputSize = outputWidth * outputHeight;

    cout << "Уменьшение масштаба (CUDA)..." << endl;

    // Подготовка данных
    vector<uint8_t> h_input_r(inputSize), h_input_g(inputSize), h_input_b(inputSize);
    const vector<Pixel> &pixels = input.getPixels();

    for (int i = 0; i < inputSize; i++)
    {
        h_input_r[i] = pixels[i].r;
        h_input_g[i] = pixels[i].g;
        h_input_b[i] = pixels[i].b;
    }

    // GPU память
    uint8_t *d_input_r, *d_input_g, *d_input_b;
    uint8_t *d_output_r, *d_output_g, *d_output_b;

    CUDA_CHECK(cudaMalloc(&d_input_r, inputSize));
    CUDA_CHECK(cudaMalloc(&d_input_g, inputSize));
    CUDA_CHECK(cudaMalloc(&d_input_b, inputSize));
    CUDA_CHECK(cudaMalloc(&d_output_r, outputSize));
    CUDA_CHECK(cudaMalloc(&d_output_g, outputSize));
    CUDA_CHECK(cudaMalloc(&d_output_b, outputSize));

    CUDA_CHECK(cudaMemcpy(d_input_r, h_input_r.data(), inputSize, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_input_g, h_input_g.data(), inputSize, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_input_b, h_input_b.data(), inputSize, cudaMemcpyHostToDevice));

    dim3 blockSize(16, 16);
    dim3 gridSize((outputWidth + blockSize.x - 1) / blockSize.x,
                  (outputHeight + blockSize.y - 1) / blockSize.y);

    downsampleKernel<<<gridSize, blockSize>>>(
        d_input_r, d_input_g, d_input_b,
        d_output_r, d_output_g, d_output_b,
        inputWidth, inputHeight,
        outputWidth, outputHeight);

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    vector<uint8_t> h_output_r(outputSize), h_output_g(outputSize), h_output_b(outputSize);
    CUDA_CHECK(cudaMemcpy(h_output_r.data(), d_output_r, outputSize, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_output_g.data(), d_output_g, outputSize, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_output_b.data(), d_output_b, outputSize, cudaMemcpyDeviceToHost));

    cudaFree(d_input_r);
    cudaFree(d_input_g);
    cudaFree(d_input_b);
    cudaFree(d_output_r);
    cudaFree(d_output_g);
    cudaFree(d_output_b);

    BMPImage result;
    result.resizeImg(outputWidth, outputHeight);
    vector<Pixel> &outPixels = result.getPixels();

    for (int i = 0; i < outputSize; i++)
    {
        outPixels[i] = Pixel(h_output_b[i], h_output_g[i], h_output_r[i]);
    }

    cout << "Масштаб уменьшен (CUDA)!" << endl;
    return result;
}

// ========== BINARIZE AND ERODE ==========

__global__ void computeIntensityKernel(
    const uint8_t *r,
    const uint8_t *g,
    const uint8_t *b,
    uint8_t *intensity,
    int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size)
    {
        intensity[idx] = (r[idx] + g[idx] + b[idx]) / 3;
    }
}

__global__ void binarizeKernel(
    const uint8_t *intensity,
    uint8_t *binary,
    int threshold,
    int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size)
    {
        binary[idx] = (intensity[idx] >= threshold) ? 1 : 0;
    }
}

__global__ void erodeKernel(
    const uint8_t *binary,
    uint8_t *eroded,
    int width,
    int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height)
        return;

    // Структурный элемент (крест)
    int se[5][2] = {{0, 0}, {-1, 0}, {1, 0}, {0, -1}, {0, 1}};

    bool erode_pixel = true;

    for (int i = 0; i < 5; i++)
    {
        int nx = x + se[i][0];
        int ny = y + se[i][1];

        if (nx < 0 || nx >= width || ny < 0 || ny >= height)
        {
            erode_pixel = false;
            break;
        }

        if (binary[ny * width + nx] == 0)
        {
            erode_pixel = false;
            break;
        }
    }

    eroded[y * width + x] = erode_pixel ? 1 : 0;
}

BMPImage IMGProcessorCUDA::binarizeAndErodeCUDA(const BMPImage &input, int threshold)
{
    int width = input.getWidth();
    int height = input.getHeight();
    int size = width * height;

    cout << "Бинаризация и эрозия (CUDA)..." << endl;

    // Подготовка данных
    vector<uint8_t> h_r(size), h_g(size), h_b(size);
    const vector<Pixel> &pixels = input.getPixels();

    for (int i = 0; i < size; i++)
    {
        h_r[i] = pixels[i].r;
        h_g[i] = pixels[i].g;
        h_b[i] = pixels[i].b;
    }

    // GPU память
    uint8_t *d_r, *d_g, *d_b, *d_intensity, *d_binary, *d_eroded;

    CUDA_CHECK(cudaMalloc(&d_r, size));
    CUDA_CHECK(cudaMalloc(&d_g, size));
    CUDA_CHECK(cudaMalloc(&d_b, size));
    CUDA_CHECK(cudaMalloc(&d_intensity, size));
    CUDA_CHECK(cudaMalloc(&d_binary, size));
    CUDA_CHECK(cudaMalloc(&d_eroded, size));

    CUDA_CHECK(cudaMemcpy(d_r, h_r.data(), size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_g, h_g.data(), size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), size, cudaMemcpyHostToDevice));

    // 1. Вычисление интенсивности
    int blockSize1D = 256;
    int gridSize1D = (size + blockSize1D - 1) / blockSize1D;
    computeIntensityKernel<<<gridSize1D, blockSize1D>>>(d_r, d_g, d_b, d_intensity, size);

    // 2. Бинаризация
    binarizeKernel<<<gridSize1D, blockSize1D>>>(d_intensity, d_binary, threshold, size);

    // 3. Эрозия
    dim3 blockSize2D(16, 16);
    dim3 gridSize2D((width + blockSize2D.x - 1) / blockSize2D.x,
                    (height + blockSize2D.y - 1) / blockSize2D.y);
    erodeKernel<<<gridSize2D, blockSize2D>>>(d_binary, d_eroded, width, height);

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // Копирование результата
    vector<uint8_t> h_eroded(size);
    CUDA_CHECK(cudaMemcpy(h_eroded.data(), d_eroded, size, cudaMemcpyDeviceToHost));

    cudaFree(d_r);
    cudaFree(d_g);
    cudaFree(d_b);
    cudaFree(d_intensity);
    cudaFree(d_binary);
    cudaFree(d_eroded);

    // Создание результата
    BMPImage result;
    result.resizeImg(width, height);
    vector<Pixel> &outPixels = result.getPixels();

    for (int i = 0; i < size; i++)
    {
        uint8_t value = h_eroded[i] * 255;
        outPixels[i] = Pixel(value, value, value);
    }

    cout << "Бинаризация и эрозия завершены (CUDA)!" << endl;
    return result;
}