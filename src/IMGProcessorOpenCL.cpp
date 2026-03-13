#include "IMGProcessorOpenCL.h"
#include <iostream>
#include <fstream>
#include <vector>
#include <cstring>

// Kernel source code (можно вынести в отдельный файл)
const char *kernelSource = R"(
__kernel void computeIntensity(
    __global const uchar* r_channel,
    __global const uchar* g_channel,
    __global const uchar* b_channel,
    __global uchar* intensity,
    int width,
    int height
) {
    int idx = get_global_id(0);
    int totalPixels = width * height;
    
    if (idx < totalPixels) {
        int r = r_channel[idx];
        int g = g_channel[idx];
        int b = b_channel[idx];
        
        intensity[idx] = (r + g + b) / 3;
    }
}
)";
const char *mergeKernelSource = R"(
__kernel void mergeMatrices(
    __global const uchar* m1, 
    __global const uchar* m2,
    __global const uchar* m3,
    __global uchar* result,
    int width,
    int height
) {
    int x = get_global_id(0);
    int y = get_global_id(1);
    
    if (x >= width || y >= height) return;
    
    int idx = y * width + x;
    
    // Значение из первой матрицы
    int val1 = m1[idx];
    
    // Соответствующий индекс во второй матрице (масштаб 1:2)
    int m2_x = x / 2;
    int m2_y = y / 2;
    int m2_width = width / 2;
    int m2_idx = m2_y * m2_width + m2_x;
    int val2 = m2[m2_idx];
    
    // Соответствующий индекс в третьей матрице (масштаб 1:4)
    int m3_x = x / 4;
    int m3_y = y / 4;
    int m3_width = width / 4;
    int m3_idx = m3_y * m3_width + m3_x;
    int val3 = m3[m3_idx];
    
    // Суммируем и ограничиваем до 255
    int sum = val1 + val2 + val3;
    if (sum > 255) sum = 255;
    
    result[idx] = (uchar)sum;
}
)";

IMGProcessorOpenCL::IMGProcessorOpenCL()
    : context(nullptr), queue(nullptr), device(nullptr),
      program(nullptr), kernel(nullptr), initialized(false)
{
}

IMGProcessorOpenCL::~IMGProcessorOpenCL()
{
    if (mergeKernel)
        clReleaseKernel(mergeKernel);
    if (kernel)
        clReleaseKernel(kernel);
    if (program)
        clReleaseProgram(program);
    if (queue)
        clReleaseCommandQueue(queue);
    if (context)
        clReleaseContext(context);
    // device не нужно освобождать отдельно
}

bool IMGProcessorOpenCL::checkError(cl_int err, const std::string &operation)
{
    if (err != CL_SUCCESS)
    {
        lastError = "OpenCL error in " + operation + ": " + std::to_string(err);
        std::cerr << lastError << std::endl;
        return false;
    }
    return true;
}

bool IMGProcessorOpenCL::initialize()
{
    cl_int err;

    // 1. Получаем платформы
    cl_uint numPlatforms;
    err = clGetPlatformIDs(0, nullptr, &numPlatforms);
    if (!checkError(err, "clGetPlatformIDs count") || numPlatforms == 0)
    {
        lastError = "No OpenCL platforms found";
        return false;
    }

    std::vector<cl_platform_id> platforms(numPlatforms);
    err = clGetPlatformIDs(numPlatforms, platforms.data(), nullptr);
    if (!checkError(err, "clGetPlatformIDs"))
        return false;

    // 2. Выбираем первую платформу с GPU
    cl_platform_id selectedPlatform = nullptr;
    for (auto p : platforms)
    {
        cl_uint numDevices;
        err = clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 0, nullptr, &numDevices);
        if (err == CL_SUCCESS && numDevices > 0)
        {
            selectedPlatform = p;
            break;
        }
    }

    if (!selectedPlatform)
    {
        lastError = "No GPU devices found on any platform";
        return false;
    }

    // 3. Получаем устройство GPU
    err = clGetDeviceIDs(selectedPlatform, CL_DEVICE_TYPE_GPU, 1, &device, nullptr);
    if (!checkError(err, "clGetDeviceIDs"))
        return false;

    // 4. Создаем контекст
    context = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &err);
    if (!checkError(err, "clCreateContext"))
        return false;

    // 5. Создаем очередь команд
    queue = clCreateCommandQueue(context, device, 0, &err);
    if (!checkError(err, "clCreateCommandQueue"))
        return false;

    // 6. Создаем программу и компилируем
    program = clCreateProgramWithSource(context, 1, &kernelSource, nullptr, &err);
    if (!checkError(err, "clCreateProgramWithSource"))
        return false;

    err = clBuildProgram(program, 1, &device, nullptr, nullptr, nullptr);
    if (err != CL_SUCCESS)
    {
        // Выводим лог ошибок компиляции
        size_t logSize;
        clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &logSize);
        std::vector<char> log(logSize);
        clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, logSize, log.data(), nullptr);
        lastError = "Kernel compilation failed:\n" + std::string(log.data());
        std::cerr << lastError << std::endl;
        return false;
    }

    // 7. Создаем kernel
    kernel = clCreateKernel(program, "computeIntensity", &err);
    if (!checkError(err, "clCreateKernel"))
        return false;
    cl_program mergeProgram = clCreateProgramWithSource(context, 1, &mergeKernelSource, nullptr, &err);
    if (!checkError(err, "clCreateProgramWithSource for merge"))
        return false;

    err = clBuildProgram(mergeProgram, 1, &device, nullptr, nullptr, nullptr);
    if (err != CL_SUCCESS)
    {
        size_t logSize;
        clGetProgramBuildInfo(mergeProgram, device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &logSize);
        std::vector<char> log(logSize);
        clGetProgramBuildInfo(mergeProgram, device, CL_PROGRAM_BUILD_LOG, logSize, log.data(), nullptr);
        lastError = "Merge kernel compilation failed:\n" + std::string(log.data());
        std::cerr << lastError << std::endl;
        return false;
    }

    mergeKernel = clCreateKernel(mergeProgram, "mergeMatrices", &err);
    if (!checkError(err, "clCreateKernel for merge"))
        return false;
    initialized = true;
    return true;
}

std::vector<uint8_t> IMGProcessorOpenCL::computeIntensityGPU(const BMPImage& input) {
    if (!initialized) {
        std::cerr << "OpenCL not initialized!" << std::endl;
        return std::vector<uint8_t>();
    }
    
    int width = input.getWidth();
    int height = input.getHeight();
    int totalPixels = width * height;
    size_t bytes = totalPixels * sizeof(uint8_t);
    
    std::cout << "computeIntensityGPU: " << width << "x" << height 
              << ", пикселей: " << totalPixels << std::endl;
    
    // Разделяем изображение на каналы
    std::vector<uint8_t> h_r(totalPixels);
    std::vector<uint8_t> h_g(totalPixels);
    std::vector<uint8_t> h_b(totalPixels);
    
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            Pixel p = input.getPixel(x, y);
            int idx = y * width + x;
            h_r[idx] = p.r;
            h_g[idx] = p.g;
            h_b[idx] = p.b;
        }
    }
    
    cl_int err;
    
    // Создаем буферы на устройстве
    cl_mem d_r = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, 
                                 bytes, h_r.data(), &err);
    if (!checkError(err, "clCreateBuffer r")) return std::vector<uint8_t>();
    
    cl_mem d_g = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                 bytes, h_g.data(), &err);
    if (!checkError(err, "clCreateBuffer g")) {
        clReleaseMemObject(d_r);
        return std::vector<uint8_t>();
    }
    
    cl_mem d_b = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                 bytes, h_b.data(), &err);
    if (!checkError(err, "clCreateBuffer b")) {
        clReleaseMemObject(d_r);
        clReleaseMemObject(d_g);
        return std::vector<uint8_t>();
    }
    
    cl_mem d_intensity = clCreateBuffer(context, CL_MEM_WRITE_ONLY, bytes, nullptr, &err);
    if (!checkError(err, "clCreateBuffer intensity")) {
        clReleaseMemObject(d_r);
        clReleaseMemObject(d_g);
        clReleaseMemObject(d_b);
        return std::vector<uint8_t>();
    }
    
    // Устанавливаем аргументы kernel
    err = clSetKernelArg(kernel, 0, sizeof(cl_mem), &d_r);
    err |= clSetKernelArg(kernel, 1, sizeof(cl_mem), &d_g);
    err |= clSetKernelArg(kernel, 2, sizeof(cl_mem), &d_b);
    err |= clSetKernelArg(kernel, 3, sizeof(cl_mem), &d_intensity);
    err |= clSetKernelArg(kernel, 4, sizeof(int), &width);
    err |= clSetKernelArg(kernel, 5, sizeof(int), &height);
    
    if (!checkError(err, "clSetKernelArg")) {
        clReleaseMemObject(d_r);
        clReleaseMemObject(d_g);
        clReleaseMemObject(d_b);
        clReleaseMemObject(d_intensity);
        return std::vector<uint8_t>();
    }
    
    // ПОЛУЧАЕМ ИНФОРМАЦИЮ ОБ УСТРОЙСТВЕ
    size_t maxWorkGroupSize;
    clGetDeviceInfo(device, CL_DEVICE_MAX_WORK_GROUP_SIZE, 
                    sizeof(maxWorkGroupSize), &maxWorkGroupSize, nullptr);
    
    size_t maxWorkItemSizes[3];
    clGetDeviceInfo(device, CL_DEVICE_MAX_WORK_ITEM_SIZES, 
                    sizeof(maxWorkItemSizes), maxWorkItemSizes, nullptr);
    
    std::cout << "  Max work group size: " << maxWorkGroupSize << std::endl;
    std::cout << "  Max work item sizes: " << maxWorkItemSizes[0] 
              << " x " << maxWorkItemSizes[1] 
              << " x " << maxWorkItemSizes[2] << std::endl;
    
    // ВЫБИРАЕМ БЕЗОПАСНЫЙ РАЗМЕР ЛОКАЛЬНОЙ ГРУППЫ
    size_t localSize = 256;  // Стандартный размер
    
    // Если устройство не поддерживает 256, уменьшаем
    if (localSize > maxWorkGroupSize) {
        localSize = maxWorkGroupSize;
        std::cout << "  Reducing local size to " << localSize << std::endl;
    }
    
    // Убеждаемся, что localSize не превышает максимальный размер по первому измерению
    if (localSize > maxWorkItemSizes[0]) {
        localSize = maxWorkItemSizes[0];
    }
    
    // РАССЧИТЫВАЕМ ГЛОБАЛЬНЫЙ РАЗМЕР (должен быть кратен localSize)
    size_t globalSize = ((totalPixels + localSize - 1) / localSize) * localSize;
    
    std::cout << "  Using local size: " << localSize << std::endl;
    std::cout << "  Using global size: " << globalSize << " (totalPixels: " << totalPixels << ")" << std::endl;
    
    // Запускаем kernel
    err = clEnqueueNDRangeKernel(queue, kernel, 1, nullptr, 
                                  &globalSize, &localSize, 0, nullptr, nullptr);
    if (!checkError(err, "clEnqueueNDRangeKernel")) {
        clReleaseMemObject(d_r);
        clReleaseMemObject(d_g);
        clReleaseMemObject(d_b);
        clReleaseMemObject(d_intensity);
        return std::vector<uint8_t>();
    }
    
    // Ждем завершения
    clFinish(queue);
    
    // Читаем результат
    std::vector<uint8_t> h_intensity(totalPixels);
    err = clEnqueueReadBuffer(queue, d_intensity, CL_TRUE, 0, 
                               bytes, h_intensity.data(), 0, nullptr, nullptr);
    
    // Очищаем память
    clReleaseMemObject(d_r);
    clReleaseMemObject(d_g);
    clReleaseMemObject(d_b);
    clReleaseMemObject(d_intensity);
    
    if (!checkError(err, "clEnqueueReadBuffer")) {
        return std::vector<uint8_t>();
    }
    
    std::cout << "  Intensity computed successfully, size: " << h_intensity.size() << std::endl;
    return h_intensity;
}
std::vector<std::vector<uint8_t>> IMGProcessorOpenCL::computeIntensityForThreeGPU(
    const BMPImage &img1,
    const BMPImage &img2,
    const BMPImage &img3)
{
    std::vector<std::vector<uint8_t>> results;
    results.reserve(3);

    results.push_back(computeIntensityGPU(img1));
    results.push_back(computeIntensityGPU(img2));
    results.push_back(computeIntensityGPU(img3));

    return results;
}
std::vector<uint8_t> IMGProcessorOpenCL::mergeMatricesGPU(
    const std::vector<uint8_t>& m1,
    const std::vector<uint8_t>& m2,
    const std::vector<uint8_t>& m3,
    int width,
    int height
) {
    if (!initialized) {
        std::cerr << "OpenCL not initialized!" << std::endl;
        return std::vector<uint8_t>();
    }
    
    int totalPixels = width * height;
    size_t bytes = totalPixels * sizeof(uint8_t);
    
    int m2_width = width / 2;
    int m2_height = height / 2;
    int m2_pixels = m2_width * m2_height;
    
    int m3_width = width / 4;
    int m3_height = height / 4;
    int m3_pixels = m3_width * m3_height;
    
    std::cout << "mergeMatricesGPU: проверка размеров" << std::endl;
    std::cout << "  m1: ожидается " << totalPixels << ", получено " << m1.size() << std::endl;
    std::cout << "  m2: ожидается " << m2_pixels << ", получено " << m2.size() << std::endl;
    std::cout << "  m3: ожидается " << m3_pixels << ", получено " << m3.size() << std::endl;
    
    if (m1.size() != totalPixels || m2.size() != m2_pixels || m3.size() != m3_pixels) {
        std::cerr << "Error: Matrix size mismatch" << std::endl;
        return std::vector<uint8_t>();
    }
    
    cl_int err;
    
    // Создаем буферы
    cl_mem d_m1 = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, 
                                  bytes, (void*)m1.data(), &err);
    if (!checkError(err, "clCreateBuffer m1")) return std::vector<uint8_t>();
    
    cl_mem d_m2 = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                  m2_pixels * sizeof(uint8_t), (void*)m2.data(), &err);
    if (!checkError(err, "clCreateBuffer m2")) {
        clReleaseMemObject(d_m1);
        return std::vector<uint8_t>();
    }
    
    cl_mem d_m3 = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                  m3_pixels * sizeof(uint8_t), (void*)m3.data(), &err);
    if (!checkError(err, "clCreateBuffer m3")) {
        clReleaseMemObject(d_m1);
        clReleaseMemObject(d_m2);
        return std::vector<uint8_t>();
    }
    
    cl_mem d_result = clCreateBuffer(context, CL_MEM_WRITE_ONLY, bytes, nullptr, &err);
    if (!checkError(err, "clCreateBuffer result")) {
        clReleaseMemObject(d_m1);
        clReleaseMemObject(d_m2);
        clReleaseMemObject(d_m3);
        return std::vector<uint8_t>();
    }
    
    // Устанавливаем аргументы
    err = clSetKernelArg(mergeKernel, 0, sizeof(cl_mem), &d_m1);
    err |= clSetKernelArg(mergeKernel, 1, sizeof(cl_mem), &d_m2);
    err |= clSetKernelArg(mergeKernel, 2, sizeof(cl_mem), &d_m3);
    err |= clSetKernelArg(mergeKernel, 3, sizeof(cl_mem), &d_result);
    err |= clSetKernelArg(mergeKernel, 4, sizeof(int), &width);
    err |= clSetKernelArg(mergeKernel, 5, sizeof(int), &height);
    
    if (!checkError(err, "clSetKernelArg for merge")) {
        clReleaseMemObject(d_m1);
        clReleaseMemObject(d_m2);
        clReleaseMemObject(d_m3);
        clReleaseMemObject(d_result);
        return std::vector<uint8_t>();
    }
    
    // ПОЛУЧАЕМ ИНФОРМАЦИЮ ОБ УСТРОЙСТВЕ
    size_t maxWorkGroupSize;
    clGetDeviceInfo(device, CL_DEVICE_MAX_WORK_GROUP_SIZE, 
                    sizeof(maxWorkGroupSize), &maxWorkGroupSize, nullptr);
    
    size_t maxWorkItemSizes[3];
    clGetDeviceInfo(device, CL_DEVICE_MAX_WORK_ITEM_SIZES, 
                    sizeof(maxWorkItemSizes), maxWorkItemSizes, nullptr);
    
    std::cout << "Max work group size: " << maxWorkGroupSize << std::endl;
    std::cout << "Max work item sizes: " << maxWorkItemSizes[0] 
              << " x " << maxWorkItemSizes[1] 
              << " x " << maxWorkItemSizes[2] << std::endl;
    
    // ВЫБИРАЕМ РАЗМЕР ЛОКАЛЬНОЙ ГРУППЫ (уменьшаем до безопасного)
    size_t localSize[2];
    
    // Для 2D kernel'а выбираем небольшие размеры, которые точно поддерживаются
    if (maxWorkItemSizes[0] >= 8 && maxWorkItemSizes[1] >= 8) {
        localSize[0] = 8;
        localSize[1] = 8;
    } else if (maxWorkItemSizes[0] >= 4 && maxWorkItemSizes[1] >= 4) {
        localSize[0] = 4;
        localSize[1] = 4;
    } else {
        localSize[0] = 1;
        localSize[1] = 1;
    }
    
    // Убеждаемся, что общий размер группы не превышает максимум
    while (localSize[0] * localSize[1] > maxWorkGroupSize) {
        if (localSize[0] > localSize[1]) {
            localSize[0] /= 2;
        } else {
            localSize[1] /= 2;
        }
    }
    
    std::cout << "Using local size: " << localSize[0] << " x " << localSize[1] << std::endl;
    
    // РАССЧИТЫВАЕМ ГЛОБАЛЬНЫЙ РАЗМЕР
    // Важно: глобальный размер должен быть кратен локальному
    size_t globalSize[2] = {
        ((width + localSize[0] - 1) / localSize[0]) * localSize[0],
        ((height + localSize[1] - 1) / localSize[1]) * localSize[1]
    };
    
    std::cout << "Using global size: " << globalSize[0] << " x " << globalSize[1] 
              << " (image: " << width << " x " << height << ")" << std::endl;
    
    // Запускаем kernel
    err = clEnqueueNDRangeKernel(queue, mergeKernel, 2, nullptr, 
                                  globalSize, localSize, 0, nullptr, nullptr);
    if (!checkError(err, "clEnqueueNDRangeKernel for merge")) {
        clReleaseMemObject(d_m1);
        clReleaseMemObject(d_m2);
        clReleaseMemObject(d_m3);
        clReleaseMemObject(d_result);
        return std::vector<uint8_t>();
    }
    
    clFinish(queue);
    
    // Читаем результат
    std::vector<uint8_t> h_result(totalPixels);
    err = clEnqueueReadBuffer(queue, d_result, CL_TRUE, 0, 
                               bytes, h_result.data(), 0, nullptr, nullptr);
    
    // Очистка
    clReleaseMemObject(d_m1);
    clReleaseMemObject(d_m2);
    clReleaseMemObject(d_m3);
    clReleaseMemObject(d_result);
    
    if (!checkError(err, "clEnqueueReadBuffer for merge")) {
        return std::vector<uint8_t>();
    }
    
    std::cout << "Merge completed successfully, result size: " << h_result.size() << std::endl;
    return h_result;
}