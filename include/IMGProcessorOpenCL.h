#pragma once
#include "bmp.h"
#include <CL/cl.h>
#include <vector>
#include <string>

class IMGProcessorOpenCL
{
private:
    cl_context context;
    cl_command_queue queue;
    cl_device_id device;
    cl_program program;
    cl_kernel kernel;
    cl_kernel mergeKernel; 

    bool initialized;
    std::string lastError;

    // Вспомогательные функции
    bool checkError(cl_int err, const std::string &operation);
    bool buildProgram(const std::string &kernelSource);

public:
    IMGProcessorOpenCL();
    ~IMGProcessorOpenCL();

    // Инициализация OpenCL
    bool initialize();

    std::vector<uint8_t> computeIntensityGPU(const BMPImage &input);

    std::vector<std::vector<uint8_t>> computeIntensityForThreeGPU(
        const BMPImage &img1,
        const BMPImage &img2,
        const BMPImage &img3);

    bool isInitialized() const { return initialized; }
    std::string getLastError() const { return lastError; }
    std::vector<uint8_t> mergeMatricesGPU(
        const std::vector<uint8_t> &m1,
        const std::vector<uint8_t> &m2,
        const std::vector<uint8_t> &m3,
        int width,
        int height);
};