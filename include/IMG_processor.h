#ifndef IMG_H
#define IMG_H

#include "bmp.h"
#include <thread>
#include <vector>
using namespace std;

class IMGProcessor
{
private:
    BMPImage result;
    static void applyEmbossFilterThread(const BMPImage &input, BMPImage &output, int startRow, int endRow);
    static void downSampleThread(const BMPImage &input, BMPImage &output, int startRow, int endRow);

public:

    static BMPImage applyEmbossFilterParallel(const BMPImage &img, int numThreads);
    static BMPImage downSampleParallel(const BMPImage &img, int numThreads);
    static BMPImage binarizeAndErodeParallel(const BMPImage &input, int numThreads, int treshold = 128);
    static void computeIntensityThread(const BMPImage &input, std::vector<uint8_t> &intensity, int startRow, int endRow);
    static void binarizeThread(const std::vector<uint8_t> &intensity, std::vector<uint8_t> &binary, int threshold, int startIdx, int endIdx);
    static void erodeThread(const std::vector<uint8_t> &binary, std::vector<uint8_t> &eroded, int width, int height, int startRow, int endRow);
    static void binaryToImageThread(const std::vector<uint8_t> &binary, BMPImage &output, int startRow, int endRow);

    // Вспомогательные функции
    static std::vector<uint8_t> computeIntensity(const BMPImage &input);
    static std::vector<uint8_t> binarize(const std::vector<uint8_t> &intensity, int threshold);
    static std::vector<uint8_t> erode(const std::vector<uint8_t> &binary, int width, int height);
    static BMPImage binaryToImage(const std::vector<uint8_t> &binary, int width, int height);

    // Параллельные версии вспомогательных функций
    static std::vector<uint8_t> computeIntensityParallel(const BMPImage &input, int numThreads);
    static std::vector<uint8_t> binarizeParallel(const std::vector<uint8_t> &intensity, int threshold, int numThreads);
    static std::vector<uint8_t> erodeParallel(const std::vector<uint8_t> &binary, int width, int height, int numThreads);
    static BMPImage binaryToImageParallel(const std::vector<uint8_t> &binary, int width, int height, int numThreads);
};

#endif