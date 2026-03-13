#include <iostream>
#include <vector>
#include <chrono>
#include "bmp.h"
#include "IMGProcessorOpenCL.h"

int main()
{
    BMPImage img1, img2, img3;

    std::cout << "Загрузка изображений..." << std::endl;
    if (!img1.load("./assets/15748na6646.bmp"))
    {
        std::cerr << "Ошибка загрузки изображений 1" << std::endl;
        return 1;
    }
    if (!img2.load("./assets/15na2.bmp"))
    {
        std::cerr << "Ошибка загрузки изображений 2" << std::endl;
        return 1;
    }
    if (!img3.load("./assets/15na4.bmp"))
    {
        std::cerr << "Ошибка загрузки изображений 3" << std::endl;
        return 1;
    }
    int w1 = img1.getWidth(), h1 = img1.getHeight();
    // int w2 = img2.getWidth(), h2 = img2.getHeight();
    // int w3 = img3.getWidth(), h3 = img3.getHeight();
    std::cout << "Размеры изображений:" << std::endl;
    // std::cout << "  img1: " << w1 << "x" << h1 << ", пикселей: " << w1 * h1 << std::endl;
    // std::cout << "  img2: " << w2 << "x" << h2 << ", пикселей: " << w2 * h2 << std::endl;
    // std::cout << "  img3: " << w3 << "x" << h3 << ", пикселей: " << w3 * h3 << std::endl;
    IMGProcessorOpenCL clProcessor;
    if (!clProcessor.initialize())
    {
        std::cerr << "Ошибка инициализации OpenCL: "
                  << clProcessor.getLastError() << std::endl;
        return 1;
    }

    auto start = std::chrono::high_resolution_clock::now();

    auto int1 = clProcessor.computeIntensityGPU(img1);
    auto int2 = clProcessor.computeIntensityGPU(img2);
    auto int3 = clProcessor.computeIntensityGPU(img3);
    // std::cout << "Размеры векторов интенсивности:" << std::endl;
    // std::cout << "  int1: " << int1.size() << " элементов" << std::endl;
    // std::cout << "  int2: " << int2.size() << " элементов" << std::endl;
    // std::cout << "  int3: " << int3.size() << " элементов" << std::endl;

    auto end = std::chrono::high_resolution_clock::now();

    auto total_time = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    std::cout << " Время выполнения: " << total_time.count() << " ms" << std::endl;
    auto merged = clProcessor.mergeMatricesGPU(int1, int2, int3, w1, h1);
    BMPImage result;
    result.resizeImg(w1, h1);

    // Преобразуем интенсивность обратно в RGB (серое изображение)
    for (int y = 0; y < h1; y++)
    {
        for (int x = 0; x < w1; x++)
        {
            int idx = y * w1 + x;
            uint8_t val = merged[idx];
            result.setPixel(x, y, Pixel(val, val, val));
        }
    }

    result.save("merged.bmp");

    return 0;
}