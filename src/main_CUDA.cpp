#include <iostream>
#include <chrono>
#include <iomanip>
#include "bmp.h"
#include "IMG_processor.h"
#include <string>
#include "IMGProcessorCUDA.cuh"

using namespace std;
using namespace chrono;

void printDuration(const string &operation, milliseconds duration)
{
    cout << operation << ": " << duration.count() << " ms" << endl;
}

int main(int argc, char *argv[])
{
    // cout << "=== Обработка BMP изображений с CUDA ===" << endl << endl;

    string inputPath, outputPath;
    int numThreads;

    if (argc >= 3)
    {
        inputPath = argv[1];
        outputPath = argv[2];
        numThreads = atoi(argv[3]);
    }
    else
    {
        cout << "Использование: " << argv[0] << " <input.bmp> <output.bmp> <число_потоков>" << endl
             << endl;
        cout << "Введите путь к входному BMP файлу: ";
        getline(cin, inputPath);

        cout << "Введите путь для сохранения результата: ";
        getline(cin, outputPath);

    }

    BMPImage image;
    if (!image.load(inputPath))
    {
        return 1;
    }
    auto start = high_resolution_clock::now();
    BMPImage result_cuda = IMGProcessorCUDA::applyEmbossFilterCUDA(image);
    BMPImage final = IMGProcessorCUDA::downsampleCUDA(result_cuda);
    auto end = high_resolution_clock::now();
    cout << "CUDA: " << duration_cast<milliseconds>(end - start).count() << " ms" << endl;
    if (!final.save(outputPath))
    {
        return 1;
    }
    return 0;
}