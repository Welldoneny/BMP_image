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
    // cout << "=== Обработка BMP изображений с параллелизацией ===" << endl << endl;

    string inputPath, outputPath;
    int numThreads;

    if (argc >= 4)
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

        cout << "Введите количество потоков (1, 2, 4, 8, etc.): ";
        cin >> numThreads;
    }

    if (numThreads < 1)
    {
        numThreads = 1;
    }

    // cout << "\nВходной файл: " << inputPath << endl;
    // cout << "Выходной файл: " << outputPath << endl;
    // cout << "Количество потоков: " << numThreads << endl << endl;

    // Загрузка изображения

    BMPImage image;
    if (!image.load(inputPath))
    {
        return 1;
    }
    auto start = high_resolution_clock::now();

    //BMPImage embossed = IMGProcessor::applyEmbossFilterParallel(image, numThreads);

    BMPImage result = IMGProcessor::downSampleParallel(image, numThreads);
    int threshold = 128;

    //BMPImage result2 = IMGProcessor::binarizeAndErodeParallel(result, numThreads, threshold);

    auto end = high_resolution_clock::now();
    cout << "При числе потоков = " << numThreads << endl;
    printDuration("Ядро рельефа + уменьшение в 2 раза + бинаризация + эрозия за ", duration_cast<milliseconds>(end - start));

    if (!result.save(outputPath))
    {
        return 1;
    }

    // cout << "\n=== Обработка завершена успешно! ===" << endl;

    return 0;
}