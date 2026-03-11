#include "IMG_processor.h"

void IMGProcessor::applyEmbossFilterThread(const BMPImage& input, BMPImage& output, int startRow, int endRow)
{
    int width = input.getWidth();

    // Ядро фильтра рельефа
    int kernel[3][3] = {
        {-2, -1, 0},
        {-1, 1, 1},
        {0, 1, 2}
    };
    for (int y = startRow; y < endRow; y++)
    {
        for (int x = 0; x < width; x++)
        {
            int sumR = 0, sumG = 0, sumB = 0;

            for (int ky = -1; ky <= 1; ky++)
            {
                for (int kx = -1; kx <= 1; kx++)
                {
                    Pixel p = input.getPixel(x + kx, y + ky);
                    int k = kernel[ky + 1][kx + 1];

                    sumR += p.r * k;
                    sumG += p.g * k;
                    sumB += p.b * k;
                }
            }
            
            sumR += 128;
            sumG += 128;
            sumB += 128;

            sumR = max(0, min(255, sumR));
            sumG = max(0, min(255, sumG));
            sumB = max(0, min(255, sumB));

            output.setPixel(x, y, Pixel(sumB, sumG, sumR));
        }
    }
}

BMPImage IMGProcessor::applyEmbossFilterParallel(const BMPImage& input, int numThreads) {
    BMPImage result;
    int height = input.getHeight();
    result.resizeImg(input.getWidth(), height);

    vector<thread> threads;
    
    int rowsPerThread = height / numThreads;
    
    for (int i = 0; i < numThreads; i++) {
        int startRow = i * rowsPerThread;
        int endRow = (i == numThreads - 1) ? height : (i + 1) * rowsPerThread;
        
        threads.emplace_back(applyEmbossFilterThread, ref(input), ref(result), startRow, endRow);
    }
    
    for (auto& thread : threads) {
        thread.join();
    }
    
    return result;
}

void IMGProcessor::downSampleThread(
    const BMPImage& input, 
    BMPImage& output, 
    int startRow, 
    int endRow
) {
    int newWidth = output.getWidth();
    
    for (int y = startRow; y < endRow; y++) {
        for (int x = 0; x < newWidth; x++) {
            Pixel p1 = input.getPixel(x * 2, y * 2);
            Pixel p2 = input.getPixel(x * 2 + 1, y * 2);
            Pixel p3 = input.getPixel(x * 2, y * 2 + 1);
            Pixel p4 = input.getPixel(x * 2 + 1, y * 2 + 1);
            
            uint8_t avgR = (p1.r + p2.r + p3.r + p4.r) / 4;
            uint8_t avgG = (p1.g + p2.g + p3.g + p4.g) / 4;
            uint8_t avgB = (p1.b + p2.b + p3.b + p4.b) / 4;
            
            output.setPixel(x, y, Pixel(avgB, avgG, avgR));
        }
    }
}

BMPImage IMGProcessor::downSampleParallel(const BMPImage& input, int numThreads) {
    int newWidth = input.getWidth() / 2;
    int newHeight = input.getHeight() / 2;
    
    BMPImage result;
    result.resizeImg(newWidth, newHeight);
    
    vector<thread> threads;
    
    int rowsPerThread = newHeight / numThreads;
    
    for (int i = 0; i < numThreads; i++) {
        int startRow = i * rowsPerThread;
        int endRow = (i == numThreads - 1) ? newHeight : (i + 1) * rowsPerThread;
        
        threads.emplace_back(downSampleThread, ref(input), ref(result), startRow, endRow);
    }
    
    for (auto& thread : threads) {
        thread.join();
    }
    
    return result;  
}

vector<uint8_t> IMGProcessor::computeIntensity(const BMPImage& input) {
    int width = input.getWidth();
    int height = input.getHeight();
    vector<uint8_t> intensity(width * height);
    
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            Pixel p = input.getPixel(x, y);
            // Интенсивность = (R + G + B) / 3
            intensity[y * width + x] = (p.r + p.g + p.b) / 3;
        }
    }
    
    return intensity;
}

// Бинаризация по пороговому значению (однопоточная версия)
vector<uint8_t> IMGProcessor::binarize(const vector<uint8_t>& intensity, int threshold) {
    vector<uint8_t> binary(intensity.size());
    
    for (size_t i = 0; i < intensity.size(); i++) {
        binary[i] = (intensity[i] >= threshold) ? 1 : 0;
    }
    
    return binary;
}

// Операция эрозии (однопоточная версия)
vector<uint8_t> IMGProcessor::erode(const vector<uint8_t>& binary, int width, int height) {
    vector<uint8_t> eroded(width * height);
    
    // Структурный элемент 3x3 (крест)
    int se[3][3] = {
        {0, 1, 0},
        {1, 1, 1},
        {0, 1, 0}
    };
    
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            // Применяем эрозию: пиксель остается 1, только если все соседи по маске тоже 1
            bool erode_pixel = true;
            
            for (int ky = -1; ky <= 1 && erode_pixel; ky++) {
                for (int kx = -1; kx <= 1 && erode_pixel; kx++) {
                    if (se[ky + 1][kx + 1] == 1) {
                        int nx = x + kx;
                        int ny = y + ky;
                        
                        // Проверка границ
                        if (nx < 0 || nx >= width || ny < 0 || ny >= height) {
                            erode_pixel = false;
                        } else if (binary[ny * width + nx] == 0) {
                            erode_pixel = false;
                        }
                    }
                }
            }
            
            eroded[y * width + x] = erode_pixel ? 1 : 0;
        }
    }
    
    return eroded;
}

// Преобразование бинарной матрицы в изображение (однопоточная версия)
BMPImage IMGProcessor::binaryToImage(const vector<uint8_t>& binary, int width, int height) {
    BMPImage result;
    result.resizeImg(width, height);
    
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            uint8_t value = binary[y * width + x] * 255;
            result.setPixel(x, y, Pixel(value, value, value));
        }
    }
    
    return result;
}

void IMGProcessor::computeIntensityThread(
    const BMPImage& input,
    vector<uint8_t>& intensity,
    int startRow,
    int endRow
) {
    int width = input.getWidth();
    
    for (int y = startRow; y < endRow; y++) {
        for (int x = 0; x < width; x++) {
            Pixel p = input.getPixel(x, y);
            intensity[y * width + x] = (p.r + p.g + p.b) / 3;
        }
    }
}

// Многопоточная версия вычисления интенсивности
vector<uint8_t> IMGProcessor::computeIntensityParallel(const BMPImage& input, int numThreads) {
    int width = input.getWidth();
    int height = input.getHeight();
    vector<uint8_t> intensity(width * height);
    
    vector<thread> threads;
    int rowsPerThread = height / numThreads;
    
    for (int i = 0; i < numThreads; i++) {
        int startRow = i * rowsPerThread;
        int endRow = (i == numThreads - 1) ? height : (i + 1) * rowsPerThread;
        
        threads.emplace_back(computeIntensityThread, ref(input), ref(intensity), startRow, endRow);
    }
    
    for (auto& thread : threads) {
        thread.join();
    }
    
    return intensity;
}

// Потоковая функция для бинаризации
void IMGProcessor::binarizeThread(
    const vector<uint8_t>& intensity,
    vector<uint8_t>& binary,
    int threshold,
    int startIdx,
    int endIdx
) {
    for (int i = startIdx; i < endIdx; i++) {
        binary[i] = (intensity[i] >= threshold) ? 1 : 0;
    }
}

// Многопоточная версия бинаризации
vector<uint8_t> IMGProcessor::binarizeParallel(const vector<uint8_t>& intensity, int threshold, int numThreads) {
    vector<uint8_t> binary(intensity.size());
    
    vector<thread> threads;
    int pixelsPerThread = intensity.size() / numThreads;
    
    for (int i = 0; i < numThreads; i++) {
        int startIdx = i * pixelsPerThread;
        int endIdx = (i == numThreads - 1) ? intensity.size() : (i + 1) * pixelsPerThread;
        
        threads.emplace_back(binarizeThread, ref(intensity), ref(binary), threshold, startIdx, endIdx);
    }
    
    for (auto& thread : threads) {
        thread.join();
    }
    
    return binary;
}

// Потоковая функция для эрозии
void IMGProcessor::erodeThread(
    const vector<uint8_t>& binary,
    vector<uint8_t>& eroded,
    int width,
    int height,
    int startRow,
    int endRow
) {
    int se[3][3] = {
        {0, 1, 0},
        {1, 1, 1},
        {0, 1, 0}
    };
    
    for (int y = startRow; y < endRow; y++) {
        for (int x = 0; x < width; x++) {
            bool erode_pixel = true;
            
            for (int ky = -1; ky <= 1 && erode_pixel; ky++) {
                for (int kx = -1; kx <= 1 && erode_pixel; kx++) {
                    if (se[ky + 1][kx + 1] == 1) {
                        int nx = x + kx;
                        int ny = y + ky;
                        
                        if (nx < 0 || nx >= width || ny < 0 || ny >= height) {
                            erode_pixel = false;
                        } else if (binary[ny * width + nx] == 0) {
                            erode_pixel = false;
                        }
                    }
                }
            }
            
            eroded[y * width + x] = erode_pixel ? 1 : 0;
        }
    }
}

// Многопоточная версия эрозии
vector<uint8_t> IMGProcessor::erodeParallel(const vector<uint8_t>& binary, int width, int height, int numThreads) {
    vector<uint8_t> eroded(width * height);
    
    vector<thread> threads;
    int rowsPerThread = height / numThreads;
    
    for (int i = 0; i < numThreads; i++) {
        int startRow = i * rowsPerThread;
        int endRow = (i == numThreads - 1) ? height : (i + 1) * rowsPerThread;
        
        threads.emplace_back(erodeThread, ref(binary), ref(eroded), width, height, startRow, endRow);
    }
    
    for (auto& thread : threads) {
        thread.join();
    }
    
    return eroded;
}

// Потоковая функция для преобразования в изображение
void IMGProcessor::binaryToImageThread(
    const vector<uint8_t>& binary,
    BMPImage& output,
    int startRow,
    int endRow
) {
    int width = output.getWidth();
    
    for (int y = startRow; y < endRow; y++) {
        for (int x = 0; x < width; x++) {
            uint8_t value = binary[y * width + x] * 255;
            output.setPixel(x, y, Pixel(value, value, value));
        }
    }
}

// Многопоточная версия преобразования в изображение
BMPImage IMGProcessor::binaryToImageParallel(const vector<uint8_t>& binary, int width, int height, int numThreads) {
    BMPImage result;
    result.resizeImg(width, height);
    
    vector<thread> threads;
    int rowsPerThread = height / numThreads;
    
    for (int i = 0; i < numThreads; i++) {
        int startRow = i * rowsPerThread;
        int endRow = (i == numThreads - 1) ? height : (i + 1) * rowsPerThread;
        
        threads.emplace_back(binaryToImageThread, ref(binary), ref(result), startRow, endRow);
    }
    
    for (auto& thread : threads) {
        thread.join();
    }
    
    return result;
}

// Многопоточная версия полной операции
BMPImage IMGProcessor::binarizeAndErodeParallel(const BMPImage& input, int numThreads, int threshold) {
    //cout << "Вычисление интенсивности (" << numThreads << " потоков)..." << endl;
    vector<uint8_t> intensity = computeIntensityParallel(input, numThreads);
    
    //cout << "Бинаризация (порог = " << threshold << ", " << numThreads << " потоков)..." << endl;
    vector<uint8_t> binary = binarizeParallel(intensity, threshold, numThreads);
    
    //cout << "Применение эрозии (" << numThreads << " потоков)..." << endl;
    vector<uint8_t> eroded = erodeParallel(binary, input.getWidth(), input.getHeight(), numThreads);
    
    //cout << "Преобразование в изображение (" << numThreads << " потоков)..." << endl;
    return binaryToImageParallel(eroded, input.getWidth(), input.getHeight(), numThreads);
}