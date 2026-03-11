#ifndef IMGPROCESSORCUDA_CUH
#define IMGPROCESSORCUDA_CUH

#include "bmp.h"

class IMGProcessorCUDA {
public:
    // CUDA версии функций
    static BMPImage applyEmbossFilterCUDA(const BMPImage& input);
    static BMPImage downsampleCUDA(const BMPImage& input);
    static BMPImage binarizeAndErodeCUDA(const BMPImage& input, int threshold = 128);
};

#endif