#ifndef BMP_H
#define BMP_H
#include <iostream>
#include <fstream>
#include <vector>
#include <cstring>
#include <cstdint>
#include <algorithm>
// Структуры для заголовков BMP
using namespace std;

#pragma pack(push, 1)
struct BMPFileHeader
{
    uint16_t fileType{0x4D42}; // "BM"
    uint32_t fileSize{0};
    uint16_t reserved1{0};
    uint16_t reserved2{0};
    uint32_t offsetData{0};
};

struct BMPInfoHeader
{
    uint32_t size{0};
    int32_t width{0};
    int32_t height{0};
    uint16_t planes{1};
    uint16_t bitCount{0};
    uint32_t compression{0};
    uint32_t sizeImage{0};
    int32_t xPixelsPerMeter{0};
    int32_t yPixelsPerMeter{0};
    uint32_t colorsUsed{0};
    uint32_t colorsImportant{0};
};

// Структура для хранения цветного пикселя (BGR формат)
struct Pixel
{
    uint8_t b, g, r;

    Pixel() : b(0), g(0), r(0) {}
    Pixel(uint8_t blue, uint8_t green, uint8_t red) : b(blue), g(green), r(red) {}
};

#pragma pack(pop)
class BMPImage
{
private:
    BMPFileHeader fileHeader;
    BMPInfoHeader infoHeader;
    vector<Pixel> pixels;
    int width;
    int height;

public:
    const vector<Pixel>& getPixels() const { return pixels; }
    vector<Pixel>& getPixels() { return pixels; }
    int rowPadding;
    BMPImage();
    bool save(const string &filename);
    bool load(const string &filename);
    Pixel getPixel(int x, int y) const;
    void setPixel(int x, int y, const Pixel &pixel);
    int getWidth() const;
    int getHeight() const;
    void resizeImg(int newWidth, int newHeight);
};
#endif