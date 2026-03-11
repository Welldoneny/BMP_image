#include "bmp.h"

BMPImage::BMPImage() : width(0), height(0), rowPadding(0) {}

bool BMPImage::load(const string &filename)
{
    ifstream file(filename.c_str(), ios::binary);

    if (!file.is_open())
    {
        cerr << "Ошибка: не удалось открыть файл " << filename << endl;
        cerr << "Проверьте:" << endl;
        cerr << "1. Существует ли файл" << endl;
        cerr << "2. Правильно ли указан путь" << endl;
        cerr << "3. Есть ли права на чтение файла" << endl;
        return false;
    }

    // Чтение заголовков
    file.read(reinterpret_cast<char *>(&fileHeader), sizeof(fileHeader));

    if (!file.good())
    {
        cerr << "Ошибка: не удалось прочитать заголовок файла" << endl;
        file.close();
        return false;
    }

    file.read(reinterpret_cast<char *>(&infoHeader), sizeof(infoHeader));

    if (!file.good())
    {
        cerr << "Ошибка: не удалось прочитать информационный заголовок" << endl;
        file.close();
        return false;
    }

    // Проверка формата
    if (fileHeader.fileType != 0x4D42)
    {
        cerr << "Ошибка: файл не является BMP (сигнатура: 0x"
             << hex << fileHeader.fileType << ")" << endl;
        file.close();
        return false;
    }

    //cout << "Глубина цвета: " << infoHeader.bitCount << " бит" << endl;

    if (infoHeader.bitCount != 24 && infoHeader.bitCount != 32)
    {
        cerr << "Ошибка: поддерживаются только 24-битные и 32-битные BMP" << endl;
        cerr << "Текущая глубина: " << infoHeader.bitCount << " бит" << endl;
        file.close();
        return false;
    }

    width = infoHeader.width;
    height = abs(infoHeader.height);

    int bytesPerPixel = infoHeader.bitCount / 8;

    // Вычисление выравнивания строк (padding)
    rowPadding = (4 - (width * bytesPerPixel) % 4) % 4;

    // cout << "Размер изображения: " << width << "x" << height << endl;
    // cout << "Байт на пиксель: " << bytesPerPixel << endl;
    // cout << "Padding: " << rowPadding << " байт" << endl;

    // Переход к данным пикселей
    file.seekg(fileHeader.offsetData, ios::beg);

    // Чтение пикселей
    pixels.resize(width * height);

    bool topDown = infoHeader.height < 0;

    for (int y = 0; y < height; y++)
    {
        int row = topDown ? y : (height - 1 - y);

        for (int x = 0; x < width; x++)
        {
            Pixel &pixel = pixels[row * width + x];
            file.read(reinterpret_cast<char *>(&pixel.b), 1);
            file.read(reinterpret_cast<char *>(&pixel.g), 1);
            file.read(reinterpret_cast<char *>(&pixel.r), 1);
            // Если 32-битный BMP, пропускаем альфа-канал
            if (bytesPerPixel == 4)
            {
                uint8_t alpha;
                file.read(reinterpret_cast<char *>(&alpha), 1);
            }
        }

        // Пропуск padding байтов
        file.seekg(rowPadding, ios::cur);
    }

    file.close();

    //cout << "Изображение успешно загружено!" << endl;
    return true;
}

bool BMPImage::save(const string &filename)
{
    ofstream file(filename.c_str(), ios::binary);

    if (!file.is_open())
    {
        cerr << "Ошибка: не удалось создать файл " << filename << endl;
        return false;
    }

    // Обновление заголовков
    rowPadding = (4 - (width * 3) % 4) % 4;

    infoHeader.width = width;
    infoHeader.height = height;
    infoHeader.size = sizeof(BMPInfoHeader);
    infoHeader.bitCount = 24;
    infoHeader.compression = 0;
    infoHeader.sizeImage = (width * 3 + rowPadding) * height;
    infoHeader.planes = 1;

    fileHeader.offsetData = sizeof(BMPFileHeader) + sizeof(BMPInfoHeader);
    fileHeader.fileSize = fileHeader.offsetData + infoHeader.sizeImage;
    fileHeader.fileType = 0x4D42;

    // Запись заголовков
    file.write(reinterpret_cast<const char *>(&fileHeader), sizeof(fileHeader));
    file.write(reinterpret_cast<const char *>(&infoHeader), sizeof(infoHeader));

    // Запись пикселей (снизу вверх)
    uint8_t paddingBytes[3] = {0, 0, 0};

    for (int y = height - 1; y >= 0; y--)
    {
        for (int x = 0; x < width; x++)
        {
            const Pixel &pixel = pixels[y * width + x];
            file.write(reinterpret_cast<const char *>(&pixel.b), 1);
            file.write(reinterpret_cast<const char *>(&pixel.g), 1);
            file.write(reinterpret_cast<const char *>(&pixel.r), 1);
        }

        // Запись padding
        if (rowPadding > 0)
        {
            file.write(reinterpret_cast<const char *>(paddingBytes), rowPadding);
        }
    }

    file.close();

    //cout << "Изображение успешно сохранено: " << filename << endl;
    return true;
}

Pixel BMPImage::getPixel(int x, int y) const
{
    if (x < 0 || x >= width || y < 0 || y >= height)
    {
        return Pixel(0, 0, 0);
    }
    return pixels[y * width + x];
}

void BMPImage::setPixel(int x, int y, const Pixel &pixel)
{
    if (x >= 0 && x < width && y >= 0 && y < height)
    {
        pixels[y * width + x] = pixel;
    }
}

int BMPImage::getWidth() const { return width; }
int BMPImage::getHeight() const { return height; }

void BMPImage::resizeImg(int newWidth, int newHeight)
{
    width = newWidth;
    height = newHeight;
    pixels.resize(width * height);
}
