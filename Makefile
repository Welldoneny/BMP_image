TARGET = ImageProcessing
CC = g++
NVCC = nvcc
CFLAGS = -std=c++11 -Wall -Wextra -O2
LDFLAGS = -pthread

PREF_SRC = ./src/
PREF_OBJ = ./obj/
PREF_INC = ./include/

# Определяем цели ДО их использования
TARGET_CL = intensity_cl
TARGET_CUDA = cuda_app

# Явно указываем файлы для каждой версии
# Обычная версия - все кроме OpenCL и CUDA
MAIN_FILES = $(PREF_SRC)main.cpp \
             $(PREF_SRC)bmp.cpp \
             $(PREF_SRC)IMG_processor.cpp

# OpenCL версия
CL_FILES = $(PREF_SRC)main_opencl.cpp \
           $(PREF_SRC)bmp.cpp \
           $(PREF_SRC)IMG_processor.cpp \
           $(PREF_SRC)IMGProcessorOpenCL.cpp

# CUDA версия
CUDA_FILES = $(PREF_SRC)main_CUDA.cpp \
             $(PREF_SRC)bmp.cpp \
             $(PREF_SRC)IMG_processor.cpp \
             $(PREF_SRC)IMGProcessorCUDA.cu

# Объектные файлы
MAIN_OBJ = $(patsubst $(PREF_SRC)%.cpp, $(PREF_OBJ)main_%.o, $(MAIN_FILES))
CL_OBJ = $(patsubst $(PREF_SRC)%.cpp, $(PREF_OBJ)cl_%.o, $(filter %.cpp, $(CL_FILES)))
CUDA_CPP_OBJ = $(patsubst $(PREF_SRC)%.cpp, $(PREF_OBJ)cuda_%.o, $(filter %.cpp, $(CUDA_FILES)))
CUDA_CU_OBJ = $(patsubst $(PREF_SRC)%.cu, $(PREF_OBJ)cuda_%.o, $(filter %.cu, $(CUDA_FILES)))

# Параметры для разных версий
CFLAGS_CL = $(CFLAGS) -I/usr/include/CL
LDFLAGS_CL = $(LDFLAGS) -lOpenCL
PARAM = -I.
LIB = -lstdc++
O2 = -O2

# Создание директории для объектных файлов
$(shell mkdir -p $(PREF_OBJ))

.PHONY: all clean run main cl cuda debug

all: main cl cuda

main: $(TARGET)

cl: $(TARGET_CL)

cuda: $(TARGET_CUDA)

# Обычная версия
$(TARGET): $(MAIN_OBJ)
	@echo "Linking $(TARGET)..."
	$(CC) $^ -o $(TARGET) $(LDFLAGS)
	@echo "Build complete!"

# OpenCL версия
$(TARGET_CL): $(CL_OBJ)
	@echo "Linking OpenCL application $(TARGET_CL)..."
	$(CC) $^ -o $(TARGET_CL) $(LDFLAGS_CL)
	@echo "OpenCL build complete!"

# CUDA версия
$(TARGET_CUDA): $(CUDA_CPP_OBJ) $(CUDA_CU_OBJ)
	@echo "Linking CUDA application $(TARGET_CUDA)..."
	$(NVCC) $^ -o $(TARGET_CUDA) $(PARAM) $(LIB) $(O2)
	@echo "CUDA build complete!"

# Правила компиляции
$(PREF_OBJ)main_%.o: $(PREF_SRC)%.cpp
	@echo "Compiling $< for main version..."
	$(CC) -c $< -o $@ $(CFLAGS) -I$(PREF_INC)

$(PREF_OBJ)cl_%.o: $(PREF_SRC)%.cpp
	@echo "Compiling $< for OpenCL version..."
	$(CC) -c $< -o $@ $(CFLAGS_CL) -I$(PREF_INC)

$(PREF_OBJ)cuda_%.o: $(PREF_SRC)%.cpp
	@echo "Compiling $< for CUDA version..."
	$(CC) -c $< -o $@ $(CFLAGS) -I$(PREF_INC)

$(PREF_OBJ)cuda_%.o: $(PREF_SRC)%.cu
	@echo "Compiling CUDA file $<..."
	$(NVCC) -c $< -o $@ $(PARAM) $(O2)

clean:
	@echo "Cleaning..."
	rm -f $(TARGET) $(TARGET_CL) $(TARGET_CUDA) $(PREF_OBJ)*.o
	@echo "Clean complete!"

run: $(TARGET)
	./$(TARGET)

# Показать переменные (для отладки)
debug:
	@echo "MAIN_FILES: $(MAIN_FILES)"
	@echo "MAIN_OBJ: $(MAIN_OBJ)"
	@echo "CL_FILES: $(CL_FILES)"
	@echo "CL_OBJ: $(CL_OBJ)"
	@echo "TARGET_CL: $(TARGET_CL)"
	@echo "CUDA_FILES: $(CUDA_FILES)"
	@echo "CUDA_CPP_OBJ: $(CUDA_CPP_OBJ)"
	@echo "CUDA_CU_OBJ: $(CUDA_CU_OBJ)"
	@echo "TARGET_CUDA: $(TARGET_CUDA)"