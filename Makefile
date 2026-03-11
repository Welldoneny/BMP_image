TARGET = ImageProcessing
CC = g++
CFLAGS = -std=c++11 -Wall -Wextra -O2
LDFLAGS = -pthread

PREF_SRC = ./src/
PREF_OBJ = ./obj/
PREF_INC = ./include/

SRC = $(wildcard $(PREF_SRC)*.cpp)
OBJ = $(patsubst $(PREF_SRC)%.cpp, $(PREF_OBJ)%.o, $(SRC))

# Создание директории для объектных файлов
$(shell mkdir -p $(PREF_OBJ))

.PHONY: all clean run

all: $(TARGET)

$(TARGET): $(OBJ)
	@echo "Linking $(TARGET)..."
	$(CC) $(OBJ) -o $(TARGET) $(LDFLAGS)
	@echo "Build complete!"

$(PREF_OBJ)%.o: $(PREF_SRC)%.cpp
	@echo "Compiling $<..."
	$(CC) -c $< -o $@ $(CFLAGS) -I$(PREF_INC)

clean:
	@echo "Cleaning..."
	rm -f $(TARGET) $(PREF_OBJ)*.o
	@echo "Clean complete!"

run: $(TARGET)
	./$(TARGET)

# Показать переменные (для отладки)
debug:
	@echo "SRC: $(SRC)"
	@echo "OBJ: $(OBJ)"
	@echo "TARGET: $(TARGET)"