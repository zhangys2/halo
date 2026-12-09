CXX ?= g++
ifndef QUANTLIB_ROOT
$(error Set QUANTLIB_ROOT to a built QuantLib checkout)
endif
BUILD_DIR ?= $(abspath ../../build)
QUANTLIB_LIB := $(QUANTLIB_ROOT)/build/linux-gcc-release/ql/libQuantLib.so.1.45.0
TARGET := $(BUILD_DIR)/quantlib_task_b

.PHONY: all clean

all: $(TARGET)

$(TARGET): quantlib_task_b.cpp
	mkdir -p $(BUILD_DIR)
	$(CXX) -O2 -std=c++17 -I$(QUANTLIB_ROOT) $< $(QUANTLIB_LIB) \
		-Wl,-rpath,$(QUANTLIB_ROOT)/build/linux-gcc-release/ql -o $@

clean:
	rm -f $(TARGET)
