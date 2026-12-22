COMPILER ?= nvcc
SOURCES := $(wildcard src/*.cu)
HEADERS := $(wildcard src/*.h)
CPPFLAGS := -Isrc
NVCCFLAGS := --std c++17
CXXFLAGS ?= $(shell pkg-config --cflags opencv4)
LDFLAGS ?= $(shell pkg-config --libs opencv4)
LDLIBS := -lnppif -lnppc

.PHONY: all clean build test lint

build: venturi_processor

venturi_processor: $(SOURCES) $(HEADERS)
	$(COMPILER) $(NVCCFLAGS) $(CPPFLAGS) $(CXXFLAGS) $(SOURCES) -o $@ $(LDFLAGS) $(LDLIBS)

clean:
	rm -f venturi_processor

all: build

test:
	python3 -m unittest discover -s tests -v

lint:
	bash -n run.sh
	shellcheck run.sh
	python3 -m compileall -q utils tests
