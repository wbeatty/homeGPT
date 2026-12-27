CXX = c++
CXXFLAGS = -std=c++20 -Wall -Wextra -g -O2

BREW_PREFIX = $(shell brew --prefix)
INCLUDES = -I$(BREW_PREFIX)/include

SRCS = main.cpp loader.cpp model.cpp threads.cpp
OBJS = $(SRCS:.cpp=.o)
HEADERS = loader.hpp model.hpp threads.hpp

PROMPT ?= The capital of France is
LABEL ?= unlabeled
N ?= 20
THREADS ?=

main: $(OBJS)
	$(CXX) $(CXXFLAGS) $(OBJS) -o main

%.o: %.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) $(INCLUDES) -c $< -o $@

run: main
	.venv/bin/python run.py -n $(N) -l "$(LABEL)" $(if $(THREADS),-t $(THREADS)) "$(PROMPT)"

# the fixed workload that plot_timings.py compares: 5 prompt + 100 new tokens
bench: main
	.venv/bin/python run.py -n 100 -l "$(LABEL)" $(if $(THREADS),-t $(THREADS)) "The capital of France is"

# charts of time per token for each label (needs a python3 with matplotlib)
plot:
	python3 plot_timings.py

# histogram of each stage's time, for the newest label or LABEL=name
plot-stages:
	python3 plot_stages.py $(if $(filter-out unlabeled,$(LABEL)),"$(LABEL)")

# compare every layer with the NumPy version (needs a python3 with numpy)
dump_layers: dump_layers.o loader.o model.o threads.o
	$(CXX) $(CXXFLAGS) $^ -o $@

test: dump_layers
	python3 test_layers.py

clean:
	rm -f main dump_layers dump_layers.o $(OBJS)

.PHONY: run bench plot plot-stages test clean
