CXX ?= g++
CXXFLAGS ?= -O3 -DNDEBUG -std=c++20 -Wall -Wextra -Werror

.PHONY: all test clean

all: remat_zero

remat_zero: remat_zero.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

test: remat_zero
	python3 tests/test_smoke.py

clean:
	rm -f remat_zero
