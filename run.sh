#!/bin/bash
set -e

# data paths in the program are relative to the project root
cd "$(dirname "$0")"

echo "#################"
echo "    COMPILING    "
echo "#################"

# -DNDEBUG disables development asserts
g++ -Wall -std=c++17 -O3 -march=native -DNDEBUG src/main.cpp -o network


echo "#################"
echo "     RUNNING     "
echo "#################"

./network --train-predictions --test-predictions
