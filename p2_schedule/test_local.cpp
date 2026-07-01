#include <iostream>
#include <fstream>
#include <string>

int main(int argc, char* argv[]) {
    std::cout << "Local test harness for Problem 2" << std::endl;
    if (argc > 1) {
        std::cout << "Input file: " << argv[1] << std::endl;
    }
    return 0;
}
