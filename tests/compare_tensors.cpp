#include <cmath>
#include <fstream>
#include <iostream>

using namespace std;

int main(int argc, char* argv[]) {
    if (argc != 3) {
        cerr << "Usage: compare_tensors actual.bin expected.bin\n";
        return 1;
    }

    ifstream actual_file(argv[1], ios::binary);
    ifstream expected_file(argv[2], ios::binary);

    if (!actual_file || !expected_file) {
        cerr << "Cannot open " << argv[1] << " or " << argv[2] << '\n';
        return 1;
    }

    long long index = 0;

    while (true) {
        float actual = 0;
        float expected = 0;

        actual_file.read(reinterpret_cast<char*>(&actual), sizeof(actual));
        expected_file.read(reinterpret_cast<char*>(&expected), sizeof(expected));

        if (actual_file.bad() || expected_file.bad()) {
            cerr << "Read failed at element " << index << '\n';
            return 1;
        }

        if (actual_file.eof() && expected_file.eof() &&
            actual_file.gcount() == 0 && expected_file.gcount() == 0) {
            return 0;
        }

        if (!actual_file || !expected_file) {
            cerr << "Tensor length mismatch or incomplete float at element "
                 << index << '\n';
            return 1;
        }

        double difference = abs(static_cast<double>(actual) - expected);
        double tolerance = 1e-5 + 1e-4 * abs(expected);

        if (!isfinite(actual) || !isfinite(expected) || difference > tolerance) {
            cerr << "Element " << index << ": expected " << expected
                 << ", got " << actual << '\n';
            return 1;
        }

        ++index;
    }
}