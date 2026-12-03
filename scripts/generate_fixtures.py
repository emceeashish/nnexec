import struct
from pathlib import Path

tests = Path(__file__).resolve().parents[1] / "tests"


def write_floats(model, filename, values):
    path = tests / model / filename
    with path.open("wb") as file:
        for value in values:
            file.write(struct.pack("<f", value))


write_floats("matmul_small", "x.bin", [2, 3])
write_floats("matmul_small", "W.bin", [4, 5])
write_floats("matmul_small", "expected_y.bin", [23])

write_floats("branch_broadcast", "x.bin", [1, 2, 3, 4, 5, 6])
write_floats("branch_broadcast", "bias.bin", [10, 20, 30])
write_floats("branch_broadcast", "factor.bin", [2])
write_floats("branch_broadcast", "expected_shifted.bin", [11, 22, 33, 14, 25, 36])
write_floats("branch_broadcast", "expected_y.bin", [9, 18, 27, 6, 15, 24])

write_floats("softmax_axis0", "x.bin", [10000, -10000, 10001, -10000])
write_floats("softmax_axis0", "expected_y.bin", [0.26894142, 0.5, 0.73105858, 0.5])

write_floats("conv_padded", "x.bin", [1, 2, 3, 4])
write_floats("conv_padded", "W.bin", [1, 10])
write_floats("conv_padded", "expected_y.bin", [20, 42, 4])

write_floats("invalid_cycle", "x.bin", [1])

write_floats("invalid_shape", "x.bin", [2, 3])
write_floats("invalid_shape", "W.bin", [4, 5, 6])