"""Fixed evaluation shapes. Lengths include the newest token."""


def shapes():
    for batch in (1, 2, 4, 8):
        for length in (256, 1024, 2048):
            yield f"B{batch}-T{length}", [length] * batch
    yield "lab-mix", [1712, 226, 225, 257]
    yield "short-mix", [226, 225, 257, 225]
    yield "two-mix", [2047, 97]
    yield "eight-mix", [64, 65, 129, 257, 387, 731, 1568, 2031]
