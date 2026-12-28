# libdropout

| **Language** | **Coverage** |
|---|---|
| ![C11](.github/language.svg) | [![coverage](.github/coverage.svg)](https://github.com/adrian-tech-enthusiast/libdropout/actions/workflows/unit-tests.yml) |

A C library with the dropout layer of neural networks, as in
[Srivastava et al. (2014)](https://jmlr.org/papers/v15/srivastava14a.html): each training step drops
a random part of the values and scales up the rest, so the network relies on no single value.

## Features

- **Inverted dropout:** in the training, each value is kept with a probability of 1 - rate and
  multiplied by 1 / (1 - rate), so its expected value stays the same. The evaluation changes
  nothing.
- **Rows too:** each value is dropped or kept for itself. So for a block of rows, make a dropout
  with `rows * features` values.
- **A dropped value is 0.0,** also when it was NaN or infinite, and so is its gradient.
- **Your own random numbers:** they come from a function that you pass, one for each value. The same
  numbers give the same output, and the library holds no global state.
- **A backward pass that can't be mixed up:** the dropout remembers its latest forward pass, and
  `dropout_backward()` follows it.
- **Wrong calls are refused:** arrays that share memory by accident, a random number outside of
  `[0, 1)`, or a backward pass without a forward pass. The call returns 1 and writes nothing.
- **No allocation in a step:** `dropout_create()` asks for all memory.

## Standards and papers

| Source | What the library takes from it | Where |
|---|---|---|
| Nitish Srivastava, Geoffrey Hinton, Alex Krizhevsky, Ilya Sutskever and Ruslan Salakhutdinov, [Dropout: A Simple Way to Prevent Neural Networks from Overfitting](https://jmlr.org/papers/v15/srivastava14a.html) (Journal of Machine Learning Research, 2014), section 4 | each value is kept or dropped by its own draw, and the gradient goes through the kept ones | `dropout_forward_training()`, `dropout_backward()` |
| the same paper, section 10 | the kept values are scaled up during the training, so nothing has to change after it | `dropout_forward_training()`, `dropout_backward()` |

What is different:

- **The rate:** the paper's `p` is the probability to keep a value. Here `rate` is the probability
  to drop it, so `p` is `1 - rate`.
- **The scaling:** section 4 of the paper multiplies the weights by `p` after the training. Section
  10 names the way of this library, 1 / `p` during the training, and calls the two equivalent when
  the learning rate and the first weights are scaled to match. Its usual name, inverted dropout,
  isn't in the paper.

A transformer applies dropout to the output of each of its sub-layers:
[Attention Is All You Need](https://arxiv.org/abs/1706.03762) (Vaswani et al., 2017), section 5.4.

## Requirements

You need a C compiler, such as `gcc` or `clang`. This library comes first:

| Library | Version | What it does here |
|---|---|---|
| [liballocator](https://github.com/adrian-tech-enthusiast/liballocator#installation) | [3.2.0](https://github.com/adrian-tech-enthusiast/liballocator/releases/tag/v3.2.0) or later | gives the memory, lets your program replace where it comes from, and tells whether two arrays share memory |

The build also needs this one, which is only a header. `.github/build.sh` fetches it. A program that
uses libdropout doesn't need it:

| Library | Version | What it does here |
|---|---|---|
| [libnum](https://github.com/adrian-tech-enthusiast/libnum#installation) | [1.0.0](https://github.com/adrian-tech-enthusiast/libnum/releases/tag/v1.0.0) or later | copies the values, and answers small questions about numbers |

## Installation

The newest version is on the
[releases page](https://github.com/adrian-tech-enthusiast/libdropout/releases). These commands
install version 3.1.1:

1. Download the library and its header:

   ```bash
   VERSION=v3.1.1
   sudo curl -fL https://github.com/adrian-tech-enthusiast/libdropout/releases/download/$VERSION/libdropout.so -o /usr/local/lib/libdropout.so
   sudo curl -fL https://raw.githubusercontent.com/adrian-tech-enthusiast/libdropout/$VERSION/include/dropout.h -o /usr/local/include/dropout.h
   ```

2. Tell the system where it is. The second command prints the path when it is found:

   ```bash
   sudo ldconfig
   ldconfig -p | grep libdropout.so
   ```

To put the library into your program instead, link `libdropout.a` from the same release, and
`liballocator.a` after it:

```bash
gcc -o my_program my_program.c libdropout.a liballocator.a
```

To build the library yourself, clone the repository, run `.github/build.sh`, and then
`sudo .github/build.sh install`, which writes to `/usr/local`, or to the folder in `PREFIX`. It
compiles with `-ffp-contract=off`, as the other libraries of this family. This one gives the same
bits without the option, because it adds no product to another number.

## Usage

### Example

It runs a training step with its backward pass, and then an evaluation:

```c
#include <dropout.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

/**
 * Give the next number in [0, 1). The same start gives the same numbers on every machine.
 */
static double draw_uniform(void *state) {
  uint64_t *place = state;
  *place = (*place * 6364136223846793005U) + 1442695040888963407U;
  uint64_t high_bits = *place >> 11;
  return (double)high_bits / 9007199254740992.0;
}

/**
 * Print four numbers behind a title.
 */
static void print_values(const char *title, const double *values) {
  printf("%s: %.1f %.1f %.1f %.1f\n", title, values[0], values[1], values[2], values[3]);
}

int main(void) {
  const double input[] = {1.0, 2.0, 3.0, 4.0};
  const double d_output[] = {1.0, 1.0, 1.0, 1.0};
  double output[4];
  double d_input[4];
  double evaluation[4];
  uint64_t place = 42;

  // Four values, and each one is dropped with a probability of 0.5.
  struct dropout *dropout = dropout_create(4, 0.5);
  int status = dropout_forward_training(dropout, input, output, draw_uniform, &place);
  status += dropout_backward(dropout, d_output, d_input);
  status += dropout_forward_evaluation(dropout, input, evaluation);
  dropout_destroy(dropout);
  if (status != 0) {
    fprintf(stderr, "Error: there is no memory, or a pass was refused.\n");
    return EXIT_FAILURE;
  }
  print_values("the output of the training", output);
  print_values("the gradient of the input", d_input);
  print_values("the output of the evaluation", evaluation);
  return EXIT_SUCCESS;
}
```

It prints:

```text
the output of the training: 2.0 0.0 0.0 8.0
the gradient of the input: 2.0 0.0 0.0 2.0
the output of the evaluation: 1.0 2.0 3.0 4.0
```

### Compiling

Save an example as `my_program.c`, and link it with both libraries:

```bash
gcc -o my_program my_program.c -ldropout -lallocator
```

## API

Each function is described in [`include/dropout.h`](include/dropout.h).

| Function | What it does |
|---|---|
| `struct dropout* dropout_create(int features, double rate)` | Creates a dropout for `features` values, each of which is dropped with the probability `rate`, in `[0, 1)`. NULL for fewer than one feature, for another rate, or when the memory is missing. |
| `void dropout_destroy(struct dropout *dropout)` | Frees a dropout; NULL does nothing. |
| `int dropout_forward_training(struct dropout *dropout, const double *input, double *output, dropout_uniform_function uniform, void *state)` | The forward pass of the training. It draws one number per value, in their order, and keeps a value whose number isn't below the rate. With a rate of 0 it draws nothing, and the generator can be NULL. |
| `int dropout_forward_evaluation(struct dropout *dropout, const double *input, double *output)` | The forward pass of the evaluation: the output is the input. |
| `int dropout_backward(const struct dropout *dropout, const double *d_output, double *d_input)` | The gradient of the input. It belongs to the latest forward pass, whichever that was. |
| `int dropout_features(const struct dropout *dropout)` | The number of values of a pass; 0 for a NULL dropout. |
| `double dropout_rate(const struct dropout *dropout)` | The probability to drop a value; NaN for a NULL dropout, because 0 is a rate. |

A function that returns an `int` status gives 0 when it did its work. It gives 1 and writes nothing
into an array when:

- a pointer is NULL where one is needed,
- the two arrays of a pass share memory; the result can be the array of the values itself,
- the generator gives a number outside of `[0, 1)`, or NaN; it isn't asked again then,
- there was no forward pass before `dropout_backward()`, or the latest one was refused.

A training that is refused for a missing pointer or for its arrays draws no number, so it can be
repeated with the same ones.

Each thread needs a dropout of its own, because every forward pass writes into it what it did.

## How it is built

The library has two parts, one file each in `src/`:

| File | Its part |
|---|---|
| `layer.c` | what a dropout holds: its size, its rate, the mask of its latest training pass, and a mark that says what the latest forward pass did |
| `passes.c` | the forward pass, in the training and in the evaluation, and the backward pass |

This is the way of `dropout_forward_training()`:

1. It takes the mark of the pass before away, so that no backward pass can follow a pass that is
   refused.
2. It asks whether the arrays may be used, and draws the mask: one number of your generator for each
   value.
3. It writes 0 for each value that the mask doesn't keep, scales the others up, and marks the pass.

`dropout_backward()` reads the mark, and does the same to the gradient: step 3 again after a
training, and a copy after an evaluation.

## From version 2 to version 3

The compiler reports each use of a field that is gone, and each call of a function that has another
name or other arguments.

| Version 2 | Version 3 |
|---|---|
| `dropout_forward(dropout, input, output, 1, uniform, state)` | `dropout_forward_training(dropout, input, output, uniform, state)` |
| `dropout_forward(dropout, input, output, 0, uniform, state)` | `dropout_forward_evaluation(dropout, input, output)` |
| `dropout_backward(dropout, d_output, d_input, is_training)` | `dropout_backward(dropout, d_output, d_input)`: the dropout knows its latest forward pass |
| `dropout->features`, `dropout->rate` | `dropout_features(dropout)`, `dropout_rate(dropout)` |
| `dropout->mask` | gone: a gradient of ones gives the scaled mask, as in the example |

These calls answer otherwise:

| Call | Version 2 | Version 3 |
|---|---|---|
| a training that drops a negative value | gave `-0.0` | gives `0.0`, also for its gradient |
| a training that drops a value which is NaN or infinite | gave NaN | gives `0.0`, also for its gradient |
| a training whose generator gives a number outside of `[0, 1)`, or NaN | took it as a draw | returns 1, and writes nothing |
| a backward pass before the first forward pass, or after a refused one | gave zeros, or used an older mask | returns 1, and writes nothing |
| a backward pass of the training after an evaluation | used the mask of the training before | gives the gradient of the evaluation, which is its latest forward pass |
| a pass whose two arrays share a part of their memory | returned 0, mostly with wrong numbers | returns 1, and writes nothing. One array for both is allowed |

For the same numbers of the generator, all other results have the same bits as in version 2.

**Look at your generator:** the usual line `(double)rand() / RAND_MAX` gives 1.0 now and then, about
once in two thousand million numbers. Version 2 took it, and now that training returns 1. Divide by
`RAND_MAX + 1.0` instead.

**The training takes about a third longer,** because each call looks at its arrays, and at each
random number. The forward pass takes 46 ns in place of 33 for 16 values, and 1.28 µs in place of
1.02 for 512 values. The backward pass takes 9 ns in place of 6 for 16 values, and the same time for
512.

Version 3 needs liballocator 3.1.0 or later.

## Contributing

Bug reports and pull requests are welcome.

1. Fork the repository, and create a branch for your change.
2. Make the change with a test for it, and run `.github/build.sh`, which builds the library and runs
   the tests.
3. Open a pull request that says what you changed and why.

## License

This library is licensed under the GNU General Public License v3.0. See [LICENSE](LICENSE).

## Contact

Mr. Adrián Morelos, <adrian.tech.enthusiast@gmail.com>
