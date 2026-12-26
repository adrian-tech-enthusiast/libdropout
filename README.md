# libdropout

| **Language** | **Coverage** |
|---|---|
| ![C11](.github/language.svg) | [![coverage](.github/coverage.svg)](https://github.com/adrian-tech-enthusiast/libdropout/actions/workflows/unit-tests.yml) |

A C library with the dropout layer of neural networks, as in
[Srivastava et al. (2014)](https://jmlr.org/papers/v15/srivastava14a.html): each training step drops
a random part of the values and scales up the rest, so the network relies on no single value.

## Features

- **Inverted dropout:** in training, each value is kept with probability 1 - rate and scaled by 1 /
  (1 - rate), so its expected value stays the same.
- **Your own random numbers:** the mask is drawn from a function you pass, one draw for each value.
  The same seed gives the same output, and the library holds no global state.
- **Forward and backward:** `dropout_backward()` applies the mask of the last forward pass to the
  gradient. Outside training, or at rate 0, both copy their input and draw nothing.
- **No allocation in a step:** the mask is allocated once, with the layer.

## Standards and papers

| Source | What the library takes from it | Where |
|---|---|---|
| Nitish Srivastava, Geoffrey Hinton, Alex Krizhevsky, Ilya Sutskever and Ruslan Salakhutdinov, [Dropout: A Simple Way to Prevent Neural Networks from Overfitting](https://jmlr.org/papers/v15/srivastava14a.html) (Journal of Machine Learning Research, 2014), section 4 | each value is kept or dropped by its own draw, and the gradient goes through the kept ones | `dropout_forward()`, `dropout_backward()` |
| the same paper, section 10 | the kept values are scaled up during the training, so nothing has to change after it | `dropout_forward()`, `dropout_backward()` |

What is different:

- **The rate:** the paper's `p` is the probability to keep a value. Here `rate` is the probability to
  drop it, so `p` is `1 - rate`.
- **The scaling:** section 4 of the paper multiplies the weights by `p` after the training. Section 10
  names the way of this library, 1 / `p` during the training, and calls the two equivalent when the
  learning rate and the first weights are scaled to match. Its usual name, inverted dropout, isn't in
  the paper.

A transformer applies dropout to the output of each of its sub-layers:
[Attention Is All You Need](https://arxiv.org/abs/1706.03762) (Vaswani et al., 2017), section 5.4.

## Requirements

You need a C compiler, such as `gcc` or `clang`. This library comes first:

| Library | Version | What it does here |
|---|---|---|
| [liballocator](https://github.com/adrian-tech-enthusiast/liballocator#installation) | [1.0.0](https://github.com/adrian-tech-enthusiast/liballocator/releases/tag/v1.0.0) or later | gives the memory, and lets your program replace where it comes from |

## Installation

The newest version is on the
[releases page](https://github.com/adrian-tech-enthusiast/libdropout/releases). These commands
install version 2.0.1:

1. Download the library and its header:

   ```bash
   VERSION=v2.0.1
   sudo curl -fL https://github.com/adrian-tech-enthusiast/libdropout/releases/download/$VERSION/libdropout.so -o /usr/local/lib/libdropout.so
   sudo curl -fL https://raw.githubusercontent.com/adrian-tech-enthusiast/libdropout/$VERSION/include/dropout.h -o /usr/local/include/dropout.h
   ```

2. Tell the system where it is. The second command prints the path when it is found:

   ```bash
   sudo ldconfig
   ldconfig -p | grep libdropout.so
   ```

To put the library into your program instead, link `libdropout.a` from the same release, and
`liballocator.a` after it. To build both yourself, clone the repository and run
`.github/build.sh install`, which writes to `/usr/local`, or to the folder in `PREFIX`.

## Usage

### Example

It runs a training step, its backward pass, and a pass outside training:

```c
#include <dropout.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

// The constants of the example's uniform source: Knuth's 64-bit linear
// congruential generator (the ones MMIX uses), and the shift that takes the
// state's top 53 bits, the standard conversion to a double in [0, 1).
#define EXAMPLE_MULTIPLIER 6364136223846793005ULL
#define EXAMPLE_INCREMENT 1442695040888963407ULL
#define EXAMPLE_SHIFT 11

// The state of the example's uniform source: the generator's current value.
struct example_state {
  uint64_t state;
};

/** Give the next number in [0, 1); the same seed gives the same numbers. */
static double example_uniform(void *state) {
  struct example_state *example = state;
  example->state = example->state * EXAMPLE_MULTIPLIER + EXAMPLE_INCREMENT;
  uint64_t top_bits = example->state >> EXAMPLE_SHIFT;
  double uniform = (double)top_bits * 0x1.0p-53;
  return uniform;
}

int main(void) {
  // A dropout over 4 features at rate 0.5: each training step drops about
  // half of the values.
  struct dropout *dropper = dropout_create(4, 0.5);
  if (dropper == NULL) {
    fprintf(stderr, "Failed to create the dropout.\n");
    return EXIT_FAILURE;
  }

  // The seeded generator: the same seed gives the same draws, so the run
  // repeats.
  struct example_state lcg;
  lcg.state = 42;

  // The training forward: the dropped values become 0, and the kept ones
  // carry 1 / (1 - 0.5) = 2.
  const double input[] = {1.0, 2.0, 3.0, 4.0};
  double output[4];
  if (dropout_forward(dropper, input, output, 1, example_uniform, &lcg) != 0) {
    fprintf(stderr, "Failed to run the training forward.\n");
    dropout_destroy(dropper);
    return EXIT_FAILURE;
  }
  printf("training output: %.1f %.1f %.1f %.1f\n", output[0], output[1], output[2], output[3]);

  // The backward applies the same mask to the gradient.
  const double d_output[] = {1.0, 1.0, 1.0, 1.0};
  double d_input[4];
  if (dropout_backward(dropper, d_output, d_input, 1) != 0) {
    fprintf(stderr, "Failed to run the training backward.\n");
    dropout_destroy(dropper);
    return EXIT_FAILURE;
  }
  printf("training backward: %.1f %.1f %.1f %.1f\n", d_input[0], d_input[1], d_input[2], d_input[3]);

  // At eval nothing is dropped, the forward is the identity, and no draw is
  // made, so the generator may be NULL.
  if (dropout_forward(dropper, input, output, 0, NULL, NULL) != 0) {
    fprintf(stderr, "Failed to run the eval forward.\n");
    dropout_destroy(dropper);
    return EXIT_FAILURE;
  }
  printf("eval output: %.1f %.1f %.1f %.1f\n", output[0], output[1], output[2], output[3]);

  dropout_destroy(dropper);
  return EXIT_SUCCESS;
}
```

It prints:

```text
training output: 2.0 0.0 0.0 8.0
training backward: 2.0 0.0 0.0 2.0
eval output: 1.0 2.0 3.0 4.0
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
| `struct dropout *dropout_create(int features, double rate)` | Creates a dropout over `features` features at the drop probability `rate`, in [0, 1); NULL for fewer than one feature, for a rate outside [0, 1), or when the memory is missing. |
| `void dropout_destroy(struct dropout *dropout)` | Frees a dropout; NULL does nothing. |
| `int dropout_forward(struct dropout *dropout, const double *input, double *output, int is_training, double (*uniform)(void *state), void *state)` | The forward pass: during training, at a nonzero rate, it draws one value per feature from the caller's generator, keeps each element whose draw is at or above the rate, rescales the kept elements by 1 / (1 - rate), and caches the mask; at eval, or at rate 0, it copies the input and draws nothing, so the generator may be NULL then. Returns 0 on success, 1 on a NULL dropout, input or output, or on a NULL generator when it has to draw. |
| `int dropout_backward(const struct dropout *dropout, const double *d_output, double *d_input, int is_training)` | The backward pass: applies the mask the latest forward cached, with the same scaling, to the gradient; at eval, or at rate 0, it copies `d_output`. It must follow the forward with the same `is_training`. Returns 0 on success, 1 on a NULL argument. |

The dropout's state is public: `struct dropout` holds `int features`, `double rate` and
`double *mask`, the kept-or-dropped mask of the latest forward, one value per feature. The mask is
allocated at create time and overwritten by each training forward, so a training step allocates
nothing.

## License

All rights are reserved: nobody may use, copy, change, merge, publish or distribute this library, or
a part of it, without a separate written agreement with the copyright holder. See
[LICENSE](LICENSE).

## Contact

Mr. Adrián Morelos, <adrian.tech.enthusiast@gmail.com>
