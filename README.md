# libdropout

| **Language** | **Coverage** |
|---|---|
| ![C11](.github/language.svg) | [![coverage](.github/coverage.svg)](https://github.com/adrian-tech-enthusiast/libdropout/actions/workflows/unit-tests.yml) |

A C library with the dropout layer of neural networks, as in
[Srivastava et al. (2014)](https://jmlr.org/papers/v15/srivastava14a.html): each training step drops
a random part of the values and scales up the rest, so the network relies on no single value.

## Features

- **Inverted dropout:** in the training, each value is kept with a probability of 1 - rate and
  multiplied by 1 / (1 - rate), so its expected value stays the same, up to rounding. An evaluation
  drops nothing, so it calls nothing.
- **Many rows at once:** each pass takes a block of rows, and a single one is a block of 1. Each
  value is dropped or kept for itself.
- **A dropped value is 0.0,** also when it was NaN or infinite, and so is its gradient.
- **Your own random numbers:** they come from a function that you pass, one for each value. The same
  numbers give the same output, and the library holds no global state.
- **A mask that you can see:** the forward pass writes which values it kept into a mask, and the
  backward pass takes the same mask. What happens between the two, such as an evaluation, can't
  change the gradient.
- **Wrong calls are refused:** arrays that share memory by accident, a random number outside of
  `[0, 1)`, or a backward pass that has no forward pass, or another number of rows. The call writes
  nothing, and its status says what is wrong.
- **No allocation in a step:** `dropout_mask_create()` asks for all memory.

## Standards and papers

| Source | What the library takes from it | Where |
|---|---|---|
| Nitish Srivastava, Geoffrey Hinton, Alex Krizhevsky, Ilya Sutskever and Ruslan Salakhutdinov, [Dropout: A Simple Way to Prevent Neural Networks from Overfitting](https://jmlr.org/papers/v15/srivastava14a.html) (Journal of Machine Learning Research, 2014), section 4 | each value is kept or dropped by its own draw, and the gradient goes through the kept ones | `dropout_forward()`, `dropout_backward()` |
| the same paper, section 10 | the kept values are scaled up during the training, so nothing has to change after it | `dropout_forward()`, `dropout_backward()` |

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

You need a C compiler, such as `gcc` or `clang`. These libraries come first:

| Library | Version | What it does here |
|---|---|---|
| [liballocator](https://github.com/adrian-tech-enthusiast/liballocator#installation) | [4.0.0](https://github.com/adrian-tech-enthusiast/liballocator/releases/tag/v4.0.0) or later | gives the memory, lets your program replace where it comes from, and tells whether two arrays share memory |
| [libprng](https://github.com/adrian-tech-enthusiast/libprng#installation) | [4.0.0](https://github.com/adrian-tech-enthusiast/libprng/releases/tag/v4.0.0) or later | its header has the type of a generator. You link it only when your program uses its generator |

The build also needs this one, which is only a header. `.github/build.sh` fetches it. A program that
uses libdropout doesn't need it:

| Library | Version | What it does here |
|---|---|---|
| [libnum](https://github.com/adrian-tech-enthusiast/libnum#installation) | [2.0.0](https://github.com/adrian-tech-enthusiast/libnum/releases/tag/v2.0.0) or later | copies the values, and answers small questions about numbers |

Only the tests need [libtest](https://github.com/adrian-tech-enthusiast/libtest), and
`.github/build.sh` fetches it.

## Installation

The newest version is on the
[releases page](https://github.com/adrian-tech-enthusiast/libdropout/releases). These commands
install version 4.0.0:

1. Download the library and its two headers:

   ```bash
   VERSION=v4.0.0
   sudo curl -fL https://github.com/adrian-tech-enthusiast/libdropout/releases/download/$VERSION/libdropout.so.4 -o /usr/local/lib/libdropout.so.4
   sudo ln -sf libdropout.so.4 /usr/local/lib/libdropout.so
   for header in dropout dropout_status_codes; do
     sudo curl -fL https://raw.githubusercontent.com/adrian-tech-enthusiast/libdropout/$VERSION/include/$header.h -o /usr/local/include/$header.h
   done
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

It sends two rows of four values forward and their gradient back. Each value is dropped with a
probability of 0.5:

```c
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <dropout.h>

/**
 * Give the next number in [0, 1). The same start gives the same numbers on every machine.
 */
static double draw_uniform(void *context) {
  uint64_t *place = context;
  *place = (*place * 6364136223846793005U) + 1442695040888963407U;
  uint64_t high_bits = *place >> 11;
  return (double)high_bits / 9007199254740992.0;
}

/**
 * Print a row behind a title.
 */
static void print_row(const char *title, const double *values) {
  printf("%s: %.1f %.1f %.1f %.1f\n", title, values[0], values[1], values[2], values[3]);
}

int main(void) {
  const double input[] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0};
  const double d_output[] = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
  double output[8];
  double d_input[8];
  uint64_t place = 42;
  const struct dropout_settings settings = {.most_rows = 2, .features = 4, .rate = 0.5};
  struct dropout_mask *mask = NULL;
  enum dropout_status status = dropout_mask_create(&settings, &mask);
  const struct dropout_forward_pass forward = {.input = input, .output = output, .row_count = 2, .uniform = draw_uniform, .context = &place};
  if (status == DROPOUT_OK) {
    status = dropout_forward(mask, &forward);
  }
  const struct dropout_backward_pass backward = {.d_output = d_output, .d_input = d_input, .row_count = 2};
  if (status == DROPOUT_OK) {
    status = dropout_backward(mask, &backward);
  }
  dropout_mask_destroy(&mask);
  if (status != DROPOUT_OK) {
    const char *reason = dropout_status_text(status);
    fprintf(stderr, "Error: %s\n", reason);
    return EXIT_FAILURE;
  }
  print_row("the output of row 1", output);
  print_row("the output of row 2", &output[4]);
  print_row("the gradient of row 1", d_input);
  print_row("the gradient of row 2", &d_input[4]);
  return EXIT_SUCCESS;
}
```

It prints:

```text
the output of row 1: 2.0 0.0 0.0 8.0
the output of row 2: 10.0 0.0 0.0 0.0
the gradient of row 1: 2.0 0.0 0.0 2.0
the gradient of row 2: 2.0 0.0 0.0 0.0
```

With the generator of libprng, `.uniform = prng_uniform` and `.context = &prng` are enough, and you
link `-lprng` too.

In an evaluation, a program hands its values on as they are, and calls nothing of this library.

### Compiling

Save an example as `my_program.c`, and link it with both libraries:

```bash
gcc -o my_program my_program.c -ldropout -lallocator
```

## API

Each function is described in [`include/dropout.h`](include/dropout.h).

| Function | What it does |
|---|---|
| `enum dropout_status dropout_mask_create(const struct dropout_settings *settings, struct dropout_mask **mask_out)` | creates a mask for passes of this size, and with this rate |
| `void dropout_mask_destroy(struct dropout_mask **mask)` | frees a mask, and sets your pointer to `NULL` |
| `enum dropout_status dropout_forward(struct dropout_mask *mask, const struct dropout_forward_pass *pass)` | the forward pass of a training. It draws one number per value, in their order, and keeps a value whose number isn't below the rate. The mask remembers which ones |
| `enum dropout_status dropout_backward(const struct dropout_mask *mask, const struct dropout_backward_pass *pass)` | the gradient of the input, for the latest forward pass with this mask |

The structs give each thing its name:

| Struct | Its fields |
|---|---|
| `struct dropout_settings` | `most_rows`, `features` and `rate`, the probability to drop a value, in `[0, 1)` |
| `struct dropout_forward_pass` | `input`, `output`, `row_count`, and your generator: `uniform` and its `context` |
| `struct dropout_backward_pass` | `d_output`, `d_input` and `row_count` |

[`include/dropout_status_codes.h`](include/dropout_status_codes.h) has every status, and
`dropout_status_text()`, which gives the sentence for one:

| Status | When |
|---|---|
| `DROPOUT_OK` | it is done |
| `DROPOUT_BAD_ARGUMENT` | a pointer is `NULL`, a count is 0, or the two arrays of a pass share a part of their memory; the result can be the array of the values itself |
| `DROPOUT_NO_MEMORY` | there is no memory for the mask |
| `DROPOUT_BAD_RATE` | the rate isn't in `[0, 1)` |
| `DROPOUT_TOO_LARGE` | the pass has more rows than `most_rows`, or no array can have so many numbers, as with a count that went below 0 |
| `DROPOUT_CALLBACK_FAILED` | your generator gave a number outside of `[0, 1)`, or NaN; it isn't asked again then |
| `DROPOUT_NO_FORWARD_PASS` | no forward pass was made with this mask, or the latest one was refused |
| `DROPOUT_WRONG_FORM` | the backward pass has another number of rows than the forward pass |

With a rate of 0, a training draws nothing, and the generator can be `NULL`. A pass that is refused
for a missing pointer, for its rows or for its arrays draws no number either, so it can be repeated
with the same ones.

A model has one mask for each place where it drops values, and each thread needs masks of its own.

## How it is built

The library has three parts, one file each in `src/`:

| File | Its part |
|---|---|
| `status_codes.c` | the sentence for each status |
| `mask.c` | the life of a mask: its settings, one byte for each value, and the number of rows of its latest forward pass |
| `passes.c` | the forward and the backward pass |

This is the way of `dropout_forward()`:

1. It takes the pass before out of the mask, so that no backward pass can follow a pass that is
   refused.
2. It asks whether the rows fit and the arrays may be used, and draws the mask: one number of your
   generator for each value. With a rate of 0 it draws nothing.
3. It writes 0 for each value that the mask doesn't keep, and scales the others up. Then the mask
   gets the number of rows.

`dropout_backward()` looks at this number, and does step 3 to the gradient.

## Upgrading

[UPGRADING.md](UPGRADING.md) says what a program has to change for each new major version.

## Contributing

Bug reports and pull requests are welcome.

1. Fork the repository, and create a branch for your change.
2. Make the change with a test for it, and run `.github/build.sh`, which builds the library and runs
   the tests.
3. Open a pull request that says what you changed and why.

What you send in comes under Apache-2.0 too, as section 5 of the license says.

## License

[Apache License 2.0](LICENSE), from version 3.2.0 on. You may use, change and pass on the library,
also in a program that is closed or sold. The license, the copyright lines and [NOTICE](NOTICE) have
to stay with it, and a file that you change has to say so. The versions before stay under the GNU
General Public License v3.0.

To credit the library, name it with its author and its address:

> libdropout by Adrián Morelos,
> https://github.com/adrian-tech-enthusiast/libdropout

[CITATION.cff](CITATION.cff) has the same for a program that writes a list of references.

## Contact

Mr. Adrián Morelos, <adrian.tech.enthusiast@gmail.com>
