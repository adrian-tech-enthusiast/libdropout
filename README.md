## LibDropout: A Small C Library for Training-Time Dropout.

`LibDropout` gives a training loop its dropout layer: at each training step it drops a random part of a layer's values and rescales the rest, so the network doesn't rely on any single value (Srivastava et al., 2014). The mask is drawn from the caller's uniform source, one draw per feature, so runs repeat: the same seed gives the same outputs. The forward caches the mask, and the backward applies the same mask to the gradient.

### Key Features

- **Inverted dropout**: during training, each element is kept with probability 1 - rate, and the kept elements carry 1 / (1 - rate), so the expected value of every element stays the same.
- **The caller's random source**: the mask is drawn from a `double (*uniform)(void *state)` the caller supplies, so runs repeat: the same seed gives the same outputs. The library never calls `rand()` and holds no global state.
- **Forward and backward**: `dropout_forward` caches the mask of the latest forward, and `dropout_backward` applies the same mask to the gradient; at eval, or at rate 0, both are the identity and draw nothing.
- **No allocation in the steps**: the mask is allocated once at create time, so a training step allocates nothing.

### Prerequisites

Ensure you have a C compiler installed on your system, such as `gcc` or `clang`.

### Installation

To make sure you obtain the most updated stable version of the
[shared library](https://en.wikipedia.org/wiki/Library_(computing)#Shared_libraries)
(a .so in Unix/Linux), download it from its
[official GitHub repository](https://github.com/adrian-tech-enthusiast/libdropout).

First, confirm the latest version available in its
[releases page](https://github.com/adrian-tech-enthusiast/libdropout/releases). At
the time of this writing, the most current stable version is `1.0.0`, the first
release.

1. The following command will download the `1.0.0` release and save the shared
   library file at /usr/local/lib/libdropout.so, which will make this library
   globally accessible to clients:

    ```bash
    sudo curl -L "https://github.com/adrian-tech-enthusiast/libdropout/releases/download/v1.0.0/libdropout.so" -o /usr/local/lib/libdropout.so
    ```

2. Next, we need to tell the loader it is available for use, so let us update
   the cache, invoking the `ldconfig` utility, which configures the system's
   dynamic loader. This configuration ensures that the loader will find the
   newly published library:

    ```bash
    sudo ldconfig;
    ```

   That should create a link to our shared library and update the cache so it
   is available for immediate use. To verify you can run:

    ```bash
    ldconfig -p | grep dropout
    ```

3. Copy the library header file (`dropout.h`) to where it can be included in one
   of the C compiler's search paths. Typical locations are `/usr/include` and
   `/usr/local/include`:

    ```bash
    sudo curl -L "https://raw.githubusercontent.com/adrian-tech-enthusiast/libdropout/v1.0.0/include/dropout.h" -o /usr/local/include/dropout.h;
    ```

   This allows the library header file to be included in your C project as
   follows:

    ```c
    #include <dropout.h> /* LibDropout functions */
    ```

   Without this `#include`, the compiler would complain about missing
   declarations for the functions LibDropout provides.

4. Finally, in order to compile your code with the library, add the link flag
   to the library during the compilation of your C project:

    ```bash
    gcc -o my_program my_program.c -ldropout
    ```

The release also attaches the static library `libdropout.a`, built for the same
portable CPU target; link it directly if you prefer static linking:

```bash
gcc -o my_program my_program.c libdropout.a
```

### Example Usage

##### A Training Step, Its Backward, and an Eval Pass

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

// One draw from the generator: advance the state and return the next value in
// [0, 1); the same seed always gives the same sequence.
double example_uniform(void *state) {
  struct example_state *example = (struct example_state *)state;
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

##### Compiling the Code

To compile your program, you might use a command like this, depending on your
setup:

```bash
gcc -o my_program my_program.c -ldropout
```

Replace `my_program.c` with the name of your source file. Make sure that
libdropout is correctly linked (see Installation).

### API

| Function | Description |
|---|---|
| `struct dropout *dropout_create(int features, double rate)` | Creates a dropout over `features` features at the drop probability `rate`, in [0, 1); NULL on failure. |
| `void dropout_destroy(struct dropout *dropout)` | Frees a dropout; NULL does nothing. |
| `int dropout_forward(struct dropout *dropout, const double *input, double *output, int is_training, double (*uniform)(void *state), void *state)` | The forward pass: during training, at a nonzero rate, it draws one value per feature from the caller's generator, keeps each element whose draw is at or above the rate, rescales the kept elements by 1 / (1 - rate), and caches the mask; at eval, or at rate 0, it copies the input and draws nothing, so the generator may be NULL then. Returns 0 on success, 1 on error. |
| `int dropout_backward(struct dropout *dropout, const double *d_output, double *d_input, int is_training)` | The backward pass: applies the mask the latest forward cached, with the same scaling, to the gradient; at eval, or at rate 0, it copies `d_output`. It must follow the forward with the same `is_training`. Returns 0 on success, 1 on error. |

The dropout's state is public: `struct dropout` holds `int features`,
`double rate` and `double *mask`, the kept-or-dropped mask of the latest
forward, one value per feature. The mask is allocated at create time and
overwritten by each training forward, so a training step allocates nothing.

### References

- Nitish Srivastava, Geoffrey Hinton, Alex Krizhevsky, Ilya Sutskever and Ruslan
  Salakhutdinov, "Dropout: A Simple Way to Prevent Neural Networks from
  Overfitting" (2014).
  <https://jmlr.org/papers/v15/srivastava14a.html>
- Ashish Vaswani et al., "Attention Is All You Need" (2017), section 3.5.
  <https://arxiv.org/abs/1706.03762>

### Contributions

Contributions are what make the open-source community such an amazing place to learn, inspire, and create. Any
contributions you make are greatly appreciated.

1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3. Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the Branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

### License

This library is proprietary. All rights reserved. See the LICENSE file for details.

### Contact

Mr. Adrián Morelos - adrian.tech.enthusiast@gmail.com
