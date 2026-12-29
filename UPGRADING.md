# Upgrading libdropout

What a program has to change for each new major version of libdropout, with the newest first.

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

**The training takes a little longer,** because each call looks at its arrays, and at each random
number. Most of its time is that of your generator.

Version 3 needs liballocator 3.2.1 or later.
