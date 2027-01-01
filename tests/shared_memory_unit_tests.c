/*
  +----------------------------------------------------------------------+
  | Copyright 2026 Adrián Morelos                                        |
  +----------------------------------------------------------------------+
  | This source file is subject to the Apache License 2.0 that is        |
  | bundled with this package in the file LICENSE, and is available      |
  | through the World Wide Web at                                        |
  | <https://www.apache.org/licenses/LICENSE-2.0>.                       |
  |                                                                      |
  | SPDX-License-Identifier: Apache-2.0                                  |
  +----------------------------------------------------------------------+
  | Author: Adrián Morelos <https://github.com/adrian-tech-enthusiast>   |
  +----------------------------------------------------------------------+
*/

/**
 * @file shared_memory_unit_tests.c
 * @brief The tests of arrays that share memory.
 *
 * A pass reads one array and writes the other one. They can be the same array, or stand side
 * by side. When the results begin inside of the values, a result is written over a value that is
 * still needed. When they begin before the values, each value was read already, but the caller
 * loses some of them. The library refuses both.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdlib.h>
#include <test.h>
#include "../include/dropout.h"
#include "shared_memory_unit_tests.h"
#include "test_masks.h"

/**
 * The number of rows and of features, and how many values that gives.
 */
#define ROWS 3
#define FEATURES 4
#define VALUES (ROWS * FEATURES)

/**
 * Send values forward through a mask, and drop some of them.
 *
 * @param struct dropout_mask *mask
 *   The mask.
 * @param const double *input
 *   The values.
 * @param double *output
 *   The place for the results.
 *
 * @return enum dropout_status
 *   What the function says.
 */
static enum dropout_status drop_values(struct dropout_mask *mask, const double *input, double *output) {
  static const double draws[VALUES] = {0.9, 0.1, 0.8, 0.7, 0.2, 0.6, 0.3, 0.5, 0.4, 0.9, 0.1, 0.6};
  struct unit_test_planned_numbers planned = {.numbers = draws, .count = VALUES, .given_count = 0};
  const struct dropout_forward_pass pass = plan_forward_pass(input, output, ROWS, &planned);
  return dropout_forward(mask, &pass);
}

/**
 * Run a forward pass.
 *
 * @param void *const *arrays
 *   The places of the values and the results.
 * @param void *context
 *   The rate, a double.
 *
 * @return int
 *   0 when it was taken; otherwise 1.
 */
static int run_forward(void *const *arrays, void *context) {
  const double *rate = context;
  struct dropout_mask *mask = create_test_mask(ROWS, FEATURES, *rate);
  enum dropout_status status = drop_values(mask, arrays[0], arrays[1]);
  dropout_mask_destroy(&mask);
  return (status == DROPOUT_OK) ? 0 : 1;
}

/**
 * Run a backward pass, whose forward pass had arrays of its own.
 *
 * @param void *const *arrays
 *   The places of the values and the results.
 * @param void *context
 *   The rate, a double.
 *
 * @return int
 *   0 when it was taken; otherwise 1.
 */
static int run_backward(void *const *arrays, void *context) {
  static const double input[VALUES] = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
  const double *rate = context;
  struct dropout_mask *mask = create_test_mask(ROWS, FEATURES, *rate);
  double output[VALUES];
  enum dropout_status forward_status = drop_values(mask, input, output);
  const struct dropout_backward_pass pass = {.d_output = arrays[0], .d_input = arrays[1], .row_count = ROWS};
  enum dropout_status status = dropout_backward(mask, &pass);
  dropout_mask_destroy(&mask);
  return (forward_status == DROPOUT_OK && status == DROPOUT_OK) ? 0 : 1;
}

/**
 * The arrays of each pass.
 */
static const struct unit_test_shared_array pass_arrays[] = {
  {.name = "the values", .count = VALUES},
  {.name = "the results", .count = VALUES, .is_written = true, .in_place_of = "the values"},
};

/** {@inheritdoc} */
int run_shared_memory_unit_tests(void) {
  double half = 0.5;
  double zero = 0.0;
  const struct unit_test_shared_call calls[] = {
    {.name = "the forward pass", .run = run_forward, .context = &half, .arrays = pass_arrays, .array_count = 2},
    {.name = "the forward pass with a rate of 0", .run = run_forward, .context = &zero, .arrays = pass_arrays, .array_count = 2},
    {.name = "the backward pass", .run = run_backward, .context = &half, .arrays = pass_arrays, .array_count = 2},
    {.name = "the backward pass with a rate of 0", .run = run_backward, .context = &zero, .arrays = pass_arrays, .array_count = 2},
  };
  int failure_count = 0;
  for (size_t i = 0; i < sizeof(calls) / sizeof(calls[0]); i++) {
    failure_count += unit_test_shared_memory(&calls[i]);
  }
  return (failure_count == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
