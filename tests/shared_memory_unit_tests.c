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

#include <stddef.h>
#include <stdlib.h>
#include <test.h>
#include "../include/dropout.h"
#include "shared_memory_unit_tests.h"

/**
 * The number of features.
 */
#define FEATURES 9

/**
 * Run a training that drops some of the values.
 *
 * @param struct dropout *dropout
 *   The dropout.
 * @param const double *values
 *   The input.
 * @param double *results
 *   The place for the output.
 *
 * @return int
 *   What the function returned.
 */
static int train(struct dropout *dropout, const double *values, double *results) {
  static const double draws[FEATURES] = {0.9, 0.1, 0.8, 0.7, 0.2, 0.6, 0.3, 0.5, 0.4};
  struct unit_test_planned_numbers planned = {.numbers = draws, .count = FEATURES, .given_count = 0};
  return dropout_forward_training(dropout, values, results, unit_test_next_number, &planned);
}

/**
 * The input of a forward pass whose backward pass is tried.
 */
static const double plain_input[FEATURES] = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};

/**
 * Run a training.
 *
 * @param void *const *arrays
 *   The places of the values and the results.
 * @param void *context
 *   Not used.
 *
 * @return int
 *   What the function returned.
 */
static int run_training(void *const *arrays, void *context) {
  (void)context;
  struct dropout *dropout = dropout_create(FEATURES, 0.5);
  int status = train(dropout, arrays[0], arrays[1]);
  dropout_destroy(dropout);
  return status;
}

/**
 * Run an evaluation.
 *
 * @param void *const *arrays
 *   The places of the values and the results.
 * @param void *context
 *   Not used.
 *
 * @return int
 *   What the function returned.
 */
static int run_evaluation(void *const *arrays, void *context) {
  (void)context;
  struct dropout *dropout = dropout_create(FEATURES, 0.5);
  int status = dropout_forward_evaluation(dropout, arrays[0], arrays[1]);
  dropout_destroy(dropout);
  return status;
}

/**
 * Run the backward pass of a training, which has arrays of its own.
 *
 * @param void *const *arrays
 *   The places of the values and the results.
 * @param void *context
 *   Not used.
 *
 * @return int
 *   What the function returned.
 */
static int run_backward(void *const *arrays, void *context) {
  (void)context;
  struct dropout *dropout = dropout_create(FEATURES, 0.5);
  double output[FEATURES];
  int status = train(dropout, plain_input, output);
  status += dropout_backward(dropout, arrays[0], arrays[1]);
  dropout_destroy(dropout);
  return status;
}

/**
 * Run the backward pass of an evaluation, which has arrays of its own.
 *
 * @param void *const *arrays
 *   The places of the values and the results.
 * @param void *context
 *   Not used.
 *
 * @return int
 *   What the function returned.
 */
static int run_backward_of_evaluation(void *const *arrays, void *context) {
  (void)context;
  struct dropout *dropout = dropout_create(FEATURES, 0.5);
  double output[FEATURES];
  int status = dropout_forward_evaluation(dropout, plain_input, output);
  status += dropout_backward(dropout, arrays[0], arrays[1]);
  dropout_destroy(dropout);
  return status;
}

/**
 * The arrays of each pass.
 */
static const struct unit_test_shared_array pass_arrays[] = {
  {.name = "the values", .count = FEATURES},
  {.name = "the results", .count = FEATURES, .is_written = 1, .in_place_of = "the values"},
};

/** {@inheritdoc} */
int run_shared_memory_unit_tests(void) {
  static const struct unit_test_shared_call calls[] = {
    {.name = "the training", .run = run_training, .arrays = pass_arrays, .array_count = 2},
    {.name = "the evaluation", .run = run_evaluation, .arrays = pass_arrays, .array_count = 2},
    {.name = "the backward pass", .run = run_backward, .arrays = pass_arrays, .array_count = 2},
    {.name = "the backward pass of an evaluation", .run = run_backward_of_evaluation, .arrays = pass_arrays, .array_count = 2},
  };
  int failure_count = 0;
  for (size_t i = 0; i < sizeof(calls) / sizeof(calls[0]); i++) {
    failure_count += unit_test_shared_memory(&calls[i]);
  }
  return (failure_count == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
