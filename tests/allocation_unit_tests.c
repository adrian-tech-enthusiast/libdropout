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
 * @file allocation_unit_tests.c
 * @brief The tests in which memory is missing.
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <allocator_counter.h>
#include <allocator_counter_failures.h>
#include <test.h>
#include <test_numbers.h>
#include "../include/dropout.h"
#include "allocation_unit_tests.h"
#include "test_masks.h"

/**
 * How often a new mask asks for memory: for itself, and for its array.
 */
#define REQUEST_COUNT 2

/**
 * Create a mask, and run both passes, which need no memory.
 *
 * @param void *context
 *   Not used.
 *
 * @return enum allocator_job_result
 *   How the job ended.
 */
static enum allocator_job_result run_passes(void *context) {
  (void)context;
  const struct dropout_settings settings = {.most_rows = 1, .features = 2, .rate = 0.5};
  struct dropout_mask *mask = NULL;
  enum dropout_status status = dropout_mask_create(&settings, &mask);
  if (status == DROPOUT_NO_MEMORY && mask == NULL) {
    return ALLOCATOR_JOB_FAILED;
  }
  static const double draws[] = {0.25, 0.75};
  static const double input[] = {1.0, 2.0};
  static const double expected[] = {0.0, 4.0};
  struct unit_test_planned_numbers planned = {.numbers = draws, .count = 2, .given_count = 0};
  double output[2] = {99.0, 99.0};
  double d_input[2] = {99.0, 99.0};
  const struct dropout_forward_pass forward = plan_forward_pass(input, output, 1, &planned);
  const struct dropout_backward_pass backward = {.d_output = input, .d_input = d_input, .row_count = 1};
  enum dropout_status forward_status = dropout_forward(mask, &forward);
  enum dropout_status backward_status = dropout_backward(mask, &backward);
  dropout_mask_destroy(&mask);
  bool is_output_right = unit_test_are_same_numbers(output, expected, 2);
  bool is_gradient_right = unit_test_are_same_numbers(d_input, expected, 2);
  bool are_taken = (forward_status == DROPOUT_OK && backward_status == DROPOUT_OK);
  return (are_taken && is_output_right && is_gradient_right) ? ALLOCATOR_JOB_DONE : ALLOCATOR_JOB_WRONG;
}

/**
 * Create the largest masks that can exist. Nobody has the memory for one, so the first request
 * fails here: the mask is not too large, and there is no memory.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_largest_masks(void) {
  size_t most_values = (size_t)PTRDIFF_MAX / sizeof(double);
  const struct dropout_settings settings[] = {
    {.most_rows = most_values, .features = 1, .rate = 0.5},
    {.most_rows = 1, .features = most_values, .rate = 0.5},
    {.most_rows = most_values / 5, .features = 5, .rate = 0.5},
  };
  struct allocator_counter *counter = allocator_counter_of_program();
  size_t right_count = 0;
  for (size_t i = 0; i < sizeof(settings) / sizeof(settings[0]); i++) {
    struct dropout_mask *mask = NULL;
    allocator_counter_fail_once(counter, 1);
    enum dropout_status status = dropout_mask_create(&settings[i], &mask);
    allocator_counter_fail_none(counter);
    right_count += (status == DROPOUT_NO_MEMORY && mask == NULL) ? 1 : 0;
    dropout_mask_destroy(&mask);
  }
  return unit_test_size("dropout_mask_create(): the largest masks that aren't too large", right_count, sizeof(settings) / sizeof(settings[0]));
}

/** {@inheritdoc} */
size_t run_allocation_unit_tests(void) {
  struct allocator_counter *counter = allocator_counter_of_program();
  const struct allocator_counter_job counted_job = {.run = run_passes, .request_count = REQUEST_COUNT};
  struct allocator_counter_result result = allocator_counter_fail_both_ways(counter, &counted_job);
  size_t failure_count = unit_test_report("dropout_mask_create() and both passes", result.text, result.is_right);
  return failure_count + check_largest_masks();
}
