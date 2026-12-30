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

#include <stddef.h>
#include <stdlib.h>
#include <allocator_counter.h>
#include <test.h>
#include "../include/dropout.h"
#include "allocation_unit_tests.h"

/**
 * How often a new dropout asks for memory: for itself, and for the mask.
 */
#define REQUEST_COUNT 2

/**
 * Create a dropout, and run all passes, which need no memory.
 *
 * @param void *context
 *   Not used.
 *
 * @return enum allocator_job_result
 *   How the job ended.
 */
static enum allocator_job_result run_passes(void *context) {
  (void)context;
  struct dropout *dropout = dropout_create(2, 0.5);
  if (dropout == NULL) {
    return ALLOCATOR_JOB_FAILED;
  }
  static const double draws[] = {0.25, 0.75};
  static const double input[] = {1.0, 2.0};
  struct unit_test_planned_numbers planned = {.numbers = draws, .count = 2, .given_count = 0};
  double output[2];
  double d_input[2];
  int status = dropout_forward_evaluation(dropout, input, output);
  status += dropout_forward_training(dropout, input, output, unit_test_next_number, &planned);
  status += dropout_backward(dropout, input, d_input);
  dropout_destroy(dropout);
  if (status != 0) {
    return ALLOCATOR_JOB_WRONG;
  }
  int is_output_right = output[0] == 0.0 && output[1] == 4.0;
  int is_gradient_right = d_input[0] == 0.0 && d_input[1] == 4.0;
  return (status == 0 && is_output_right != 0 && is_gradient_right != 0) ? ALLOCATOR_JOB_DONE : ALLOCATOR_JOB_WRONG;
}

/** {@inheritdoc} */
int run_allocation_unit_tests(void) {
  struct allocator_counter *counter = allocator_counter_of_program();
  const struct allocator_counter_job counted_job = {.run = run_passes, .request_count = REQUEST_COUNT};
  char text[ALLOCATOR_COUNTER_TEXT_SIZE];
  int is_right = allocator_counter_fail_both_ways(counter, &counted_job, text, sizeof(text));
  int failure_count = unit_test_report("dropout_create() and all passes", is_right, text);
  return (failure_count == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
