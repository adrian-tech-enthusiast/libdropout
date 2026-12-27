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
#include "test_memory.h"

/**
 * How often a new dropout asks for memory: for itself, and for the mask.
 */
#define REQUEST_COUNT 2

/**
 * The most rounds of a job, above the number of requests.
 */
#define MOST_ROUNDS 4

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
  int is_output_right = output[0] == 0.0 && output[1] == 4.0;
  int is_gradient_right = d_input[0] == 0.0 && d_input[1] == 4.0;
  return (status == 0 && is_output_right == 1 && is_gradient_right == 1) ? ALLOCATOR_JOB_DONE : ALLOCATOR_JOB_WRONG;
}

/** {@inheritdoc} */
int run_allocation_unit_tests(void) {
  struct allocator_counter *counter = test_memory_counter();
  struct allocator_counter_report report = allocator_counter_fail_each(counter, run_passes, NULL, MOST_ROUNDS);
  int failure_count = unit_test_report("dropout_create() and all passes", report.failed_count == REQUEST_COUNT, "ask for memory two times");
  failure_count += unit_test_report("dropout_create()", report.wrong_count == 0, "says when memory is missing, and leaves no block");
  return (failure_count == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
