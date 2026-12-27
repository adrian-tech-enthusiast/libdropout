/**
 * @file shared_memory_unit_tests.c
 * @brief The tests of arrays that share memory.
 *
 * A pass reads one array and writes the other one. They can be the same array, or stand side
 * by side. With any other distance, a result would be written over a value that is still
 * needed.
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
 * The passes.
 */
enum pass {

  /**
   * The forward pass of the training.
   */
  PASS_TRAINING,

  /**
   * The forward pass of the evaluation.
   */
  PASS_EVALUATION,

  /**
   * The backward pass after a training.
   */
  PASS_BACKWARD,

  /**
   * The backward pass after an evaluation.
   */
  PASS_BACKWARD_OF_EVALUATION,

  /**
   * How many there are.
   */
  PASS_COUNT,
};

/**
 * The names of the passes.
 */
static const char *const pass_names[PASS_COUNT] = {"the training", "the evaluation", "the backward pass", "the backward pass of an evaluation"};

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
static int run_training(struct dropout *dropout, const double *values, double *results) {
  static const double draws[FEATURES] = {0.9, 0.1, 0.8, 0.7, 0.2, 0.6, 0.3, 0.5, 0.4};
  struct unit_test_planned_numbers planned = {.numbers = draws, .count = FEATURES, .given_count = 0};
  return dropout_forward_training(dropout, values, results, unit_test_next_number, &planned);
}

/**
 * Run a pass. A backward pass has a forward pass before it, with arrays of its own.
 *
 * @param void *const *arrays
 *   The places of the values and the results.
 * @param void *context
 *   The pass, an enum pass.
 *
 * @return int
 *   What the function returned.
 */
static int run_pass(void *const *arrays, void *context) {
  const enum pass *pass = context;
  struct dropout *dropout = dropout_create(FEATURES, 0.5);
  static const double input[FEATURES] = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
  double output[FEATURES];
  int status = 0;
  if (*pass == PASS_TRAINING) {
    status = run_training(dropout, arrays[0], arrays[1]);
  }
  if (*pass == PASS_EVALUATION) {
    status = dropout_forward_evaluation(dropout, arrays[0], arrays[1]);
  }
  if (*pass == PASS_BACKWARD) {
    status = run_training(dropout, input, output);
    status += dropout_backward(dropout, arrays[0], arrays[1]);
  }
  if (*pass == PASS_BACKWARD_OF_EVALUATION) {
    status = dropout_forward_evaluation(dropout, input, output);
    status += dropout_backward(dropout, arrays[0], arrays[1]);
  }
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
  int failure_count = 0;
  for (int i = 0; i < PASS_COUNT; i++) {
    enum pass pass = (enum pass)i;
    const struct unit_test_shared_call call = {.name = pass_names[i], .run = run_pass, .context = &pass, .arrays = pass_arrays, .array_count = 2};
    failure_count += unit_test_shared_memory(&call);
  }
  return (failure_count == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
