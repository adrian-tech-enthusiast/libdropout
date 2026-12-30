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
 * @file pass_unit_tests.c
 * @brief The tests of what the passes give: known answers, NaN and infinities, and which
 * forward pass a backward pass follows.
 */

#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <test.h>
#include "../include/dropout.h"
#include "pass_unit_tests.h"

/**
 * The number of features in most tests, and the most of all.
 */
#define FEATURES 5
#define MOST_FEATURES 100

/**
 * The step of the central differences, and how far they may be from the gradient. The output
 * is linear, so only the rounding counts.
 */
#define STEP 1e-3
#define DIFFERENCE_TOLERANCE 1e-10

/**
 * The room for the name of a check.
 */
#define NAME_SIZE 120

/**
 * A training with its rate and its random numbers, calculated by hand.
 */
struct training {

  /**
   * What is particular to it.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The rate.
   *
   * @var double rate.
   */
  double rate;

  /**
   * The random numbers.
   *
   * @var double draws[FEATURES].
   */
  double draws[FEATURES];

  /**
   * The input.
   *
   * @var double input[FEATURES].
   */
  double input[FEATURES];

  /**
   * The right output.
   *
   * @var double output[FEATURES].
   */
  double output[FEATURES];

  /**
   * The right gradient of the input, for a gradient of the output of 5, -6, 7, -8 and 9.
   *
   * @var double d_input[FEATURES].
   */
  double d_input[FEATURES];
};

/**
 * The gradient of the output in all tests.
 */
static const double d_output[FEATURES] = {5.0, -6.0, 7.0, -8.0, 9.0};

/**
 * The trainings. 0x1.7ffffffffffffp-1 is the largest number below 0.75, and
 * 0x1.fffffffffffffp-1 the largest one below 1. With a rate of 0.1, the first four outputs have
 * another last digit than a division by 0.9 gives.
 */
static const struct training trainings[] = {
  {"a rate of 0.5", 0.5, {0.3, 0.7, 0.9, 0.1, 0.6}, {1.0, 2.0, 3.0, 4.0, 5.0}, {0.0, 4.0, 6.0, 0.0, 10.0}, {0.0, -12.0, 14.0, 0.0, 18.0}},
  {"a rate of 0.1", 0.1, {0.9, 0.1, 0.5, 0.2, 0.3}, {3.0, 7.0, 11.0, 0.7, 1.0}, {3.3333333333333335, 7.777777777777779, 12.222222222222223, 0.7777777777777778, 1.1111111111111112}, {5.555555555555555, -6.666666666666667, 7.777777777777779, -8.88888888888889, 10.0}},
  {"a draw beside the rate", 0.75, {0.75, 0x1.7ffffffffffffp-1, 0.9, 0.1, 0.8}, {1.0, 2.0, 3.0, 4.0, 5.0}, {4.0, 0.0, 12.0, 0.0, 20.0}, {20.0, 0.0, 28.0, 0.0, 36.0}},
  {"the smallest and the largest draw", 0.5, {0.0, 0x1.fffffffffffffp-1, 0.0, 0.0, 0x1.fffffffffffffp-1}, {1.0, 2.0, 3.0, 4.0, 5.0}, {0.0, 4.0, 0.0, 0.0, 10.0}, {0.0, -12.0, 0.0, 0.0, 18.0}},
  {"dropped values that are negative", 0.5, {0.1, 0.1, 0.1, 0.1, 0.9}, {-1.0, -0.0, -DBL_MAX, 4.0, -5.0}, {0.0, 0.0, 0.0, 0.0, -10.0}, {0.0, 0.0, 0.0, 0.0, 18.0}},
  {"dropped values that are no finite number", 0.5, {0.1, 0.1, 0.1, 0.9, 0.9}, {NAN, INFINITY, -INFINITY, 4.0, -0.0}, {0.0, 0.0, 0.0, 8.0, -0.0}, {0.0, 0.0, 0.0, -16.0, 18.0}},
  {"kept values whose results are no finite number", 0.5, {0.9, 0.9, 0.9, 0.9, 0.9}, {NAN, INFINITY, -INFINITY, DBL_MAX, 0x1p1023}, {NAN, INFINITY, -INFINITY, INFINITY, INFINITY}, {10.0, -12.0, 14.0, -16.0, 18.0}},
  {"a rate just below 1", 0x1.fffffffffffffp-1, {0x1.fffffffffffffp-1, 0.9, 0.0, 0.5, 0x1.fffffffffffffp-1}, {1.0, 2.0, 3.0, 4.0, 5.0}, {0x1p53, 0.0, 0.0, 0.0, 0x1.4p55}, {0x1.4p55, 0.0, 0.0, 0.0, 0x1.2p56}},
};

/**
 * Check both passes of a training, and that a second backward pass gives the same.
 *
 * @param const struct training *test
 *   The training.
 *
 * @return int
 *   How many checks failed.
 */
static int check_training(const struct training *test) {
  struct dropout *dropout = dropout_create(FEATURES, test->rate);
  struct unit_test_planned_numbers planned = {.numbers = test->draws, .count = FEATURES, .given_count = 0};
  double output[FEATURES];
  double d_input[FEATURES];
  double second_d_input[FEATURES];
  int status = dropout_forward_training(dropout, test->input, output, unit_test_next_number, &planned);
  status += dropout_backward(dropout, d_output, d_input);
  status += dropout_backward(dropout, d_output, second_d_input);
  dropout_destroy(dropout);
  if (status != 0) {
    return unit_test_report(test->name, 0, "is taken by both passes");
  }
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "%s: the output", test->name); // The room is enough for each name.
  int failure_count = unit_test_identical(name, output, test->output, FEATURES);
  (void)snprintf(name, sizeof(name), "%s: the gradient of the input", test->name); // The room is enough for each name.
  failure_count += unit_test_identical(name, d_input, test->d_input, FEATURES);
  (void)snprintf(name, sizeof(name), "%s: the gradient of a second backward pass", test->name); // The room is enough for each name.
  failure_count += unit_test_identical(name, second_d_input, test->d_input, FEATURES);
  return failure_count + unit_test_report(test->name, planned.given_count == FEATURES, "draws one number for each value");
}

/**
 * Check a pass that drops nothing: both arrays are the same, bit for bit, also NaN and -0.0.
 *
 * @param const char *subject
 *   What the pass is.
 * @param const struct dropout *dropout
 *   The dropout, after this forward pass.
 * @param const double *input
 *   The input of the pass.
 * @param const double *output
 *   Its output.
 *
 * @return int
 *   How many checks failed.
 */
static int check_unchanged(const char *subject, const struct dropout *dropout, const double *input, const double *output) {
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "%s: the output is the input", subject); // The room is enough for each name.
  int failure_count = unit_test_identical(name, output, input, FEATURES);
  double d_input[FEATURES] = {99.0, 99.0, 99.0, 99.0, 99.0};
  int status = dropout_backward(dropout, input, d_input);
  failure_count += unit_test_report(subject, status == 0, "can be followed by a backward pass");
  (void)snprintf(name, sizeof(name), "%s: the gradient is handed on", subject); // The room is enough for each name.
  return failure_count + unit_test_identical(name, d_input, input, FEATURES);
}

/**
 * An input for the passes that hand it on as it is.
 */
static const double unchanged_input[FEATURES] = {1.0, NAN, -INFINITY, -0.0, 5.0};

/**
 * Check the evaluation: it changes nothing.
 *
 * @return int
 *   How many checks failed.
 */
static int check_evaluation(void) {
  double output[FEATURES];
  struct dropout *dropout = dropout_create(FEATURES, 0.5);
  int status = dropout_forward_evaluation(dropout, unchanged_input, output);
  int failure_count = unit_test_report("the evaluation", status == 0, "is done");
  if (status == 0) {
    failure_count += check_unchanged("the evaluation", dropout, unchanged_input, output);
  }
  dropout_destroy(dropout);
  return failure_count;
}

/**
 * Check the training with a rate of 0: it changes nothing and draws nothing.
 *
 * @return int
 *   How many checks failed.
 */
static int check_training_without_a_rate(void) {
  static const double draw = 0.0;
  struct unit_test_planned_numbers planned = {.numbers = &draw, .count = 1, .given_count = 0};
  double output[FEATURES];
  struct dropout *dropout = dropout_create(FEATURES, 0.0);
  int status = dropout_forward_training(dropout, unchanged_input, output, unit_test_next_number, &planned);
  int failure_count = unit_test_report("a training with a rate of 0", status == 0 && planned.given_count == 0, "draws nothing");
  if (status == 0) {
    failure_count += check_unchanged("a training with a rate of 0", dropout, unchanged_input, output);
  }
  status = dropout_forward_training(dropout, unchanged_input, output, NULL, NULL);
  failure_count += unit_test_report("a training with a rate of 0", status == 0, "needs no generator");
  dropout_destroy(dropout);
  return failure_count;
}

/**
 * Check that a backward pass follows the latest forward pass, and no earlier one.
 *
 * @return int
 *   How many checks failed.
 */
static int check_latest_pass(void) {
  const struct training *test = &trainings[0];
  struct dropout *dropout = dropout_create(FEATURES, test->rate);
  struct unit_test_planned_numbers planned = {.numbers = test->draws, .count = FEATURES, .given_count = 0};
  double output[FEATURES];
  double evaluation_gradient[FEATURES];
  double training_gradient[FEATURES];
  int status = dropout_forward_training(dropout, test->input, output, unit_test_next_number, &planned);
  status += dropout_forward_evaluation(dropout, test->input, output);
  status += dropout_backward(dropout, d_output, evaluation_gradient);
  status += dropout_forward_training(dropout, test->input, output, unit_test_next_number, &planned);
  status += dropout_backward(dropout, d_output, training_gradient);
  dropout_destroy(dropout);
  if (status != 0) {
    return unit_test_report("three forward and two backward passes", 0, "are done");
  }
  int failure_count = unit_test_identical("the gradient after an evaluation that follows a training", evaluation_gradient, d_output, FEATURES);
  return failure_count + unit_test_identical("the gradient after a training that follows an evaluation", training_gradient, test->d_input, FEATURES);
}

/**
 * Add up the output of a training, with a weight for each value.
 *
 * @param const double *input
 *   The input.
 *
 * @return double
 *   The sum of the output, weighted with d_output; NaN when the pass is refused.
 */
static double weigh_output(const double *input) {
  static const double draws[FEATURES] = {0.2, 0.31, 0.3, 0.1, 0.9};
  struct unit_test_planned_numbers planned = {.numbers = draws, .count = FEATURES, .given_count = 0};
  struct dropout *dropout = dropout_create(FEATURES, 0.3);
  double output[FEATURES];
  int status = dropout_forward_training(dropout, input, output, unit_test_next_number, &planned);
  dropout_destroy(dropout);
  if (status != 0) {
    return NAN;
  }
  double sum = 0.0;
  for (size_t i = 0; i < FEATURES; i++) {
    sum = sum + (d_output[i] * output[i]);
  }
  return sum;
}

/**
 * Check the gradient against central differences, with the same mask in each pass.
 *
 * @return int
 *   How many checks failed.
 */
static int check_differences(void) {
  double input[FEATURES] = {0.5, -1.5, 2.0, 0.25, -0.75};
  double differences[FEATURES];
  for (size_t i = 0; i < FEATURES; i++) {
    double value = input[i];
    input[i] = value + STEP;
    double above = weigh_output(input);
    input[i] = value - STEP;
    double below = weigh_output(input);
    input[i] = value;
    differences[i] = (above - below) / (2.0 * STEP);
  }

  // The draws 0.31, 0.3 and 0.9 keep their values.
  double scale = 1.0 / 0.7;
  const double expected[FEATURES] = {0.0, -6.0 * scale, 7.0 * scale, 0.0, 9.0 * scale};
  return unit_test_array("the central differences of a training", differences, expected, FEATURES, DIFFERENCE_TOLERANCE);
}

/**
 * Tell whether a training of one size is right: every value has its own draw and its own place.
 *
 * @param int features
 *   The size, below MOST_FEATURES.
 *
 * @return int
 *   1 when each value is right, and nothing is written behind the last one; otherwise 0.
 */
static int is_size_right(int features) {
  static const double draws[] = {0.9, 0.1, 0.8, 0.7, 0.2, 0.6, 0.3};
  int draw_count = sizeof(draws) / sizeof(draws[0]);
  double input[MOST_FEATURES];
  double output[MOST_FEATURES];
  for (int i = 0; i < MOST_FEATURES; i++) {
    input[i] = i + 1.0;
    output[i] = 99.5;
  }
  struct unit_test_planned_numbers planned = {.numbers = draws, .count = (size_t)draw_count, .given_count = 0};
  struct dropout *dropout = dropout_create(features, 0.5);
  int status = dropout_forward_training(dropout, input, output, unit_test_next_number, &planned);
  dropout_destroy(dropout);
  if (status != 0) {
    return 0;
  }
  for (int i = 0; i < features; i++) {
    double expected = (draws[i % draw_count] >= 0.5) ? 2.0 * input[i] : 0.0;
    if (output[i] != expected) {
      return 0;
    }
  }
  return output[features] == 99.5;
}

/**
 * Check a training of each size.
 *
 * @return int
 *   How many checks failed.
 */
static int check_sizes(void) {
  int wrong_count = 0;
  for (int features = 1; features < MOST_FEATURES; features++) {
    if (!is_size_right(features)) {
      wrong_count++;
    }
  }
  return unit_test_report("a training of 1 to 99 features", wrong_count == 0, "writes each value, and nothing behind the last one");
}

/** {@inheritdoc} */
int run_pass_unit_tests(void) {
  int failure_count = 0;
  for (size_t i = 0; i < sizeof(trainings) / sizeof(trainings[0]); i++) {
    failure_count += check_training(&trainings[i]);
  }
  failure_count += check_evaluation();
  failure_count += check_training_without_a_rate();
  failure_count += check_latest_pass();
  failure_count += check_differences();
  failure_count += check_sizes();
  return (failure_count == 0) ? EXIT_SUCCESS : EXIT_FAILURE;
}
