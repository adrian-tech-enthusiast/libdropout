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
 * @brief The tests of what the passes give: known answers, NaN and infinities, several rows, and
 *   which forward pass a backward pass follows.
 */

#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
#include <test.h>
#include <test_numbers.h>
#include "../include/dropout.h"
#include "pass_unit_tests.h"
#include "test_masks.h"

/**
 * The number of features in most tests, and the most rows and features of all.
 */
#define FEATURES 5
#define MOST_ROWS 9
#define MOST_FEATURES 40

/**
 * The step of the central differences, and how far they may be from the gradient. The output
 * is linear, so only the rounding counts.
 */
#define STEP 1e-3
#define DIFFERENCE_TOLERANCE 1e-10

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
 * @return size_t
 *   How many checks failed.
 */
static size_t check_training(const struct training *test) {
  struct dropout_mask *mask = create_test_mask(1, FEATURES, test->rate);
  struct unit_test_planned_numbers planned = {.numbers = test->draws, .count = FEATURES, .given_count = 0};
  double output[FEATURES];
  double d_input[FEATURES];
  double second_d_input[FEATURES];
  const struct dropout_forward_pass forward = plan_forward_pass(test->input, output, 1, &planned);
  enum dropout_status status = dropout_forward(mask, &forward);
  struct dropout_backward_pass backward = {.d_output = d_output, .d_input = d_input, .row_count = 1};
  enum dropout_status first_status = dropout_backward(mask, &backward);
  backward.d_input = second_d_input;
  enum dropout_status second_status = dropout_backward(mask, &backward);
  dropout_mask_destroy(&mask);
  if (status != DROPOUT_OK || first_status != DROPOUT_OK || second_status != DROPOUT_OK) {
    return unit_test_report(test->name, "is taken by both passes", false);
  }
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "%s: the output", test->name); // The room is enough for each name.
  size_t failure_count = unit_test_identical(name, output, test->output, FEATURES);
  (void)snprintf(name, sizeof(name), "%s: the gradient of the input", test->name); // The room is enough for each name.
  failure_count += unit_test_identical(name, d_input, test->d_input, FEATURES);
  (void)snprintf(name, sizeof(name), "%s: the gradient of a second backward pass", test->name); // The room is enough for each name.
  failure_count += unit_test_identical(name, second_d_input, test->d_input, FEATURES);
  return failure_count + unit_test_report(test->name, "draws one number for each value", planned.given_count == FEATURES);
}

/**
 * Check the training with a rate of 0: it changes nothing, bit for bit, also NaN and -0.0, and it
 * draws nothing.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_training_without_a_rate(void) {
  static const double input[FEATURES] = {1.0, NAN, -INFINITY, -0.0, 5.0};
  static const double draw = 0.0;
  struct unit_test_planned_numbers planned = {.numbers = &draw, .count = 1, .given_count = 0};
  double output[FEATURES] = {99.0, 99.0, 99.0, 99.0, 99.0};
  double d_input[FEATURES] = {99.0, 99.0, 99.0, 99.0, 99.0};
  struct dropout_mask *mask = create_test_mask(1, FEATURES, 0.0);
  struct dropout_forward_pass forward = plan_forward_pass(input, output, 1, &planned);
  enum dropout_status status = dropout_forward(mask, &forward);
  size_t failure_count = unit_test_report("a training with a rate of 0", "draws nothing", status == DROPOUT_OK && planned.given_count == 0);
  failure_count += unit_test_identical("a training with a rate of 0: the output is the input", output, input, FEATURES);
  const struct dropout_backward_pass backward = {.d_output = input, .d_input = d_input, .row_count = 1};
  status = dropout_backward(mask, &backward);
  failure_count += unit_test_report("a training with a rate of 0", "can be followed by a backward pass", status == DROPOUT_OK);
  failure_count += unit_test_identical("a training with a rate of 0: the gradient is handed on", d_input, input, FEATURES);
  forward.uniform = NULL;
  forward.context = NULL;
  status = dropout_forward(mask, &forward);
  failure_count += unit_test_report("a training with a rate of 0", "needs no generator", status == DROPOUT_OK);
  dropout_mask_destroy(&mask);
  return failure_count;
}

/**
 * Check that a backward pass follows the latest forward pass with its own mask, and no other one.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_latest_pass(void) {
  static const double all_kept[FEATURES] = {0.9, 0.9, 0.9, 0.9, 0.9};
  static const double doubled[FEATURES] = {10.0, -12.0, 14.0, -16.0, 18.0};
  const struct training *test = &trainings[0];
  struct dropout_mask *mask = create_test_mask(1, FEATURES, test->rate);
  struct dropout_mask *other_mask = create_test_mask(1, FEATURES, test->rate);
  struct unit_test_planned_numbers draws = {.numbers = test->draws, .count = FEATURES, .given_count = 0};
  struct unit_test_planned_numbers other_draws = {.numbers = all_kept, .count = FEATURES, .given_count = 0};
  double output[FEATURES];
  const struct dropout_forward_pass pass = plan_forward_pass(test->input, output, 1, &draws);
  const struct dropout_forward_pass other_pass = plan_forward_pass(test->input, output, 1, &other_draws);
  bool are_done = (dropout_forward(mask, &pass) == DROPOUT_OK && dropout_forward(other_mask, &other_pass) == DROPOUT_OK);
  double gradient[FEATURES] = {0.0};
  double other_gradient[FEATURES] = {0.0};
  const struct dropout_backward_pass backward = {.d_output = d_output, .d_input = gradient, .row_count = 1};
  const struct dropout_backward_pass other_backward = {.d_output = d_output, .d_input = other_gradient, .row_count = 1};
  are_done = (dropout_backward(mask, &backward) == DROPOUT_OK && are_done);
  are_done = (dropout_backward(other_mask, &other_backward) == DROPOUT_OK && are_done);
  size_t failure_count = unit_test_identical("the gradient of a pass, after one with another mask", gradient, test->d_input, FEATURES);
  failure_count += unit_test_identical("the gradient of the pass with the other mask", other_gradient, doubled, FEATURES);
  are_done = (dropout_forward(mask, &other_pass) == DROPOUT_OK && are_done);
  are_done = (dropout_backward(mask, &backward) == DROPOUT_OK && are_done);
  failure_count += unit_test_identical("the gradient of the second pass with a mask", gradient, doubled, FEATURES);
  dropout_mask_destroy(&mask);
  dropout_mask_destroy(&other_mask);
  return failure_count + unit_test_report("three forward and three backward passes", "are done", are_done);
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
  struct dropout_mask *mask = create_test_mask(1, FEATURES, 0.3);
  double output[FEATURES];
  const struct dropout_forward_pass pass = plan_forward_pass(input, output, 1, &planned);
  enum dropout_status status = dropout_forward(mask, &pass);
  dropout_mask_destroy(&mask);
  if (status != DROPOUT_OK) {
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
 * @return size_t
 *   How many checks failed.
 */
static size_t check_differences(void) {
  struct unit_test_tolerance tolerance = unit_test_within(DIFFERENCE_TOLERANCE);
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
  return unit_test_close_array("the central differences of a training", tolerance, differences, expected, FEATURES);
}

/**
 * Tell whether a training of one size is right: every value has its own draw and its own place, row
 * after row, also when the mask has room for more rows.
 *
 * @param size_t row_count
 *   The number of rows, below MOST_ROWS.
 * @param size_t features
 *   The number of features, at most MOST_FEATURES.
 *
 * @return bool
 *   true when each value is right, and nothing is written behind the last one; otherwise false.
 */
static bool is_size_right(size_t row_count, size_t features) {
  static const double draws[] = {0.9, 0.1, 0.8, 0.7, 0.2, 0.6, 0.3};
  size_t draw_count = sizeof(draws) / sizeof(draws[0]);
  double input[MOST_ROWS * MOST_FEATURES];
  double output[MOST_ROWS * MOST_FEATURES];
  for (size_t i = 0; i < MOST_ROWS * MOST_FEATURES; i++) {
    input[i] = (double)i + 1.0;
    output[i] = 99.5;
  }
  struct unit_test_planned_numbers planned = {.numbers = draws, .count = draw_count, .given_count = 0};
  struct dropout_mask *mask = create_test_mask(row_count + 1, features, 0.5);
  const struct dropout_forward_pass pass = plan_forward_pass(input, output, row_count, &planned);
  enum dropout_status status = dropout_forward(mask, &pass);
  dropout_mask_destroy(&mask);
  if (status != DROPOUT_OK) {
    return false;
  }
  size_t count = row_count * features;
  for (size_t i = 0; i < count; i++) {
    double expected = (draws[i % draw_count] >= 0.5) ? 2.0 * input[i] : 0.0;
    if (output[i] != expected) {
      return false;
    }
  }
  return output[count] == 99.5;
}

/**
 * Check a training of each size.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_sizes(void) {
  size_t right_count = 0;
  for (size_t row_count = 1; row_count < MOST_ROWS; row_count++) {
    for (size_t features = 1; features <= MOST_FEATURES; features++) {
      bool is_right = is_size_right(row_count, features);
      right_count += is_right ? 1 : 0;
    }
  }
  return unit_test_report("a training of 1 to 8 rows with 1 to 40 features", "writes each value, and nothing behind the last one", right_count == (MOST_ROWS - 1) * MOST_FEATURES);
}

/** {@inheritdoc} */
size_t run_pass_unit_tests(void) {
  size_t failure_count = 0;
  for (size_t i = 0; i < sizeof(trainings) / sizeof(trainings[0]); i++) {
    failure_count += check_training(&trainings[i]);
  }
  failure_count += check_training_without_a_rate();
  failure_count += check_latest_pass();
  failure_count += check_differences();
  failure_count += check_sizes();
  return failure_count;
}
