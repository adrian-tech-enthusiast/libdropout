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
 * @file refusal_unit_tests.c
 * @brief The tests of what the functions refuse, and what stays as it was then.
 */

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <test.h>
#include <test_arrays.h>
#include <test_numbers.h>
#include "../include/dropout.h"
#include "refusal_unit_tests.h"
#include "test_masks.h"

/**
 * The number of features, the rows of a good pass, the most rows of the mask, and the rows that the
 * arrays have: one more than the mask takes. So a pass that should be refused for its rows has no
 * other reason.
 */
#define FEATURES 3
#define ROWS 2
#define MOST_ROWS 3
#define ARRAY_ROWS 4
#define VALUES (ARRAY_ROWS * FEATURES)

/**
 * The input, and the gradient of the output.
 */
static const double values[VALUES] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0};

/**
 * What a call of dropout_mask_create() asks for, and its answer.
 */
struct creation {

  /**
   * What is particular to it.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The settings.
   *
   * @var struct dropout_settings settings.
   */
  struct dropout_settings settings;

  /**
   * The answer.
   *
   * @var enum dropout_status expected.
   */
  enum dropout_status expected;
};

/**
 * The calls: both ends of each range, and NaN. The product of the two sizes wraps around for
 * SIZE_MAX / 2 + 1 rows of 2 features: it would be 0.
 */
static const struct creation creations[] = {
  {"1 row of 1 feature", {1, 1, 0.5}, DROPOUT_OK},
  {"settings of nothing but zeros", {0, 0, 0.0}, DROPOUT_BAD_ARGUMENT},
  {"0 rows", {0, 1, 0.5}, DROPOUT_BAD_ARGUMENT},
  {"0 features", {1, 0, 0.5}, DROPOUT_BAD_ARGUMENT},
  {"a rate of 0", {1, 2, 0.0}, DROPOUT_OK},
  {"a rate of -0.0", {1, 2, -0.0}, DROPOUT_OK},
  {"a rate just below 0", {1, 2, -0x1p-1074}, DROPOUT_BAD_RATE},
  {"a rate just below 1", {1, 2, 0x1.fffffffffffffp-1}, DROPOUT_OK},
  {"a rate of 1", {1, 2, 1.0}, DROPOUT_BAD_RATE},
  {"a rate of infinity", {1, 2, INFINITY}, DROPOUT_BAD_RATE},
  {"a rate of -infinity", {1, 2, -INFINITY}, DROPOUT_BAD_RATE},
  {"a rate of NaN", {1, 2, NAN}, DROPOUT_BAD_RATE},
  {"one row more than an array can have", {((size_t)PTRDIFF_MAX / sizeof(double)) + 1, 1, 0.5}, DROPOUT_TOO_LARGE},
  {"one feature more than an array can have", {1, ((size_t)PTRDIFF_MAX / sizeof(double)) + 1, 0.5}, DROPOUT_TOO_LARGE},
  {"rows that went below 0", {(size_t)(3 - 4), 2, 0.5}, DROPOUT_TOO_LARGE},
  {"features that went below 0", {2, (size_t)(3 - 4), 0.5}, DROPOUT_TOO_LARGE},
  {"sizes whose product wraps around", {(SIZE_MAX / 2) + 1, 2, 0.5}, DROPOUT_TOO_LARGE},
};

/**
 * Check one call of dropout_mask_create(): a refusal sets the pointer to NULL.
 *
 * @param const struct creation *test
 *   The call.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_creation(const struct creation *test) {
  struct dropout_mask *other = create_test_mask(1, 1, 0.5);
  struct dropout_mask *mask = other;
  enum dropout_status status = dropout_mask_create(&test->settings, &mask);
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "dropout_mask_create() with %s", test->name); // The room is enough for each name.
  size_t failure_count = unit_test_report(name, "gives the right status", status == test->expected);
  bool is_pointer_right = (test->expected == DROPOUT_OK) ? (mask != NULL && mask != other) : (mask == NULL);
  failure_count += unit_test_report(name, (test->expected == DROPOUT_OK) ? "gives a mask" : "gives NULL", is_pointer_right);
  if (is_pointer_right) {
    dropout_mask_destroy(&mask);
  }
  dropout_mask_destroy(&other);
  return failure_count;
}

/**
 * Check that a mask needs its settings and a place, and that nothing happens to one that is gone.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_missing_pointers(void) {
  struct dropout_mask *other = create_test_mask(1, 1, 0.5);
  struct dropout_mask *mask = other;
  enum dropout_status status = dropout_mask_create(NULL, &mask);
  size_t failure_count = unit_test_report("dropout_mask_create() refuses", "no settings", status == DROPOUT_BAD_ARGUMENT && mask == NULL);
  const struct dropout_settings settings = {.most_rows = 1, .features = 1, .rate = 0.5};
  status = dropout_mask_create(&settings, NULL);
  failure_count += unit_test_report("dropout_mask_create() refuses", "no place for the mask", status == DROPOUT_BAD_ARGUMENT);
  dropout_mask_destroy(&other);
  failure_count += unit_test_report("dropout_mask_destroy()", "sets the pointer to NULL", other == NULL);
  dropout_mask_destroy(&other);
  dropout_mask_destroy(NULL);
  return failure_count + unit_test_report("dropout_mask_destroy()", "takes a mask that is gone, and no address", other == NULL);
}

/**
 * What is wrong with a call.
 */
enum mistake {

  /**
   * There is no mask.
   */
  MISTAKE_NO_MASK,

  /**
   * There is no pass.
   */
  MISTAKE_NO_PASS,

  /**
   * There is no array to read.
   */
  MISTAKE_NO_INPUT,

  /**
   * There is no array to write.
   */
  MISTAKE_NO_OUTPUT,

  /**
   * There is no generator.
   */
  MISTAKE_NO_GENERATOR,

  /**
   * The array to write begins at the second value of the one to read.
   */
  MISTAKE_SHARED_ARRAYS,

  /**
   * The array to write begins at the last value of the one to read.
   */
  MISTAKE_SHARED_END,

  /**
   * There are no rows.
   */
  MISTAKE_NO_ROWS,

  /**
   * There is one row less than in the pass before.
   */
  MISTAKE_FEWER_ROWS,

  /**
   * There is one row more than in the pass before, which the mask has room for.
   */
  MISTAKE_MORE_ROWS,

  /**
   * There is one row more than the mask has room for.
   */
  MISTAKE_TOO_MANY_ROWS,
};

/**
 * A call that is refused after a good training.
 */
struct refused_call {

  /**
   * What is called, and what is wrong.
   *
   * @var const char *name.
   */
  const char *name;

  /**
   * The rate of the mask.
   *
   * @var double rate.
   */
  double rate;

  /**
   * Whether it is a forward pass.
   *
   * @var bool is_forward.
   */
  bool is_forward;

  /**
   * What is wrong with the call.
   *
   * @var enum mistake mistake.
   */
  enum mistake mistake;

  /**
   * The answer.
   *
   * @var enum dropout_status expected.
   */
  enum dropout_status expected;

  /**
   * What a backward pass after it says: DROPOUT_OK when the training before the call is still the
   * latest forward pass, and DROPOUT_NO_FORWARD_PASS when there is none any more.
   *
   * @var enum dropout_status expected_after.
   */
  enum dropout_status expected_after;
};

/**
 * The calls. Only a refused forward pass with this mask takes away the pass before.
 */
static const struct refused_call refused_calls[] = {
  {"a training without a mask", 0.5, true, MISTAKE_NO_MASK, DROPOUT_BAD_ARGUMENT, DROPOUT_OK},
  {"a training without arrays", 0.5, true, MISTAKE_NO_PASS, DROPOUT_BAD_ARGUMENT, DROPOUT_NO_FORWARD_PASS},
  {"a training without an input", 0.5, true, MISTAKE_NO_INPUT, DROPOUT_BAD_ARGUMENT, DROPOUT_NO_FORWARD_PASS},
  {"a training without an output", 0.5, true, MISTAKE_NO_OUTPUT, DROPOUT_BAD_ARGUMENT, DROPOUT_NO_FORWARD_PASS},
  {"a training without a generator", 0.5, true, MISTAKE_NO_GENERATOR, DROPOUT_BAD_ARGUMENT, DROPOUT_NO_FORWARD_PASS},
  {"a training whose arrays share memory", 0.5, true, MISTAKE_SHARED_ARRAYS, DROPOUT_BAD_ARGUMENT, DROPOUT_NO_FORWARD_PASS},
  {"a training whose arrays share the last value", 0.5, true, MISTAKE_SHARED_END, DROPOUT_BAD_ARGUMENT, DROPOUT_NO_FORWARD_PASS},
  {"a training without rows", 0.5, true, MISTAKE_NO_ROWS, DROPOUT_BAD_ARGUMENT, DROPOUT_NO_FORWARD_PASS},
  {"a training with more rows than the mask takes", 0.5, true, MISTAKE_TOO_MANY_ROWS, DROPOUT_TOO_LARGE, DROPOUT_NO_FORWARD_PASS},
  {"a training with a rate of 0 and without an input", 0.0, true, MISTAKE_NO_INPUT, DROPOUT_BAD_ARGUMENT, DROPOUT_NO_FORWARD_PASS},
  {"a training with a rate of 0 and without an output", 0.0, true, MISTAKE_NO_OUTPUT, DROPOUT_BAD_ARGUMENT, DROPOUT_NO_FORWARD_PASS},
  {"a training with a rate of 0 whose arrays share memory", 0.0, true, MISTAKE_SHARED_ARRAYS, DROPOUT_BAD_ARGUMENT, DROPOUT_NO_FORWARD_PASS},
  {"a training with a rate of 0 and too many rows", 0.0, true, MISTAKE_TOO_MANY_ROWS, DROPOUT_TOO_LARGE, DROPOUT_NO_FORWARD_PASS},
  {"a backward pass without a mask", 0.5, false, MISTAKE_NO_MASK, DROPOUT_BAD_ARGUMENT, DROPOUT_OK},
  {"a backward pass without arrays", 0.5, false, MISTAKE_NO_PASS, DROPOUT_BAD_ARGUMENT, DROPOUT_OK},
  {"a backward pass without the gradient of the output", 0.5, false, MISTAKE_NO_INPUT, DROPOUT_BAD_ARGUMENT, DROPOUT_OK},
  {"a backward pass without a place for the gradient", 0.5, false, MISTAKE_NO_OUTPUT, DROPOUT_BAD_ARGUMENT, DROPOUT_OK},
  {"a backward pass whose arrays share memory", 0.5, false, MISTAKE_SHARED_ARRAYS, DROPOUT_BAD_ARGUMENT, DROPOUT_OK},
  {"a backward pass whose arrays share the last value", 0.5, false, MISTAKE_SHARED_END, DROPOUT_BAD_ARGUMENT, DROPOUT_OK},
  {"a backward pass without rows", 0.5, false, MISTAKE_NO_ROWS, DROPOUT_WRONG_FORM, DROPOUT_OK},
  {"a backward pass with fewer rows", 0.5, false, MISTAKE_FEWER_ROWS, DROPOUT_WRONG_FORM, DROPOUT_OK},
  {"a backward pass with more rows", 0.5, false, MISTAKE_MORE_ROWS, DROPOUT_WRONG_FORM, DROPOUT_OK},
};

/**
 * Give the number of rows of a call.
 *
 * @param enum mistake mistake
 *   What is wrong with the call.
 *
 * @return size_t
 *   The number of rows, at most ARRAY_ROWS.
 */
static size_t choose_rows(enum mistake mistake) {
  if (mistake == MISTAKE_NO_ROWS) {
    return 0;
  }
  if (mistake == MISTAKE_FEWER_ROWS) {
    return ROWS - 1;
  }
  if (mistake == MISTAKE_MORE_ROWS) {
    return ROWS + 1;
  }
  return (mistake == MISTAKE_TOO_MANY_ROWS) ? MOST_ROWS + 1 : ROWS;
}

/**
 * Give the array that a call reads.
 *
 * @param enum mistake mistake
 *   What is wrong with the call.
 * @param const double *results
 *   The place for the results, which two mistakes read too.
 *
 * @return const double*
 *   The array, or NULL.
 */
static const double* choose_input(enum mistake mistake, const double *results) {
  if (mistake == MISTAKE_NO_INPUT) {
    return NULL;
  }
  return (mistake == MISTAKE_SHARED_ARRAYS || mistake == MISTAKE_SHARED_END) ? results : values;
}

/**
 * Give the array that a call writes.
 *
 * @param enum mistake mistake
 *   What is wrong with the call.
 * @param double *results
 *   The place for the results of twice as many values.
 *
 * @return double*
 *   The array, or NULL.
 */
static double* choose_output(enum mistake mistake, double *results) {
  if (mistake == MISTAKE_NO_OUTPUT) {
    return NULL;
  }
  if (mistake == MISTAKE_SHARED_ARRAYS) {
    return &results[1];
  }
  return (mistake == MISTAKE_SHARED_END) ? &results[(ROWS * FEATURES) - 1] : results;
}

/**
 * Make a call with its mistake.
 *
 * @param const struct refused_call *test
 *   The call.
 * @param struct dropout_mask *mask
 *   The mask.
 * @param double *results
 *   The place for 2 * VALUES numbers.
 * @param struct unit_test_planned_numbers *draws
 *   The random numbers.
 *
 * @return enum dropout_status
 *   What the function says.
 */
static enum dropout_status make_call(const struct refused_call *test, struct dropout_mask *mask, double *results, struct unit_test_planned_numbers *draws) {
  struct dropout_mask *used_mask = (test->mistake == MISTAKE_NO_MASK) ? NULL : mask;
  const double *input = choose_input(test->mistake, results);
  double *output = choose_output(test->mistake, results);
  size_t row_count = choose_rows(test->mistake);
  if (test->is_forward) {
    struct dropout_forward_pass forward = plan_forward_pass(input, output, row_count, draws);
    if (test->mistake == MISTAKE_NO_GENERATOR) {
      forward.uniform = NULL;
    }
    return dropout_forward(used_mask, (test->mistake == MISTAKE_NO_PASS) ? NULL : &forward);
  }
  const struct dropout_backward_pass backward = {.d_output = input, .d_input = output, .row_count = row_count};
  return dropout_backward(used_mask, (test->mistake == MISTAKE_NO_PASS) ? NULL : &backward);
}

/**
 * Check one call: it is refused, writes and draws nothing, and leaves the right state behind.
 *
 * @param const struct refused_call *test
 *   The call.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_refused_call(const struct refused_call *test) {
  static const double draw = 0.75;
  struct unit_test_planned_numbers draws = {.numbers = &draw, .count = 1, .given_count = 0};
  struct dropout_mask *mask = create_test_mask(MOST_ROWS, FEATURES, test->rate);
  double output[VALUES];
  const struct dropout_forward_pass good_pass = plan_forward_pass(values, output, ROWS, &draws);
  const struct dropout_backward_pass backward = {.d_output = values, .d_input = output, .row_count = ROWS};
  enum dropout_status first_status = dropout_forward(mask, &good_pass);
  draws.given_count = 0;
  double results[2 * VALUES];
  unit_test_mark_doubles(results, 2 * VALUES);
  enum dropout_status status = make_call(test, mask, results, &draws);
  size_t failure_count = unit_test_report(test->name, "is refused", first_status == DROPOUT_OK && status == test->expected);
  size_t change_count = unit_test_count_changed_doubles(results, 2 * VALUES);
  failure_count += unit_test_report(test->name, "writes and draws nothing", change_count == 0 && draws.given_count == 0);
  status = dropout_backward(mask, &backward);
  failure_count += unit_test_report(test->name, (test->expected_after == DROPOUT_OK) ? "leaves the pass before it" : "leaves no pass behind", status == test->expected_after);
  status = dropout_forward(mask, &good_pass);
  first_status = dropout_backward(mask, &backward);
  dropout_mask_destroy(&mask);
  return failure_count + unit_test_report(test->name, "can be followed by a good training", status == DROPOUT_OK && first_status == DROPOUT_OK);
}

/**
 * Check that a backward pass before any forward pass is refused.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_missing_forward_pass(void) {
  struct dropout_mask *mask = create_test_mask(MOST_ROWS, FEATURES, 0.5);
  double results[VALUES];
  unit_test_mark_doubles(results, VALUES);
  const struct dropout_backward_pass pass = {.d_output = values, .d_input = results, .row_count = ROWS};
  enum dropout_status status = dropout_backward(mask, &pass);
  dropout_mask_destroy(&mask);
  size_t change_count = unit_test_count_changed_doubles(results, VALUES);
  return unit_test_report("dropout_backward()", "is refused before the first forward pass", status == DROPOUT_NO_FORWARD_PASS && change_count == 0);
}

/**
 * Check what a wrong number of the generator does: the call is refused, nothing is written, no
 * further number is drawn, and no backward pass is possible.
 *
 * @param double number
 *   The number.
 * @param size_t place
 *   Its place among the draws.
 *
 * @return size_t
 *   How many checks failed.
 */
static size_t check_wrong_draw(double number, size_t place) {
  double draws[FEATURES] = {0.75, 0.25, 0.75};
  struct unit_test_planned_numbers planned = {.numbers = draws, .count = FEATURES, .given_count = 0};
  struct dropout_mask *mask = create_test_mask(1, FEATURES, 0.5);
  double results[FEATURES];
  const struct dropout_forward_pass forward = plan_forward_pass(values, results, 1, &planned);
  const struct dropout_backward_pass backward = {.d_output = values, .d_input = results, .row_count = 1};
  enum dropout_status status = dropout_forward(mask, &forward);
  draws[place] = number;
  planned.given_count = 0;
  unit_test_mark_doubles(results, FEATURES);
  enum dropout_status wrong_status = dropout_forward(mask, &forward);
  enum dropout_status backward_status = dropout_backward(mask, &backward);
  dropout_mask_destroy(&mask);
  char name[NAME_SIZE];
  (void)snprintf(name, sizeof(name), "draw %zu of %g", place + 1, number); // The room is enough for each number.
  size_t failure_count = unit_test_report(name, "is refused", status == DROPOUT_OK && wrong_status == DROPOUT_CALLBACK_FAILED);
  size_t change_count = unit_test_count_changed_doubles(results, FEATURES);
  failure_count += unit_test_report(name, "writes nothing", change_count == 0);
  failure_count += unit_test_report(name, "is the last one", planned.given_count == place + 1);
  return failure_count + unit_test_report(name, "leaves no pass behind", backward_status == DROPOUT_NO_FORWARD_PASS);
}

/** {@inheritdoc} */
size_t run_refusal_unit_tests(void) {
  size_t failure_count = check_missing_pointers();
  for (size_t i = 0; i < sizeof(creations) / sizeof(creations[0]); i++) {
    failure_count += check_creation(&creations[i]);
  }
  for (size_t i = 0; i < sizeof(refused_calls) / sizeof(refused_calls[0]); i++) {
    failure_count += check_refused_call(&refused_calls[i]);
  }
  failure_count += check_missing_forward_pass();
  static const double wrong_numbers[] = {1.0, -0x1p-1074, INFINITY, -INFINITY, NAN};
  for (size_t i = 0; i < sizeof(wrong_numbers) / sizeof(wrong_numbers[0]); i++) {
    for (size_t place = 0; place < FEATURES; place++) {
      failure_count += check_wrong_draw(wrong_numbers[i], place);
    }
  }
  return failure_count;
}
